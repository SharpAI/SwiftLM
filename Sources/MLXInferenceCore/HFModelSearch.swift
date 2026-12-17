// HFModelSearch.swift — Live HuggingFace model search for MLX models
//
// API: https://huggingface.co/api/models?library=mlx&pipeline_tag=text-generation
//      &search=<query>&sort=trending&limit=20&full=false
//
// Mirrors the Aegis-AI pattern (LocalLanguageModels.tsx + modelService.ts):
//   library=mlx  →  filters to MLX-format models (mlx-community and others)
//   pipeline_tag →  text-generation or text2text-generation
//   sort         →  trending (default), downloads, likes, lastModified

import Foundation

// MARK: — HF API model result

public struct HFModelResult: Identifiable, Sendable, Decodable {
    public let id: String               // e.g. "mlx-community/Qwen2.5-7B-Instruct-4bit"
    public let likes: Int?
    public let downloads: Int?
    public let pipeline_tag: String?    // "text-generation"
    public let tags: [String]?
    
    // Dynamically fetched after initial list
    public var usedStorage: Int64? = nil

    // Computed helpers
    public var repoOwner: String { String(id.split(separator: "/").first ?? "") }
    public var repoName: String  { String(id.split(separator: "/").last  ?? "") }
    public var isMlxCommunity: Bool { repoOwner == "mlx-community" }

    public var formatDisplay: String {
        guard let t = tags else { return "MLX" }
        if t.contains("gguf") { return "GGUF" }
        if t.contains("safetensors") { return "MLX" }
        return "MLX" // Default assumption from mlx-community
    }

    public var storageDisplay: String? {
        guard let s = usedStorage else { return nil }
        if s >= 1_000_000_000 {
            return String(format: "%.1f GB", Double(s) / 1_000_000_000)
        } else {
            return String(format: "%.1f MB", Double(s) / 1_000_000)
        }
    }

    /// Best-effort parameter size extracted from the model ID name.
    public var paramSizeHint: String? {
        let patterns = [
            #"(\d+)[xX](\d+(?:\.\d+)?)[Bb](?![Ii][Tt])"#,   // 8x7B, 2x3.5B MoE; not 4bit
            #"(\d+(?:\.\d+)?)[BbmM](?![Ii][Tt])"#           // 7B, 0.5B, 350M; not 4bit / 8bits
        ]
        for pattern in patterns {
            if let match = repoName.range(of: pattern, options: .regularExpression) {
                return String(repoName[match])
            }
        }
        return nil
    }

    /// True if the model name suggests MoE architecture.
    public var isMoE: Bool {
        let lower = repoName.lowercased()
        return lower.contains("moe") || lower.contains("-a") || lower.contains("_a")
    }

    public var downloadsDisplay: String {
        guard let d = downloads else { return "" }
        if d >= 1_000_000 { return String(format: "%.1fM↓", Double(d) / 1_000_000) }
        if d >= 1_000     { return String(format: "%.0fk↓", Double(d) / 1_000) }
        return "\(d)↓"
    }

    public var likesDisplay: String {
        guard let l = likes, l > 0 else { return "" }
        if l >= 1_000 { return String(format: "%.0fk♥", Double(l) / 1_000) }
        return "\(l)♥"
    }
}

// MARK: — Sort options (matching Aegis-AI LocalLanguageModels sort selector)

public enum HFSortOption: String, CaseIterable, Sendable {
    case trending    = "trendingScore"
    case downloads   = "downloads"
    case likes       = "likes"
    case lastModified = "lastModified"

    public var label: String {
        switch self {
        case .trending:     return "Trending"
        case .downloads:    return "Downloads"
        case .likes:        return "Likes"
        case .lastModified: return "Newest"
        }
    }
}

// MARK: — Size Filter

public enum HFSizeFilter: CaseIterable, Sendable, Equatable {
    case under0_5B, under1B, under3B, under7B, under13B, under32B, all

    public var label: String {
        switch self {
        case .under0_5B: return "≤0.5B"
        case .under1B: return "≤1B"
        case .under3B: return "≤3B"
        case .under7B: return "≤7B"
        case .under13B: return "≤13B"
        case .under32B: return "≤32B"
        case .all: return "All"
        }
    }

    public func matches(_ paramSizeText: String?) -> Bool {
        if self == .all { return true }
        guard let txt = paramSizeText?.lowercased() else { return false }
        
        let size: Double
        if txt.hasSuffix("m") {
            let mStr = String(txt.dropLast())
            guard let mSize = Double(mStr) else { return false }
            size = mSize / 1000.0 // Convert to Billions
        } else if txt.hasSuffix("b") {
            let bStr = String(txt.dropLast())
            if let xIdx = bStr.firstIndex(of: "x") {
                guard let count = Double(bStr[..<xIdx]),
                      let expertSize = Double(bStr[bStr.index(after: xIdx)...]) else { return false }
                size = count * expertSize
            } else {
                guard let bSize = Double(bStr) else { return false }
                size = bSize
            }
        } else {
            return false
        }
        
        switch self {
        case .under0_5B: return size <= 0.6
        case .under1B: return size <= 1.5 // Grace margin for 1.3B etc.
        case .under3B: return size <= 3.8 // Grace margin for 3.5B etc.
        case .under7B: return size <= 7.5
        case .under13B: return size <= 14.0
        case .under32B: return size <= 33.0
        case .all: return true
        }
    }
}

// MARK: — HFModelSearchService

@MainActor
public final class HFModelSearchService: ObservableObject {
    typealias DataFetcher = @Sendable (URL) async throws -> (Data, URLResponse)

    public static let shared = HFModelSearchService()

    @Published public var results: [HFModelResult] = []
    @Published public var isSearching = false
    @Published public var errorMessage: String? = nil
    @Published public var hasMore = false
    @Published public var strictMLX: Bool = true

    private let hfBase = "https://huggingface.co/api/models"
    private let maxFetchTries = 3
    private let pageSize = 20
    private let fetchData: DataFetcher
    private let debounceNanoseconds: UInt64

    private var nextPageUrlString: String? = nil
    private var currentQuery = ""
    private var currentSort = HFSortOption.trending
    private var currentSizeFilter = HFSizeFilter.all
    private var debounceTask: Task<Void, Never>? = nil
    private var loadMoreTask: Task<Void, Never>? = nil
    /// Counts searches. A page fetch remembers the count it started under and publishes
    /// nothing once a newer search has started: cancelling the debounce task does not stop
    /// a fetch that is already awaiting the network, and a `loadMore()` fetch is not in
    /// that task at all. Before this, a superseded fetch wrote "Search failed: cancelled"
    /// and `isSearching = false` over the search that replaced it.
    private var generation = 0

    internal init(
        fetchData: @escaping DataFetcher = { url in try await URLSession.shared.data(from: url) },
        debounceNanoseconds: UInt64 = 300_000_000
    ) {
        self.fetchData = fetchData
        self.debounceNanoseconds = debounceNanoseconds
    }

    // MARK: — Public API

    /// Debounced search — safe to call on every keystroke.
    public func search(query: String, sort: HFSortOption = .trending, sizeFilter: HFSizeFilter = .all) {
        debounceTask?.cancel()
        loadMoreTask?.cancel()
        loadMoreTask = nil
        nextPageUrlString = nil
        hasMore = false
        generation += 1
        let sleepNanoseconds = debounceNanoseconds
        debounceTask = Task {
            if sleepNanoseconds > 0 {
                // 300ms debounce by default
                try? await Task.sleep(nanoseconds: sleepNanoseconds)
            }
            guard !Task.isCancelled else { return }
            currentQuery = query
            currentSort  = sort
            currentSizeFilter = sizeFilter
            nextPageUrlString = nil
            hasMore = false
            results = []
            await fetchPage()
        }
    }

    /// Load next page of results.
    public func loadMore() {
        guard hasMore, !isSearching, loadMoreTask == nil, nextPageUrlString != nil else { return }
        loadMoreTask = Task { await fetchPage() }
    }

    // MARK: — Parsing & URL Helpers

    /// Extract a trimmed `owner/repo` ID when the user entered a direct repository query,
    /// rejecting whitespace inside either component, empty leading/trailing slashes, or
    /// path-traversal / query-delimiter characters.
    nonisolated static func directRepoId(from query: String) -> String? {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return nil }
        let owner = parts[0]
        let repo = parts[1]
        guard !owner.isEmpty, !repo.isEmpty else { return nil }
        let hasInvalidContent: (Substring) -> Bool = { part in
            part == "." || part == ".."
                || part.contains(where: { $0.isWhitespace || $0 == "?" || $0 == "#" })
        }
        guard !hasInvalidContent(owner), !hasInvalidContent(repo) else { return nil }
        return "\(owner)/\(repo)"
    }

    /// Build a percent-encoded HuggingFace model detail URL without force-unwrapping.
    nonisolated static func modelDetailURL(for modelId: String) -> URL? {
        let trimmed = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        let segments = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard !segments.isEmpty,
              segments.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." })
        else { return nil }
        guard var url = URL(string: "https://huggingface.co/api/models") else { return nil }
        for segment in segments {
            url.appendPathComponent(String(segment), isDirectory: false)
        }
        return url
    }

    /// Extract the `rel="next"` URL from an RFC 8288 `Link` header without crashing on
    /// malformed brackets (`><`) or splitting URLs that contain commas inside `<...>`.
    nonisolated static func nextPageURL(fromLinkHeader header: String?) -> String? {
        guard let header, !header.isEmpty else { return nil }
        var index = header.startIndex
        while index < header.endIndex {
            guard let open = header[index...].firstIndex(of: "<") else { break }
            let urlStart = header.index(after: open)
            guard urlStart < header.endIndex,
                  let close = header[urlStart...].firstIndex(of: ">")
            else { break }
            let urlString = String(header[urlStart..<close])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let paramsStart = header.index(after: close)
            var scan = paramsStart
            var inQuotes = false
            while scan < header.endIndex {
                let ch = header[scan]
                if ch == "\"" {
                    inQuotes.toggle()
                } else if ch == "," && !inQuotes {
                    break
                }
                scan = header.index(after: scan)
            }
            let params = header[paramsStart..<scan]
            let isNext = params.split(separator: ";").contains { param in
                let kv = param.split(separator: "=", maxSplits: 1)
                guard kv.count == 2 else { return false }
                let key = kv[0].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                guard key == "rel" else { return false }
                let rawVal = kv[1].trimmingCharacters(in: .whitespacesAndNewlines)
                let unquoted = rawVal.trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                return unquoted.split(whereSeparator: \.isWhitespace).contains {
                    $0.lowercased() == "next"
                }
            }
            if isNext, !urlString.isEmpty,
               let parsed = URL(string: urlString),
               let scheme = parsed.scheme?.lowercased(),
               scheme == "https" || scheme == "http" {
                return urlString
            }
            index = scan < header.endIndex ? header.index(after: scan) : header.endIndex
        }
        return nil
    }

    // MARK: — Private

    private func fetchDirectRepo(_ modelId: String) async -> HFModelResult? {
        guard let url = Self.modelDetailURL(for: modelId) else { return nil }
        do {
            let (data, resp) = try await fetchData(url)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return nil }
            struct Detail: Decodable {
                let id: String
                let likes: Int?
                let downloads: Int?
                let pipeline_tag: String?
                let tags: [String]?
                let usedStorage: Int64?
            }
            guard let detail = try? JSONDecoder().decode(Detail.self, from: data) else { return nil }
            var result = HFModelResult(
                id: detail.id,
                likes: detail.likes,
                downloads: detail.downloads,
                pipeline_tag: detail.pipeline_tag,
                tags: detail.tags
            )
            result.usedStorage = detail.usedStorage
            return result
        } catch { return nil }
    }

    private func fetchPage() async {
        print("HFSearch: fetchPage started. Query: '\(currentQuery)' Sort: \(currentSort.rawValue)")
        let generation = self.generation
        // True once a newer search has started (or this fetch's task was cancelled with
        // it): the published state belongs to that search, so this one stops here.
        func superseded() -> Bool { Task.isCancelled || generation != self.generation }
        isSearching = true
        errorMessage = nil

        // ── Direct repo ID fast-path ──────────────────────────────────────
        // If the query looks like "owner/model-name" skip search entirely
        // and hit the model detail endpoint. This is needed because the HF
        // search API filters on pipeline_tag which many MLX uploads don't match.
        if let directId = Self.directRepoId(from: currentQuery) {
            let result = await fetchDirectRepo(directId)
            if superseded() { return }
            if let result {
                results = [result]
            } else {
                // Also try with prefix variants (e.g. user typed partial name without quant suffix)
                results = []
                errorMessage = nil
            }
            isSearching = false
            hasMore = false
            loadMoreTask = nil
            print("HFSearch: fetchPage finished")
            return
        }

        var localResults: [HFModelResult] = []
        var tries = 0
        let fetcher = self.fetchData

        while localResults.count < 10 && tries < maxFetchTries {
            tries += 1

            var urlToFetch: URL
            if let next = nextPageUrlString, let url = URL(string: next) {
                urlToFetch = url
            } else {
                var finalQuery = currentQuery.trimmingCharacters(in: .whitespacesAndNewlines)
                if !strictMLX && !finalQuery.lowercased().contains("mlx") && !finalQuery.isEmpty {
                    finalQuery = finalQuery + " mlx"
                }

                guard var components = URLComponents(string: hfBase) else { break }
                var queryItems: [URLQueryItem] = [
                    // NOTE: pipeline_tag intentionally omitted — many MLX uploads use
                    // text2text-generation, feature-extraction, etc. Filtering by
                    // pipeline_tag causes legitimate models to disappear from results.
                    URLQueryItem(name: "sort",  value: currentSort.rawValue),
                    URLQueryItem(name: "limit", value: "\(pageSize)"),
                    URLQueryItem(name: "full",  value: "false"),
                ]
                if !finalQuery.isEmpty {
                    queryItems.append(URLQueryItem(name: "search", value: finalQuery))
                }
                if strictMLX {
                    queryItems.append(URLQueryItem(name: "library", value: "mlx"))
                }
                components.queryItems = queryItems
                guard let constructedUrl = components.url else { break }
                urlToFetch = constructedUrl
            }

            do {
                let (data, response) = try await fetcher(urlToFetch)
                if superseded() { return }
                guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                    errorMessage = "HuggingFace API unavailable"
                    break
                }

                nextPageUrlString = Self.nextPageURL(
                    fromLinkHeader: http.value(forHTTPHeaderField: "Link")
                )

                var page = try JSONDecoder().decode([HFModelResult].self, from: data)
                let originalPageCount = page.count

                // Strip GGUF models explicitly (SwiftLM engine only locally loads MLX tensors)
                page = page.filter { result in
                    let isGGUF = result.formatDisplay == "GGUF" || result.id.lowercased().contains("gguf")
                    return !isGGUF
                }

                // Local Size Filtering
                if currentSizeFilter != .all {
                    page = page.filter { currentSizeFilter.matches($0.paramSizeHint) }
                }

                if !page.isEmpty {
                    // Fetch usedStorage for each matched model seamlessly without throwing
                    await withTaskGroup(of: (Int, Int64?).self) { group in
                        for i in 0..<page.count {
                            guard let detailUrl = Self.modelDetailURL(for: page[i].id) else {
                                continue
                            }
                            group.addTask {
                                do {
                                    let (detailData, detailResp) = try await fetcher(detailUrl)
                                    guard let httpD = detailResp as? HTTPURLResponse, httpD.statusCode == 200 else { return (i, nil) }
                                    struct HFFullDetails: Decodable { let usedStorage: Int64? }
                                    let details = try? JSONDecoder().decode(HFFullDetails.self, from: detailData)
                                    return (i, details?.usedStorage)
                                } catch { return (i, nil) }
                            }
                        }
                        for await (index, size) in group {
                            if let size = size { page[index].usedStorage = size }
                        }
                    }
                    if superseded() { return }
                    localResults.append(contentsOf: page)
                }

                if originalPageCount < pageSize || nextPageUrlString == nil {
                    hasMore = false
                    break // end of HF pagination — never loop back to page 1 without a next cursor
                } else {
                    hasMore = true
                }
            } catch is CancellationError {
                return
            } catch let error as URLError where error.code == .cancelled {
                // The request was cancelled with this fetch's task: a newer search's doing.
                return
            } catch {
                if superseded() { return }
                errorMessage = "Search failed: \(error.localizedDescription)"
                break
            }
        }

        if superseded() { return }
        if !localResults.isEmpty {
            var seen = Set(results.map(\.id))
            let unique = localResults.filter { seen.insert($0.id).inserted }
            results.append(contentsOf: unique)
        }

        isSearching = false
        loadMoreTask = nil
        print("HFSearch: fetchPage finished")
    }
}
