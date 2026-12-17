import Foundation
import XCTest
@testable import MLXInferenceCore

final class HFModelSearchLifecycleTests: XCTestCase {

    private final class RequestLog: @unchecked Sendable {
        private let lock = NSLock()
        private var urls: [URL] = []

        func record(_ url: URL) {
            lock.lock()
            urls.append(url)
            lock.unlock()
        }

        func snapshot() -> [URL] {
            lock.lock()
            defer { lock.unlock() }
            return urls
        }
    }

    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false

        func set() {
            lock.lock()
            value = true
            lock.unlock()
        }

        var isSet: Bool {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
    }

    private func httpResponse(url: URL, status: Int = 200, headers: [String: String]? = nil) -> HTTPURLResponse {
        HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
    }

    private func encodeModels(_ items: [(id: String, tags: [String]?)]) -> Data {
        let payload: [[String: Any]] = items.map { item in
            var dict: [String: Any] = ["id": item.id, "likes": 10, "downloads": 100]
            if let tags = item.tags {
                dict["tags"] = tags
            }
            return dict
        }
        return try! JSONSerialization.data(withJSONObject: payload)
    }

    @MainActor
    private func waitUntil(
        timeoutSeconds: Double = 2.0,
        _ description: String,
        condition: @MainActor () -> Bool
    ) async -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        let met = condition()
        if !met {
            XCTFail("Timed out waiting for: \(description)")
        }
        return met
    }

    // MARK: — Pure Parsing & URL Safety

    func testNextPageURLParsingHandlesValidCommasMalformedBracketsAndInvalidURLs() {
        XCTAssertEqual(
            HFModelSearchService.nextPageURL(
                fromLinkHeader: #"<https://huggingface.co/api/models?cursor=abc&limit=20>; rel="next""#
            ),
            "https://huggingface.co/api/models?cursor=abc&limit=20"
        )
        XCTAssertEqual(
            HFModelSearchService.nextPageURL(
                fromLinkHeader: #"<https://huggingface.co/api/models?cursor=p1>; rel="prev", <https://huggingface.co/api/models?cursor=a,b>; rel="next""#
            ),
            "https://huggingface.co/api/models?cursor=a,b"
        )
        XCTAssertEqual(
            HFModelSearchService.nextPageURL(
                fromLinkHeader: #"<https://huggingface.co/api/models?cursor=unquoted>; rel=next"#
            ),
            "https://huggingface.co/api/models?cursor=unquoted"
        )
        XCTAssertEqual(
            HFModelSearchService.nextPageURL(
                fromLinkHeader: #"<https://huggingface.co/api/models?cursor=multi>; rel="collection next""#
            ),
            "https://huggingface.co/api/models?cursor=multi"
        )
        // Reversed brackets must not crash with String index out-of-bounds.
        XCTAssertNil(HFModelSearchService.nextPageURL(fromLinkHeader: #">bad<; rel="next""#))
        XCTAssertNil(HFModelSearchService.nextPageURL(fromLinkHeader: #"<>; rel="next""#))
        XCTAssertNil(HFModelSearchService.nextPageURL(fromLinkHeader: #"<not a url>; rel="next""#))
        XCTAssertNil(HFModelSearchService.nextPageURL(fromLinkHeader: #"<https://huggingface.co/api/models?p=2>; rel="next-page""#))
        XCTAssertNil(HFModelSearchService.nextPageURL(fromLinkHeader: nil))
    }

    func testDirectRepoIdAndModelDetailURLHandling() {
        XCTAssertEqual(
            HFModelSearchService.directRepoId(from: "  mlx-community/Qwen2.5-7B-Instruct-4bit \n"),
            "mlx-community/Qwen2.5-7B-Instruct-4bit"
        )
        XCTAssertNil(HFModelSearchService.directRepoId(from: "qwen 2.5/3"))
        XCTAssertNil(HFModelSearchService.directRepoId(from: "/owner/repo/"))
        XCTAssertNil(HFModelSearchService.directRepoId(from: "owner/repo/extra"))
        XCTAssertNil(HFModelSearchService.directRepoId(from: "../secret"))
        XCTAssertNil(HFModelSearchService.directRepoId(from: "owner/repo?foo=1"))
        XCTAssertNil(HFModelSearchService.directRepoId(from: "owner/repo#frag"))

        // Safe percent-encoding for spaces, Unicode, and reserved characters (no force-unwrap crash).
        let encoded = HFModelSearchService.modelDetailURL(for: "org/Qwen 2.5 模型#1")
        XCTAssertNotNil(encoded)
        XCTAssertEqual(encoded?.host, "huggingface.co")
        XCTAssertTrue(encoded?.absoluteString.contains("Qwen%202.5") == true)
        XCTAssertNil(HFModelSearchService.modelDetailURL(for: ""))
        XCTAssertNil(HFModelSearchService.modelDetailURL(for: "org/../secret"))
    }

    // MARK: — Service Pagination, Crash Safety & Cancellation

    @MainActor
    func testFullPageWithoutNextLinkDoesNotRefetchPageOneOrDuplicateResults() async {
        let log = RequestLog()
        // 20 items (= pageSize): 16 GGUF filtered out + 4 MLX kept (< 10 target), with NO Link header.
        var rawItems: [(id: String, tags: [String]?)] = (1...16).map { ("org/model-\($0)-GGUF", ["gguf"]) }
        rawItems += (1...4).map { ("mlx-community/Qwen-\($0)B-4bit", ["safetensors"]) }
        let pageData = encodeModels(rawItems)
        let detailData = #"{"usedStorage": 2000000000}"#.data(using: .utf8)!

        let service = HFModelSearchService(
            fetchData: { [self] url in
                log.record(url)
                if url.path == "/api/models" {
                    return (pageData, self.httpResponse(url: url))
                }
                return (detailData, self.httpResponse(url: url))
            },
            debounceNanoseconds: 0
        )

        service.search(query: "qwen", sort: .trending)
        let finished = await waitUntil("initial search finishes") {
            !service.isSearching && !service.results.isEmpty
        }
        guard finished else { return }

        let listRequests = log.snapshot().filter { $0.path == "/api/models" }
        XCTAssertEqual(listRequests.count, 1, "Must not re-fetch page 1 when Link rel=next is absent")
        XCTAssertEqual(service.results.map(\.id), [
            "mlx-community/Qwen-1B-4bit",
            "mlx-community/Qwen-2B-4bit",
            "mlx-community/Qwen-3B-4bit",
            "mlx-community/Qwen-4B-4bit",
        ])
        XCTAssertFalse(service.hasMore)

        // Subsequent loadMore() must be a no-op with no cursor.
        service.loadMore()
        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertEqual(log.snapshot().filter { $0.path == "/api/models" }.count, 1)
    }

    @MainActor
    func testModelIDWithSpacesAndUnicodeInPageDoesNotCrashDetailFetch() async {
        let log = RequestLog()
        let pageData = encodeModels([
            ("org/Qwen 2.5 模型#1", ["safetensors"]),
            ("org/../secret", ["safetensors"]),
            ("mlx-community/Clean-7B-4bit", ["safetensors"]),
        ])
        let detailData = #"{"usedStorage": 4200000000}"#.data(using: .utf8)!

        let service = HFModelSearchService(
            fetchData: { [self] url in
                log.record(url)
                if url.path == "/api/models" {
                    return (pageData, self.httpResponse(url: url))
                }
                return (detailData, self.httpResponse(url: url))
            },
            debounceNanoseconds: 0
        )

        service.search(query: "qwen", sort: .trending)
        let finished = await waitUntil("search with spaces/unicode/reserved model IDs finishes") {
            !service.isSearching && service.results.count == 3
        }
        guard finished else { return }

        XCTAssertNil(service.errorMessage)
        let detailRequests = log.snapshot().filter { $0.path != "/api/models" }
        XCTAssertEqual(
            Set(detailRequests.map(\.absoluteString)),
            Set([
                "https://huggingface.co/api/models/org/Qwen%202.5%20%E6%A8%A1%E5%9E%8B%231",
                "https://huggingface.co/api/models/mlx-community/Clean-7B-4bit",
            ]),
            "Detail requests must percent-encode reserved characters in-path and skip traversal IDs"
        )
        XCTAssertTrue(detailRequests.allSatisfy { $0.fragment == nil && $0.query == nil })
        XCTAssertEqual(service.results.map(\.id), [
            "org/Qwen 2.5 模型#1",
            "org/../secret",
            "mlx-community/Clean-7B-4bit",
        ])
        XCTAssertEqual(service.results[0].usedStorage, 4_200_000_000)
        XCTAssertNil(service.results[1].usedStorage)
        XCTAssertEqual(service.results[2].usedStorage, 4_200_000_000)
    }

    @MainActor
    func testPaginationDeduplicatesOverlappingIDsAcrossPages() async {
        let page1Items = (1...20).map { ("mlx-community/Model-\($0)-4bit", ["safetensors"] as [String]?) }
        let page2Items: [(id: String, tags: [String]?)] = [
            ("mlx-community/Model-19-4bit", ["safetensors"]),
            ("mlx-community/Model-20-4bit", ["safetensors"]),
            ("mlx-community/Model-21-4bit", ["safetensors"]),
        ]
        let page1Data = encodeModels(page1Items)
        let page2Data = encodeModels(page2Items)
        let detailData = #"{"usedStorage": 1500000000}"#.data(using: .utf8)!
        let nextURL = "https://huggingface.co/api/models?cursor=p2,x&limit=20"

        let service = HFModelSearchService(
            fetchData: { [self] url in
                if url.absoluteString == nextURL {
                    return (page2Data, self.httpResponse(url: url))
                }
                if url.path == "/api/models" {
                    return (
                        page1Data,
                        self.httpResponse(url: url, headers: ["Link": "<\(nextURL)>; rel=\"next\""])
                    )
                }
                return (detailData, self.httpResponse(url: url))
            },
            debounceNanoseconds: 0
        )

        service.search(query: "model", sort: .trending)
        let page1Done = await waitUntil("page 1 completes") {
            !service.isSearching && service.results.count == 20
        }
        guard page1Done else { return }
        XCTAssertTrue(service.hasMore)

        service.loadMore()
        let page2Done = await waitUntil("page 2 completes") {
            !service.isSearching && !service.hasMore
        }
        guard page2Done else { return }

        XCTAssertEqual(service.results.count, 21, "Overlapping IDs across pages must be deduplicated")
        XCTAssertEqual(Set(service.results.map(\.id)).count, 21)
        XCTAssertEqual(service.results.last?.id, "mlx-community/Model-21-4bit")
    }

    @MainActor
    func testNewSearchCancelsInFlightLoadMoreAndClearsStaleHasMoreOnFailure() async {
        let page1Items = (1...20).map { ("mlx-community/First-\($0)-4bit", ["safetensors"] as [String]?) }
        let page1Data = encodeModels(page1Items)
        let detailData = #"{"usedStorage": 1000000000}"#.data(using: .utf8)!
        let nextURL = "https://huggingface.co/api/models?cursor=page2&limit=20"

        let loadMoreStarted = Flag()
        let loadMoreCancelled = Flag()

        let service = HFModelSearchService(
            fetchData: { [self] url in
                if url.absoluteString == nextURL {
                    loadMoreStarted.set()
                    do {
                        try await Task.sleep(nanoseconds: 5_000_000_000)
                    } catch {
                        loadMoreCancelled.set()
                        throw error
                    }
                    return (Data("[]".utf8), self.httpResponse(url: url))
                }
                if url.path == "/api/models",
                   let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?
                    .queryItems?.first(where: { $0.name == "search" })?.value,
                   query == "replacement" {
                    return (Data(), self.httpResponse(url: url, status: 500))
                }
                if url.path == "/api/models" {
                    return (
                        page1Data,
                        self.httpResponse(url: url, headers: ["Link": "<\(nextURL)>; rel=\"next\""])
                    )
                }
                return (detailData, self.httpResponse(url: url))
            },
            debounceNanoseconds: 0
        )

        service.search(query: "first", sort: .trending)
        let page1Done = await waitUntil("first search finishes") {
            !service.isSearching && service.hasMore && service.results.count == 20
        }
        guard page1Done else { return }

        service.loadMore()
        let started = await waitUntil("loadMore request starts") { loadMoreStarted.isSet }
        guard started else { return }

        // Replace with a failing search while loadMore() is in flight.
        service.search(query: "replacement", sort: .trending)
        let replacedDone = await waitUntil("replacement search finishes and cancels loadMore") {
            !service.isSearching && service.errorMessage != nil && loadMoreCancelled.isSet
        }
        guard replacedDone else { return }

        XCTAssertTrue(loadMoreCancelled.isSet, "New search must cancel in-flight loadMore task")
        XCTAssertEqual(service.results.count, 0)
        XCTAssertFalse(service.hasMore, "Failed replacement search must not inherit stale hasMore")
        XCTAssertEqual(service.errorMessage, "HuggingFace API unavailable")
    }

    @MainActor
    func testLoadMoreDuringDebounceWindowDoesNotFetchPreviousCursor() async {
        let log = RequestLog()
        let firstItems = (1...20).map { ("mlx-community/First-\($0)-4bit", ["safetensors"] as [String]?) }
        let stalePage2Items = [("mlx-community/StalePage2-1-4bit", ["safetensors"] as [String]?)]
        let secondItems = [("mlx-community/Second-1-4bit", ["safetensors"] as [String]?)]
        let firstData = encodeModels(firstItems)
        let stalePage2Data = encodeModels(stalePage2Items)
        let secondData = encodeModels(secondItems)
        let detailData = #"{"usedStorage": 1000000000}"#.data(using: .utf8)!
        let oldNextURL = "https://huggingface.co/api/models?cursor=first_p2&limit=20"

        let service = HFModelSearchService(
            fetchData: { [self] url in
                log.record(url)
                if url.absoluteString == oldNextURL {
                    return (stalePage2Data, self.httpResponse(url: url))
                }
                if url.path == "/api/models",
                   let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?
                    .queryItems?.first(where: { $0.name == "search" })?.value {
                    if query == "second" {
                        return (secondData, self.httpResponse(url: url))
                    }
                    return (
                        firstData,
                        self.httpResponse(url: url, headers: ["Link": "<\(oldNextURL)>; rel=\"next\""])
                    )
                }
                return (detailData, self.httpResponse(url: url))
            },
            debounceNanoseconds: 150_000_000
        )

        service.search(query: "first", sort: .trending)
        let firstDone = await waitUntil("first debounced search finishes") {
            !service.isSearching && service.hasMore && service.results.count == 20
        }
        guard firstDone else { return }

        // Start a new search and immediately call loadMore() inside the debounce window.
        service.search(query: "second", sort: .trending)
        XCTAssertFalse(service.hasMore, "Starting a new search must synchronously clear hasMore")
        service.loadMore()

        let secondDone = await waitUntil("second debounced search finishes") {
            !service.isSearching && service.results.map(\.id).contains("mlx-community/Second-1-4bit")
        }
        guard secondDone else { return }

        XCTAssertFalse(
            log.snapshot().map(\.absoluteString).contains(oldNextURL),
            "loadMore() during debounce must not fetch the previous query's cursor"
        )
        XCTAssertEqual(service.results.map(\.id), ["mlx-community/Second-1-4bit"])
        XCTAssertFalse(service.hasMore)
    }

    @MainActor
    func testDirectRepoSearchTrimsWhitespaceAndPopulatesStorage() async {
        let log = RequestLog()
        let detailJSON = #"{"id":"mlx-community/Qwen3-8B-4bit","likes":55,"downloads":1200,"pipeline_tag":"text-generation","tags":["mlx","safetensors"],"usedStorage":4800000000}"#.data(using: .utf8)!

        let service = HFModelSearchService(
            fetchData: { [self] url in
                log.record(url)
                return (detailJSON, self.httpResponse(url: url))
            },
            debounceNanoseconds: 0
        )

        service.search(query: "  mlx-community/Qwen3-8B-4bit  ")
        let done = await waitUntil("direct repo search completes") {
            !service.isSearching && service.results.count == 1
        }
        guard done else { return }

        XCTAssertEqual(
            log.snapshot().map(\.absoluteString),
            ["https://huggingface.co/api/models/mlx-community/Qwen3-8B-4bit"]
        )
        XCTAssertEqual(service.results.first?.id, "mlx-community/Qwen3-8B-4bit")
        XCTAssertEqual(service.results.first?.usedStorage, 4_800_000_000)
        XCTAssertFalse(service.hasMore)
        XCTAssertNil(service.errorMessage)
    }
}
