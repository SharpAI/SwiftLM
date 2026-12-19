// ModelStorage.swift — Platform-aware model storage resolution
// macOS: ~/.cache/huggingface/hub/ (or $HF_HUB_CACHE / $HF_HOME/hub — same as huggingface-cli)
// iOS:   ~/Library/Application Support/SwiftBuddy/Models/ (persistent, excluded from iCloud)

import Foundation

public enum ModelStorage {

    // MARK: — Platform Paths

    /// Test hook: when set, overrides `cacheRoot` entirely. Deliberately not public —
    /// tests reach it through `@testable import`.
    nonisolated(unsafe) static var cacheRootOverride: URL?

    /// Root directory where model files are stored on this platform.
    /// This is the `downloadBase` passed to `HubApi`.
    public static var cacheRoot: URL {
        if let cacheRootOverride { return cacheRootOverride }
        #if os(macOS)
        // macOS: Single source of truth with Python (huggingface-cli / mlx_lm).
        // Precedence matches huggingface_hub: HF_HUB_CACHE points at the hub
        // directory itself, HF_HOME at its parent.
        let environment = ProcessInfo.processInfo.environment
        if let hubCache = environment["HF_HUB_CACHE"], !hubCache.isEmpty {
            return URL(fileURLWithPath: hubCache)
        }
        if let hfHome = environment["HF_HOME"], !hfHome.isEmpty {
            return URL(fileURLWithPath: hfHome).appendingPathComponent("hub")
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub")
        #else
        // iOS: Application Support — persistent, NOT purgeable, excluded from iCloud
        return applicationSupportModelsRoot
        #endif
    }

    /// iOS-specific persistent models directory.
    public static var applicationSupportModelsRoot: URL {
        let base = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first!
            .appendingPathComponent("SwiftBuddy/Models", isDirectory: true)
        ensureDirectory(base)
        return base
    }

    /// HuggingFace hub subdirectory name for a model ID.
    /// e.g. "mlx-community/Qwen2.5-7B-Instruct-4bit"
    ///   → "models--mlx-community--Qwen2.5-7B-Instruct-4bit"
    public static func hubDirName(for modelId: String) -> String {
        "models--" + modelId.replacingOccurrences(of: "/", with: "--")
    }

    /// Local cache directory for a model, or nil if not downloaded.
    public static func cacheDirectory(for modelId: String) -> URL? {
        materializedDirectory(for: modelId) ?? hubCacheDirectory(for: modelId) ?? plainDirectory(for: modelId)
    }

    /// A model folder copied straight into the cache root, with no `models--` prefix
    /// and no `snapshots/` level — e.g. `<cacheRoot>/Qwen3.5-27B-oQ6/` or
    /// `<cacheRoot>/mlx-community/Qwen3.5-27B-oQ6/` (issue #110).
    static func plainDirectory(for modelId: String) -> URL? {
        guard let dir = plainDirectoryURL(for: modelId) else { return nil }
        return directoryExists(dir) ? dir : nil
    }

    private static func plainDirectoryURL(for modelId: String) -> URL? {
        let url = modelId.split(separator: "/").reduce(cacheRoot) { url, component in
            url.appendingPathComponent(String(component), isDirectory: true)
        }
        return isSafeModelDirectory(url) ? url : nil
    }

    /// Whether a URL is a location a model may legitimately occupy, i.e. a strict
    /// descendant of the cache root that is neither the root itself nor the shared
    /// `models/` wrapper.
    ///
    /// `delete()` calls `FileManager.removeItem` on the directories associated with an
    /// id, so this is a destructive-action guard and must resolve the path rather than
    /// compare strings: an id of `"models/"`, `"/models"` or `"./models"` all reduce to
    /// `<cacheRoot>/models`, and `".."` components escape the root entirely.
    static func isSafeModelDirectory(_ url: URL) -> Bool {
        // Resolve symlinks on both sides: standardizedFileURL alone is lexical, so an
        // existing symlink component under the root could point anywhere and still look
        // like a descendant. Note resolvingSymlinksInPath only resolves paths that
        // exist — for a path that does not, the two sides can end up in different
        // namespaces and the descendant check fails, i.e. it fails closed. That is the
        // safe direction, and such paths are dropped by the directoryExists filter in
        // associatedDirectories anyway.
        let root = cacheRoot.resolvingSymlinksInPath().standardizedFileURL
        let candidate = url.resolvingSymlinksInPath().standardizedFileURL
        let rootComponents = root.pathComponents
        let candidateComponents = candidate.pathComponents

        // Must be strictly below the cache root, by at least one component.
        guard candidateComponents.count > rootComponents.count,
            Array(candidateComponents.prefix(rootComponents.count)) == rootComponents
        else { return false }

        // Never the shared layout wrapper or anything directly inside it that is not a
        // concrete model (i.e. the wrapper itself or an org directory). macOS APFS is
        // case-insensitive by default, so "Models" and "models" are the same directory
        // while == on the strings is not — a case-sensitive compare here let
        // delete("Models") wipe every downloaded model (review finding on #116).
        let relative = Array(candidateComponents.dropFirst(rootComponents.count))
        let isWrapperName =
            relative[0].compare("models", options: [.caseInsensitive]) == .orderedSame
        if isWrapperName && relative.count < 3 { return false }
        return true
    }

    /// Swift Hub's materialized repository directory.
    /// `HubApi(downloadBase: cacheRoot).snapshot(from:)` writes here.
    public static func materializedDirectory(for modelId: String) -> URL? {
        let dir = materializedDirectoryURL(for: modelId)
        // Same guard delete() applies, so an org-less id like "gpt2" — which resolves to
        // <root>/models/gpt2 and is rejected there — is not loadable here either. It was
        // previously loadable but undeletable: delete() removed nothing and reported
        // success (review finding on #116). scanDownloadedModels only emits org/name, so
        // no listed model is affected.
        return directoryExists(dir) && isSafeModelDirectory(dir) ? dir : nil
    }

    private static func materializedDirectoryURL(for modelId: String) -> URL {
        cacheRoot
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent(modelId, isDirectory: true)
    }

    /// Hugging Face hub cache directory used by Python tools and older SwiftBuddy paths.
    public static func hubCacheDirectory(for modelId: String) -> URL? {
        let dir = hubCacheDirectoryURL(for: modelId)
        return directoryExists(dir) ? dir : nil
    }

    private static func hubCacheDirectoryURL(for modelId: String) -> URL {
        cacheRoot.appendingPathComponent(hubDirName(for: modelId), isDirectory: true)
    }

    private static func directoryExists(_ url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) && isDirectory.boolValue
    }

    /// The directory holding a model's weight files.
    ///
    /// Resolves through every supported layout — see `scanDownloadedModels()` — and
    /// only falls back to the canonical hub path when none of them exist. Returning a
    /// path that does not exist would silently misconfigure consumers such as SSD
    /// expert streaming, which points its reader at this directory.
    public static func snapshotDirectory(for modelId: String) -> URL {
        modelContentDirectories(for: modelId).first ?? cacheRoot
            .appendingPathComponent(hubDirName(for: modelId))
            .appendingPathComponent("snapshots/main")
    }

    /// Resolve the active snapshot directory for a model in the Hugging Face hub cache.
    /// Prefer refs/main because snapshot directories are usually commit hashes, not "main".
    public static func resolvedSnapshotDirectory(for modelId: String) -> URL? {
        guard let dir = hubCacheDirectory(for: modelId) else { return nil }

        let snapshotsDir = dir.appendingPathComponent("snapshots", isDirectory: true)
        guard FileManager.default.fileExists(atPath: snapshotsDir.path) else { return nil }

        let refsMain = dir.appendingPathComponent("refs/main")
        if let hashString = try? String(contentsOf: refsMain, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !hashString.isEmpty {
            let snapshot = snapshotsDir.appendingPathComponent(hashString, isDirectory: true)
            if FileManager.default.fileExists(atPath: snapshot.path) {
                return snapshot
            }
        }

        let mainSnapshot = snapshotsDir.appendingPathComponent("main", isDirectory: true)
        if FileManager.default.fileExists(atPath: mainSnapshot.path) {
            return mainSnapshot
        }

        guard let contents = try? FileManager.default.contentsOfDirectory(
            at: snapshotsDir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }

        let directories = contents.filter { url in
            (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        }
        return directories.count == 1 ? directories[0] : nil
    }

    /// The directory to load a model from when it does not live at the materialized
    /// `<cacheRoot>/models/<id>` path that `HubApi` resolves, i.e. when the user copied
    /// it in by hand or it came from `huggingface-cli`. Returns nil when the standard
    /// path applies, so callers keep the normal id-based flow (and its download
    /// behaviour) for everything else.
    public static func localLoadDirectory(for modelId: String) -> URL? {
        guard let directory = validatedContentDirectory(for: modelId) else { return nil }
        return localLoadDirectory(for: modelId, validatedDirectory: directory)
    }

    /// A leftover materialized directory can coexist with a valid copy elsewhere.
    /// Only use HubApi's id-based loader if the materialized copy itself validated.
    static func localLoadDirectory(for modelId: String, validatedDirectory: URL) -> URL? {
        validatedDirectory == materializedDirectoryURL(for: modelId) ? nil : validatedDirectory
    }

    /// The first directory for this model whose files actually pass verification.
    ///
    /// `isDownloaded` succeeds when *any* candidate validates, so pairing it with
    /// `modelContentDirectories.first` could hand a caller a different, broken directory
    /// — e.g. a half-deleted `snapshots/<hash>/` that still exists while the real weights
    /// sit in a hand-copied folder. Callers loading by directory have no download
    /// fallback, so the directory they get must be the one that validated.
    public static func validatedContentDirectory(for modelId: String) -> URL? {
        validatedContentDirectory(for: modelId, logFailures: false)
    }

    public static func isDownloaded(_ modelId: String) -> Bool {
        validatedContentDirectory(for: modelId) != nil
    }

    // MARK: — Model Config Inspection

    /// Read the model's maximum context length from its config.json.
    /// Checks `text_config.max_position_embeddings` first (VLM/MoE models),
    /// then falls back to top-level `max_position_embeddings`.
    public static func readMaxContextLength(for modelId: String) -> Int? {
        maxContextLength(fromConfig: readModelConfig(for: modelId))
    }

    /// Same as `readMaxContextLength(for:)` but for a model addressed by an
    /// arbitrary directory rather than a HuggingFace-cache-resolved model ID —
    /// used when loading a model the user pointed at directly (see
    /// `isLocalDirectoryPath`).
    public static func readMaxContextLength(inDirectory directory: URL) -> Int? {
        maxContextLength(fromConfig: readModelConfig(inDirectory: directory))
    }

    private static func maxContextLength(fromConfig config: [String: Any]?) -> Int? {
        guard let config else { return nil }

        // VLM/MoE models nest the context length in text_config
        if let textConfig = config["text_config"] as? [String: Any],
           let maxPos = textConfig["max_position_embeddings"] as? Int {
            return maxPos
        }

        // Standard LLMs have it at top level
        if let maxPos = config["max_position_embeddings"] as? Int {
            return maxPos
        }

        // Fallback: some models use n_ctx or max_seq_len
        if let nCtx = config["n_ctx"] as? Int { return nCtx }
        if let maxSeq = config["max_seq_len"] as? Int { return maxSeq }

        return nil
    }

    // MARK: — Local Directory Models

    /// Whether `modelId` is actually a filesystem path to a directory the user
    /// pointed the app at directly (e.g. a model on an external drive downloaded
    /// via `hf download --local-dir`), rather than a HuggingFace repo ID.
    ///
    /// Mirrors the identical check the `SwiftLM` CLI's `Server.swift` already
    /// does for `--model`: a plain `FileManager` existence + directory check, no
    /// `~` expansion (the caller is expected to hand over an already-resolved
    /// absolute path — see `ModelManagementView`'s `NSOpenPanel` flow).
    public static func isLocalDirectoryPath(_ modelId: String) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: modelId, isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    /// Whether `directory` looks like a usable model folder — same weight/config
    /// validation `verifyModelIntegrity` applies to HuggingFace-cache layouts,
    /// reused here so a folder picked via `NSOpenPanel` can be rejected with a
    /// clear error before `InferenceEngine.load` ever attempts to construct a
    /// model from it.
    public static func validateLocalModelDirectory(_ directory: URL) -> Bool {
        validateModelFiles(in: directory, logFailures: true)
    }

    /// Verifies that all required safetensors files are present in the snapshot directory.
    /// This prevents the engine from entering `.ready` state if a download was interrupted or corrupted.
    public static func verifyModelIntegrity(for modelId: String) -> Bool {
        validatedContentDirectory(for: modelId, logFailures: true) != nil
    }

    static func validatedContentDirectory(for modelId: String, logFailures: Bool) -> URL? {
        if hasIncompleteFiles(for: modelId) {
            if logFailures { print("[ModelStorage] Integrity Check Failed: Incomplete download files remain for \(modelId)") }
            return nil
        }

        for directory in modelContentDirectories(for: modelId) {
            if validateModelFiles(in: directory, logFailures: logFailures) {
                return directory
            }
        }

        if logFailures { print("[ModelStorage] Integrity Check Failed: No valid model files found for \(modelId)") }
        return nil
    }

    private static func modelContentDirectories(for modelId: String) -> [URL] {
        var directories: [URL] = []
        func append(_ url: URL?) {
            guard let url, !directories.contains(url) else { return }
            directories.append(url)
        }

        append(materializedDirectory(for: modelId))
        append(resolvedSnapshotDirectory(for: modelId))
        // Issue #110: a `models--org--name` folder copied by hand often holds the
        // weights directly, with no `snapshots/<hash>/` level for the HF cache layout.
        append(hubCacheDirectory(for: modelId))
        // …and a folder copied in without the `models--` prefix at all.
        append(plainDirectory(for: modelId))
        return directories
    }

    private static func validateModelFiles(in snapshotDir: URL, logFailures: Bool) -> Bool {
        // 0. Verify core metadata files
        let requiredJsonFiles = ["config.json", "tokenizer.json"]
        for file in requiredJsonFiles {
            let path = snapshotDir.appendingPathComponent(file)
            if !FileManager.default.fileExists(atPath: path.path) {
                // Some models might not have tokenizer.json if they use tokenizer.model, so we only strictly enforce config.json
                if file == "config.json" {
                    if logFailures { print("[ModelStorage] Integrity Check Failed: Missing \(file) in \(snapshotDir.path)") }
                    return false
                }
            } else if fileSizeResolvingSymlink(path) == 0 {
                if logFailures { print("[ModelStorage] Integrity Check Failed: \(file) is corrupted (0 bytes)") }
                return false
            }
        }

        // 1. Try to read model.safetensors.index.json
        let indexJsonPath = snapshotDir.appendingPathComponent("model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexJsonPath.path) {
            if let error = shardedIndexValidationError(at: indexJsonPath, in: snapshotDir) {
                if logFailures, let logMessage = error.logMessage {
                    print("[ModelStorage] Integrity Check Failed: \(logMessage)")
                }
                return false
            }
            return true
        }

        // 2. If no index.json, it might be a single safetensors file model
        let singleSafetensors = snapshotDir.appendingPathComponent("model.safetensors")
        if let size = fileSizeResolvingSymlink(singleSafetensors), size > 1024 {
            return true
        }

        if logFailures { print("[ModelStorage] Integrity Check Failed: No safetensors found in \(snapshotDir.path)") }
        return false
    }

    private static func shardedIndexValidationError(
        at indexJsonPath: URL,
        in snapshotDir: URL
    ) -> (logMessage: String?, diagnosticReason: String)? {
        guard let data = try? Data(contentsOf: indexJsonPath),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = json["weight_map"] as? [String: String] else {
            return (
                logMessage: nil,
                diagnosticReason: "model.safetensors.index.json is invalid or missing weight_map"
            )
        }
        // Collect all unique safetensors filenames
        let requiredFiles = Set(weightMap.values)
        guard !requiredFiles.isEmpty else {
            return (
                logMessage: "model.safetensors.index.json has empty weight_map",
                diagnosticReason: "model.safetensors.index.json has an empty weight_map"
            )
        }
        if requiredFiles.contains(where: { $0.isEmpty }) {
            return (
                logMessage: "Empty shard filename in model.safetensors.index.json",
                diagnosticReason: "model.safetensors.index.json contains an empty shard filename"
            )
        }
        var totalShardBytes: Int64 = 0
        for file in requiredFiles.sorted() {
            let filePath = snapshotDir.appendingPathComponent(file)
            var isDir: ObjCBool = false
            let exists = FileManager.default.fileExists(atPath: filePath.path, isDirectory: &isDir)
            if exists && isDir.boolValue {
                return (
                    logMessage: "\(file) is a directory, not a file",
                    diagnosticReason: "weight shard \(file) in model.safetensors.index.json is a directory, not a file"
                )
            }
            guard exists, let size = fileSizeResolvingSymlink(filePath) else {
                return (
                    logMessage: "Missing \(file)",
                    diagnosticReason: "weight files missing or truncated relative to model.safetensors.index.json"
                )
            }
            guard size > 1024 else {
                return (
                    logMessage: "\(file) is too small (\(size) bytes)",
                    diagnosticReason: "weight files missing or truncated relative to model.safetensors.index.json"
                )
            }
            totalShardBytes += size
        }

        if let metadata = json["metadata"] as? [String: Any],
           let expectedTensorBytes = int64Value(metadata["total_size"]),
           totalShardBytes < expectedTensorBytes {
            return (
                logMessage: "shard bytes \(totalShardBytes) below index total_size \(expectedTensorBytes)",
                diagnosticReason: "weight files missing or truncated relative to model.safetensors.index.json"
            )
        }
        return nil
    }

    public static func readModelConfig(for modelId: String) -> [String: Any]? {
        for directory in modelContentDirectories(for: modelId) {
            if let config = readModelConfig(inDirectory: directory) { return config }
        }
        return nil
    }

    /// Same as `readModelConfig(for:)` but for an already-resolved directory —
    /// used for local models addressed directly by path (see
    /// `isLocalDirectoryPath`), which have no HuggingFace-cache layout to scan.
    public static func readModelConfig(inDirectory directory: URL) -> [String: Any]? {
        let configPath = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configPath),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return config
    }

    /// A cheap "does this config declare a Mixture-of-Experts model" check, for
    /// models with no `ModelCatalog` entry to consult — chiefly local-directory
    /// models (`isLocalDirectoryPath`), which can never match a catalog id since
    /// the catalog only lists HuggingFace-style ids.
    ///
    /// Checks the same field names `Sources/SwiftLM/ModelProfiler.swift`'s
    /// `findExpertCounts` looks for (`num_local_experts`/`num_experts`/
    /// `n_routed_experts`), at the top level and inside `text_config` (the most
    /// common one-level VLM/multimodal wrapper). `ModelProfiler` itself lives in
    /// the CLI target and isn't importable from here; this intentionally doesn't
    /// replicate its full breadth-first nested-wrapper walk — this check only
    /// needs a yes/no answer for "should SSD expert streaming default on," not
    /// the exact expert counts, so the common cases are enough.
    public static func configIndicatesMoE(_ config: [String: Any]) -> Bool {
        let expertKeys = ["num_local_experts", "num_experts", "n_routed_experts"]
        func hasExpertCount(_ container: [String: Any]) -> Bool {
            expertKeys.contains { (container[$0] as? Int).map { $0 > 0 } ?? false }
        }
        if hasExpertCount(config) { return true }
        if let textConfig = config["text_config"] as? [String: Any], hasExpertCount(textConfig) {
            return true
        }
        return false
    }

    // MARK: — Disk Operations

    /// Total bytes used by all model files on disk.
    public static func totalDiskUsage() -> Int64 {
        guard FileManager.default.fileExists(atPath: cacheRoot.path) else { return 0 }
        return directorySize(at: cacheRoot)
    }

    /// Bytes used by a specific model on disk.
    public static func sizeOnDisk(for modelId: String) -> Int64 {
        associatedDirectories(for: modelId).reduce(Int64(0)) { $0 + directorySize(at: $1) }
    }

    /// Delete all cached files for a model.
    public static func delete(_ modelId: String) throws {
        var firstError: Error?
        for dir in associatedDirectories(for: modelId) {
            do {
                try FileManager.default.removeItem(at: dir)
            } catch {
                if firstError == nil { firstError = error }
            }
        }
        if let firstError { throw firstError }
    }

    // MARK: — iCloud Exclusion (iOS)

    /// Mark a URL as excluded from iCloud backup.
    /// Call this after creating any model storage directory on iOS.
    public static func excludeFromBackup(_ url: URL) {
        var mutable = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutable.setResourceValues(values)
    }

    // MARK: — Scan

    public struct ScannedModel: Sendable {
        public let modelId: String
        public let cacheDirectory: URL
        public let sizeBytes: Int64
        public let modifiedDate: Date?
    }

    // FileManager can enumerate through an intermediate symlink, but on macOS
    // it can fail when the directory being listed is itself the symlink.
    private static func cacheEntries() -> [URL] {
        (try? FileManager.default.contentsOfDirectory(
            at: cacheRoot.resolvingSymlinksInPath(),
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        )) ?? []
    }

    /// Scan the cache root and return all recognizable downloaded models.
    ///
    /// Recognised layouts, all rooted at `cacheRoot`:
    ///   - `models--org--name/snapshots/<hash>/`  — the huggingface-cli cache layout
    ///   - `models--org--name/`                   — the same folder copied by hand,
    ///                                              weights sitting directly inside
    ///   - `models/org/name/`                     — Swift Hub's materialized layout
    ///   - `org/name/` or `name/`                 — a model folder copied straight in
    ///
    /// The last two forms exist because users copy model folders into the cache by
    /// hand and expect them to appear (issue #110). Directories that look like a model
    /// but fail verification are reported by `diagnoseUnrecognizedDirectories()`.
    public static func scanDownloadedModels() -> [ScannedModel] {
        var resultsById: [String: ScannedModel] = [:]
        for dir in cacheEntries() {
            if dir.lastPathComponent.hasPrefix("models--") {
                let modelId = dir.lastPathComponent
                    .replacingOccurrences(of: "^models--", with: "", options: .regularExpression)
                    .replacingOccurrences(of: "--", with: "/")
                addScannedModelIfDownloaded(modelId: modelId, resultsById: &resultsById)
            } else if dir.lastPathComponent.compare("models", options: [.caseInsensitive]) == .orderedSame {
                guard let organizations = try? FileManager.default.contentsOfDirectory(
                    at: dir,
                    includingPropertiesForKeys: nil,
                    options: [.skipsHiddenFiles]
                ) else { continue }

                for organization in organizations where directoryExists(organization) {
                    guard let modelDirs = try? FileManager.default.contentsOfDirectory(
                        at: organization,
                        includingPropertiesForKeys: nil,
                        options: [.skipsHiddenFiles]
                    ) else { continue }

                    for modelDir in modelDirs where directoryExists(modelDir) {
                        let modelId = "\(organization.lastPathComponent)/\(modelDir.lastPathComponent)"
                        addScannedModelIfDownloaded(modelId: modelId, resultsById: &resultsById)
                    }
                }
            } else if directoryExists(dir) {
                // Hand-copied folder: either the model itself, or an org directory
                // holding one (issue #110).
                let name = dir.lastPathComponent
                if containsModelConfig(dir) {
                    addScannedModelIfDownloaded(modelId: name, resultsById: &resultsById)
                } else {
                    let children = (try? FileManager.default.contentsOfDirectory(
                        at: dir,
                        includingPropertiesForKeys: nil,
                        options: [.skipsHiddenFiles]
                    )) ?? []
                    for child in children where directoryExists(child) && containsModelConfig(child) {
                        addScannedModelIfDownloaded(
                            modelId: "\(name)/\(child.lastPathComponent)",
                            resultsById: &resultsById
                        )
                    }
                }
            }
        }
        return resultsById.values.sorted { ($0.modifiedDate ?? .distantPast) > ($1.modifiedDate ?? .distantPast) }
    }

    /// A directory holding a model's own files (as opposed to a cache wrapper).
    private static func containsModelConfig(_ directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent("config.json").path)
    }

    /// Directories under the cache root that look like a model but were not returned
    /// by `scanDownloadedModels()`, paired with the reason each was rejected.
    ///
    /// Without this, a model the app refuses to list is indistinguishable from one it
    /// never looked at — which is what made issue #110 hard to diagnose.
    /// - Parameter knownModels: the result of a `scanDownloadedModels()` the caller
    ///   already performed; omit to run a fresh scan.
    public static func diagnoseUnrecognizedDirectories(
        knownModels: [ScannedModel]? = nil
    ) -> [(directory: URL, reason: String)] {
        // Compare canonical paths: contentsOfDirectory resolves symlinks (/var →
        // /private/var) while cacheDirectory builds paths from cacheRoot verbatim,
        // so raw string comparison would report every valid model as unrecognized.
        let scanned = knownModels ?? scanDownloadedModels()
        let recognized = Set(scanned.map { canonicalPath($0.cacheDirectory) })
        let listedPaths = Set(scanned.flatMap { [$0.modelId, hubDirName(for: $0.modelId)] })
        var findings: [(directory: URL, reason: String)] = []
        for dir in cacheEntries() where directoryExists(dir) &&
            !(dir.lastPathComponent.compare("models", options: [.caseInsensitive]) == .orderedSame
              && !containsModelConfig(dir)) {
            let candidates = containsModelConfig(dir)
                ? [dir]
                : ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? [])
                    .filter { directoryExists($0) && containsModelConfig($0) }

            for candidate in candidates where !recognized.contains(canonicalPath(candidate)) {
                // The scan lists one directory per ID. A second hand-copied folder
                // can be valid too, but a broken copy still needs a diagnostic.
                let relativePath = candidate == dir
                    ? dir.lastPathComponent
                    : "\(dir.lastPathComponent)/\(candidate.lastPathComponent)"
                if listedPaths.contains(relativePath),
                   validateModelFiles(in: candidate, logFailures: false),
                   countIncompleteFiles(in: candidate) == 0 {
                    continue
                }
                findings.append((candidate, rejectionReason(for: candidate)))
            }
        }
        return findings
    }

    private static func canonicalPath(_ url: URL) -> String {
        url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    private static func rejectionReason(for directory: URL) -> String {
        if countIncompleteFiles(in: directory) > 0 {
            return "contains .incomplete files — finish or delete the partial download"
        }
        // Check the metadata first: validateModelFiles rejects a zero-byte config.json
        // or tokenizer.json before it ever looks at weights, so reporting a weights
        // reason there sent the user to inspect the wrong file (review finding on #116).
        for name in ["config.json", "tokenizer.json"] {
            let path = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: path.path) else {
                if name == "config.json" { return "config.json is missing" }
                continue
            }
            if fileSizeResolvingSymlink(path) == 0 { return "\(name) is empty (0 bytes)" }
        }
        let indexPath = directory.appendingPathComponent("model.safetensors.index.json")
        let hasIndex = FileManager.default.fileExists(atPath: indexPath.path)
        let single = directory.appendingPathComponent("model.safetensors")
        let singleSize = fileSizeResolvingSymlink(single)
        if !hasIndex {
            // A single-file model is judged on its own size before anything is said about
            // shards — otherwise a truncated model.safetensors was reported as "sharded
            // weights present", naming an index.json that never existed.
            if let singleSize {
                return singleSize > 1024
                    ? "model.safetensors is present but the model still failed verification"
                    : "model.safetensors is truncated (\(singleSize) bytes)"
            }
            let shards = (try? FileManager.default.contentsOfDirectory(atPath: directory.path))?
                .filter { $0.hasSuffix(".safetensors") && $0 != "model.safetensors" } ?? []
            if shards.isEmpty {
                return "no .safetensors weights found (GGUF and .npz models are not supported)"
            }
            return "sharded weights present but model.safetensors.index.json is missing"
        }
        if let indexError = shardedIndexValidationError(at: indexPath, in: directory) {
            return indexError.diagnosticReason
        }
        return "model.safetensors.index.json is present but the model still failed verification"
    }

    private static func addScannedModelIfDownloaded(
        modelId: String,
        resultsById: inout [String: ScannedModel]
    ) {
        // Verification considers every layout in priority order, regardless of which
        // directory the scan encountered first. Only scan and size each model once.
        guard resultsById[modelId] == nil,
              let content = validatedContentDirectory(for: modelId) else { return }

        // Show in Finder opens the repository root for a Hub snapshot. In all other
        // layouts the verified content directory is itself the cache directory.
        let hub = hubCacheDirectoryURL(for: modelId)
        let snapshots = hub.appendingPathComponent("snapshots", isDirectory: true)
        // Directory enumeration can resolve a symlink in the cache root (e.g. /var).
        let parent = content.deletingLastPathComponent()
        let dir = canonicalPath(parent) == canonicalPath(snapshots) ? hub : content
        let modified = (try? dir.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
        resultsById[modelId] = ScannedModel(
            modelId: modelId,
            cacheDirectory: dir,
            sizeBytes: sizeOnDisk(for: modelId),
            modifiedDate: modified
        )
    }

    // MARK: — Incomplete Downloads

    /// A model whose download was interrupted and can be resumed.
    public struct IncompleteDownload: Identifiable, Sendable {
        public let id: String  // modelId
        public let cacheDirectory: URL
        /// Bytes downloaded so far (sum of complete + incomplete files)
        public let downloadedBytes: Int64
        /// When the partial download was last modified
        public let lastModified: Date?
    }

    /// Check whether a model directory has any `.incomplete` partial files (iOS path)
    /// or incomplete blobs (macOS HubApi path).
    public static func hasIncompleteFiles(for modelId: String) -> Bool {
        associatedDirectories(for: modelId).contains { countIncompleteFiles(in: $0) > 0 }
    }

    /// Scan the cache root for model directories that have partial downloads
    /// but are NOT fully downloaded (i.e. `isDownloaded()` returns false, or
    /// the directory contains `.incomplete` files).
    public static func scanIncompleteDownloads() -> [IncompleteDownload] {
        var resultsById: [String: IncompleteDownload] = [:]
        for dir in cacheEntries() {
            if dir.lastPathComponent.hasPrefix("models--") {
                let modelId = dir.lastPathComponent
                    .replacingOccurrences(of: "^models--", with: "", options: .regularExpression)
                    .replacingOccurrences(of: "--", with: "/")
                addIncompleteDownloadIfNeeded(modelId: modelId, dir: dir, resultsById: &resultsById)
            } else if dir.lastPathComponent.compare("models", options: [.caseInsensitive]) == .orderedSame {
                guard let organizations = try? FileManager.default.contentsOfDirectory(
                    at: dir,
                    includingPropertiesForKeys: [.contentModificationDateKey],
                    options: [.skipsHiddenFiles]
                ) else { continue }

                for organization in organizations where directoryExists(organization) {
                    guard let modelDirs = try? FileManager.default.contentsOfDirectory(
                        at: organization,
                        includingPropertiesForKeys: [.contentModificationDateKey],
                        options: [.skipsHiddenFiles]
                    ) else { continue }

                    for modelDir in modelDirs where directoryExists(modelDir) {
                        let modelId = "\(organization.lastPathComponent)/\(modelDir.lastPathComponent)"
                        addIncompleteDownloadIfNeeded(modelId: modelId, dir: modelDir, resultsById: &resultsById)
                    }
                }
            }
        }
        return resultsById.values.sorted { ($0.lastModified ?? .distantPast) > ($1.lastModified ?? .distantPast) }
    }

    private static func addIncompleteDownloadIfNeeded(
        modelId: String,
        dir: URL,
        resultsById: inout [String: IncompleteDownload]
    ) {
        // Skip fully completed models unless they have leftover .incomplete files.
        if isDownloaded(modelId) && !hasIncompleteFiles(for: modelId) {
            return
        }

        // Must have SOME content (not just an empty directory).
        let size = directorySize(at: dir)
        guard size > 0 else { return }

        let modified = (try? dir.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
        let candidate = IncompleteDownload(
            id: modelId,
            cacheDirectory: dir,
            downloadedBytes: size,
            lastModified: modified
        )

        if let existing = resultsById[modelId],
           (existing.lastModified ?? .distantPast) >= (candidate.lastModified ?? .distantPast) {
            return
        }
        resultsById[modelId] = candidate
    }

    /// Count `.incomplete` files in a directory tree.
    private static func countIncompleteFiles(in directory: URL) -> Int {
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else { return 0 }

        var count = 0
        for case let fileURL as URL in enumerator {
            if fileURL.pathExtension == "incomplete" {
                count += 1
            }
        }
        return count
    }

    // MARK: — Helpers

    private static func associatedDirectories(for modelId: String) -> [URL] {
        var candidates = [
            materializedDirectoryURL(for: modelId),
            hubCacheDirectoryURL(for: modelId),
        ]
        // Only a hand-copied folder that actually exists — plainDirectoryURL for an
        // unknown id can point at an unrelated directory, and delete() walks this list.
        if let plain = plainDirectory(for: modelId) {
            candidates.append(plain)
        }
        // Every path here is a removeItem target. An empty id makes
        // appendingPathComponent("") a no-op, so materializedDirectoryURL(for: "")
        // resolves to the shared `models/` wrapper and would delete every downloaded
        // model; the same guard covers `..` escapes on any of the three layouts.
        candidates = candidates.filter { isSafeModelDirectory($0) }

        var seen = Set<String>()
        return candidates.filter { url in
            guard directoryExists(url), !seen.contains(url.path) else { return false }
            seen.insert(url.path)
            return true
        }
    }

    private static func fileSizeResolvingSymlink(_ url: URL) -> Int64? {
        let resolved = url.resolvingSymlinksInPath()
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.path) else { return nil }
        if let size = attrs[.size] as? Int64 { return size }
        if let size = attrs[.size] as? NSNumber { return size.int64Value }
        return nil
    }

    private static func int64Value(_ value: Any?) -> Int64? {
        switch value {
        case let value as Int64: return value
        case let value as Int: return Int64(value)
        case let value as NSNumber: return value.int64Value
        case let value as String: return Int64(value)
        default: return nil
        }
    }

    private static func ensureDirectory(_ url: URL) {
        guard !FileManager.default.fileExists(atPath: url.path) else { return }
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        #if !os(macOS)
        excludeFromBackup(url)
        #endif
    }

    static func directorySize(at url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else { return 0 }

        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            let size = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
            total += Int64(size)
        }
        return total
    }
}
