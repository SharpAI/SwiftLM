// ModelDownloadManager.swift — Orchestrates storage + download + network monitoring
// Replaces the old single-file manager with the layered ModelStorage + ModelDownloader.

import Foundation
import Network
import Combine
#if os(macOS)
import Hub
#endif

// MARK: — Downloaded Model

public struct DownloadedModel: Identifiable, Sendable {
    public let id: String
    public let cacheDirectory: URL
    public let sizeBytes: Int64
    public let modifiedDate: Date?

    public var displaySize: String {
        formatBytes(sizeBytes)
    }
}

// MARK: — Download Progress (UI-facing)

public struct ModelDownloadProgress: Sendable {
    public let modelId: String
    public let fractionCompleted: Double   // 0.0–1.0
    public let currentFile: String
    public let speedMBps: Double?

    public var speedString: String {
        guard let s = speedMBps else { return "" }
        return String(format: "%.1f MB/s", s)
    }
    public var percentString: String { "\(Int(fractionCompleted * 100))%" }
}

// MARK: — Network Status

public enum NetworkStatus: Sendable {
    case unknown
    case wifi
    case cellular
    case offline
}

// MARK: — ModelDownloadManager

@MainActor
public final class ModelDownloadManager: ObservableObject {

    // MARK: Published state
    @Published public private(set) var downloadedModels: [DownloadedModel] = []
    @Published public private(set) var incompleteDownloads: [ModelStorage.IncompleteDownload] = []
    @Published public private(set) var activeDownloads: [String: ModelDownloadProgress] = [:]
    @Published public private(set) var totalDiskUsageBytes: Int64 = 0
    @Published public private(set) var networkStatus: NetworkStatus = .unknown

    private var downloadedModelIDs: Set<String> = []
    /// Paths already reported by the unrecognized-directory diagnostic (issue #110),
    /// so refreshing the models view does not reprint the same lines.
    private var loggedUnrecognizedPaths: Set<String> = []
    /// In-flight background scan, cancelled when a newer refresh supersedes it.
    private var backgroundRefreshTask: Task<Void, Never>?
    /// Incremented by every refresh; a background scan whose stamp is stale is dropped.
    private var refreshGeneration: UInt64 = 0

    // MARK: Persistence
    private let lastModelKey = "swiftlm.lastLoadedModelId"
    private let userDefaults: UserDefaults
    public var lastLoadedModelId: String? {
        get { userDefaults.string(forKey: lastModelKey) }
        set { userDefaults.set(newValue, forKey: lastModelKey) }
    }

    // MARK: Network monitoring
    private let monitor: NWPathMonitor?
    private let monitorQueue = DispatchQueue(label: "com.sharpai.swiftlm.netmonitor")

    // MARK: In-flight download tasks
    struct StorageScanResult: Sendable {
        let scanned: [ModelStorage.ScannedModel]
        let incomplete: [ModelStorage.IncompleteDownload]
        let unrecognized: [(directory: URL, reason: String)]

        nonisolated static func live() -> StorageScanResult {
            let scanned = ModelStorage.scanDownloadedModels()
            let incomplete = ModelStorage.scanIncompleteDownloads()
            let unrecognized = ModelStorage.diagnoseUnrecognizedDirectories(knownModels: scanned)
            return StorageScanResult(
                scanned: scanned,
                incomplete: incomplete,
                unrecognized: unrecognized
            )
        }
    }

    typealias SnapshotAttempt = @Sendable (
        _ modelId: String,
        _ attempt: Int,
        _ progressHandler: @escaping @Sendable (_ fractionCompleted: Double, _ completedBytes: Int64) -> Void
    ) async throws -> Void

    private let snapshotAttempt: SnapshotAttempt
    private let sleep: @Sendable (UInt64) async throws -> Void
    private let deleteModelStorage: (String) throws -> Void
    private let scanStorage: @Sendable () -> StorageScanResult
    private let refreshStorageOnChange: Bool
    private var downloadTasks: [String: Task<Void, Error>] = [:]
    /// Monotonic token per model ID so cancelled or superseded downloads cannot
    /// overwrite progress, clear a newer download's banner, or corrupt state on unwind.
    private var downloadTokenCounter: UInt64 = 0
    private var downloadTokens: [String: UInt64] = [:]

    internal func hasActiveDownloadTask(for modelId: String) -> Bool {
        downloadTasks[modelId] != nil
    }

    internal var activeDownloadTokenCount: Int {
        downloadTokens.count
    }

    // MARK: iOS RAM budget
    /// On iOS, use 40% (conservative, avoids jetsam) or 55% in Performance Mode.
    /// On macOS, use 75% (generous, no jetsam).
    public static var ramBudgetFraction: Double {
        #if os(iOS)
        let performanceMode = UserDefaults.standard.bool(forKey: "swiftlm.performanceMode")
        return performanceMode ? 0.55 : 0.40
        #else
        return 0.75
        #endif
    }

    public convenience init() {
        self.init(
            snapshotAttempt: { modelId, attempt, progressHandler in
                try await Self.defaultSnapshotAttempt(
                    modelId: modelId,
                    attempt: attempt,
                    progressHandler: progressHandler
                )
            },
            sleep: { try await Task.sleep(nanoseconds: $0) },
            deleteModelStorage: { try ModelStorage.delete($0) },
            scanStorage: { StorageScanResult.live() },
            userDefaults: .standard,
            refreshStorageOnChange: true,
            startMonitoring: true
        )
    }

    init(
        snapshotAttempt: @escaping SnapshotAttempt,
        sleep: @escaping @Sendable (UInt64) async throws -> Void = { try await Task.sleep(nanoseconds: $0) },
        deleteModelStorage: @escaping (String) throws -> Void = { _ in },
        scanStorage: @escaping @Sendable () -> StorageScanResult = {
            StorageScanResult(scanned: [], incomplete: [], unrecognized: [])
        },
        userDefaults: UserDefaults = .standard,
        refreshStorageOnChange: Bool = false,
        startMonitoring: Bool = false
    ) {
        self.snapshotAttempt = snapshotAttempt
        self.sleep = sleep
        self.deleteModelStorage = deleteModelStorage
        self.scanStorage = scanStorage
        self.userDefaults = userDefaults
        self.refreshStorageOnChange = refreshStorageOnChange
        self.monitor = startMonitoring ? NWPathMonitor() : nil
        if startMonitoring {
            startNetworkMonitor()
        }
        if refreshStorageOnChange {
            refresh()
        }
    }

    deinit {
        monitor?.cancel()
    }

    private nonisolated static func defaultSnapshotAttempt(
        modelId: String,
        attempt: Int,
        progressHandler: @escaping @Sendable (_ fractionCompleted: Double, _ completedBytes: Int64) -> Void
    ) async throws {
        #if os(macOS)
        let hub = HubApi(downloadBase: ModelStorage.cacheRoot)
        print("[ModelDownloadManager] Calling hub.snapshot for \(modelId)")
        _ = try await hub.snapshot(
            from: modelId,
            matching: ["*.safetensors", "*.json", "*.model", "*.txt", "*.tiktoken"],
            progressHandler: { @Sendable progress in
                progressHandler(progress.fractionCompleted, progress.completedUnitCount)
            }
        )
        #endif
    }

    // MARK: — Network Monitoring

    private func startNetworkMonitor() {
        guard let monitor else { return }
        monitor.pathUpdateHandler = { [weak self] path in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if path.status == .unsatisfied {
                    self.networkStatus = .offline
                } else if path.usesInterfaceType(.wifi) || path.usesInterfaceType(.wiredEthernet) {
                    self.networkStatus = .wifi
                } else if path.usesInterfaceType(.cellular) {
                    self.networkStatus = .cellular
                } else {
                    self.networkStatus = .unknown
                }
            }
        }
        monitor.start(queue: monitorQueue)
    }

    /// True if the current connection is cellular (may warn before large downloads).
    public var isOnCellular: Bool { networkStatus == .cellular }

    /// True if offline.
    public var isOffline: Bool { networkStatus == .offline }

    // MARK: — Storage

    /// Re-scan off the main actor, then publish on it.
    ///
    /// `refresh()` walks every model directory recursively (integrity, size, incomplete
    /// files, diagnostics). That is seconds of work on a large cache, and the models view
    /// calls it on every appearance, so it must not run on the main actor (issue #110
    /// review).
    public func refreshInBackground() {
        // Supersede any in-flight scan and stamp this one. Without both, a scan started
        // before a delete could land afterwards and re-add the deleted model to the
        // list — .onAppear fires on every appearance, and refresh() still runs
        // synchronously from init/download/delete (review finding on #116).
        backgroundRefreshTask?.cancel()
        refreshGeneration &+= 1
        let generation = refreshGeneration
        let scanStorage = self.scanStorage
        backgroundRefreshTask = Task.detached(priority: .utility) { [weak self] in
            let result = scanStorage()
            guard !Task.isCancelled else { return }
            await MainActor.run {
                guard let self, self.refreshGeneration == generation else { return }
                self.apply(
                    scanned: result.scanned,
                    incomplete: result.incomplete,
                    unrecognized: result.unrecognized
                )
            }
        }
    }

    /// Re-scan the cache and update published state.
    public func refresh() {
        // This result is the newest, so any in-flight background scan is stale.
        backgroundRefreshTask?.cancel()
        refreshGeneration &+= 1
        let result = scanStorage()
        apply(
            scanned: result.scanned,
            incomplete: result.incomplete,
            unrecognized: result.unrecognized
        )
    }

    private func apply(
        scanned: [ModelStorage.ScannedModel],
        incomplete: [ModelStorage.IncompleteDownload],
        unrecognized: [(directory: URL, reason: String)]
    ) {
        downloadedModels = scanned.map { s in
            DownloadedModel(
                id: s.modelId,
                cacheDirectory: s.cacheDirectory,
                sizeBytes: s.sizeBytes,
                modifiedDate: s.modifiedDate
            )
        }
        downloadedModelIDs = Set(downloadedModels.map(\.id))
        totalDiskUsageBytes = downloadedModels.reduce(0) { $0 + $1.sizeBytes }
        incompleteDownloads = incomplete.filter { !activeDownloads.keys.contains($0.id) }
        logUnrecognized(unrecognized)
    }

    private func logUnrecognized(_ unrecognized: [(directory: URL, reason: String)]) {
        let paths = Set(unrecognized.map(\.directory.path))
        guard paths != loggedUnrecognizedPaths else { return }
        loggedUnrecognizedPaths = paths
        for finding in unrecognized {
            print("[ModelStorage] Not listed: \(finding.directory.path) — \(finding.reason)")
        }
    }

    public func isDownloaded(_ modelId: String) -> Bool {
        downloadedModelIDs.contains(modelId)
    }

    /// True if a model has a partial download that can be resumed.
    public func hasIncompleteDownload(_ modelId: String) -> Bool {
        incompleteDownloads.contains { $0.id == modelId }
    }

    public func downloadedModel(for modelId: String) -> DownloadedModel? {
        downloadedModels.first(where: { $0.id == modelId })
    }

    /// Delete a model and free disk space (including any partial downloads).
    public func delete(_ modelId: String) throws {
        let cancelledActive = cancelDownloadInternal(modelId: modelId, refreshIncomplete: false)
        do {
            try deleteModelStorage(modelId)
        } catch {
            if cancelledActive && refreshStorageOnChange {
                refreshInBackground()
            }
            throw error
        }
        if refreshStorageOnChange {
            refresh()
        }
        if lastLoadedModelId == modelId { lastLoadedModelId = nil }
    }

    /// Resume an incomplete download. This calls startDownload() which will
    /// automatically resume from where it left off (partial files + HTTP Range).
    @discardableResult
    public func resumeDownload(modelId: String) -> Task<Void, Error> {
        return startDownload(modelId: modelId)
    }

    // MARK: — Download

    /// Start downloading a model.
    /// iOS: Uses ModelDownloader with per-file resume + retry.
    /// macOS: Uses HubApi.snapshot() which handles resume internally; we add retry around it.
    @discardableResult
    public func startDownload(
        modelId: String,
        retryConfig: DownloadRetryConfig = .default
    ) -> Task<Void, Error> {
        print("[ModelDownloadManager] startDownload called for \(modelId)")
        downloadTasks[modelId]?.cancel()

        downloadTokenCounter &+= 1
        let token = downloadTokenCounter
        downloadTokens[modelId] = token

        // Register 0% progress synchronously on @MainActor so UI banners and
        // incompleteDownloads filtering immediately observe this download as active,
        // and an immediate cancelDownload() cannot be raced by a deferred 0% write.
        print("[ModelDownloadManager] Registering 0% progress for \(modelId)")
        activeDownloads[modelId] = ModelDownloadProgress(
            modelId: modelId,
            fractionCompleted: 0.0,
            currentFile: "Preparing download...",
            speedMBps: nil
        )
        incompleteDownloads.removeAll { $0.id == modelId }

        let snapshotAttempt = self.snapshotAttempt
        let sleep = self.sleep
        let refreshOnComplete = self.refreshStorageOnChange

        // Inherit @MainActor so synchronous startDownload -> cancelDownload cancels before
        // the task starts its first network/snapshot attempt.
        let task = Task<Void, Error> { [weak self] in
            print("[ModelDownloadManager] Task started for \(modelId)")

            do {
                try Task.checkCancellation()

                #if !os(macOS)
                try await ModelDownloader.shared.download(
                    modelId: modelId,
                    retryConfig: retryConfig
                ) { [weak self] fp in
                    Task { @MainActor [weak self] in
                        self?.updateDownloadProgressIfCurrent(
                            modelId: modelId,
                            token: token,
                            progress: ModelDownloadProgress(
                                modelId: modelId,
                                fractionCompleted: fp.overallFraction,
                                currentFile: fp.fileName,
                                speedMBps: fp.speedBytesPerSec.map { $0 / 1_000_000 }
                            )
                        )
                    }
                }
                #else
                // macOS: HubApi.snapshot() already supports resume via incomplete blob
                // files and HTTP Range headers. We add retry for transient failures.
                let speedTracker = DownloadSpeedTracker()
                var lastError: Error?
                let maxRetries = max(retryConfig.maxRetries, 0)
                for attempt in 0...maxRetries {
                    try Task.checkCancellation()
                    do {
                        if attempt > 0 {
                            let delay = retryConfig.delay(for: attempt - 1)
                            print("[ModelDownloadManager] Retry \(attempt)/\(maxRetries) for \(modelId) after \(String(format: "%.1f", delay))s")
                            try await sleep(UInt64(delay * 1_000_000_000))
                            try Task.checkCancellation()
                            speedTracker.reset()
                        }

                        try await snapshotAttempt(modelId, attempt) { [weak self] pct, completedBytes in
                            // Feed cumulative bytes into the EWMA tracker
                            speedTracker.record(totalBytes: completedBytes)
                            let smoothedSpeed = speedTracker.speedBytesPerSec

                            Task { @MainActor [weak self] in
                                self?.updateDownloadProgressIfCurrent(
                                    modelId: modelId,
                                    token: token,
                                    progress: ModelDownloadProgress(
                                        modelId: modelId,
                                        fractionCompleted: pct,
                                        currentFile: attempt > 0 ? "(retry \(attempt))" : "",
                                        speedMBps: smoothedSpeed.map { $0 / 1_000_000 }
                                    )
                                )
                            }
                        }
                        print("[ModelDownloadManager] hub.snapshot FINISHED SUCCESSFULLY for \(modelId)")
                        lastError = nil
                        break  // Success
                    } catch is CancellationError {
                        print("[ModelDownloadManager] Task was CANCELLED for \(modelId)")
                        throw CancellationError()
                    } catch {
                        lastError = error
                        print("[ModelDownloadManager] Download failed for \(modelId): \(error.localizedDescription)")
                        // Only retry transient network errors
                        if let urlError = error as? URLError {
                            switch urlError.code {
                            case .cancelled:
                                if Task.isCancelled {
                                    print("[ModelDownloadManager] Task was CANCELLED for \(modelId)")
                                    throw CancellationError()
                                }
                                throw error
                            case .userCancelledAuthentication:
                                throw error
                            case .notConnectedToInternet, .networkConnectionLost,
                                 .timedOut, .cannotConnectToHost, .dnsLookupFailed:
                                continue
                            default:
                                if attempt >= maxRetries { throw error }
                                continue
                            }
                        }
                        // Non-URLError (e.g. auth failure) — don't retry
                        throw error
                    }
                }
                if let error = lastError { throw error }
                #endif

                try Task.checkCancellation()

                let wasCurrent = self?.finishDownloadIfCurrent(
                    modelId: modelId,
                    token: token,
                    succeeded: true,
                    refreshOnChange: refreshOnComplete
                ) ?? false
                if !wasCurrent {
                    try Task.checkCancellation()
                }
            } catch let urlError as URLError where urlError.code == .cancelled && Task.isCancelled {
                print("[ModelDownloadManager] Task was CANCELLED for \(modelId)")
                _ = self?.finishDownloadIfCurrent(
                    modelId: modelId,
                    token: token,
                    succeeded: false,
                    refreshOnChange: refreshOnComplete
                )
                throw CancellationError()
            } catch {
                print("\n[ModelDownloadManager] HuggingFace Download Failed for \(modelId): \(error.localizedDescription)\n")
                _ = self?.finishDownloadIfCurrent(
                    modelId: modelId,
                    token: token,
                    succeeded: false,
                    refreshOnChange: refreshOnComplete
                )
                throw error
            }
        }

        downloadTasks[modelId] = task
        return task
    }

    private func updateDownloadProgressIfCurrent(
        modelId: String,
        token: UInt64,
        progress: ModelDownloadProgress
    ) {
        guard downloadTokens[modelId] == token else { return }
        activeDownloads[modelId] = progress
    }

    @discardableResult
    private func finishDownloadIfCurrent(
        modelId: String,
        token: UInt64,
        succeeded: Bool,
        refreshOnChange: Bool
    ) -> Bool {
        guard downloadTokens[modelId] == token else { return false }
        downloadTokens.removeValue(forKey: modelId)
        downloadTasks.removeValue(forKey: modelId)
        activeDownloads.removeValue(forKey: modelId)
        if succeeded {
            lastLoadedModelId = modelId
            if refreshOnChange {
                refresh()
            }
        } else if refreshOnChange {
            // Rescan off the main actor so an interrupted/partial download (e.g. a failed
            // Resume) reappears in `incompleteDownloads` once it is no longer active.
            refreshInBackground()
        }
        return true
    }

    /// Cancel an in-progress download.
    public func cancelDownload(modelId: String) {
        _ = cancelDownloadInternal(modelId: modelId, refreshIncomplete: refreshStorageOnChange)
    }

    @discardableResult
    private func cancelDownloadInternal(modelId: String, refreshIncomplete: Bool) -> Bool {
        let hadTrackedDownload =
            downloadTokens.removeValue(forKey: modelId) != nil
            || downloadTasks[modelId] != nil
            || activeDownloads[modelId] != nil
        downloadTasks[modelId]?.cancel()
        downloadTasks.removeValue(forKey: modelId)
        activeDownloads.removeValue(forKey: modelId)
        if hadTrackedDownload && refreshIncomplete {
            refreshInBackground()
        }
        return hadTrackedDownload
    }

    /// Update progress from an external source (e.g. InferenceEngine's loadContainer callback).
    public func updateProgress(_ progress: ModelDownloadProgress) {
        activeDownloads[progress.modelId] = progress
    }

    /// Clear progress for a model (called on completion or cancellation).
    public func clearProgress(modelId: String) {
        activeDownloads.removeValue(forKey: modelId)
    }

    // MARK: — iOS RAM filtering

    /// Returns models appropriate for this device, applying the platform RAM budget.
    public func modelsForDevice() -> [ModelEntry] {
        let device = DeviceProfile.current
        let usableRAM = device.physicalRAMGB * Self.ramBudgetFraction
        return ModelCatalog.all.filter { $0.ramRequiredGB <= usableRAM }
    }

    // MARK: — Cellular Download Threshold (bytes)

    /// Models larger than this threshold trigger a cellular warning on iOS.
    public static let cellularWarnThresholdBytes: Int64 = 200 * 1_024 * 1_024  // 200 MB

    public func shouldWarnForCellular(modelId: String) -> Bool {
        guard isOnCellular else { return false }
        guard let entry = ModelCatalog.all.first(where: { $0.id == modelId }) else { return false }
        let estimatedBytes = Int64(entry.ramRequiredGB * 1_073_741_824)  // rough estimate
        return estimatedBytes > Self.cellularWarnThresholdBytes
    }
}

// MARK: — Helpers

private func formatBytes(_ bytes: Int64) -> String {
    let gb = Double(bytes) / 1_073_741_824
    let mb = Double(bytes) / 1_048_576
    if gb >= 1.0 { return String(format: "%.1f GB", gb) }
    return String(format: "%.0f MB", mb)
}
