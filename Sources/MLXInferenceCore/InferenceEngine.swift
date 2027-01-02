// InferenceEngine.swift — Core MLX inference engine for SwiftLM Chat
// Handles: model load/unload, token streaming, memory/thermal pressure response.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Hub
import Tokenizers
#if canImport(UIKit)
import UIKit
#endif

// MARK: — Hub Downloader bridge (Downloader protocol conformance over HubApi)

private struct HubDownloader: Downloader, Sendable {
    let hub: HubApi
    func download(
        id: String, revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        try await hub.snapshot(
            from: id,
            matching: patterns,
            progressHandler: progressHandler)
    }
}

// MARK: — swift-transformers TokenizerLoader bridge

private struct TransformersTokenizerLoader: TokenizerLoader, Sendable {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await AutoTokenizer.from(modelFolder: directory)
        return TransformersTokenizerBridge(upstream)
    }
}

private struct TransformersTokenizerBridge: MLXLMCommon.Tokenizer, Sendable {
    let upstream: any Tokenizers.Tokenizer
    init(_ upstream: any Tokenizers.Tokenizer) { self.upstream = upstream }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }
    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}


// MARK: — Model State

public enum ModelState: Equatable, Sendable {
    case idle
    case downloading(progress: Double, speed: String)
    case loading(progress: Double, stage: String)
    case ready(modelId: String)
    case generating
    case error(String)
}

// MARK: — Thermal State

public enum ThermalLevel: Sendable {
    case nominal, fair, serious, critical
    public var displayString: String {
        switch self {
        case .nominal: return "Normal"
        case .fair:    return "Warm"
        case .serious: return "Hot — generation may be slow"
        case .critical: return "Critical — generation paused"
        }
    }
    public var isThrottled: Bool { self == .serious || self == .critical }
}

// MARK: — Generation Token

public enum BuddyGenerationFinishReason: Equatable, Sendable {
    case length
}

public struct GenerationToken: Sendable {
    public let text: String
    public let isThinking: Bool
    public let toolCall: BuddyToolCall?
    public let finishReason: BuddyGenerationFinishReason?
    /// The template opened a reasoning block before the first inline chunk.
    public let startsInThinking: Bool

    public init(text: String, isThinking: Bool = false, toolCall: BuddyToolCall? = nil,
                finishReason: BuddyGenerationFinishReason? = nil, startsInThinking: Bool = false) {
        self.startsInThinking = startsInThinking
        self.text = text
        self.isThinking = isThinking
        self.toolCall = toolCall
        self.finishReason = finishReason
    }
}

// MARK: — Inference Metrics

/// Live performance counters updated at the end of each generation pass.
public struct InferenceMetrics: Sendable {
    /// Time from first-token request to first decoded token (seconds).
    public var ttft: Double
    /// Prompt / prefill throughput (tokens per second).
    public var prefillToksPerSec: Double
    /// Decode throughput — tokens generated per second after the first token.
    public var decodeToksPerSec: Double
    /// Draft token acceptance rate (if speculative decoding is active, 0.0-1.0).
    public var draftAcceptanceRate: Double?

    public init(ttft: Double, prefillToksPerSec: Double, decodeToksPerSec: Double, draftAcceptanceRate: Double? = nil) {
        self.ttft = ttft
        self.prefillToksPerSec = prefillToksPerSec
        self.decodeToksPerSec = decodeToksPerSec
        self.draftAcceptanceRate = draftAcceptanceRate
    }

    public static let zero = InferenceMetrics(ttft: 0, prefillToksPerSec: 0, decodeToksPerSec: 0, draftAcceptanceRate: nil)
}

// MARK: — InferenceEngine

@MainActor
public final class InferenceEngine: ObservableObject {
    @Published public private(set) var state: ModelState = .idle
    @Published public private(set) var thermalLevel: ThermalLevel = .nominal
    @Published public private(set) var activeContextTokens: Int = 0
    @Published public private(set) var maxContextWindow: Int = 0
    /// Performance counters from the most recent completed generation.
    @Published public private(set) var lastMetrics: InferenceMetrics = .zero

    /// Set when a corrupted/truncated model is detected during inference.
    /// The UI should observe this and offer to delete & re-download.
    @Published public var corruptedModelId: String? = nil

    /// Whether to automatically unload the model when the app backgrounds
    /// and reload it when returning to foreground.
    /// Defaults to true on iOS (prevents jetsam), false on macOS.
    public var autoOffloadOnBackground: Bool = {
        #if os(iOS)
        return true
        #else
        return false
        #endif
    }()

    /// Shared download + storage manager.
    public let downloadManager = ModelDownloadManager()

    private var container: ModelContainer?
    private var currentModelId: String?
    /// The ID of the last model that was successfully loaded. Remains set during .generating.
    public var loadedModelId: String? { currentModelId }
    /// Thread-safe FIFO queue serializing `nonisolated generate()` runs so concurrent
    /// callers execute in call order without overlapping on the shared `ModelContainer`.
    private let generationQueue = GenerationQueue()

    // All NotificationCenter observers collected for clean deregistration
    // nonisolated(unsafe): populated exclusively from MainActor init, read only in deinit
    // after all strong references have dropped — no concurrent access possible.
    // Declared nonisolated(unsafe) to satisfy Swift 6 deinit isolation rules.
    nonisolated(unsafe) private var observers: [NSObjectProtocol] = []

    // Tracks the model ID active before app backgrounding so we can restore it on foreground.
    private var backgroundedModelId: String?
    /// Timestamp of when the app entered background. Used to implement a
    /// grace-period: short background sessions (<30 s) skip the unload cycle.
    private var backgroundedAt: Date?
    private static let backgroundGracePeriod: TimeInterval = 30

    public init() {
        setupPressureHandlers()
    }

    /// Test hook: attaches an in-memory `ModelContainer` without disk or network I/O.
    /// Deliberately not public — tests reach it through `@testable import MLXInferenceCore`.
    func setLoadedContainerForTesting(_ container: ModelContainer, modelId: String) {
        self.container = container
        self.currentModelId = modelId
        self.state = .ready(modelId: modelId)
    }

    /// Test hook: overrides the observed thermal level without mutating process state.
    func setThermalLevelForTesting(_ level: ThermalLevel) {
        self.thermalLevel = level
    }

    deinit {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
    }

    // MARK: — Pressure Handlers

    private func setupPressureHandlers() {
        #if canImport(UIKit)
        // ── REACTIVE: Memory warning (last resort) ────────────────────────────
        // OS sends this *after* pressure builds. We still handle it as a fallback
        // in case the proactive unload wasn't triggered (e.g. app was already
        // under pressure from another process).
        observers.append(
            NotificationCenter.default.addObserver(
                forName: UIApplication.didReceiveMemoryWarningNotification,
                object: nil, queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if case .generating = self.state { return }  // don't interrupt mid-stream
                    self.unload()
                    self.state = .error("Unloaded due to memory pressure. Tap to reload.")
                }
            }
        )

        // ── PROACTIVE: App entered background ───────────────────────────────
        // didEnterBackground fires ONLY when the user truly leaves the app
        // (home gesture / Lock button). willResignActive fires too broadly:
        // notification banners, screenshots, system alerts — all trigger it.
        observers.append(
            NotificationCenter.default.addObserver(
                forName: UIApplication.didEnterBackgroundNotification,
                object: nil, queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.autoOffloadOnBackground else { return }

                    self.backgroundedAt = Date()

                    // Only remember model ID when it was actually loaded.
                    switch self.state {
                    case .ready(let id):  self.backgroundedModelId = id
                    case .generating:     self.backgroundedModelId = self.currentModelId
                    default:              self.backgroundedModelId = nil
                    }

                    self.stopGeneration()
                    self.unload()
                    self.state = .idle
                }
            }
        )

        // ── PROACTIVE: App returning to foreground ───────────────────────────
        // willEnterForeground fires before the app is fully active, giving us
        // time to start reloading before the UI appears.
        observers.append(
            NotificationCenter.default.addObserver(
                forName: UIApplication.willEnterForegroundNotification,
                object: nil, queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.autoOffloadOnBackground else { return }

                    // Grace period: if the user was gone for less than 30 seconds
                    // (e.g. a brief app-switcher peek), don't burn time reloading.
                    let elapsed = self.backgroundedAt.map { Date().timeIntervalSince($0) } ?? 999
                    self.backgroundedAt = nil

                    guard elapsed >= Self.backgroundGracePeriod else {
                        // Short absence — stay idle, let the user decide what to do.
                        self.backgroundedModelId = nil
                        return
                    }

                    let modelToReload = self.backgroundedModelId
                        ?? self.downloadManager.lastLoadedModelId
                    self.backgroundedModelId = nil
                    if let modelId = modelToReload {
                        await self.load(modelId: modelId)
                    }
                }
            }
        )
        #endif

        // ── Thermal state monitoring (all platforms) ──────────────────────────
        observers.append(
            NotificationCenter.default.addObserver(
                forName: ProcessInfo.thermalStateDidChangeNotification,
                object: nil, queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.updateThermalLevel()
                }
            }
        )
        updateThermalLevel()
    }

    private func updateThermalLevel() {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal:  thermalLevel = .nominal
        case .fair:     thermalLevel = .fair
        case .serious:  thermalLevel = .serious
        case .critical:
            thermalLevel = .critical
            // Critical: stop any generation immediately
            stopGeneration()
        @unknown default: thermalLevel = .nominal
        }
    }

    // MARK: — Model Loading

    /// Load a model by HuggingFace ID. Downloads if not cached.
    /// Uses ModelStorage.cacheRoot as the HubApi download base.
    /// For MoE models, activates expert streaming via ExpertStreamingConfig so
    /// only active expert weights are resident in RAM during inference.
    public func load(modelId: String) async {
        guard state != .ready(modelId: modelId) else { return }
        if case .generating = state, currentModelId == modelId, container != nil { return }
        guard !thermalLevel.isThrottled else {
            state = .error("Device is too hot. Let it cool before loading a model.")
            return
        }
        generationQueue.cancelAll(invalidateState: true)
        corruptedModelId = nil

        // A path the user pointed the app at directly (e.g. via "Add Local
        // Model…") — never downloaded, never in the HF cache, so the usual
        // verify-or-download flow doesn't apply; go straight to loading it.
        // Resolved once here (not re-checked inside loadVerifiedModel) so the
        // answer can't change between this check and that one.
        if ModelStorage.isLocalDirectoryPath(modelId) {
            await loadVerifiedModel(modelId: modelId, directory: URL(filePath: modelId), isExplicitLocal: true)
            return
        }

        // A path-shaped modelId (starts with "/") that ISN'T currently a valid
        // directory — most likely a local model whose directory the app last saw
        // is now inaccessible (external drive unplugged, folder moved/renamed).
        // A real HuggingFace repo id is always "org/name" with no leading slash,
        // so this can't misfire on one. Without this check, `lastLoadedModelId`
        // persisting a local path and auto-resuming on launch (SwiftBuddyApp)
        // would fall through to verifyModelIntegrity/downloadThenLoad below and
        // try to download the raw filesystem path as if it were a repo id.
        if modelId.hasPrefix("/") {
            dropLoadedModel()
            state = .error(
                "Can't find \"\(URL(filePath: modelId).lastPathComponent)\" — the folder may have "
                    + "moved or its drive isn't connected."
            )
            return
        }

        guard let directory = ModelStorage.validatedContentDirectory(for: modelId, logFailures: true) else {
            await downloadThenLoad(modelId: modelId)
            return
        }

        await loadVerifiedModel(modelId: modelId, directory: directory)
    }

    private func downloadThenLoad(modelId: String) async {
        print("[InferenceEngine] Model \(modelId) is missing or incomplete. Starting download before load.")
        releaseLoadedModelResources()
        state = .downloading(progress: 0.0, speed: "Preparing...")

        let task = downloadManager.startDownload(modelId: modelId)

        do {
            try await task.value
            state = .downloading(progress: 1.0, speed: "Verifying...")

            guard let directory = ModelStorage.validatedContentDirectory(for: modelId, logFailures: true) else {
                markModelCorrupted(
                    modelId: modelId,
                    message: "Model files are incomplete after download. Choose a recovery option."
                )
                return
            }

            await loadVerifiedModel(modelId: modelId, directory: directory)
        } catch is CancellationError {
            state = .idle
        } catch {
            state = .error("Failed to download \(modelId): \(error.localizedDescription)")
        }
    }

    /// Use the same directory for configuration, expert streaming and context limits.
    /// Only folders selected directly by the user bypass cache-specific recovery.
    private func loadVerifiedModel(modelId: String, directory: URL, isExplicitLocal: Bool = false) async {
        dropLoadedModel()
        setLoadingState(progress: 0.05, stage: "Preparing model configuration")
        currentModelId = modelId
        let explicitLocalDirectory = isExplicitLocal ? directory : nil

        do {
            let hub = HubApi(downloadBase: ModelStorage.cacheRoot)

            // For MoE models, enable expert streaming before loading so
            // loadWeights() initialises ExpertStreamerManager correctly.
            // lazyLoad=true means weights are mmap'd and not paged into RAM
            // at load time — only active expert pages touch RAM during inference.
            // A model the user copied in by hand does not live at the materialized
            // `<cacheRoot>/models/<id>` path that ModelConfiguration(id:) resolves
            // through HubApi. Recognising those layouts in the scan (issue #110) without
            // pointing the loader at them would list the model and then re-download it —
            // several GB for a model already on disk. Load such models by directory.
            var config: ModelConfiguration
            if let loadDirectory = explicitLocalDirectory
                ?? ModelStorage.localLoadDirectory(for: modelId, validatedDirectory: directory)
            {
                config = ModelConfiguration(directory: loadDirectory)
            } else {
                config = ModelConfiguration(id: modelId)
            }
            // A local directory never matches a catalog id (the catalog only lists
            // HuggingFace-style ids) — fall back to inspecting its own config.json
            // rather than silently defaulting to "not MoE" and disabling SSD expert
            // streaming for exactly the large-MoE-on-external-drive case this local-
            // directory support exists for.
            let isMoE: Bool
            if let catalogIsMoE = ModelCatalog.all.first(where: { $0.id == modelId })?.isMoE {
                isMoE = catalogIsMoE
            } else if let explicitLocalDirectory,
                let localConfig = ModelStorage.readModelConfig(inDirectory: explicitLocalDirectory)
            {
                isMoE = ModelStorage.configIndicatesMoE(localConfig)
            } else {
                isMoE = false
            }
            let generationConfig = GenerationConfig.load()
            if generationConfig.enableMTP {
                setenv("SWIFTLM_MTP_ENABLE", "1", 1)
            } else {
                unsetenv("SWIFTLM_MTP_ENABLE")
            }
            // SSD expert streaming defaults ON for MoE until the user saves a preference.
            // Once persisted, the saved toggle becomes authoritative for all models.
            let shouldStream = generationConfig.effectiveStreamExperts(defaultingTo: isMoE)
            if shouldStream {
                config.lazyLoad = true
                ExpertStreamingConfig.shared.activate(
                    modelDirectory: directory,
                    useDirectIO: {
                        #if os(macOS)
                        return true
                        #else
                        return false
                        #endif
                    }()
                )
                print("[InferenceEngine] SSD expert streaming: enabled (isMoE=\(isMoE), persisted=\(GenerationConfig.hasPersistedConfig), setting=\(generationConfig.streamExperts))")
            } else {
                print("[InferenceEngine] SSD expert streaming: disabled")
            }

            setLoadingState(progress: 0.15, stage: "Inspecting model architecture")
            let downloader = HubDownloader(hub: hub)
            let architecture = try await ModelArchitectureProbe.inspect(
                configuration: config,
                downloader: downloader
            )

            let loadingStage = architecture.supportsVision
                ? "Loading multimodal model"
                : "Loading language model"

            setLoadingState(progress: 0.22, stage: loadingStage)

            if architecture.supportsVision {
                container = try await VLMModelFactory.shared.loadContainer(
                    from: downloader,
                    using: TransformersTokenizerLoader(),
                    configuration: config
                ) { [weak self] progress in
                    Task { @MainActor in
                        guard let self else { return }
                        let pct = progress.fractionCompleted
                        self.setLoadingState(progress: 0.22 + (pct * 0.68), stage: loadingStage)
                    }
                }
            } else {
                container = try await LLMModelFactory.shared.loadContainer(
                    from: downloader,
                    using: TransformersTokenizerLoader(),
                    configuration: config
                ) { [weak self] progress in
                    Task { @MainActor in
                        guard let self else { return }
                        let pct = progress.fractionCompleted
                        self.setLoadingState(progress: 0.22 + (pct * 0.68), stage: loadingStage)
                    }
                }
            }

            downloadManager.clearProgress(modelId: modelId)
            downloadManager.lastLoadedModelId = modelId
            downloadManager.refresh()

            // Verify integrity to catch incomplete downloads before marking as ready.
            // A local directory was already validated once before load() was ever
            // called (see ModelManagementView's "Add Local Model…" flow) — no
            // "delete and re-download" recovery makes sense for a folder outside our
            // cache, so this re-check exists to catch the same class of problem
            // (missing/truncated weights) with a message that doesn't imply that.
            setLoadingState(progress: 0.94, stage: "Verifying model files")
            let integrityOK = explicitLocalDirectory.map(ModelStorage.validateLocalModelDirectory)
                ?? ModelStorage.verifyModelIntegrity(for: modelId)
            guard integrityOK else {
                let message = explicitLocalDirectory != nil
                    ? "Model safetensors files are missing or incomplete in this folder."
                    : "Model safetensors files are incomplete. Please delete and re-download."
                throw NSError(domain: "InferenceEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
            }

            // Read the model's actual max context length from config.json
            setLoadingState(progress: 0.98, stage: "Reading model limits")
            if let ctxLen = ModelStorage.readMaxContextLength(inDirectory: directory) {
                self.maxContextWindow = ctxLen
                print("[InferenceEngine] Model context window: \(ctxLen) tokens")
            } else {
                self.maxContextWindow = 8192  // conservative fallback for models without explicit limits
                print("[InferenceEngine] No explicit context limit found in config.json, defaulting to 8192")
            }

            state = .ready(modelId: modelId)

        } catch {
            ExpertStreamingConfig.shared.deactivate()
            downloadManager.clearProgress(modelId: modelId)
            // A local directory's modelId is a full absolute path — show just the
            // folder name in the error text, matching how "Downloaded" rows
            // elsewhere in the app already display HF ids trimmed to their last
            // component, rather than a raw POSIX path that wraps awkwardly in a
            // narrow error banner.
            let displayName = explicitLocalDirectory?.lastPathComponent ?? modelId
            state = .error("Failed to load \(displayName): \(error.localizedDescription)")

            // If the model is incomplete/corrupted, flag it so the UI shows the "Delete
            // & Re-download" button. markModelCorrupted itself no-ops corruptedModelId
            // for a local directory (see its doc comment) — no guard needed here.
            let nsError = error as NSError
            if nsError.domain == "InferenceEngine" && nsError.code == 1 || Self.isModelCorruptionError(error) {
                markModelCorrupted(
                    modelId: modelId,
                    message: "Model weights are corrupted or incomplete. Choose a recovery option."
                )
                return
            }

            container = nil
            currentModelId = nil
            self.maxContextWindow = 0
            self.activeContextTokens = 0
        }
    }

    /// Unload the current model and free all GPU memory.
    public func unload() {
        releaseLoadedModelResources()
        corruptedModelId = nil
        state = .idle
    }

    /// Cancels active generation and releases the currently loaded model without
    /// changing MLX's Metal buffer cache limit.
    private func dropLoadedModel() {
        generationQueue.cancelAll(invalidateState: true)
        container = nil
        currentModelId = nil
        maxContextWindow = 0
        activeContextTokens = 0
        ExpertStreamingConfig.shared.deactivate()
    }

    private func releaseLoadedModelResources() {
        dropLoadedModel()
        MLX.Memory.cacheLimit = 0
    }

    private func setLoadingState(progress: Double, stage: String) {
        state = .loading(progress: min(max(progress, 0), 1), stage: stage)
    }

    /// Flags a model as corrupted so the UI offers "Delete & Re-download" — except
    /// for a local directory, where that recovery makes no sense: there's no repo
    /// to re-download from, and delete would silently no-op anyway
    /// (`ModelStorage.delete` only ever resolves paths under `cacheRoot`, so an
    /// external-drive path never matches anything it would try to remove). This
    /// guard lives here, not at each call site, so every current and future
    /// caller gets it — a per-call-site guard is easy to add to one call and
    /// forget on the others, which is exactly what happened before this was
    /// centralized (three generation-time call sites had no guard while the
    /// load-time one did).
    private func markModelCorrupted(modelId: String?, message: String) {
        let failedModelId = modelId ?? currentModelId
        releaseLoadedModelResources()
        state = .error(message)
        if let failedModelId, ModelStorage.isLocalDirectoryPath(failedModelId) {
            corruptedModelId = nil
        } else {
            corruptedModelId = failedModelId
        }
    }

    private static func isModelCorruptionError(_ error: Error) -> Bool {
        let description = error.localizedDescription.lowercased()
        return description.contains("ssd streaming")
            || description.contains("pread")
            || description.contains("safetensors")
            || description.contains("corrupt")
            || description.contains("incomplete")
    }

    public func clearCorruptionRecovery() {
        corruptedModelId = nil
        if case .error = state {
            state = .idle
        }
    }

    // MARK: — Generation
}

// MARK: — Helpers

/// Removes all `<think>…</think>` spans from `text`, including the closing tag's
/// trailing newline when present.  Used to sanitise assistant history messages
/// before they are re-submitted to the Jinja chat-template renderer on subsequent
/// turns — Qwen3 (and similar "thinking" models) raise TemplateException error 1
/// when prior assistant turns contain raw thinking tags.
///
/// Trimming is applied only when at least one tag span was actually removed so
/// that assistant messages without thinking content are returned byte-for-byte
/// (preserving leading spaces, code-block indentation, etc.).
func stripThinkingTags(from text: String) -> String {
    var result = text
    var stripped = false
    while let openRange = result.range(of: "<think>") {
        stripped = true
        if let closeRange = result.range(of: "</think>", range: openRange.lowerBound..<result.endIndex) {
            // Include the optional newline that immediately follows </think>
            var endIdx = closeRange.upperBound
            if endIdx < result.endIndex && result[endIdx] == "\n" {
                endIdx = result.index(after: endIdx)
            }
            result.removeSubrange(openRange.lowerBound..<endIdx)
        } else {
            // Unclosed <think> — strip from opening tag to end of string
            result.removeSubrange(openRange.lowerBound...)
            break
        }
    }
    // Only trim surrounding whitespace that was introduced by stripping;
    // leave untouched messages that contained no think tags.
    return stripped ? result.trimmingCharacters(in: .whitespacesAndNewlines) : result
}

/// Sendable wrapper returning the `AsyncStream<Generation>` and underlying MLX producer
/// `Task` from `ModelContainer.perform` so `InferenceEngine.generate(...)` can cancel and
/// await `producerTask.value` before releasing the FIFO turn.
private struct GenerationTaskHandle: Sendable {
    let stream: AsyncStream<Generation>
    let producerTask: Task<Void, Never>
}

/// Thread-safe FIFO queue serializing `InferenceEngine.generate(...)` runs so concurrent
/// callers (e.g. `ServerManager`, background extraction, interactive chat) execute in
/// call order without overlapping on the shared MLX `ModelContainer`.
///
/// Ownership invariant:
/// - `enqueue()` assigns a ticket synchronously inside `nonisolated generate(...)`.
///   If no run is currently active, the ticket becomes `active` immediately; otherwise
///   it is appended to `waiters`.
/// - Every ticket that becomes `active` (on `enqueue()` or via promotion in `finishRun`)
///   receives `true` from `waitForTurn(_:)` and MUST invoke `finishRun(_:)` on its `defer`
///   path — even if cancelled before or after promotion — so the queue never stalls.
/// - `cancelTicket(_:)` cancels a single stream: waiting tickets are removed and resumed
///   immediately with `false` without disturbing the active run; cancelling the active
///   ticket cancels its task while leaving `active` occupied until its `defer` calls
///   `finishRun(_:)` after the MLX producer task unwinds.
/// - `cancelAll()` (used by `stopGeneration()`, `unload()`, `load()`, corruption recovery)
///   cancels and invalidates the active run plus all queued waiters while keeping `active`
///   occupied until the active run unwinds, so a new `generate()` call issued right after
///   cancellation queues behind unwinding cleanup and never overlaps on the model.
private final class GenerationQueue: @unchecked Sendable {
    private final class Entry {
        let id: UInt64
        var task: Task<Void, Never>?
        var continuation: CheckedContinuation<Bool, Never>?
        var cancelled = false
        var invalidated = false

        init(id: UInt64) {
            self.id = id
        }
    }

    private let lock = NSLock()
    private var nextID: UInt64 = 0
    private var active: Entry?
    private var waiters: [Entry] = []
    private var entries: [UInt64: Entry] = [:]

    /// Synchronously reserves a FIFO ticket before `generate()` returns its `AsyncStream`.
    func enqueue() -> UInt64 {
        lock.withLock {
            nextID &+= 1
            let entry = Entry(id: nextID)
            entries[entry.id] = entry
            if active == nil {
                active = entry
            } else {
                waiters.append(entry)
            }
            return entry.id
        }
    }

    /// Attaches the driving `Task` to `id`, or cancels `newTask` immediately if the ticket
    /// has already been cancelled or completed.
    func install(_ newTask: Task<Void, Never>, for id: UInt64) {
        let shouldCancel: Bool = lock.withLock {
            guard let entry = entries[id] else { return true }
            entry.task = newTask
            return entry.cancelled
        }
        if shouldCancel {
            newTask.cancel()
        }
    }

    /// Waits until ticket `id` owns the active turn.
    /// Returns `true` if `id` is `active` (in which case the caller MUST call `finishRun(id)`
    /// in `defer`, even if cancelled), or `false` if the ticket was cancelled while waiting.
    func waitForTurn(_ id: UInt64) async -> Bool {
        let immediate: Bool? = lock.withLock {
            // Check `active?.id == id` BEFORE `entry.cancelled`: if this ticket already
            // owns `active` (even if cancelled right before/after promotion), it MUST
            // return `true` so its `defer` runs `finishRun(id)` and advances the queue.
            if active?.id == id {
                return true
            }
            guard let entry = entries[id], !entry.cancelled else {
                return false
            }
            return nil
        }
        if let immediate {
            return immediate
        }

        return await withTaskCancellationHandler {
            await withCheckedContinuation { (cont: CheckedContinuation<Bool, Never>) in
                let resumeNow: Bool? = lock.withLock {
                    if active?.id == id {
                        return true
                    }
                    guard let entry = entries[id], !entry.cancelled else {
                        return false
                    }
                    entry.continuation = cont
                    return nil
                }
                if let resumeNow {
                    cont.resume(returning: resumeNow)
                }
            }
        } onCancel: {
            self.cancelTicket(id)
        }
    }

    /// Cancels a single ticket (from consumer cancellation / stream termination).
    func cancelTicket(_ id: UInt64) {
        let (contToResume, taskToCancel): (CheckedContinuation<Bool, Never>?, Task<Void, Never>?) = lock.withLock {
            guard let entry = entries[id] else { return (nil, nil) }
            entry.cancelled = true
            if active?.id == id {
                // Keep `active` occupied until the active task unwinds and calls `finishRun(id)`.
                return (nil, entry.task)
            }
            entries.removeValue(forKey: id)
            waiters.removeAll { $0.id == id }
            let cont = entry.continuation
            entry.continuation = nil
            return (cont, entry.task)
        }
        contToResume?.resume(returning: false)
        taskToCancel?.cancel()
    }

    /// Cancels the active run (if any) plus every queued waiter.
    /// When `invalidateState` is `true` (e.g. `unload()`, `load()`, corruption recovery),
    /// marks the unwinding active run invalidated so its `defer` will not overwrite the
    /// caller's new engine state. Returns `true` if an active run is currently unwinding.
    @discardableResult
    func cancelAll(invalidateState: Bool) -> Bool {
        let (hadActive, activeTask, cancelledWaiters): (
            Bool,
            Task<Void, Never>?,
            [(CheckedContinuation<Bool, Never>?, Task<Void, Never>?)]
        ) = lock.withLock {
            var activeTask: Task<Void, Never>? = nil
            let hasActive = active != nil
            if let current = active {
                current.cancelled = true
                if invalidateState {
                    current.invalidated = true
                }
                activeTask = current.task
            }
            var drained: [(CheckedContinuation<Bool, Never>?, Task<Void, Never>?)] = []
            drained.reserveCapacity(waiters.count)
            for waiter in waiters {
                waiter.cancelled = true
                waiter.invalidated = true
                entries.removeValue(forKey: waiter.id)
                let cont = waiter.continuation
                waiter.continuation = nil
                drained.append((cont, waiter.task))
            }
            waiters.removeAll()
            return (hasActive, activeTask, drained)
        }
        activeTask?.cancel()
        for (cont, task) in cancelledWaiters {
            cont?.resume(returning: false)
            task?.cancel()
        }
        return hadActive
    }

    /// Returns `true` only while `id` is the active, uncancelled, non-invalidated run.
    func isValid(_ id: UInt64) -> Bool {
        lock.withLock {
            guard let current = active, current.id == id else { return false }
            return !current.cancelled && !current.invalidated
        }
    }

    /// Returns `true` while `id` is the active run and has not been invalidated by a model
    /// lifecycle transition (`unload()`, `load(...)`, `markModelCorrupted()`). Used so a
    /// genuine SSD corruption error observed during a cancelled run (consumer disconnect or
    /// `stopGeneration()`) still triggers corruption recovery while the same model is resident.
    func isNotInvalidated(_ id: UInt64) -> Bool {
        lock.withLock {
            guard let current = active, current.id == id else { return false }
            return !current.invalidated
        }
    }

    /// Releases the active turn held by `id` and promotes the next live FIFO waiter (if any).
    func finishRun(_ id: UInt64) -> (wasInvalidated: Bool, hasNextActive: Bool) {
        let (wasInvalidated, hasNextActive, nextContinuation): (
            Bool, Bool, CheckedContinuation<Bool, Never>?
        ) = lock.withLock {
            guard let current = active, current.id == id else {
                return (true, active != nil, nil)
            }
            let invalidated = current.invalidated
            entries.removeValue(forKey: id)
            active = nil

            while !waiters.isEmpty {
                let candidate = waiters.removeFirst()
                if candidate.cancelled {
                    entries.removeValue(forKey: candidate.id)
                    continue
                }
                active = candidate
                let cont = candidate.continuation
                candidate.continuation = nil
                return (invalidated, true, cont)
            }
            return (invalidated, false, nil)
        }
        nextContinuation?.resume(returning: true)
        return (wasInvalidated, hasNextActive)
    }
}

extension InferenceEngine {
    // MARK: — Generation (continued)

    private static let stopMarkers = ["<end_of_turn>", "<|im_end|>", "<|eot_id|>"]

    /// Earliest occurrence of any hard-stop marker in `text`.
    private static func earliestStopMarkerRange(in text: String) -> Range<String.Index>? {
        var earliest: Range<String.Index>?
        for marker in stopMarkers {
            guard let range = text.range(of: marker) else { continue }
            if earliest == nil || range.lowerBound < earliest!.lowerBound {
                earliest = range
            }
        }
        return earliest
    }

    /// Longest proper prefix of any stop marker that matches the suffix of `text`,
    /// held back until the next chunk resolves whether a split stop marker is forming.
    private static func pendingStopMarkerPrefixLength(_ text: String) -> Int {
        var longest = 0
        for marker in stopMarkers {
            let maxLen = min(text.count, marker.count - 1)
            guard maxLen > 0 else { continue }
            for len in stride(from: maxLen, through: 1, by: -1) where len > longest {
                if text.hasSuffix(marker.prefix(len)) {
                    longest = len
                    break
                }
            }
        }
        return longest
    }

    /// Stream generated tokens for `messages` using the currently loaded model.
    ///
    /// Concurrent `generate(...)` calls are serialized in FIFO call order so callers
    /// (e.g. `ServerManager`, background extraction, interactive chat) never truncate each
    /// other or overlap on the shared MLX `ModelContainer`. Cancelling a returned stream
    /// cancels only that ticket; `stopGeneration()`, `unload()`, and `load(...)` cancel both
    /// the active run and any queued waiters.
    ///
    /// - Important: Do not await a second `generate(...)` stream while still holding open an
    ///   earlier `generate(...)` stream on the same task — under FIFO serialization, the
    ///   nested call will wait for the outer stream to finish and deadlock.
    public nonisolated func generate(
        messages: [ChatMessage],
        config: GenerationConfig = .default,
        tools: [[String: any Sendable]]? = nil,
        structuredHistory: Bool = false,
        thinkingRequest: BuddyThinkingRequest? = nil,
        reportFinishReason: Bool = false,
        inlineThinkingForDisplay: Bool = false
    ) -> AsyncStream<GenerationToken> {
        let runID = generationQueue.enqueue()
        return AsyncStream { continuation in
            let task = Task { @MainActor in
                let acquired = await self.generationQueue.waitForTurn(runID)
                guard acquired else {
                    continuation.finish()
                    return
                }
                defer {
                    _ = SSDStreamingErrorLatch.shared.consume()
                    let (wasInvalidated, hasNext) = self.generationQueue.finishRun(runID)
                    if !wasInvalidated, !hasNext, case .generating = self.state {
                        self.state = (self.container != nil ? self.currentModelId : nil)
                            .map { .ready(modelId: $0) } ?? .idle
                    }
                    continuation.finish()
                }
                guard !Task.isCancelled, self.generationQueue.isValid(runID),
                      let container = self.container else {
                    return
                }
                let runModelId = self.currentModelId

                // Don't generate when throttled
                if self.thermalLevel == .critical {
                    continuation.yield(GenerationToken(text: "\n\n[Generation paused: device temperature critical]"))
                    return
                }

                guard config.maxTokens > 0 else {
                    if reportFinishReason {
                        continuation.yield(GenerationToken(text: "", finishReason: .length))
                    }
                    return
                }

                if self.state != .generating {
                    self.state = .generating
                }

                var latchedSSDError: Error? = nil

                do {
                    let structuredMessages: [Chat.Message]? = structuredHistory
                        ? try messages.map { try $0.buddyChatMessage() } : nil
                    var finalMessages: [[String: String]] = []
                    var pendingSystemContext = ""
                    
                    for msg in messages {
                        if msg.role == .system {
                            pendingSystemContext += msg.content + "\n\n"
                        } else {
                            // Use the canonical role name — Qwen3 (and most models) use
                            // "assistant", not "model". The "model" alias is Gemma-specific
                            // and breaks Qwen3's Jinja chat template on multi-turn history.
                            let roleRaw = msg.role.rawValue  // "user" | "assistant" | "tool"
                            var content = msg.content
                            
                            // Strip <think>…</think> blocks from prior assistant turns.
                            // If the model generated thinking content on a previous turn and
                            // it was not already split into thinkingContent, the raw tags will
                            // be present in `content`. Feeding them back into the Jinja template
                            // on the next request causes TemplateException error 1 on Qwen3.
                            if msg.role == .assistant {
                                content = stripThinkingTags(from: content)
                            }
                            
                            if roleRaw == "user" && !pendingSystemContext.isEmpty {
                                content = "[SYSTEM CONTEXT / PERSONA DATA]\n" + pendingSystemContext + "\n[END CONTEXT]\n\n" + content
                                pendingSystemContext = "" // Clear after injecting
                            }
                            finalMessages.append(["role": roleRaw, "content": content])
                        }
                    }
                    
                    let mlxMessages = finalMessages
                    var params = GenerateParameters(
                        maxTokens: config.maxTokens,
                        kvBits: config.kvBits,
                        kvGroupSize: config.kvGroupSize,
                        temperature: config.temperature,
                        topP: config.topP,
                        topK: config.topK,
                        minP: config.minP,
                        repetitionPenalty: config.repetitionPenalty,
                        prefillStepSize: config.prefillSize
                    )
                    if structuredHistory {
                        params.toolCallPolicy = .init(recovery: .disabled)
                    }
                    params.repetitionContextSize = 20
                    // MLXLMCommon samplers draw from their own RandomState seeded via
                    // GenerateParameters.seed (#219); also seed global MLXRandom for paths
                    // that sample from it directly.
                    params.seed = config.seed
                    if let seed = config.seed {
                        MLX.seed(seed)
                    }

                    var thinkingActive = false
                    var emittedOutput = ""
                    var heldStopTail = ""
                    var stoppedByMarker = false
                    var tokenCount = 0

                    var enableThinking = config.enableThinking
                    if structuredHistory, let thinkingRequest {
                        let gemma4 = await container.configuration.toolCallFormat == .gemma4
                        enableThinking = thinkingRequest.resolve(
                            serverFlag: config.enableThinking, gemma4: gemma4,
                            hasTools: tools?.isEmpty == false)
                    }

                    var firstDisplayChunk = true
                    var displayStartsInThinking = false
                    func emitText(_ fragment: String) {
                        guard !fragment.isEmpty else { return }
                        if inlineThinkingForDisplay {
                            continuation.yield(GenerationToken(text: fragment, startsInThinking: firstDisplayChunk && displayStartsInThinking))
                            firstDisplayChunk = false
                            return
                        }
                        emittedOutput += fragment
                        if enableThinking {
                            if emittedOutput.contains("<think>") && !emittedOutput.contains("</think>") {
                                thinkingActive = true
                            } else if emittedOutput.contains("</think>") {
                                thinkingActive = false
                            }
                        }
                        continuation.yield(GenerationToken(text: fragment, isThinking: thinkingActive))
                    }

                    // ── Metrics timing ──────────────────────────────────────
                    let generationStart = Date()
                    var firstTokenDate: Date? = nil

                    // Pass enable_thinking to the Jinja chat template so the model
                    // actually generates <think> blocks when thinking mode is ON.
                    // Without this kwarg, Qwen3's template defaults to thinking=false
                    // regardless of what the UI toggle shows.
                    let additionalContext: [String: any Sendable]? = enableThinking
                        ? ["enable_thinking": true]
                        : ["enable_thinking": false]
                    let userInput: UserInput
                    if let structuredMessages {
                        userInput = UserInput(chat: structuredMessages, tools: tools, additionalContext: additionalContext)
                    } else {
                        userInput = UserInput(messages: mlxMessages, additionalContext: additionalContext)
                    }
                    let lmInput = try await container.prepare(input: userInput)
                    guard !Task.isCancelled, self.generationQueue.isValid(runID) else { return }
                    
                    // Use the real token count from the prepared LMInput rather than
                    // a character-length heuristic (which was consistently off by 2–3×
                    // for CJK and code content).
                    let baseTokens = lmInput.text.tokens.size
                    if inlineThinkingForDisplay && enableThinking {
                        let tokens = lmInput.text.tokens.flattened()
                        let tailTokens = tokens.size > 0 ? tokens[max(0, tokens.size - 32)...].asArray(Int.self) : []
                        let tail = await container.tokenizer.decode(tokenIds: tailTokens, skipSpecialTokens: false)
                        displayStartsInThinking = ThinkingStateTracker.opensUnclosedThinkingBlock(tail)
                        guard !Task.isCancelled, self.generationQueue.isValid(runID) else { return }
                    }
                    self.activeContextTokens = baseTokens
                    
                    // maxContextWindow is already set during loadModel() from config.json

                    // TurboKV: enable 3-bit PolarQuant+QJL on every KVCacheSimple cache layer.
                    // KVCacheSimple is a cache object (not a neural-network Module), so we
                    // iterate the cache array — mirroring the pattern in Server.swift.
                    let generateParams = params
                    let cache = try await container.perform { ctx in try ctx.model.newCache(parameters: generateParams) }
                    guard !Task.isCancelled, self.generationQueue.isValid(runID) else { return }
                    if config.turboKV {
                        for layer in cache {
                            if let simple = layer as? KVCacheSimple {
                                simple.turboQuantEnabled = true
                            }
                        }
                        print("[InferenceEngine] TurboKV enabled for this request")
                    }

                    let handle: GenerationTaskHandle = try await container.perform { ctx in
                        let inlineContext = ctx.withInlineReasoning
                        // MTP speculative decoding path: use MTPTokenIterator when
                        //   1. The config requests MTP (enableMTP=true)
                        //   2. The loaded model conforms to MTPLanguageModel
                        if config.enableMTP, let mtpModel = inlineContext.model as? (any MTPLanguageModel) {
                            let iterator = try MTPTokenIterator(
                                input: lmInput,
                                model: mtpModel,
                                cache: cache,
                                parameters: generateParams,
                                numMTPTokens: config.numMTPTokens
                            )
                            let (stream, producerTask) = MLXLMCommon.generateTask(
                                promptTokenCount: baseTokens,
                                modelConfiguration: inlineContext.configuration,
                                tokenizer: inlineContext.tokenizer,
                                iterator: iterator,
                                tools: tools,
                                toolCallPolicy: generateParams.toolCallPolicy,
                                reasoningPrimedInside: false
                            )
                            return GenerationTaskHandle(stream: stream, producerTask: producerTask)
                        } else if let diffusionModel = inlineContext.model as? (any BlockDiffusionLanguageModel) {
                            let iterator = try BlockDiffusionTokenIterator(
                                input: lmInput,
                                model: diffusionModel,
                                cache: cache,
                                parameters: generateParams
                            )
                            let (stream, producerTask) = MLXLMCommon.generateTask(
                                promptTokenCount: baseTokens,
                                modelConfiguration: inlineContext.configuration,
                                tokenizer: inlineContext.tokenizer,
                                iterator: iterator,
                                tools: tools,
                                toolCallPolicy: generateParams.toolCallPolicy,
                                reasoningPrimedInside: false
                            )
                            return GenerationTaskHandle(stream: stream, producerTask: producerTask)
                        } else {
                            let iterator = try TokenIterator(
                                input: lmInput,
                                model: inlineContext.model,
                                cache: cache,
                                parameters: generateParams
                            )
                            let (stream, producerTask) = MLXLMCommon.generateTask(
                                promptTokenCount: baseTokens,
                                modelConfiguration: inlineContext.configuration,
                                tokenizer: inlineContext.tokenizer,
                                iterator: iterator,
                                tools: tools,
                                toolCallPolicy: generateParams.toolCallPolicy,
                                reasoningPrimedInside: false
                            )
                            return GenerationTaskHandle(stream: stream, producerTask: producerTask)
                        }
                    }

                    var mtpAcceptanceRate: Double? = nil

                    if !Task.isCancelled, self.generationQueue.isValid(runID) {
                        for await generation in handle.stream {
                            guard !Task.isCancelled, self.generationQueue.isValid(runID) else { break }

                            if case .chunk(let text, tokenId: _) = generation {
                                // Record time-to-first-token on the very first chunk
                                if firstTokenDate == nil {
                                    firstTokenDate = Date()
                                }

                                tokenCount += 1

                                // Update the UI token counter periodically to save CPU
                                if tokenCount % 10 == 0 {
                                    self.activeContextTokens = baseTokens + tokenCount
                                }

                                if structuredHistory {
                                    // Keep the output bounded while allowing MLX's final
                                    // info event to report the actual stop reason.
                                    if tokenCount <= config.maxTokens { emitText(text) }
                                    continue
                                }
                                // HTTP callers requesting termination metadata must let MLX
                                // deliver its final info event. Bound visible chunks while
                                // draining that event; UI callers retain the early exit.
                                if reportFinishReason, tokenCount > config.maxTokens { continue }
                                // Hard-stop constraint for Gemma 2/3 and DeepSeek MoE bounds since MLX fails to parse multi-array JSON eos_token_id manifests.
                                // Hold any ambiguous stop-marker prefix across chunks so split markers never leak,
                                // trim at the earliest marker (dropping trailing text), and never yield empty chunks.
                                let candidate = heldStopTail + text
                                if let stopRange = Self.earliestStopMarkerRange(in: candidate) {
                                    let beforeStop = String(candidate[..<stopRange.lowerBound])
                                    heldStopTail = ""
                                    stoppedByMarker = true
                                    emitText(beforeStop)
                                    break
                                }

                                let holdLen = Self.pendingStopMarkerPrefixLength(candidate)
                                let releasable = String(candidate.dropLast(holdLen))
                                heldStopTail = String(candidate.suffix(holdLen))
                                emitText(releasable)

                                if !reportFinishReason, tokenCount >= config.maxTokens {
                                    if !heldStopTail.isEmpty {
                                        emitText(heldStopTail)
                                        heldStopTail = ""
                                    }
                                    break
                                }
                            } else if case .toolCall(let call) = generation {
                                guard structuredHistory else { continue }
                                let args = call.function.arguments.mapValues { $0.anyValue }
                                guard let data = try? JSONSerialization.data(withJSONObject: args, options: [.sortedKeys]),
                                      let json = String(data: data, encoding: .utf8) else { continue }
                                let wire = BuddyToolCall(
                                    id: (call.id?.isEmpty == false ? call.id : nil) ?? "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))",
                                    function: .init(name: call.function.name, arguments: json))
                                continuation.yield(GenerationToken(text: "", toolCall: wire))
                            } else if case .info(let info) = generation {
                                if (structuredHistory || reportFinishReason), case .length = info.stopReason {
                                    continuation.yield(GenerationToken(text: "", finishReason: .length))
                                }
                                // `proposedDraftTokens`/`acceptedDraftTokens` are `Int?` as of
                                // mlx-swift-lm 348ff97 (nil for non-MTP iterators, renamed from
                                // the previously non-optional `totalDraftTokens`/`acceptedDraftTokens`).
                                if let proposed = info.proposedDraftTokens, proposed > 0,
                                    let accepted = info.acceptedDraftTokens
                                {
                                    mtpAcceptanceRate = Double(accepted) / Double(proposed)
                                }
                            }
                        }
                    }

                    // Ensure the MLX producer task has exited and synchronized its execution
                    // stream before `defer` advances the FIFO queue to the next caller, so
                    // model/cache access never overlaps even immediately after cancellation.
                    handle.producerTask.cancel()
                    await handle.producerTask.value

                    // Drain the global SSD error latch right after the producer exits — even
                    // if this run was cancelled or invalidated — so a stale error cannot leak
                    // into the next queued run.
                    latchedSSDError = SSDStreamingErrorLatch.shared.consume()

                    if !Task.isCancelled, self.generationQueue.isValid(runID), !stoppedByMarker, !heldStopTail.isEmpty {
                        emitText(heldStopTail)
                        heldStopTail = ""
                    }

                    // ── Publish metrics for the completed turn ───────────────
                    if !Task.isCancelled, self.generationQueue.isValid(runID) {
                        let totalElapsed = Date().timeIntervalSince(generationStart)
                        let ttft = firstTokenDate.map { $0.timeIntervalSince(generationStart) } ?? 0
                        // Prefill throughput: prompt tokens / time-to-first-token
                        let prefillTps = (ttft > 0 && baseTokens > 0)
                            ? Double(baseTokens) / ttft
                            : 0
                        // Decode throughput: generated tokens / time spent decoding
                        let decodeElapsed = totalElapsed - ttft
                        let decodeTps = (decodeElapsed > 0 && tokenCount > 1)
                            ? Double(tokenCount - 1) / decodeElapsed
                            : 0
                        self.lastMetrics = InferenceMetrics(
                            ttft: ttft,
                            prefillToksPerSec: prefillTps,
                            decodeToksPerSec: decodeTps,
                            draftAcceptanceRate: mtpAcceptanceRate
                        )
                    }
                } catch is CancellationError {
                    // Cancelled by stopGeneration(), unload(), load(), or consumer termination.
                } catch let ssdError as SSDStreamingError {
                    let msg = "Model weights are corrupted or incomplete. Please re-download the model."
                    if self.generationQueue.isValid(runID) {
                        // Corrupted/truncated safetensors — surface a clear, actionable error
                        print("[InferenceEngine] SSD Streaming Error: \(ssdError.localizedDescription)")
                        continuation.yield(GenerationToken(text: "\n\n[Error: \(msg)]"))
                        self.markModelCorrupted(modelId: runModelId, message: msg)
                    } else if self.generationQueue.isNotInvalidated(runID),
                              self.container != nil,
                              self.currentModelId == runModelId {
                        // Consumer cancel or stopGeneration() coincided with a real SSD corruption
                        // error while the same model is still loaded — still surface recovery and
                        // cancel queued runs so they do not execute on corrupted weights.
                        print("[InferenceEngine] SSD Streaming Error during cancelled run: \(ssdError.localizedDescription)")
                        self.markModelCorrupted(modelId: runModelId, message: msg)
                    }
                } catch {
                    if self.generationQueue.isValid(runID) {
                        // Check if the generic error is also an SSD streaming issue
                        if Self.isModelCorruptionError(error) {
                            let msg = "Model weights are corrupted or incomplete. Please re-download the model."
                            self.markModelCorrupted(modelId: runModelId, message: msg)
                        }
                        continuation.yield(GenerationToken(text: "\n\n[Error: \(error.localizedDescription)]"))
                    } else if Self.isModelCorruptionError(error),
                              self.generationQueue.isNotInvalidated(runID),
                              self.container != nil,
                              self.currentModelId == runModelId {
                        let msg = "Model weights are corrupted or incomplete. Please re-download the model."
                        self.markModelCorrupted(modelId: runModelId, message: msg)
                    }
                }

                let latchedError = latchedSSDError ?? SSDStreamingErrorLatch.shared.consume()
                if let latchedError {
                    // Report genuine SSD corruption when this run was NOT invalidated by
                    // unload()/load() and the same model is still loaded — even if the run was
                    // cancelled by consumer disconnect or stopGeneration(). Invalidated runs
                    // still drain the latch above so a stale error cannot poison a new model.
                    if self.generationQueue.isNotInvalidated(runID),
                       self.container != nil,
                       self.currentModelId == runModelId {
                        let msg = "Model weights are corrupted or incomplete. Please re-download the model."
                        print("[InferenceEngine] Latched SSD error after generation: \(latchedError.localizedDescription)")
                        self.markModelCorrupted(modelId: runModelId, message: msg)
                    }
                }
                // State restoration from `.generating` back to `.ready`/`.idle` happens
                // uniformly in `defer` above once the FIFO queue drains so early returns
                // (prepare-phase cancellation, maxTokens <= 0, thermal pause, or post-
                // promotion cancellation) never leave the engine stuck in `.generating`
                // and back-to-back queued runs never flicker to `.ready`.
            }
            generationQueue.install(task, for: runID)
            continuation.onTermination = { [generationQueue] termination in
                if case .cancelled = termination {
                    generationQueue.cancelTicket(runID)
                }
            }
        }
    }

    public func stopGeneration() {
        let hadActive = generationQueue.cancelAll(invalidateState: false)
        if !hadActive, case .generating = state, let id = currentModelId, container != nil {
            state = .ready(modelId: id)
        }
    }

    /// Delete corrupted model files and start a fresh download.
    /// Called from the UI when the user confirms re-download after corruption is detected.
    public func deleteCorruptedAndRedownload() {
        guard let modelId = corruptedModelId else { return }

        releaseLoadedModelResources()
        state = .downloading(progress: 0.0, speed: "Deleting corrupted files...")

        do {
            try ModelStorage.delete(modelId)
            print("[InferenceEngine] Successfully deleted corrupted cache directory for \(modelId).")
        } catch {
            print("[InferenceEngine] FAILED to delete corrupted cache: \(error.localizedDescription)")
            state = .error("Failed to delete corrupted model: \(error.localizedDescription)")
            return
        }
        downloadManager.refresh()
        corruptedModelId = nil

        print("[InferenceEngine] Deleted corrupted files for \(modelId), starting fresh download")
        Task { @MainActor in
            await downloadThenLoad(modelId: modelId)
        }
    }
}
