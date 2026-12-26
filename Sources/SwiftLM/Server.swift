// SwiftLM — Native Swift OpenAI-compatible HTTP server backed by Apple MLX Swift
//
// Endpoints:
//   GET  /health                    → { "status": "ok", "model": "<id>" }
//   GET  /v1/models                 → OpenAI-style model list
//   POST /v1/chat/completions       → OpenAI Chat Completions (streaming + non-streaming)
//   POST /v1/completions            → OpenAI Text Completions (streaming + non-streaming)
//
// Usage:
//   SwiftLM --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 5413

import ArgumentParser
import CoreImage
import DFlash
import Foundation
import HTTPTypes
import Hummingbird
import Hub
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import MLXInferenceCore
import NIOCore
import Tokenizers

extension LMInput: @retroactive @unchecked Sendable {}
extension MLXLMCommon.LMInput.Text: @retroactive @unchecked Sendable {}
extension MLXLMCommon.LMInput.ProcessedImage: @retroactive @unchecked Sendable {}

// ── Hub/Tokenizer bridges (Downloader + TokenizerLoader conformances) ─────────

private struct HubDownloader: Downloader, Sendable {
    let hub: HubApi
    func download(
        id: String, revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        try await hub.snapshot(from: id, matching: patterns, progressHandler: progressHandler)
    }
}

private struct TransformersTokenizerLoader: TokenizerLoader, Sendable {
    /// Carried purely so template diagnostics can name the offending checkpoint; the
    /// on-disk directory is a snapshot hash and means nothing to the person reading it.
    let modelId: String
    init(modelId: String = "this model") { self.modelId = modelId }

    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let unigramRemapped = Self.remappingUnigramTokenizerClassIfNeeded(in: directory, modelId: modelId)
        let effectiveDirectory = remappingBPECompatibleTokenizerClassIfNeeded(in: unigramRemapped, modelId: modelId)
        let t = try await AutoTokenizer.from(modelFolder: effectiveDirectory)
        return TransformersTokenizerBridge(t, modelId: modelId)
    }

    /// swift-transformers' `TokenizerModel.from(...)` picks a concrete tokenizer
    /// implementation purely from the `tokenizer_class` name string (its
    /// `knownTokenizers` table) — it never inspects `tokenizer.json`'s own
    /// `model.type`. After stripping a `"Fast"` suffix, `"PreTrainedTokenizerFast"`
    /// becomes `"PreTrainedTokenizer"`, which the table maps explicitly to
    /// `BPETokenizer`. When the checkpoint's actual `tokenizer.json` is Unigram
    /// (SentencePiece-style — common for models trained from scratch with a custom
    /// vocab, e.g. several Japanese LLM projects that build their own vocab and
    /// save via `AutoTokenizer`/`PreTrainedTokenizerFast` without a dedicated
    /// subclass), there is no `merges` field and `BPETokenizer` hits a
    /// `fatalError` instead of throwing (SwiftLM#155, reported by @kei-Optim).
    ///
    /// Workaround until the fix lands upstream in `huggingface/swift-transformers`
    /// (`TokenizerModel.from` should consult `tokenizer.json`'s `model.type` when
    /// `tokenizer_class` is generic/unknown): if `tokenizer.json` declares a
    /// Unigram model and `tokenizer_config.json`'s `tokenizer_class` isn't already
    /// one of the table's Unigram-mapped names, build a scratch copy of the
    /// checkpoint directory — original files referenced via symlink, so the HF
    /// cache is untouched — with `tokenizer_config.json`'s `tokenizer_class`
    /// rewritten to `"XLMRobertaTokenizer"`, which resolves to `UnigramTokenizer`.
    /// Its `init(tokenizerConfig:tokenizerData:addedTokens:)` doesn't depend on the
    /// class name itself, so the rewrite is otherwise inert.
    private static func remappingUnigramTokenizerClassIfNeeded(
        in directory: URL, modelId: String
    ) -> URL {
        let tokenizerDataURL = directory.appendingPathComponent("tokenizer.json")
        let tokenizerConfigURL = directory.appendingPathComponent("tokenizer_config.json")
        guard
            let tokenizerData = try? Data(contentsOf: tokenizerDataURL),
            let tokenizerJSON = try? JSONSerialization.jsonObject(with: tokenizerData) as? [String: Any],
            (tokenizerJSON["model"] as? [String: Any])?["type"] as? String == "Unigram",
            let configData = try? Data(contentsOf: tokenizerConfigURL),
            var configJSON = try? JSONSerialization.jsonObject(with: configData) as? [String: Any]
        else {
            return directory
        }

        let unigramMappedClasses: Set<String> = [
            "XLMRobertaTokenizer", "Xlm-RobertaTokenizer", "T5Tokenizer",
        ]
        let currentClass = (configJSON["tokenizer_class"] as? String)?
            .replacingOccurrences(of: "Fast", with: "")
        if let currentClass, unigramMappedClasses.contains(currentClass) {
            return directory
        }

        let originalClassDescription = (configJSON["tokenizer_class"] as? String) ?? "unset"
        let scratchDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlm-unigram-tokenizer-\(UUID().uuidString)", isDirectory: true)
        do {
            try FileManager.default.createDirectory(
                at: scratchDirectory, withIntermediateDirectories: true)
            let contents = try FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)
            for fileURL in contents where fileURL.lastPathComponent != "tokenizer_config.json" {
                try FileManager.default.createSymbolicLink(
                    at: scratchDirectory.appendingPathComponent(fileURL.lastPathComponent),
                    withDestinationURL: fileURL)
            }
            configJSON["tokenizer_class"] = "XLMRobertaTokenizer"
            let rewritten = try JSONSerialization.data(
                withJSONObject: configJSON, options: [.prettyPrinted])
            try rewritten.write(to: scratchDirectory.appendingPathComponent("tokenizer_config.json"))
        } catch {
            // Scratch-directory setup is best-effort — fall through to the original
            // directory rather than fail the whole load over a workaround failing.
            return directory
        }

        print(
            "[SwiftLM] \(modelId): tokenizer.json is Unigram but tokenizer_class is generic "
                + "(\"\(originalClassDescription)\"); loading via a remapped tokenizer_class "
                + "so it resolves to UnigramTokenizer instead of crashing in BPETokenizer.")
        return scratchDirectory
    }
}

/// `tokenizer_class` values that swift-transformers does not list in its `knownTokenizers`
/// table but whose `tokenizer.json` is the same byte-level BPE as GPT-2, so `BPETokenizer`
/// loads them correctly. Loading such a checkpoint otherwise fails with
/// `unsupportedTokenizer("GPTNeoXTokenizer")` before the server starts (OLMoE, GPT-NeoX
/// and Pythia derivatives).
let bpeCompatibleTokenizerClasses: Set<String> = ["GPTNeoXTokenizer"]

/// Returns `directory` unchanged unless its `tokenizer_class` is one of
/// `bpeCompatibleTokenizerClasses` *and* `tokenizer.json` declares a BPE model. In that
/// case it returns a scratch copy, original files symlinked so the HF cache is untouched,
/// whose `tokenizer_config.json` says `GPT2Tokenizer`, which swift-transformers maps to
/// `BPETokenizer`. Checking `model.type` keeps a mislabelled Unigram or WordPiece
/// checkpoint from being forced into the BPE implementation.
///
/// Same mechanism as `TransformersTokenizerLoader.remappingUnigramTokenizerClassIfNeeded`;
/// delete both once swift-transformers selects the implementation from `model.type`.
func remappingBPECompatibleTokenizerClassIfNeeded(in directory: URL, modelId: String) -> URL {
    let tokenizerDataURL = directory.appendingPathComponent("tokenizer.json")
    let tokenizerConfigURL = directory.appendingPathComponent("tokenizer_config.json")
    guard
        let tokenizerData = try? Data(contentsOf: tokenizerDataURL),
        let tokenizerJSON = try? JSONSerialization.jsonObject(with: tokenizerData) as? [String: Any],
        (tokenizerJSON["model"] as? [String: Any])?["type"] as? String == "BPE",
        let configData = try? Data(contentsOf: tokenizerConfigURL),
        var configJSON = try? JSONSerialization.jsonObject(with: configData) as? [String: Any],
        let declared = configJSON["tokenizer_class"] as? String,
        bpeCompatibleTokenizerClasses.contains(declared.replacingOccurrences(of: "Fast", with: ""))
    else {
        return directory
    }

    let scratchDirectory = FileManager.default.temporaryDirectory
        .appendingPathComponent("swiftlm-bpe-tokenizer-\(UUID().uuidString)", isDirectory: true)
    do {
        try FileManager.default.createDirectory(at: scratchDirectory, withIntermediateDirectories: true)
        let contents = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        for fileURL in contents where fileURL.lastPathComponent != "tokenizer_config.json" {
            try FileManager.default.createSymbolicLink(
                at: scratchDirectory.appendingPathComponent(fileURL.lastPathComponent),
                withDestinationURL: fileURL)
        }
        configJSON["tokenizer_class"] = "GPT2Tokenizer"
        let rewritten = try JSONSerialization.data(withJSONObject: configJSON, options: [.prettyPrinted])
        try rewritten.write(to: scratchDirectory.appendingPathComponent("tokenizer_config.json"))
    } catch {
        // Best-effort, as for the Unigram remap: fall back to the original directory and
        // let the loader report its own error.
        return directory
    }

    print("[SwiftLM] \(modelId): tokenizer_class \"\(declared)\" is not in swift-transformers' table; "
        + "tokenizer.json is byte-level BPE, so loading it as GPT2Tokenizer.")
    return scratchDirectory
}

/// A chat template that the Jinja parser rejected.
///
/// Worth its own type because the underlying error says only what the parser choked on
/// — `parser('Unexpected token type: closeExpression')` — with no hint that the subject
/// is a file shipped inside someone else's checkpoint. A model published with a
/// malformed template loads fine, starts fine, and then fails every request, which
/// reads as "the server is broken" rather than "this checkpoint is broken". That
/// happened for real: LiquidAI republished LFM2.5-VL-450M-MLX-4bit with
/// `{- bos_token -}}` (one brace short) and identifying it took a bisect across two
/// model revisions.
struct MalformedChatTemplate: Error, CustomStringConvertible {
    let modelId: String
    let underlying: String

    var description: String {
        """
        The chat template shipped with \(modelId) is not valid Jinja and could not be \
        parsed: \(underlying). This is a defect in the model's chat_template.jinja (or \
        the chat_template field of its tokenizer_config.json), not in the request — \
        report it to whoever publishes the checkpoint. Pinning to an earlier revision \
        of the model is the usual workaround.
        """
    }
}

private struct TransformersTokenizerBridge: MLXLMCommon.Tokenizer, Sendable {
    let upstream: any Tokenizers.Tokenizer
    /// Only used to name the model in template diagnostics.
    let modelId: String
    init(_ upstream: any Tokenizers.Tokenizer, modelId: String = "this model") {
        self.upstream = upstream
        self.modelId = modelId
    }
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
            // Issue #168: JSON `null` in tool schemas decodes to NSNull via AnyCodable.
            // swift-jinja's Value.init(any:) has no NSNull case, so a single null anywhere
            // in a tool spec aborted the whole render with a misleading "Optional<Any>"
            // conversion error that was then mislabeled as a broken template. Take the
            // NSNulls out (and unwrap nested optionals) before handing anything to the
            // template engine; `sanitizeForJinja` says what happens to each kind of null.
            return try upstream.applyChatTemplate(
                messages: messages.map { $0.mapValuesDeep(sanitizeForJinja) },
                tools: tools?.map { $0.mapValuesDeep(sanitizeForJinja) },
                additionalContext: additionalContext.map { $0.mapValuesDeep(sanitizeForJinja) })
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        } catch {
            // A missing template is a legitimate state (base models have none) and keeps
            // its own error above. Anything else here means the template exists but the
            // parser would not take it, which is worth naming precisely.
            throw MalformedChatTemplate(
                modelId: modelId, underlying: String(describing: error))
        }
    }
}

/// True when a VLM load failed because the checkpoint doesn't match the VLM code:
/// its config doesn't decode, its weights don't line up with the module tree, or the
/// factory doesn't know the model/processor type. Only these justify retrying an
/// auto-detected VLM as a text-only LLM. Anything else (cancellation, download, I/O)
/// would fail the same way again and just hide the real error.
func isVLMCheckpointMismatch(_ error: any Error) -> Bool {
    switch error {
    case is DecodingError, is UpdateError:
        return true
    case let factoryError as ModelFactoryError:
        switch factoryError {
        case .unsupportedModelType, .unsupportedProcessorType, .configurationDecodingError,
            .invalidConfiguration:
            return true
        default:
            return false
        }
    default:
        return false
    }
}

/// One-shot flags for TurboKV configuration notices.
enum TurboKVNotice {
    nonisolated(unsafe) static var warnedNoLayers = false
}

/// What a JSON `null` inside an array is handed to the template as: a real `nil`, which
/// swift-jinja reads as `none`. `NSNull` itself is a type it cannot convert.
let jinjaNone: any Sendable = Optional<Bool>.none as any Sendable

/// Makes a decoded JSON value safe for the chat template engine. A JSON `null` decodes to
/// `NSNull`, which swift-jinja cannot convert (#168), so nulls are dealt with here:
/// - a dictionary entry whose value is null is dropped, the template sees a missing key;
/// - an array element that is null stays where it is and reaches the template as `none`.
///   Dropping it would move every later element up by one (#264).
/// Returns `nil` only when the value itself is null. See
/// `TransformersTokenizerBridge.applyChatTemplate`.
func sanitizeForJinja(_ value: any Sendable) -> (any Sendable)? {
    if value is NSNull { return nil }
    let mirror = Mirror(reflecting: value)
    if mirror.displayStyle == .optional {
        guard let child = mirror.children.first else { return nil }
        return sanitizeForJinja(child.value as any Sendable)
    }
    if let dict = value as? [String: Any] {
        var out: [String: any Sendable] = [:]
        for (key, val) in dict {
            if let cleaned = sanitizeForJinja(val as any Sendable) {
                out[key] = cleaned
            }
        }
        return out
    }
    if let arr = value as? [Any] {
        return arr.map { sanitizeForJinja($0 as any Sendable) ?? jinjaNone }
    }
    return value
}

extension Dictionary where Key == String, Value == any Sendable {
    func mapValuesDeep(_ transform: (any Sendable) -> (any Sendable)?) -> [String: any Sendable] {
        var out: [String: any Sendable] = [:]
        for (key, val) in self {
            if let cleaned = transform(val) {
                out[key] = cleaned
            }
        }
        return out
    }
}

// ── CLI ──────────────────────────────────────────────────────────────────────

final class ProgressTracker {
    var isDone = false
    var spinnerFrames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    var frameIndex = 0
    let modelId: String
    private var trackingTask: Task<Void, Never>?
    private var lastUpdate: TimeInterval = 0
    private var lastBytes: Int64 = 0
    private var speedStr = "0.0 MB/s"
    private var progress: Progress?
    
    init(modelId: String) {
        self.modelId = modelId
    }

    /// True while a `\r` progress bar is on screen without its closing newline.
    nonisolated(unsafe) static var barOpen = false

    /// Stops redrawing and ends the bar's line, so later output (and the `exiting`
    /// event, which the daemon parses per line) starts on a fresh line.
    func finish() {
        isDone = true
        trackingTask?.cancel()
        if Self.barOpen {
            // The Task may be cancelled before its last frame; show where it ended.
            if let progress {
                print(frame(fraction: progress.fractionCompleted).padding(
                    toLength: 100, withPad: " ", startingAt: 0), terminator: "")
            }
            print("")
            fflush(stdout)
            Self.barOpen = false
        }
    }
    
    func getDownloadedBytes() -> Int64 {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let folderName = "models--" + modelId.replacingOccurrences(of: "/", with: "--")
        let modelHubDir = home.appendingPathComponent(".cache/huggingface/hub/\(folderName)")
        let downloadDir = home.appendingPathComponent(".cache/huggingface/download")
        
        func sumDir(_ dir: URL) -> Int64 {
            var total: Int64 = 0
            if let enumerator = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey]) {
                for case let file as URL in enumerator {
                    if let attr = try? file.resourceValues(forKeys: [.fileSizeKey, .isSymbolicLinkKey]),
                       let size = attr.fileSize,
                       attr.isSymbolicLink != true {
                        total += Int64(size)
                    }
                }
            }
            return total
        }
        
        return sumDir(modelHubDir) + sumDir(downloadDir)
    }
    
    /// One `\r` frame of the download bar at `fraction`.
    private func frame(fraction: Double) -> String {
        let pct = Int(fraction * 100)
        var completedMB = String(format: "%.1f", Double(self.lastBytes) / 1_048_576)
        var totalMB = "???"
        if fraction > 0.001 {
            let extrapolated = (Double(self.lastBytes) / fraction) / 1_048_576.0
            totalMB = String(format: "%.1f", extrapolated)
        } else if fraction == 0.0 {
             completedMB = "0.0"
        }
        
        let barLength = 20
        let completedBars = min(barLength, Int(fraction * Double(barLength)))
        let emptyBars = max(0, barLength - completedBars)
        
        var bars = ""
        if completedBars > 0 {
            bars += String(repeating: "=", count: completedBars - 1) + ">"
        }
        bars += String(repeating: " ", count: emptyBars)
        
        let pctStr = String(format: "%3d%%", pct)
        let spinner = self.spinnerFrames[self.frameIndex]
        let speedText = "| Speed: \(self.speedStr)"
        
        return String(format: "\r[SwiftLM] Download: [%@] %@ %@ (%@ MB / %@ MB) %@", bars, pctStr, spinner, completedMB, totalMB, speedText)
    }

    func printProgress(_ progress: Progress) {
        self.progress = progress
        if trackingTask == nil {
            lastUpdate = Date().timeIntervalSince1970
            lastBytes = getDownloadedBytes()
            
            trackingTask = Task {
                while !self.isDone && !Task.isCancelled {
                    let now = Date().timeIntervalSince1970
                    let fraction = progress.fractionCompleted
                    
                    let interval = now - self.lastUpdate
                    if interval >= 0.25 {
                        self.frameIndex = (self.frameIndex + 1) % self.spinnerFrames.count
                        
                        let currentBytes = self.getDownloadedBytes()
                        let diff = Double(currentBytes - self.lastBytes)
                        if diff >= 0 {
                            let speedMBps = (diff / interval) / 1_048_576.0
                            self.speedStr = String(format: "%.1f MB/s", speedMBps)
                        } else {
                            // File moved/cleaned up cache, omit negative speed
                        }
                        
                        self.lastBytes = currentBytes
                        self.lastUpdate = now
                    }
                    
                    let msg = self.frame(fraction: fraction)
                    
                    if self.isDone { break }
                    print(msg.padding(toLength: 100, withPad: " ", startingAt: 0), terminator: "")
                    fflush(stdout)
                    Self.barOpen = true

                    if fraction >= 1.0 {
                        print("")
                        Self.barOpen = false
                        self.isDone = true
                        break
                    }
                    
                    do {
                        try await Task.sleep(nanoseconds: 100_000_000) // 100ms
                    } catch {
                        break
                    }
                }
            }
        }
    }
}

/// Emit one machine-readable JSON-lines event on stdout for the Aegis-AI
/// daemon to consume (`docs/AEGIS_INTEGRATION.md`, and the daemon's own
/// `daemon/spec/engine-protocol.md`). Shared by the `ready` event and the
/// `exiting` event so the JSON-encode-and-flush boilerplate isn't
/// duplicated at each call site — this is deliberately the SAME manual
/// `JSONSerialization` shape the pre-existing `ready` event already used,
/// not a new encoding convention.
///
/// Code-review finding: encoding failure used to be silently swallowed —
/// for a protocol-critical signal the daemon is meant to positively rely
/// on (not just infer), a dropped emit with zero diagnostic trail would be
/// hard to ever notice. Logs to stderr on failure instead.
/// `preface` lines are written in the same `print` as the JSON, so no generation
/// token can land between them and push the JSON off the start of its line.
func emitEvent(_ payload: [String: Any], preface: String? = nil) {
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
          let json = String(data: data, encoding: .utf8)
    else {
        FileHandle.standardError.write(
            Data("[SwiftLM] failed to encode event for stdout: \(payload)\n".utf8))
        return
    }
    var out = ""
    if ProgressTracker.barOpen {
        out += "\n"
        ProgressTracker.barOpen = false
    }
    if let preface { out += preface + "\n" }
    print(out + json)
    fflush(stdout)
}

/// Ends the process after a requested shutdown (SIGTERM/SIGINT) without running
/// C++ static destructors or `atexit` handlers.
///
/// `exit()` tears those down while an inference thread may still be inside an MLX
/// GPU eval, so a shutdown during generation crashed (SIGSEGV in
/// `CustomKernel::eval_gpu`'s kernel map, or SIGABRT) right after the
/// `exiting{reason:"requested"}` event: the daemon saw a crash report and a
/// non-zero status for a clean stop. Nothing needs those destructors at this
/// point; stdout/stderr are flushed so the exiting event and logs are not lost.
func exitAfterShutdownRequest() -> Never {
    fflush(stdout)
    fflush(stderr)
    Darwin._exit(0)
}

/// Where `run()` is when it throws, so `classifyExitReason` can produce a more
/// precise `reason` than "something failed" and `detail` can name which load
/// stalled. Set immediately before each fallible stage begins; read only if
/// that stage (or something after it and before the next `phase =` update)
/// throws.
enum LoadPhase: String {
    case startup
    case architectureProbe
    case mainModelLoad
    case draftModelLoad
    case mtpAssistantLoad
    case chatTemplateProbe
    case portBind
}

/// Maps a thrown error (plus the `LoadPhase` it happened in) to one of the
/// daemon's closed snake_case `reason` values (`daemon/spec/engine-protocol.md`
/// in the Aegis-AI repo). Unrecognized/unclassifiable failures fall back to
/// `binary_error` rather than inventing a new reason string, since the daemon
/// treats the set as closed and ignores values it doesn't recognize.
func classifyExitReason(_ error: Error, phase: LoadPhase) -> String {
    // Port bind failures surface as NIOCore.IOError wrapping the bind() errno.
    // EADDRINUSE is the case Aegis-AI's daemon cares about distinguishing (it
    // means "something else already owns this port", not a SwiftLM defect).
    if phase == .portBind {
        if let ioError = error as? IOError, ioError.errnoCode == EADDRINUSE {
            return "port_conflict"
        }
        // Any other error thrown while binding is still a bind-phase failure,
        // not a model-load one — fall through to the generic classification
        // below rather than mislabeling it model_load_failed.
    }

    // A malformed chat_template.jinja is a model artifact defect, not a binary
    // defect — bucket it (and every other failure raised while a model/probe
    // was loading) under model_load_failed.
    if error is MalformedChatTemplate {
        return "model_load_failed"
    }
    switch phase {
    case .architectureProbe, .mainModelLoad, .draftModelLoad, .mtpAssistantLoad,
        .chatTemplateProbe:
        return "model_load_failed"
    default:
        break
    }

    // MLX/Metal allocation failures don't have a dedicated Swift error type in
    // mlx-swift (uncaught MLX errors call fatalError directly, which is out of
    // scope here — see AEGIS_INTEGRATION.md). When one does reach us as a
    // thrown Swift error, it's identifiable only by message text.
    let message = String(describing: error).lowercased()
    if message.contains("out of memory") || message.contains("cannot allocate")
        || message.contains("enomem") || message.contains("bad_alloc") {
        return "out_of_memory"
    }

    return "binary_error"
}

@main
struct MLXServer: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "SwiftLM",
        abstract: "OpenAI-compatible LLM server powered by Apple MLX"
    )

    @Option(name: .long, help: "HuggingFace model ID or local path")
    var model: String

    @Option(name: .long, help: "Port to listen on")
    var port: Int = 5413

    @Option(name: .long, help: "Host to bind")
    var host: String = "127.0.0.1"

    @Option(name: .long, help: "Max tokens to generate per request (default)")
    var maxTokens: Int = 2048

    @Option(name: .long, help: "Context window size (KV cache). When set, uses sliding window cache")
    var ctxSize: Int?

    @Option(name: .long, help: "Default sampling temperature (0 = greedy, overridable per-request)")
    var temp: Float = 0.6

    @Option(name: .long, help: "Default top-p nucleus sampling (overridable per-request)")
    var topP: Float = 1.0

    @Option(name: .long, help: "Default top-k sampling (overridable per-request)")
    var topK: Int?

    @Option(name: .long, help: "Default min-p sampling (overridable per-request)")
    var minP: Float?

    @Option(name: .long, help: "Repetition penalty factor (overridable per-request)")
    var repeatPenalty: Float?

    @Option(name: .long, help: "Number of parallel request slots (minimum 1)")
    var parallel: Int = 1

    @Option(name: .long, help: "Reject prompts longer than this many tokens with an OpenAI-style 400 (context_length_exceeded) before prefill. Default: no limit")
    var maxPromptTokens: Int?

    @Option(name: .long, help: "Prompt cache entries kept in memory (LRU; values below 1 are raised to 1). More entries let interleaved sessions each keep their prefix, at the cost of one KV copy per entry. Under memory pressure the cache keeps only its most recent entry (warning) or is emptied (critical)")
    var promptCacheEntries: Int = 1

    @Flag(name: .long, help: "Enable thinking/reasoning mode (Qwen3.5 etc). Default: disabled")
    var thinking: Bool = false

    @Option(name: .long, help: "Hard cap on reasoning tokens per request (overridable per request with thinking_budget). After N thinking tokens the server closes the thinking block and the model answers. 0 closes it immediately. Needs thinking enabled and --max-tokens (or the request's max_tokens) large enough to hold the budget plus the answer. Default: no cap")
    var thinkingBudget: Int?

    @Flag(name: .long, help: "Do not echo generated tokens to stdout as they stream. Request log lines are unaffected.")
    var noTokenEcho: Bool = false

    @Flag(name: .long, help: "Enable VLM (vision-language model) mode for image inputs")
    var vision: Bool = false

    @Flag(name: .long, help: "Load a vision-capable checkpoint as a text-only LLM, skipping VLM auto-detection. Text-only workloads then get the prompt cache, which is still skipped for many VLM-loaded models (text-only requests on Gemma 4 and Qwen3.5/3.6 are cached)")
    var noVision: Bool = false

    @Flag(name: .long, help: "Enable ALM (audio-language model) mode for audio inputs")
    var audio: Bool = false

    @Option(name: .long, help: "GPU memory limit in MB (default: system limit)")
    var memLimit: Int?

    @Option(name: .long, help: "API key for bearer token authentication")
    var apiKey: String?

    @Flag(name: .long, help: "Profile model memory requirements and exit (dry-run)")
    var info: Bool = false

    @Option(name: .long, help: "Number of layers to run on GPU (\"auto\" or integer, default: auto)")
    var gpuLayers: String?

    @Option(name: .long, help: "Allowed CORS origin (* for all, or a specific origin URL)")
    var cors: String?

    @Flag(name: .long, help: "Force re-calibration of optimal memory settings (normally auto-cached)")
    var calibrate: Bool = false

    @Flag(name: .long, help: "Enable SSD expert streaming for MoE models (Flash-MoE style memory-mapping)")
    var streamExperts: Bool = false

    @Flag(name: .long, help: "Enable 16-worker background SSD thread pool queue (PAPPS). Requires --stream-experts.")
    var ssdPrefetch: Bool = false

    @Flag(name: .long, help: "Enable TurboQuant KV-cache compression (3-bit PolarQuant+QJL). Compresses KV history > 8192 tokens to ~3.5 bits/token — recommended for 100k+ context. Default: disabled")
    var turboKV: Bool = false

    @Option(name: .long, help: "Chunk size for prefill evaluation (default: 512, lower to prevent GPU timeout on large models)")
    var prefillSize: Int = 512

    @Option(name: .long, help: "Draft model for speculative decoding (local path or HuggingFace ID). Must share tokenizer with main model.")
    var draftModel: String?

    @Option(name: .long, help: "Number of draft tokens per speculation round (default: 4)")
    var numDraftTokens: Int = 4

    @Flag(name: .long, help: "Enable DFlash block-diffusion speculative decoding. Requires a DFlash draft model (auto-resolved or specified via --draft-model).")
    var dflash: Bool = false

    @Option(name: .long, help: "DFlash block size (number of tokens per draft block). Default: use draft model's configured block_size.")
    var dflashBlockSize: Int?

    @Flag(name: .long, help: "Enable Multi-Token Prediction (MTP) Speculative Decoding.")
    var mtp: Bool = false

    @Option(name: .long, help: "Number of MTP tokens to generate per speculation round (default: 3)")
    var numMtpTokens: Int = 3

    @Option(name: .long, help: "Assistant checkpoint providing MTP heads, for model families that ship them separately instead of in the main checkpoint (Gemma 4). Ignored when the main model carries its own MTP heads (Qwen3.5, DeepSeek V4).")
    var mtpAssistantModel: String?

    func validate() throws {
        if parallel < 1 {
            throw ValidationError("--parallel must be at least 1.")
        }
        if let thinkingBudget, thinkingBudget < 0 {
            throw ValidationError("--thinking-budget must be 0 or more.")
        }
        if vision && noVision {
            throw ValidationError("--vision and --no-vision are mutually exclusive.")
        }
    }

    /// Entry point. Delegates to `runInner`, then — on any thrown error, at any
    /// stage — self-reports it as an `exiting` event before rethrowing, so
    /// process exit status is unchanged but the daemon gets a positive signal
    /// instead of having to infer failure cause from an empty pipe.
    /// `reason: "requested"` (the SIGTERM/SIGINT path, below in `runInner`)
    /// already had its own emit before this task; this handles every other
    /// exit path — see `docs/AEGIS_INTEGRATION.md` for the full reason list.
    mutating func run() async throws {
        var phase = LoadPhase.startup
        do {
            try await runInner(phase: &phase)
        } catch {
            let reason = classifyExitReason(error, phase: phase)
            emitEvent([
                "event": "exiting",
                "reason": reason,
                "detail": String(describing: error),
            ])
            throw error
        }
    }

    private mutating func runInner(phase: inout LoadPhase) async throws {
        // Raise the open-file limit: large sharded models (e.g. Kimi K2.5, 182 safetensor
        // shards) + draft model + metallib + dylibs can exhaust the default macOS FD limit of 256.
        var rl = rlimit()
        getrlimit(RLIMIT_NOFILE, &rl)
        if rl.rlim_cur < 4096 {
            rl.rlim_cur = min(4096, rl.rlim_max)
            setrlimit(RLIMIT_NOFILE, &rl)
        }

        // Cap Metal command buffer size BEFORE any MLX operation to prevent the
        // 5-second Apple GPU Watchdog from killing processes under swap pressure.
        // This env var must be set before MLX's Metal backend initializes.
        // Value 50 splits large computation graphs into ~1-layer chunks so macOS
        // can page in weights incrementally without exceeding the watchdog timeout.
        if self.draftModel != nil || self.streamExperts || self.mtp {
            setenv("MLX_MAX_OPS_PER_BUFFER", "50", 1)
        }

        if self.mtp {
            setenv("SWIFTLM_MTP_ENABLE", "1", 1)
        }

        // SSD expert streaming keeps one persistent pread buffer set per layer, so
        // concurrent requests overwrite each other's experts and corrupt the heap.
        if self.streamExperts && self.parallel > 1 {
            print("[SwiftLM] Warning: --stream-experts supports one request at a time; ignoring --parallel \(self.parallel) and using 1.")
            self.parallel = 1
        }

        if self.promptCacheEntries < 1 {
            print("[SwiftLM] Warning: --prompt-cache-entries must be at least 1, got \(self.promptCacheEntries). Using 1.")
            self.promptCacheEntries = 1
        }

        // Register SwiftLM-owned DFlash model types before any model loading.
        await registerDFlashModelTypes()

        print("[SwiftLM] Loading model: \(model)")
        let modelId = model

        // ── Load model ──
        // Same root the loader's HubApi uses further down.
        let cliHub = HubApi(
            downloadBase: URL.applicationSupportDirectory
                .appendingPathComponent("MLX", isDirectory: true)
                .appendingPathComponent("HuggingFace", isDirectory: true))
        let isHubId = !ModelStorage.isLocalDirectoryPath(modelId)
            && !FileManager.default.fileExists(atPath: modelId)

        var modelConfig = resolveModelConfiguration(for: modelId)
        if case .directory(let localDirectory) = modelConfig.id {
            if ModelStorage.isLocalDirectoryPath(modelId) {
                print("[SwiftLM] Loading from local directory: \(modelId)")
            } else {
                // Any validated copy in the shared HF cache, in any supported layout. Note
                // this deliberately does NOT use localLoadDirectory: that skips the
                // materialized `models/<org>/<name>` layout on the grounds that HubApi
                // resolves it, which is true for the app but not here — the CLI's HubApi
                // below is rooted at Application Support, so a model the app downloaded is
                // invisible to it and would be fetched again (#110).
                print("[SwiftLM] Loading from local cache: \(localDirectory.path)")
            }
        }
        
        // ── Pre-load profiling (only when needed) ──
        // modelDirectory is used for SSD streaming setup (line ~402) and partition
        // planning (line ~474), so it must be declared at this scope.
        // ModelProfiler.profile() does a filesystem walk; only run it when
        // --stream-experts is active to avoid startup overhead on normal launches.
        // resolveModelDirectory checks ModelStorage.validatedContentDirectory first, then
        // ModelStorage.cacheRoot (HF_HUB_CACHE / HF_HOME / ~/.cache), the CLI Hub cache
        // under Application Support, and legacy cache roots across all supported layouts.
        var modelDirectory = resolveModelDirectory(modelId: modelId)
        var modelDirectoryComplete = false
        // --info doesn't download; don't profile a copy that is clearly partial.
        if self.streamExperts, self.info, isHubId, let dir = modelDirectory,
            localWeightState(in: dir) == .incomplete
        {
            modelDirectory = nil
        }
        if self.streamExperts, !self.info, isHubId {
            // A Hub or download failure here is a model problem, not a binary one.
            phase = .architectureProbe
            let resolved = try await resolveStreamingDirectory(
                modelId: modelId, candidate: modelDirectory, hub: cliHub)
            modelDirectory = resolved.directory
            modelDirectoryComplete = resolved.complete
        }
        var mainModelProfile: ModelProfile? = nil
        if self.streamExperts, let dir = modelDirectory {
            mainModelProfile = ModelProfiler.profile(modelDirectory: dir, modelId: modelId)

            // Fix #72 follow-up: If the user passed --stream-experts but the model
            // is not an MoE, disable the flag early to prevent incorrect memory limits
            // and erroneous auto-capping of draft tokens.
            if let profile = mainModelProfile, !profile.isMoE {
                print("[SwiftLM] ⚠️  Model does not support SSD expert streaming (\(profile.modelType) is not MoE). Ignoring --stream-experts flag.")
                let countDescription = profile.numExperts.map { "routed-expert count is \($0)" }
                    ?? "no routed-expert count found in config.json (num_local_experts / num_experts / n_routed_experts)"
                print("[SwiftLM]    \(countDescription).")
                print("[SwiftLM]    If this model *is* MoE, please report it — see issue #112.")
                self.streamExperts = false
            }
        }

        // Streaming is activated for `modelDirectory`, and only a load of that exact
        // directory streams. Load from it, or a different lookup could pick another copy.
        // A complete copy also loads from here after the MoE check turns streaming off.
        if let dir = modelDirectory, self.streamExperts || modelDirectoryComplete {
            modelConfig = ModelConfiguration(directory: dir)
        }

        // Inject streaming flag into config to bypass eval(model) if requested
        if self.streamExperts {
            modelConfig.lazyLoad = true
        }

        // ── Strategy: --stream-experts + --draft-model ───────────────────────────
        // README.md notes speculative decoding is "counterproductive" for SSD-streaming
        // MoE at the default 4 draft tokens: the verify pass sends N+1 positions each
        // routing to *different* experts, scaling SSD I/O by the union of all expert
        // selections across every position simultaneously.
        //
        // However, with numDraftTokens = 1, the verify pass sends only 2 positions —
        // minimal fan-out. If the draft acceptance rate is ≥ 50%, the draft model's
        // speed advantage (~73 tok/s) still yields net positive throughput despite the
        // 2× SSD I/O overhead, especially on models where the draft hit rate is high.
        //
        // Strategy: auto-cap numDraftTokens to 1 and print a performance advisory.
        // This keeps the combination functional while minimising the fan-out penalty.
        // Users who understand the tradeoff can still benefit from the draft model.
        if self.streamExperts, self.draftModel != nil {
            if self.numDraftTokens > 1 {
                print("[SwiftLM] ⚠️  SSD streaming + draft model: auto-capping --num-draft-tokens to 1")
                print("[SwiftLM]    With N>1 draft tokens the verify pass fans expert I/O across N+1 SSD")
                print("[SwiftLM]    positions simultaneously, which regresses throughput vs no draft model.")
                print("[SwiftLM]    At 1 draft token (2 positions) the fan-out is minimal and net positive")
                print("[SwiftLM]    if draft acceptance rate ≥ 50%.")
                print("[SwiftLM]    ℹ️  For best throughput: use --stream-experts alone (no draft model).")
                self.numDraftTokens = 1
            } else {
                print("[SwiftLM] ℹ️  SSD streaming + draft model (1 token/round): minimal fan-out mode active.")
            }
        }

        // ── Fix #72: Compute draft model footprint ONCE (Copilot review) ──────
        // Resolved before the streamExperts block so the exact byte count can be
        // reused for the early cap, both strategy branches, and logging without
        // repeating the filesystem walk.  Use weightFileSizeBytes (exact bytes)
        // instead of weightMemoryGB * 1_073_741_824 to avoid the ~7% GiB/GB
        // mismatch flagged in Copilot review (weightMemoryGB = bytes / 1e9, not /2^30).
        let draftFootprintBytes = resolveDraftFootprintBytes(draftModel: self.draftModel)

        if self.streamExperts, let modelDir = modelDirectory {
            setenv("EXPERIMENTAL_SSD_STREAM", modelDir.path, 1)
            // Activate the modern Swift ExpertStreamingConfig so Load.swift can:
            //  1. Initialize ExpertStreamerManager (shard index for getFile())
            //  2. Assign tensorName on every QuantizedSwitchLinear after quantize()
            // Without this, the streamedGatherMM direct-NVMe path never fires.
            ExpertStreamingConfig.shared.activate(
                modelDirectory: modelDir,
                useDirectIO: true  // macOS: 5 GB/s pread() via moe_stream_op.cpp
            )
            // Cap Metal command buffer size to avoid the 5s Apple GPU Watchdog.
            setenv("MLX_MAX_OPS_PER_BUFFER", "50", 1)
            print("[SwiftLM] Enabled Async SSD Streaming on directory: \(modelDir.lastPathComponent)")

            // ── Fix #72 (inference-time): Context-aware memoryLimit ────────────
            // The 200 GB sentinel bypasses MLX eval_impl's spin-wait loop and is
            // safe for SSD streaming alone, because only one model's expert pages
            // are demanded at a time.
            //
            // With --draft-model, speculative decoding alternates between the draft
            // model and the main model in tight succession.  If combined weights
            // exceed physical RAM, both models' pages thrash the SSD page cache
            // simultaneously, and the 200 GB sentinel lets MLX demand 40+ GB
            // without any back-pressure — swapping out to disk aggressively.
            //
            // Fix: when the combined footprint exceeds 70% of physical RAM, lower
            // memoryLimit to physicalRAM × 1.1.  MLX will then hit its hard limit
            // sooner and begin evicting old expert pages more aggressively instead
            // of extending into swap.
            let system = ModelProfiler.systemProfile()
            if draftFootprintBytes > 0 {
                print("[SwiftLM] 📦 Draft model footprint: \(String(format: "%.2f", Double(draftFootprintBytes) / 1e9))GB reserved from SSD budget")
            }
            Memory.cacheLimit = computeSSDMemoryBudget(totalRAMBytes: system.totalRAMBytes, draftWeightBytes: draftFootprintBytes)

            // Determine safe memoryLimit sentinel
            let mainFootprintBytes = mainModelProfile?.weightFileSizeBytes ?? 0
            let combinedFootprint = mainFootprintBytes + draftFootprintBytes
            let physicalRAM = Int(system.totalRAMBytes)
            let combinedExceedsRAM = combinedFootprint > Int(Double(physicalRAM) * 0.70)

            if combinedExceedsRAM && draftFootprintBytes > 0 {
                // Combined model weights exceed 70% of physical RAM.
                // Speculative decoding causes both models' pages to be demanded
                // simultaneously during draft+verify cycles, which will thrash
                // the SSD page cache and trigger heavy swap.
                // Use a tight memoryLimit so MLX evicts pages rather than swapping.
                let tightLimit = Int(Double(physicalRAM) * 1.1)
                Memory.memoryLimit = tightLimit
                print("[SwiftLM] ⚠️  SSD + draft-model RAM pressure warning:")
                print("[SwiftLM]    Main model: \(String(format: "%.1f", Double(mainFootprintBytes) / 1e9))GB  Draft: \(String(format: "%.1f", Double(draftFootprintBytes) / 1e9))GB  Combined: \(String(format: "%.1f", Double(combinedFootprint) / 1e9))GB  Physical RAM: \(String(format: "%.1f", Double(physicalRAM) / 1e9))GB")
                print("[SwiftLM]    Speculative decoding alternates both models' forward passes.")
                print("[SwiftLM]    On this machine the combined weight exceeds physical RAM,")
                print("[SwiftLM]    causing page-cache thrashing and swap during inference.")
                print("[SwiftLM]    → Recommendation: remove --draft-model on this machine,")
                print("[SwiftLM]      or use a smaller draft model whose weights fit in")
                print("[SwiftLM]      remaining RAM after the main model's page budget (\(Memory.cacheLimit / (1024*1024*1024))GB).")
                print("[SwiftLM]    Memory limit set to \(tightLimit / (1024*1024*1024))GB (tight cap for MLX eviction pressure)")
            } else {
                // No draft model, or combined fits in RAM — use the standard sentinel
                // to bypass MLX eval_impl's spin-wait loop safely.
                Memory.memoryLimit = 200 * 1024 * 1024 * 1024 // 200 GB sentinel
            }
        } else if self.streamExperts {
            // modelDirectory is nil — model not yet downloaded (first-run).
            // Still apply the SSD memory cap so the download itself is bounded.
            let system = ModelProfiler.systemProfile()
            Memory.cacheLimit = computeSSDMemoryBudget(totalRAMBytes: system.totalRAMBytes, draftWeightBytes: draftFootprintBytes)
            Memory.memoryLimit = 200 * 1024 * 1024 * 1024 // 200 GB sentinel
        }
        
        var partitionPlan: PartitionPlan?
        var modelIsMoE = false
        if let modelDir = modelDirectory {
           let profile = mainModelProfile ?? ModelProfiler.profile(modelDirectory: modelDir, modelId: modelId)
           if let profile = profile {
            modelIsMoE = profile.isMoE
            let system = ModelProfiler.systemProfile()
            let contextSize = self.ctxSize ?? 4096
            let plan = ModelProfiler.plan(model: profile, system: system, contextSize: contextSize, draftWeightBytes: draftFootprintBytes)
            partitionPlan = plan

            // --info mode: print report and exit
            if self.info {
                ModelProfiler.printReport(plan: plan, model: profile, system: system)
                return
            }

            // Apply memory strategy
            switch plan.strategy {
            case .fullGPU:
                Memory.cacheLimit = plan.recommendedCacheLimit
                print("[SwiftLM] \(plan.strategy.emoji) Memory strategy: FULL GPU (\(String(format: "%.1f", plan.weightMemoryGB))GB model, \(String(format: "%.1f", system.availableRAMGB))GB available, cache limited to \(plan.recommendedCacheLimit / (1024*1024))MB)")
            case .swapAssisted:
                if self.streamExperts {
                    // SSD Streaming: expert weights are mmap'd from SSD via the OS page cache.
                    // No swap involved — the page cache evicts stale expert pages cleanly.
                    // draftFootprintBytes pre-computed once above (Copilot review).
                    let physicalBudget = computeSSDMemoryBudget(totalRAMBytes: system.totalRAMBytes, draftWeightBytes: draftFootprintBytes)
                    Memory.cacheLimit = physicalBudget
                    print("[SwiftLM] 💾 Memory strategy: SSD STREAMING (page-cache managed, \(physicalBudget / (1024*1024*1024))GB RAM budget, no swap)")
                } else {
                    Memory.cacheLimit = plan.recommendedCacheLimit
                    print("[SwiftLM] \(plan.strategy.emoji) Memory strategy: SWAP-ASSISTED (\(String(format: "%.1f", plan.overcommitRatio))× overcommit, cache limited to \(plan.recommendedCacheLimit / (1024*1024))MB)")
                    for w in plan.warnings { print("[SwiftLM]    \(w)") }
                }
            case .layerPartitioned:
                if self.streamExperts {
                    // draftFootprintBytes pre-computed once above (Copilot review).
                    let physicalBudget = computeSSDMemoryBudget(totalRAMBytes: system.totalRAMBytes, draftWeightBytes: draftFootprintBytes)
                    Memory.cacheLimit = physicalBudget
                    print("[SwiftLM] 💾 Memory strategy: SSD STREAMING (page-cache managed, \(physicalBudget / (1024*1024*1024))GB RAM budget, no swap)")
                } else {
                    Memory.cacheLimit = plan.recommendedCacheLimit
                    print("[SwiftLM] \(plan.strategy.emoji) Memory strategy: LAYER PARTITIONED (\(plan.recommendedGPULayers)/\(plan.totalLayers) GPU layers, cache limited to \(plan.recommendedCacheLimit / (1024*1024))MB)")
                    for w in plan.warnings { print("[SwiftLM]    \(w)") }
                }
            case .tooLarge:
                Memory.cacheLimit = plan.recommendedCacheLimit
                print("[SwiftLM] \(plan.strategy.emoji) WARNING: Model is \(String(format: "%.1f", plan.overcommitRatio))× system RAM. Loading will be extremely slow.")
                for w in plan.warnings { print("[SwiftLM]    \(w)") }
            }
           }
        } else if self.info {
            print("[SwiftLM] Model not yet downloaded. Run without --info to download first, or provide a local path.")
            return
        }

        // ── Determine GPU layer count ──
        // Priority: 1) explicit --gpu-layers flag, 2) partition plan auto, 3) nil (all GPU)
        var requestedGPULayers: Int? = nil
        if let gpuLayersArg = self.gpuLayers {
            if gpuLayersArg == "auto" {
                // Use partition plan recommendation if available
                requestedGPULayers = partitionPlan?.recommendedGPULayers
                print("[SwiftLM] --gpu-layers auto → \(requestedGPULayers.map(String.init) ?? "all") layers on GPU")
            } else if let n = Int(gpuLayersArg) {
                requestedGPULayers = n
                print("[SwiftLM] --gpu-layers \(n) → \(n) layers on GPU")
            } else {
                print("[SwiftLM] Warning: --gpu-layers must be 'auto' or an integer, got '\(gpuLayersArg)'. Using all GPU.")
            }
        } else if let plan = partitionPlan,
                  (plan.strategy == .layerPartitioned || plan.strategy == .swapAssisted),
                  plan.overcommitRatio > 1.0 {
            if self.streamExperts {
                print("[SwiftLM] SSD Streaming active: Bypassing CPU auto-partitioning (forcing all layers to GPU)")
                partitionPlan?.gpuLayers = plan.totalLayers
                // Keep requestedGPULayers = nil (all GPU)
            } else {
                // Auto-partition when model exceeds available RAM (no flag needed)
                requestedGPULayers = plan.recommendedGPULayers
                print("[SwiftLM] Auto-partitioning: \(plan.recommendedGPULayers)/\(plan.totalLayers) layers on GPU")
            }
        }

        let cacheRoot = URL.applicationSupportDirectory
            .appendingPathComponent("MLX", isDirectory: true)
            .appendingPathComponent("HuggingFace", isDirectory: true)
        let hub = HubApi(downloadBase: cacheRoot)
        let downloader = HubDownloader(hub: hub)
        phase = .architectureProbe
        let architecture = try await ModelArchitectureProbe.inspect(
            configuration: modelConfig,
            downloader: downloader
        )
        // architecture is probed above for both paths; the CLI previously discarded it
        // here (`let isVision = self.vision`), so a known VLM checkpoint loaded as a
        // plain LLM unless the user remembered `--vision` — confirmed by running
        // LiquidAI/LFM2.5-VL-450M-MLX-4bit without the flag: "Loading LLM" and the
        // subsequent image request failed. InferenceEngine.swift (SwiftBuddy's loader)
        // already auto-detects unconditionally; this mirrors that for the CLI binary
        // while keeping --vision/--audio as explicit overrides.
        // Speculative/MTP decoding (--draft-model, --dflash, --mtp) only wires up
        // BaseLanguageModel from LLMModelFactory — a VLMModelFactory container isn't
        // a DualModelMTP/generateMTP participant. Auto-detection must not flip a
        // speculative-decoding session into VLM mode just because the checkpoint
        // carries a vision_config (e.g. mlx-community/Qwen3.5-*-4bit ships one even
        // when used purely as a text draft/main pair): doing so crashed the server
        // with a Trace/BPT trap on the first real generation request, caught by CI's
        // speculative-decoding suite. --vision remains a valid explicit override.
        let speculativeDecodingRequested = self.draftModel != nil || self.dflash || self.mtp
        let autoDetectedVision = !self.audio && architecture.supportsVision
            && !speculativeDecodingRequested && !self.noVision
        // A text-only model type has no VLM or audio implementation to load, so --vision and
        // --audio cannot be honoured for it; load it as a language model and say so.
        let textOnlyModel = architecture.modelType.map { ModelArchitectureProbe.textOnlyModelTypes.contains($0) } ?? false
        if textOnlyModel, self.vision || self.audio {
            print("[SwiftLM] Note: \(architecture.modelType ?? "unknown") is implemented as a text-only model; ignoring --vision/--audio and loading as a text-only LLM.")
        }
        var isVision = (self.vision || autoDetectedVision) && !textOnlyModel
        if architecture.supportsVision, !self.vision, !self.audio, speculativeDecodingRequested {
            print(
                "[SwiftLM] Note: \(architecture.modelType ?? "unknown") reports vision support, but speculative/MTP decoding was requested; loading as a text-only LLM."
            )
        } else if architecture.supportsVision, !self.audio, self.noVision {
            print(
                "[SwiftLM] Note: \(architecture.modelType ?? "unknown") reports vision support, but --no-vision was given; loading as a text-only LLM."
            )
        } else if autoDetectedVision {
            print(
                "[SwiftLM] Auto-detected VLM config (\(architecture.modelType ?? "unknown")); enabling vision mode."
            )
        }
        let container: ModelContainer
        
        // Handle getting the simple model ID string for the tracker
        let resolvedModelId: String = {
            if case .id(let idStr, _) = modelConfig.id { return idStr }
            return self.model
        }()
        let tracker = ProgressTracker(modelId: resolvedModelId)
        defer { tracker.finish() }
        
        let isAudio = self.audio && !textOnlyModel
        phase = .mainModelLoad
        if isVision && isAudio {
            // Flush: stdout is block-buffered on a pipe, and a slow load would hide this line if the process is killed.
            print("[SwiftLM] Loading Omni-Language Model (Text + Vision + Audio)...")
            fflush(stdout)
            container = try await OmniModelFactory.shared.loadContainer(
                from: downloader,
                using: TransformersTokenizerLoader(modelId: resolvedModelId),
                configuration: modelConfig
            ) { progress in
                tracker.printProgress(progress)
            }
        } else if isVision {
            print("[SwiftLM] Loading VLM (vision-language model)...")
            fflush(stdout)
            do {
                container = try await VLMModelFactory.shared.loadContainer(
                    from: downloader,
                    using: TransformersTokenizerLoader(modelId: resolvedModelId),
                    configuration: modelConfig
                ) { progress in
                    tracker.printProgress(progress)
                }
            } catch where !self.vision && isVLMCheckpointMismatch(error) {
                // Vision was only auto-detected, and the vision side of the checkpoint
                // doesn't match the VLM code (e.g. a preprocessor_config.json without
                // image_mean). The text model can still serve, so fall back rather than
                // exit. Cancellation, network and I/O errors still propagate, as does
                // any error under an explicit --vision.
                print("[SwiftLM] ⚠️  Auto-detected VLM failed to load (\(error)); loading as a text-only LLM. Pass --vision to make this fatal.")
                isVision = false
                container = try await LLMModelFactory.shared.loadContainer(
                    from: downloader,
                    using: TransformersTokenizerLoader(modelId: resolvedModelId),
                    configuration: modelConfig
                ) { progress in
                    tracker.printProgress(progress)
                }
            }
        } else if isAudio {
            print("[SwiftLM] Loading ALM (audio-language model)...")
            fflush(stdout)
            // Use OmniModelFactory (VLM-backed) so Gemma4's audio tower is loaded
            // and the native prepareForMultimodal path extracts real mel features.
            container = try await OmniModelFactory.shared.loadContainer(
                from: downloader,
                using: TransformersTokenizerLoader(modelId: resolvedModelId),
                configuration: modelConfig
            ) { progress in
                tracker.printProgress(progress)
            }
        } else {
            print("[SwiftLM] Loading LLM (large language model)...")
            fflush(stdout)
            container = try await LLMModelFactory.shared.loadContainer(
                from: downloader,
                using: TransformersTokenizerLoader(modelId: resolvedModelId),
                configuration: modelConfig
            ) { progress in
                tracker.printProgress(progress)
            }
        }

        // Final after the VLM→LLM fallback above; later closures capture this `let`.
        let loadedAsVision = isVision
        if loadedAsVision || isAudio {
            print("[SwiftLM] Note: on VLM/Omni loads the prompt cache is used for text requests on Gemma 4 and Qwen3.5/3.6 only (Qwen not with --turbo-kv, --mtp or a draft model); other models re-prefill each text prompt in full.")
        }

        tracker.finish()
        print("[SwiftLM] Loaded model configuration. Inferred tool call format: \(String(describing: await container.configuration.toolCallFormat))")

        // ── Check if target model supports DFlash ──
        let dflashTargetModel: (any DFlashTargetModel)? = await container.perform { context -> (any DFlashTargetModel)? in
            context.model as? any DFlashTargetModel
        }
        if self.dflash {
            if dflashTargetModel != nil {
                print("[SwiftLM] DFlash: target model supports DFlashTargetModel")
            } else {
                print("[SwiftLM] ⚠️  DFlash enabled but target model does NOT conform to DFlashTargetModel")
            }
        }

        // ── Load draft model for speculative decoding ──
        let draftModelRef: DraftModelRef?
        let numDraftTokensConfig = self.numDraftTokens
        if let draftModelPath = self.draftModel, !self.dflash {
            print("[SwiftLM] Loading draft model for speculative decoding: \(draftModelPath)")
            var draftConfig = resolveModelConfiguration(
                for: draftModelPath, validatedDirectory: validatedLoadableDirectory(for:))
            if case .directory(let localDirectory) = draftConfig.id,
               !ModelStorage.isLocalDirectoryPath(draftModelPath)
            {
                print("[SwiftLM] Loading draft model from local cache: \(localDirectory.path)")
            }
            // Fix #72: mirror lazyLoad so the draft model's weights are mmap'd
            // (not eagerly paged into unified RAM) when SSD streaming is active.
            if self.streamExperts {
                draftConfig.lazyLoad = true
            }
            let draftDownloader = HubDownloader(hub: HubApi(downloadBase: cacheRoot))
            phase = .draftModelLoad
            let draftContainer = try await LLMModelFactory.shared.loadContainer(
                from: draftDownloader,
                using: TransformersTokenizerLoader(modelId: resolvedModelId),
                configuration: draftConfig
            ) { progress in
                // Silent loading for draft model
            }
            draftModelRef = await draftContainer.extractDraftModel()
            print("[SwiftLM] Draft model loaded successfully (\(numDraftTokensConfig) tokens/round)")
            print("[SwiftLM] Using speculative decoding: \(draftModelPath) → \(modelId) (\(numDraftTokensConfig) draft tokens/round)")
        } else {
            draftModelRef = nil
        }

        // ── Load the MTP assistant, for families that ship MTP heads separately ──
        // Qwen3.5 and DeepSeek V4 carry their MTP heads inside the main checkpoint and
        // conform to MTPLanguageModel directly, so generateMTP already works for them.
        // Gemma 4 does not: Google ships the heads as a separate assistant checkpoint,
        // and Gemma4AssistantModel conforms to DualModelMTP — MTPLanguageModel plus a
        // back-reference to the trunk it drafts for. Loading it here and injecting that
        // reference is what makes --mtp mean anything for Gemma 4; without it the flag
        // is silently a no-op, because the main model fails the MTPLanguageModel test.
        var mtpAssistantModelRef: (any DualModelMTP)? = nil
        if self.mtp, let assistantPath = self.mtpAssistantModel {
            print("[SwiftLM] Loading MTP assistant: \(assistantPath)")
            var assistantConfig = resolveModelConfiguration(for: assistantPath)
            if self.streamExperts { assistantConfig.lazyLoad = true }
            let assistantDownloader = HubDownloader(hub: HubApi(downloadBase: cacheRoot))
            phase = .mtpAssistantLoad
            let assistantContainer = try await LLMModelFactory.shared.loadContainer(
                from: assistantDownloader,
                using: TransformersTokenizerLoader(modelId: resolvedModelId),
                configuration: assistantConfig
            ) { _ in }
            mtpAssistantModelRef = await assistantContainer.perform { assistantContext in
                assistantContext.model as? (any DualModelMTP)
            }
            if mtpAssistantModelRef == nil {
                print("[SwiftLM] ⚠️  \(assistantPath) does not provide MTP heads (not a DualModelMTP).")
                print("[SwiftLM]    Ignoring --mtp-assistant-model; generation will not use MTP.")
            } else {
                // The assistant drafts *for* this trunk, so it needs a reference to it.
                let assistant = mtpAssistantModelRef
                await container.perform { mainContext in
                    assistant?.mainModelRef = mainContext.model
                }
                print("[SwiftLM] MTP assistant ready (\(self.numMtpTokens) tokens/round)")
            }
        }
        let loadedMTPAssistant = mtpAssistantModelRef

        // ── Load DFlash draft model for block-diffusion speculative decoding ──
        let dflashModel: DFlashDraftModel?
        let dflashBlockSizeConfig = self.dflashBlockSize
        let dflashConfig = DFlashDraftConfiguration.self
        if self.dflash {
            // Resolve draft model reference
            let resolvedDraftRef: String
            if let explicit = self.draftModel {
                resolvedDraftRef = explicit
            } else if let autoRef = DFlashDraftRegistry.resolveDraftRef(modelRef: modelId) {
                resolvedDraftRef = autoRef
                print("[SwiftLM] DFlash: auto-resolved draft model → \(autoRef)")
            } else {
                print("[SwiftLM] ⚠️  DFlash enabled but no draft model found for '\(modelId)'. Use --draft-model to specify one.")
                resolvedDraftRef = ""
            }

            if !resolvedDraftRef.isEmpty {
                print("[SwiftLM] Loading DFlash draft model: \(resolvedDraftRef)")
                let draftDir = resolveModelDirectory(modelId: resolvedDraftRef)
                if let dir = draftDir {
                    do {
                        let configURL = dir.appendingPathComponent("config.json")
                        let data = try Data(contentsOf: configURL)
                        let config = try JSONDecoder().decode(dflashConfig, from: data)
                        let model = DFlashDraftModel(config)

                        // Load weights
                        let weightURL = dir.appendingPathComponent("weights.safetensors")
                        let ntURL = dir.appendingPathComponent("model.safetensors")
                        let actualWeightURL = FileManager.default.fileExists(atPath: weightURL.path) ? weightURL : ntURL

                        let weights = try loadArrays(url: actualWeightURL)
                        let sanitized = model.sanitize(weights: weights)
                        let parameters = ModuleParameters.unflattened(sanitized)
                        try model.update(parameters: parameters, verify: .none)

                        dflashModel = model
                        // Register DFlashKernels as the global provider
                        // so Qwen35GatedDeltaNet can use tape-recording forward
                        DFlashKernelRegistry.provider = DFlashKernels.shared
                        DFlashDumper.setup()
                        print("[SwiftLM] DFlash draft model loaded (block_size=\(model.blockSize), \(model.targetLayerIDs.count) target layers, mask_token=\(model.maskTokenID))")
                        print("[SwiftLM] Draft model loaded successfully (\(model.blockSize) block size, DFlash mode)")
                        print("[SwiftLM] Using speculative decoding: \(resolvedDraftRef) → \(modelId) (DFlash block-diffusion)")
                    } catch {
                        print("[SwiftLM] ⚠️  Failed to load DFlash draft model: \(error)")
                        dflashModel = nil
                    }
                } else {
                    print("[SwiftLM] ⚠️  DFlash draft model not found locally: \(resolvedDraftRef). Download it first with: hf download \(resolvedDraftRef)")
                    dflashModel = nil
                }
            } else {
                dflashModel = nil
            }
        } else {
            dflashModel = nil
        }


        // ── Apply GPU/CPU layer partitioning ──
        if let gpuCount = requestedGPULayers {
            let actual = await container.setGPULayers(gpuCount)
            if let actual {
                let total = partitionPlan?.totalLayers ?? actual
                let cpuCount = total - actual
                print("[SwiftLM] 🔀 Layer split active: \(actual) GPU / \(cpuCount) CPU")
                if splitMayUseCPU(requested: gpuCount, applied: actual, expertStreaming: ExpertStreamingConfig.shared.isEnabled),
                    !cpuKernelCompilerAvailable()
                {
                    MLX.compile(enable: false)
                    print("[SwiftLM] ⚠️  No C++ compiler (g++) found, which CPU layers need for compiled MLX functions; running with MLX compile disabled.")
                    print("[SwiftLM]    Install the Command Line Tools (xcode-select --install) to enable it.")
                }
                if modelIsMoE && cpuCount > 0 {
                    // CPU-resident MoE layers run the quantized expert matmuls on a
                    // single core (~0.4 tok/s prefill on Gemma 4 26B-A4B, see #176).
                    print("[SwiftLM] ⚠️  \(cpuCount) MoE layers will run on the CPU, which is very slow (expect well under 1 tok/s).")
                    print("[SwiftLM]    For MoE models that don't fit in GPU memory, prefer --stream-experts over --gpu-layers.")
                }
                // Update the partition plan to reflect actual split
                partitionPlan?.gpuLayers = actual
            } else {
                print("[SwiftLM] ⚠️  Model does not support layer partitioning (architecture not yet adapted)")
            }
        }

        // ── Apply SSD Expert Streaming ──
        if self.streamExperts {
            let streamingEnabled = await container.setStreamExperts(true)
            if streamingEnabled {
                print("[SwiftLM] 💾 SSD Expert Streaming enabled (lazy load + layer-sync)")
                if self.ssdPrefetch {
                    MLXFast.setPrefetchEnabled(true)
                    print("[SwiftLM] 🚀 PAPPS 16-Worker Thread Pool prefetcher enabled!")
                }
            } else {
                print("[SwiftLM] ⚠️  Model does not support SSD expert streaming")
            }
        }

        // ── Auto-calibration (Wisdom system) ──
        if let plan = partitionPlan, !self.streamExperts {
            if self.calibrate {
                // Force re-calibration
                if let wisdom = try? await Calibrator.calibrate(
                    container: container, plan: plan, modelId: modelId,
                    contextSize: self.ctxSize ?? 4096
                ) {
                    Memory.cacheLimit = wisdom.cacheLimit
                }
            } else if let wisdom = Calibrator.loadWisdom(modelId: modelId) {
                // Load cached wisdom
                if wisdom.cacheLimit > 0 {
                    Memory.cacheLimit = wisdom.cacheLimit
                }
                print("[SwiftLM] 📊 Loaded wisdom: \(String(format: "%.1f", wisdom.tokPerSec)) tok/s, cache=\(wisdom.cacheLimit / (1024*1024))MB (calibrated \(wisdom.calibratedAt.formatted(.relative(presentation: .named))))")
            }
        } else if self.streamExperts {
            print("[SwiftLM] 🧠 Auto-calibration (Wisdom) bypassed for SSD Streaming")
        }

        // Render the chat template once before opening the port. A checkpoint whose
        // template does not parse otherwise loads cleanly, reports ready, and then fails
        // every single request — a shape that reads as a broken server rather than a
        // broken model, and that survives restarts without ever explaining itself.
        // Failing here instead costs one template render and makes the cause the first
        // thing anybody sees.
        //
        // A model with no chat template at all is a different and legitimate case (base
        // models ship without one, and /v1/completions does not need it), so that is
        // passed over rather than treated as a defect.
        phase = .chatTemplateProbe
        do {
            let probeTokenizer = await container.tokenizer
            // Shaped like the simplest real request rather than a bare minimum: one user
            // turn with a generation prompt is what every chat template is written to
            // handle, so a failure here is the template's, not the probe's.
            _ = try probeTokenizer.applyChatTemplate(
                messages: [["role": "user", "content": "ping"]],
                tools: nil,
                additionalContext: ["add_generation_prompt": true]
            )
        } catch let error as MalformedChatTemplate {
            print("[SwiftLM] ❌ \(error.description)")
            throw error
        } catch {
            // Missing template, or a template that needs context this probe does not
            // supply. Neither is a reason to refuse to start.
        }

        // Issue #168: render once more with a minimal non-empty tools array. The probe
        // above uses `tools: nil`, so a checkpoint whose template (or tool payload)
        // breaks only under the tools branch loaded clean and then failed every real
        // agentic request. Warn rather than abort: a tools-broken model still serves
        // plain chat and /v1/completions.
        do {
            let probeTokenizer = await container.tokenizer
            let probeTool: [String: any Sendable] = [
                "type": "function",
                "function": [
                    "name": "probe",
                    "description": "startup chat-template tools probe",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "query": ["type": "string", "default": NSNull() as any Sendable]
                        ],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]
            _ = try probeTokenizer.applyChatTemplate(
                messages: [["role": "user", "content": "ping"]],
                tools: [probeTool],
                additionalContext: ["add_generation_prompt": true]
            )
        } catch let error as MalformedChatTemplate {
            print("[SwiftLM] ⚠️  chat-template tools probe failed (plain chat may still work): \(error.description)")
        } catch {
            // Same lenient pass as above: no template, or context the probe lacks.
        }

        // mlx-swift-lm's concurrent loader materializes every tensor in the
        // checkpoint before `sanitize` runs, so tensors the model drops (e.g. a
        // vision tower when loading text-only) are freed into MLX's buffer cache.
        // With --stream-experts the cache limit is the SSD budget, so those
        // buffers would otherwise stay resident for the life of the server.
        Memory.clearCache()

        print("[SwiftLM] Model loaded. Starting HTTP server on \(host):\(port)")

        // ── Capture CLI defaults into a shared config ──
        let config = ServerConfig(
            modelId: modelId,
            maxTokens: self.maxTokens,
            ctxSize: self.ctxSize,
            temp: self.temp,
            topP: self.topP,
            topK: self.topK,
            minP: self.minP,
            repeatPenalty: self.repeatPenalty,
            thinking: self.thinking,
            thinkingBudget: self.thinkingBudget,
            maxPromptTokens: self.maxPromptTokens,
            promptCacheEntries: self.promptCacheEntries,
            tokenEcho: !self.noTokenEcho,
            isVision: loadedAsVision,
            prefillSize: self.prefillSize,
            turboKV: self.turboKV,
            mtp: self.mtp,
            numMtpTokens: self.numMtpTokens,
            mtpAssistantModel: self.mtpAssistantModel
        )

        let parallelSlots = self.parallel
        let corsOrigin = self.cors
        let apiKeyValue = self.apiKey

        // ── Memory limit enforcement (overrides wisdom) ──
        if let memLimitMB = self.memLimit {
            let bytes = memLimitMB * 1024 * 1024
            Memory.memoryLimit = bytes
            Memory.cacheLimit = bytes
            print("[SwiftLM] Memory limit set to \(memLimitMB)MB (overrides wisdom)")
        }

        // ── Concurrency limiter ──
        let semaphore = AsyncSemaphore(limit: parallelSlots)

        // ── Server stats tracker ──
        let stats = ServerStats()

        let ctxSizeStr = config.ctxSize.map { String($0) } ?? "model_default"
        let topKStr = config.topK.map { String($0) } ?? "disabled"
        let minPStr = config.minP.map { String($0) } ?? "disabled"
        let penaltyStr = config.repeatPenalty.map { String($0) } ?? "disabled"
        let corsStr = corsOrigin ?? "disabled"
        let memLimitStr = self.memLimit.map { "\($0)MB" } ?? "system_default"
        let authStr = apiKeyValue != nil ? "enabled" : "disabled"
        let thinkingStr = config.thinking ? "enabled" : "disabled"
        let ssdStr = self.streamExperts ? "enabled" : "disabled"
        let turboKVStr = config.turboKV ? "enabled" : "disabled"
        let mtpStr = config.mtp ? "enabled (\(config.numMtpTokens) tokens/round)" : "disabled"
        print("[SwiftLM] Config: ctx_size=\(ctxSizeStr), temp=\(config.temp), top_p=\(config.topP), top_k=\(topKStr), min_p=\(minPStr), repeat_penalty=\(penaltyStr), parallel=\(parallelSlots), cors=\(corsStr), mem_limit=\(memLimitStr), auth=\(authStr), thinking=\(thinkingStr), ssd_stream=\(ssdStr), turbo_kv=\(turboKVStr), mtp=\(mtpStr), prompt_cache_entries=\(config.promptCacheEntries)")
        if config.turboKV, let ctx = config.ctxSize {
            print("[SwiftLM] ⚠️  --turbo-kv has no effect with --ctx-size \(ctx): a bounded context gives the attention layers a RotatingKVCache, and TurboKV only compresses KVCacheSimple. Drop --ctx-size to use --turbo-kv.")
        }

        // ── Build Hummingbird router ──
        // The non-streaming handlers need the connection to notice a client leaving.
        let router = Router(context: ConnectionRequestContext.self)

        // ── CORS middleware ──
        if let origin = corsOrigin {
            router.add(middleware: CORSMiddleware(allowedOrigin: origin))
        }

        // ── API key authentication middleware ──
        if let key = apiKeyValue {
            router.add(middleware: ApiKeyMiddleware(apiKey: key))
        }

        // Health (enhanced v3 with memory + stats + partition plan)
        let isSSDStream = self.streamExperts  // capture before escaping closure
        router.get("/health") { [partitionPlan] _, _ -> Response in
            let activeMemMB = Memory.activeMemory / (1024 * 1024)
            let peakMemMB = Memory.peakMemory / (1024 * 1024)
            let cacheMemMB = Memory.cacheMemory / (1024 * 1024)
            let deviceInfo = GPU.deviceInfo()
            let totalMemMB = deviceInfo.memorySize / (1024 * 1024)
            let snapshot = await stats.snapshot()
            // Build partition info string
            var partitionJson = ""
            if let plan = partitionPlan {
                let isSSD = isSSDStream
                let pData: [String: Any] = [
                    "strategy": isSSD ? "ssd_streaming" : plan.strategy.rawValue,
                    "overcommit_ratio": round(plan.overcommitRatio * 100) / 100,
                    "model_weight_gb": round(plan.weightMemoryGB * 10) / 10,
                    "kv_cache_gb": round(plan.kvCacheMemoryGB * 10) / 10,
                    "total_required_gb": round(plan.totalRequiredGB * 10) / 10,
                    "gpu_layers": isSSD ? plan.totalLayers : plan.gpuLayers,
                    "cpu_layers": isSSD ? 0 : (plan.totalLayers - plan.gpuLayers),
                    "total_layers": plan.totalLayers,
                    "estimated_tok_s": isSSD
                        ? round(max(plan.estimatedTokensPerSec, plan.estimatedTokensPerSec * plan.overcommitRatio) * 10) / 10
                        : round(plan.estimatedTokensPerSec * 10) / 10,
                    "ssd_stream": isSSD
                ]
                if let pJson = try? JSONSerialization.data(withJSONObject: pData),
                   let pStr = String(data: pJson, encoding: .utf8) {
                    partitionJson = ",\"partition\":\(pStr)"
                }
            }
            let payload = """
{"status":"ok","model":"\(modelId)","vision":\(loadedAsVision),"memory":{"active_mb":\(activeMemMB),"peak_mb":\(peakMemMB),"cache_mb":\(cacheMemMB),"total_system_mb":\(totalMemMB),"gpu_architecture":"\(deviceInfo.architecture)"},"stats":{"requests_total":\(snapshot.requestsTotal),"requests_active":\(snapshot.requestsActive),"tokens_generated":\(snapshot.tokensGenerated),"avg_tokens_per_sec":\(String(format: "%.2f", snapshot.avgTokensPerSec))}\(partitionJson)}
"""
            return Response(
                status: .ok,
                headers: jsonHeaders(),
                body: .init(byteBuffer: ByteBuffer(string: payload))
            )
        }

        // Models list
        router.get("/v1/models") { _, _ -> Response in
            let payload = """
            {"object":"list","data":[{"id":"\(modelId)","object":"model","created":\(Int(Date().timeIntervalSince1970)),"owned_by":"mlx-community"}]}
            """
            return Response(
                status: .ok,
                headers: jsonHeaders(),
                body: .init(byteBuffer: ByteBuffer(string: payload))
            )
        }

        // Chat completions — handler extracted to avoid type-checker timeout
        let promptCache = PromptCache(maxEntries: config.promptCacheEntries)
        // Cached KV is the largest evictable allocation; give it back before the OS has to
        // compress or kill. A warning drops every entry but the most recent one (the live
        // conversation), so with the default --prompt-cache-entries 1 it drops nothing; a
        // critical event drops all of them, including that last one. Keep the source for
        // the server's lifetime.
        let memoryPressure = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical])
        memoryPressure.setEventHandler {
            let critical = memoryPressure.data.contains(.critical)
            Task {
                let dropped = await promptCache.evict(keepMostRecent: !critical)
                guard dropped > 0 else { return }
                // The evicted KV buffers go back to MLX's allocator cache, not to the OS, so
                // without this the eviction frees almost no memory. Safe while a request is
                // generating: it only releases buffers the allocator holds unused. It takes
                // MLX's global eval lock and so may wait for an in-flight eval, which is why
                // it runs here and not on the GCD handler thread.
                Memory.clearCache()
                print("[SwiftLM] Memory pressure (\(critical ? "critical" : "warning")): evicted \(dropped) prompt cache \(dropped == 1 ? "entry" : "entries")")
            }
        }
        memoryPressure.resume()
        router.post("/v1/chat/completions") { request, context -> Response in
            do {
                let bodyData = try await collectBody(request)
                return try await handleChatCompletion(
                    request: request, bodyData: bodyData, config: config, container: container, semaphore: semaphore, stats: stats, promptCache: promptCache,
                    draftModelRef: draftModelRef, numDraftTokens: numDraftTokensConfig,
                    dflashModel: dflashModel, dflashBlockSize: dflashBlockSizeConfig,
                    dflashTargetModel: dflashTargetModel,
                    mtpAssistant: loadedMTPAssistant,
                    channel: context.channel
                )
            } catch {
                return Response(
                    status: .internalServerError,
                    headers: jsonHeaders(),
                    body: .init(byteBuffer: ByteBuffer(string: errorJSON(error)))
                )
            }
        }

        // Text completions — handler extracted to avoid type-checker timeout
        router.post("/v1/completions") { request, context -> Response in
            do {
                let bodyData = try await collectBody(request)
                return try await handleTextCompletion(
                    request: request, bodyData: bodyData, config: config, container: container, semaphore: semaphore, stats: stats,
                    channel: context.channel
                )
            } catch {
                return Response(
                    status: .internalServerError,
                    headers: jsonHeaders(),
                    body: .init(byteBuffer: ByteBuffer(string: errorJSON(error)))
                )
            }
        }

        // Prometheus-compatible metrics endpoint
        router.get("/metrics") { _, _ -> Response in
            let activeMemBytes = Memory.activeMemory
            let peakMemBytes = Memory.peakMemory
            let cacheMemBytes = Memory.cacheMemory
            let snapshot = await stats.snapshot()
            let uptime = snapshot.uptimeSeconds
            var lines: [String] = []
            lines.append("# HELP swiftlm_requests_total Total requests processed")
            lines.append("# TYPE swiftlm_requests_total counter")
            lines.append("swiftlm_requests_total \(snapshot.requestsTotal)")
            lines.append("# HELP swiftlm_requests_active Currently active requests")
            lines.append("# TYPE swiftlm_requests_active gauge")
            lines.append("swiftlm_requests_active \(snapshot.requestsActive)")
            lines.append("# HELP swiftlm_tokens_generated_total Total tokens generated")
            lines.append("# TYPE swiftlm_tokens_generated_total counter")
            lines.append("swiftlm_tokens_generated_total \(snapshot.tokensGenerated)")
            lines.append("# HELP swiftlm_tokens_per_second Average token generation rate")
            lines.append("# TYPE swiftlm_tokens_per_second gauge")
            lines.append("swiftlm_tokens_per_second \(String(format: "%.2f", snapshot.avgTokensPerSec))")
            lines.append("# HELP swiftlm_memory_active_bytes Active GPU memory usage")
            lines.append("# TYPE swiftlm_memory_active_bytes gauge")
            lines.append("swiftlm_memory_active_bytes \(activeMemBytes)")
            lines.append("# HELP swiftlm_memory_peak_bytes Peak GPU memory usage")
            lines.append("# TYPE swiftlm_memory_peak_bytes gauge")
            lines.append("swiftlm_memory_peak_bytes \(peakMemBytes)")
            lines.append("# HELP swiftlm_memory_cache_bytes Cached GPU memory")
            lines.append("# TYPE swiftlm_memory_cache_bytes gauge")
            lines.append("swiftlm_memory_cache_bytes \(cacheMemBytes)")
            lines.append("# HELP swiftlm_uptime_seconds Server uptime")
            lines.append("# TYPE swiftlm_uptime_seconds gauge")
            lines.append("swiftlm_uptime_seconds \(String(format: "%.0f", uptime))")

            // ── SSD Flash-Stream metrics (only emitted when --stream-experts is active) ──
            if isSSDStream {
                let ssd = MLXFast.ssdMetricsSnapshot()
                lines.append("# HELP swiftlm_ssd_throughput_mbps NVMe read throughput (10 s rolling average, MB/s)")
                lines.append("# TYPE swiftlm_ssd_throughput_mbps gauge")
                lines.append("swiftlm_ssd_throughput_mbps \(String(format: "%.1f", ssd.throughputMBperS))")
                lines.append("# HELP swiftlm_ssd_bytes_read_total Lifetime bytes read from SSD for expert weights")
                lines.append("# TYPE swiftlm_ssd_bytes_read_total counter")
                lines.append("swiftlm_ssd_bytes_read_total \(ssd.totalBytesRead)")
                lines.append("# HELP swiftlm_ssd_chunks_total Lifetime expert chunks loaded from SSD")
                lines.append("# TYPE swiftlm_ssd_chunks_total counter")
                lines.append("swiftlm_ssd_chunks_total \(ssd.totalChunks)")
                lines.append("# HELP swiftlm_ssd_chunk_latency_ms Average per-chunk SSD read latency (ms, lifetime)")
                lines.append("# TYPE swiftlm_ssd_chunk_latency_ms gauge")
                lines.append("swiftlm_ssd_chunk_latency_ms \(String(format: "%.4f", ssd.avgChunkLatencyMS))")
            }

            lines.append("")
            let metrics = lines.joined(separator: "\n")
            return Response(
                status: .ok,
                headers: HTTPFields([HTTPField(name: .contentType, value: "text/plain; version=0.0.4; charset=utf-8")]),
                body: .init(byteBuffer: ByteBuffer(string: metrics))
            )
        }

        // ── Start server ──
        let app = Application(
            router: router,
            configuration: .init(address: .hostname(host, port: port))
        )

        print("[SwiftLM] ✅ Ready. Listening on http://\(host):\(port)")

        // ── Emit machine-readable ready event for Aegis integration ──
        var readyEvent: [String: Any] = [
            "event": "ready",
            "port": port,
            "model": modelId,
            "engine": "mlx",
            "vision": loadedAsVision
        ]
        if let plan = partitionPlan {
            var info = plan.healthInfo
            if self.streamExperts {
                // SSD streaming bypasses swap — report accurate strategy and suppress swap estimate
                info["strategy"] = "ssd_streaming"
                info["ssd_stream"] = true
                // Measured 3.81 tok/s on 122B MoE; use a reasonable SSD-streaming estimate
                // (swap estimate is artificially divided by overcommit — not applicable here)
                let ssdEstimate = max(plan.estimatedTokensPerSec, plan.estimatedTokensPerSec * plan.overcommitRatio)
                info["estimated_tok_s"] = round(ssdEstimate * 10) / 10
                // All layers on GPU when SSD streaming is active
                info["gpu_layers"] = plan.totalLayers
                info["cpu_layers"] = 0
            }
            readyEvent["partition"] = info
        }
        emitEvent(readyEvent)

        // ── Graceful shutdown on SIGTERM/SIGINT ──
        // Engine Protocol v1 (`daemon/spec/engine-protocol.md` §3, TD-7):
        // emit `exiting{reason:"requested"}` before exiting so the daemon
        // can tell a planned, no-error stop apart from a real failure —
        // `requested` has no `ExitClassification` equivalent on the daemon
        // side (a daemon-requested stop never reaches that classifier at
        // all), it exists purely for the daemon to positively confirm this
        // was a clean shutdown, not infer it from absence of other signals.
        let shutdownSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        let interruptSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)
        // Code-review finding: if the daemon's read end of our stdout pipe
        // is already gone by the time a shutdown signal arrives (e.g. the
        // daemon itself already crashed), the exiting-event print()/fflush
        // below can raise SIGPIPE — whose default disposition kills this
        // process via signal instead of reaching exitAfterShutdownRequest(), producing
        // exactly the ambiguous "was this a crash?" signature this feature
        // exists to eliminate. Ignore SIGPIPE so a closed pipe surfaces as
        // an ordinary EPIPE write error instead.
        signal(SIGPIPE, SIG_IGN)

        shutdownSource.setEventHandler {
            emitEvent(
                ["event": "exiting", "reason": "requested"],
                preface: "\n[SwiftLM] Received SIGTERM, shutting down gracefully...")
            exitAfterShutdownRequest()
        }
        interruptSource.setEventHandler {
            emitEvent(
                ["event": "exiting", "reason": "requested"],
                preface: "\n[SwiftLM] Received SIGINT, shutting down gracefully...")
            exitAfterShutdownRequest()
        }
        shutdownSource.resume()
        interruptSource.resume()

        phase = .portBind
        try await app.runService()
    }
}

// ── Server Config ────────────────────────────────────────────────────────────

struct ServerConfig: Sendable {
    let modelId: String
    let maxTokens: Int
    let ctxSize: Int?
    let temp: Float
    let topP: Float
    let topK: Int?
    let minP: Float?
    let repeatPenalty: Float?
    let thinking: Bool
    /// `--thinking-budget`: default cap on reasoning tokens. nil = no cap.
    let thinkingBudget: Int?
    /// `--max-prompt-tokens`: longer prompts are rejected before prefill. nil = no limit.
    let maxPromptTokens: Int?
    /// `--prompt-cache-entries`: LRU capacity of the prompt cache.
    let promptCacheEntries: Int
    /// Echo each generated chunk to stdout (`--no-token-echo` turns it off).
    let tokenEcho: Bool
    let isVision: Bool
    let prefillSize: Int
    /// When true, each KVCacheSimple layer compresses history > 8192 tokens to 3-bit PolarQuant.
    let turboKV: Bool
    let mtp: Bool
    let numMtpTokens: Int
    let mtpAssistantModel: String?
}

// ── SSD Memory Budget ────────────────────────────────────────────────────────

/// Compute the page-cache budget (bytes) for SSD streaming mode.
///
/// Formula: `totalRAM × 0.85 − osHeadroom − draftWeightBytes`, floored at 2 GB.
///
/// - Parameters:
///   - totalRAMBytes: Physical RAM reported by the OS (e.g. `system.totalRAMBytes`).
///   - draftWeightBytes: Weight size (bytes) of the draft model, or 0 if none.
///     Subtracted so the draft model's resident pages don't push the main model's
///     page cache over the physical limit and trigger swap (Issue #72).
/// - Returns: The recommended `Memory.cacheLimit` value in bytes.
func computeSSDMemoryBudget(totalRAMBytes: UInt64, draftWeightBytes: Int = 0) -> Int {
    let osHeadroom = 4 * 1024 * 1024 * 1024  // 4 GB for OS + system processes
    let raw = Int(Double(totalRAMBytes) * 0.85) - osHeadroom - draftWeightBytes
    return max(raw, 2 * 1024 * 1024 * 1024)  // floor at 2 GB
}

// ── Model Directory Resolution ───────────────────────────────────────────────

/// Build a `ModelConfiguration` for a CLI model flag (`--model`, `--draft-model`,
/// `--mtp-assistant-model`), preferring: 1) direct local directory path, 2) a verified
/// local copy in `ModelStorage` (honouring `HF_HUB_CACHE` / `HF_HOME` and all supported
/// cache layouts so cached models are not re-downloaded into Application Support), and
/// 3) the HuggingFace model ID for `HubApi` resolution/download.
func resolveModelConfiguration(
    for modelId: String,
    validatedDirectory: (String) -> URL? = ModelStorage.validatedContentDirectory(for:)
) -> ModelConfiguration {
    if ModelStorage.isLocalDirectoryPath(modelId) {
        return ModelConfiguration(directory: URL(filePath: modelId))
    }
    if let localDirectory = validatedDirectory(modelId) {
        return ModelConfiguration(directory: localDirectory)
    }
    return ModelConfiguration(id: modelId)
}

/// A validated cache copy that a directory load can use as is. `ModelStorage` doesn't
/// require `tokenizer.json`, and a directory load doesn't download what is missing.
func validatedLoadableDirectory(for modelId: String) -> URL? {
    ModelStorage.validatedContentDirectory(for: modelId)
        .flatMap { hasModelConfigAndTokenizer(in: $0) ? $0 : nil }
}

/// Exact on-disk weight footprint (in bytes) of the configured draft model, or 0 when
/// no draft model is configured or its files are not present locally.
func resolveDraftFootprintBytes(
    draftModel: String?,
    searchRoots: [URL]? = nil
) -> Int {
    guard let draftPath = draftModel,
          let draftDir = resolveModelDirectory(modelId: draftPath, searchRoots: searchRoots),
          let draftProfile = ModelProfiler.profile(modelDirectory: draftDir, modelId: draftPath)
    else {
        return 0
    }
    return draftProfile.weightFileSizeBytes
}

private func hasModelConfig(in directory: URL) -> Bool {
    let url = directory.appendingPathComponent("config.json")
    let fm = FileManager.default
    guard fm.fileExists(atPath: url.path) else { return false }
    let resolved = url.resolvingSymlinksInPath()
    guard let attrs = try? fm.attributesOfItem(atPath: resolved.path),
          (attrs[.type] as? FileAttributeType) == .typeRegular,
          let size = attrs[.size] as? Int
    else {
        return false
    }
    return size > 0
}

private func defaultModelCacheRoots() -> [URL] {
    let fm = FileManager.default
    let candidates: [URL] = [
        ModelStorage.cacheRoot,
        URL.applicationSupportDirectory
            .appendingPathComponent("MLX", isDirectory: true)
            .appendingPathComponent("HuggingFace", isDirectory: true),
        fm.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("huggingface/hub", isDirectory: true),
        fm.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub", isDirectory: true),
    ].compactMap { $0 }

    var seen: Set<String> = []
    var unique: [URL] = []
    for root in candidates {
        let key = root.standardizedFileURL.path
        if seen.insert(key).inserted {
            unique.append(root)
        }
    }
    return unique
}

/// Every directory under `root` that has a `config.json` for `modelId`, best first.
private func modelDirectoryCandidates(
    modelId: String,
    components: [String],
    inCacheRoot root: URL
) -> [URL] {
    let fm = FileManager.default
    var found: [URL] = []

    // 1. Swift Hub materialized layout: <root>/models/<org>/<name>
    if components.count >= 2 {
        let materialized = components.reduce(root.appendingPathComponent("models", isDirectory: true)) {
            $0.appendingPathComponent($1, isDirectory: true)
        }
        if hasModelConfig(in: materialized) {
            found.append(materialized)
        }
    }

    // 2. HuggingFace Hub cache layout: <root>/models--<org>--<name>/...
    let hubDir = root.appendingPathComponent(ModelStorage.hubDirName(for: modelId), isDirectory: true)
    let snapshotsDir = hubDir.appendingPathComponent("snapshots", isDirectory: true)

    // Prefer refs/main so pinned or rolled-back revisions win over newer snapshot mtimes.
    // A pinned revision with some weights is a partial copy of that revision: another
    // revision of the repo must not stand in for it.
    var pinnedHasWeights = false
    let refsMain = hubDir.appendingPathComponent("refs/main")
    if let hash = try? String(contentsOf: refsMain, encoding: .utf8)
        .trimmingCharacters(in: .whitespacesAndNewlines),
       !hash.isEmpty, !hash.contains("/"), hash != ".", hash != ".."
    {
        let refSnapshot = snapshotsDir.appendingPathComponent(hash, isDirectory: true)
        if hasModelConfig(in: refSnapshot) {
            found.append(refSnapshot)
            pinnedHasWeights = !loadedWeightNames(in: refSnapshot).isEmpty
        }
    }

    let mainSnapshot = snapshotsDir.appendingPathComponent("main", isDirectory: true)
    if !pinnedHasWeights, hasModelConfig(in: mainSnapshot) {
        found.append(mainSnapshot)
    }

    if !pinnedHasWeights, let snapshots = try? fm.contentsOfDirectory(
        at: snapshotsDir, includingPropertiesForKeys: [.isDirectoryKey])
    {
        let sorted = snapshots
            .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
            .sorted { a, b in
                let aDate = (try? fm.attributesOfItem(atPath: a.path)[.modificationDate] as? Date) ?? .distantPast
                let bDate = (try? fm.attributesOfItem(atPath: b.path)[.modificationDate] as? Date) ?? .distantPast
                return aDate > bDate
            }
        found += sorted.filter { hasModelConfig(in: $0) }
    }

    // Hand-copied models--<org>--<name>/ directory with files directly inside (issue #110).
    if hasModelConfig(in: hubDir) {
        found.append(hubDir)
    }

    // 3. Hand-copied plain layout: <root>/<org>/<name> or <root>/<name> (issue #110),
    //    excluding the shared `models/` wrapper and org directories inside it.
    let isWrapper = components[0].compare("models", options: [.caseInsensitive]) == .orderedSame
    if !(isWrapper && components.count < 3) {
        let plain = components.reduce(root) { $0.appendingPathComponent($1, isDirectory: true) }
        if hasModelConfig(in: plain) {
            found.append(plain)
        }
    }

    return found
}

/// Resolve a model ID to its local directory (if already downloaded).
/// Checks: 1) direct local directory path, 2) validated `ModelStorage` copy (when using
/// default roots), and 3) all supported layouts across `searchRoots` (`ModelStorage.cacheRoot`,
/// which honours `HF_HUB_CACHE` / `HF_HOME`, the CLI Hub download root under Application
/// Support, and legacy `~/Library/Caches` / `~/.cache` HuggingFace Hub roots).
/// Returns nil if the model hasn't been downloaded yet.
func resolveModelDirectory(
    modelId: String,
    searchRoots: [URL]? = nil
) -> URL? {
    // 1. Direct local path
    if ModelStorage.isLocalDirectoryPath(modelId) {
        let url = URL(filePath: modelId)
        return hasModelConfig(in: url) ? url : nil
    }

    guard !modelId.isEmpty, !modelId.hasPrefix("/") else { return nil }
    let rawComponents = modelId.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
    guard !rawComponents.isEmpty,
          rawComponents.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." })
    else {
        return nil
    }

    // 2. Prefer a verified complete ModelStorage copy when using default roots.
    if searchRoots == nil,
       let validated = ModelStorage.validatedContentDirectory(for: modelId),
       hasModelConfig(in: validated)
    {
        return validated
    }

    // 3. Scan cache roots in priority order across all supported layouts.
    let roots = searchRoots ?? defaultModelCacheRoots()
    // A copy with its weights wins; a config-only one (an interrupted or removed
    // download) is returned only when nothing better exists.
    var configOnly: URL?
    for root in roots {
        for found in modelDirectoryCandidates(modelId: modelId, components: rawComponents, inCacheRoot: root) {
            if localWeightState(in: found) != .incomplete { return found }
            if configOnly == nil { configOnly = found }
        }
    }

    return configOnly
}

// ── Server Stats Tracker ───────────────────────────────────────────────────────

actor ServerStats {
    private var requestsTotal: Int = 0
    private var requestsActive: Int = 0
    private var tokensGenerated: Int = 0
    private var totalGenerationTimeSeconds: Double = 0
    private let startTime = Date()

    struct Snapshot: Sendable {
        let requestsTotal: Int
        let requestsActive: Int
        let tokensGenerated: Int
        let avgTokensPerSec: Double
        let uptimeSeconds: TimeInterval
    }

    func requestStarted() {
        requestsTotal += 1
        requestsActive += 1
    }

    func requestFinished(tokens: Int, duration: TimeInterval) {
        requestsActive -= 1
        tokensGenerated += tokens
        totalGenerationTimeSeconds += duration
    }

    func snapshot() -> Snapshot {
        let tps = totalGenerationTimeSeconds > 0 ? Double(tokensGenerated) / totalGenerationTimeSeconds : 0
        return Snapshot(
            requestsTotal: requestsTotal,
            requestsActive: requestsActive,
            tokensGenerated: tokensGenerated,
            avgTokensPerSec: tps,
            uptimeSeconds: Date().timeIntervalSince(startTime)
        )
    }
}



/// Recurrent (MambaCache) layer state captured after `position` prompt tokens, keyed by
/// layer index. Recurrent state cannot be rewound, so a hybrid prompt that diverges from a
/// cached one resumes from the last checkpoint before the divergence instead of from zero.
struct RecurrentCheckpoint {
    let position: Int
    let layers: [Int: [MLXArray]]
}

actor PromptCache {
    struct CachedState {
        let tokens: [Int]            // Full token sequence that generated this KV state
        let states: [[MLXArray]]     // Per-layer KV state arrays
        let metaStates: [[String]]   // Per-layer metadata
        /// Hybrid entries only: earlier recurrent states, ascending by position, each
        /// strictly before `tokens.count` (the entry's own state covers that one).
        var checkpoints: [RecurrentCheckpoint] = []
    }

    /// Most checkpoints kept per entry; each holds one small recurrent state per layer.
    static let maxCheckpoints = 4

    /// Most recently used first. Holds at most `maxEntries`.
    private var entries: [CachedState] = []
    private let maxEntries: Int
    private var hits: Int = 0
    private var misses: Int = 0

    init(maxEntries: Int = 1) { self.maxEntries = max(1, maxEntries) }

    /// How many trailing tokens of a saved prompt a newer prompt may drop or rewrite and
    /// still replace it (see `isSuperseded`).
    ///
    /// The generic save runs after the first decode token, so the prompt it saves ends with
    /// the generation prompt (`<|im_start|>assistant\n<think>\n`). Templates that re-render
    /// history (Qwen3 reasoning templates drop or rewrite it) and edits or regenerations of
    /// the last message make the next turn diverge from the previous prompt only in its
    /// last few tokens, so the old prompt is no longer an exact prefix even though it is
    /// the same conversation. 16 covers those generation prompts with room to spare.
    ///
    /// For a cache that can be rewound to any shorter prefix, replacing is bounded: the new
    /// entry holds the KV for the shared prefix, so any prompt that could have reused the
    /// old entry loses at most this many tokens of reuse, and the slot goes to something
    /// else instead of a near-duplicate. A state that cannot be rewound that way (recurrent
    /// layers, a sliding window that has already dropped tokens) has no such bound and is
    /// only replaced by an exact extension; `save` picks the rule.
    static let supersedeSlack = 16

    /// Length of the shared prefix of two token sequences.
    private static func commonPrefixLength(_ a: [Int], _ b: [Int]) -> Int {
        var n = 0
        for (x, y) in zip(a, b) {
            guard x == y else { break }
            n += 1
        }
        return n
    }

    /// Whether saving `new` makes the saved `old` redundant.
    ///
    /// An exact prefix always does. With `exactPrefixOnly` false (a cache that can be rewound
    /// to any shorter prefix) so does a near-prefix: `old` diverges from `new` in at most
    /// `supersedeSlack` trailing tokens, and what it shares with `new` outweighs what it does
    /// not. The second condition keeps entries that merely start alike apart: a zero-match
    /// entry is never removable, and a short one (a shared BOS or chat-template header) is
    /// not replaced by an unrelated prompt just because the whole entry is shorter than the
    /// slack. Two conversations that share only a system prompt both stay as long as each
    /// carries more than `supersedeSlack` tokens of its own.
    ///
    /// `exactPrefixOnly` is set when the new state cannot stand in for the old one on a
    /// partial match (see `canRewindToAnyPrefix`): recurrent (hybrid) snapshots are valid
    /// only at exactly `tokens.count` and consumed by `restoreExactPrefix`, and a wrapped
    /// ring buffer is rejected by `usableMatch` for any rewind past one token, so for them a
    /// near-prefix replacement would lose the whole hit, not a few tokens.
    static func isSuperseded(_ old: [Int], by new: [Int], exactPrefixOnly: Bool) -> Bool {
        if new.starts(with: old) { return true }
        if exactPrefixOnly { return false }
        let shared = commonPrefixLength(old, new)
        let stale = old.count - shared
        return stale <= supersedeSlack && shared > stale
    }

    /// Whether a sliding-window ring buffer has already dropped tokens (offset beyond its
    /// window). Such a ring can only be rewound by the one slot a full-match replay
    /// overwrites; anything deeper would leave the window pointing at evicted keys.
    private static func ringHasDroppedTokens(metaState meta: [String]) -> Bool {
        // RotatingKVCache.metaState: keep, maxSize, step, offset, idx, ...
        guard meta.count > 3, let maxSize = Int(meta[1]), let offset = Int(meta[3]) else {
            return false
        }
        return offset > maxSize
    }

    /// Whether a state saved from `cache` can be restored at any shorter prefix, so that it
    /// can stand in for a near-prefix entry it replaces: no recurrent layer, and no ring
    /// buffer that has dropped tokens. This is the same condition `usableMatch` applies when
    /// restoring.
    private static func canRewindToAnyPrefix(cache: [KVCache], metaStates: [[String]]) -> Bool {
        for (layer, meta) in zip(cache, metaStates) {
            if layer is MambaCache { return false }
            if layer is RotatingKVCache, ringHasDroppedTokens(metaState: meta) { return false }
        }
        return true
    }

    /// Save the full prompt token sequence and its KV state.
    /// IMPORTANT: We must eval() the state arrays immediately. The state getter may
    /// produce lazy computation graphs (e.g. TurboKV decode → reshape → concatenate).
    /// If not materialized now, those lazy references point to the live cache tensors
    /// which get overwritten by subsequent requests, causing stale data / SIGTRAP on restore.
    ///
    /// Recurrent (MambaCache) layers are refused unless `allowRecurrent` is set: their
    /// state is only valid if captured at exactly `tokens.count`, which the generic
    /// post-first-token save cannot guarantee. Only the hybrid path (which snapshots at
    /// a known boundary) passes true.
    ///
    /// `checkpoints` are the recurrent states captured while prefilling this prompt;
    /// `resumedFrom` is how many tokens a restore supplied, so the entry that supplied them
    /// passes its own checkpoints (and, for an exact hit, its end state) on to this one.
    func save(
        tokens: [Int], cache: [KVCache], allowRecurrent: Bool = false,
        checkpoints: [RecurrentCheckpoint] = [], resumedFrom: Int = 0
    ) {
        if !allowRecurrent, cache.contains(where: { $0 is MambaCache }) {
            return
        }
        // Nothing can restore an empty prompt, and it would only take a slot.
        guard !tokens.isEmpty else { return }
        let P = tokens.count
        // For attention KVCacheSimple layers, the state tensor is [B, H, T, D] with a
        // pre-allocated T that can exceed the actual prompt length P. If we store the
        // full over-sized buffer, restore()'s trim() by (cached.tokens.count - matchLen)
        // still leaves T - P slots of garbage beyond the valid prefix. Slice T to P at
        // save time so cached.tokens.count === cached state's T.
        let states: [[MLXArray]] = cache.map { layer -> [MLXArray] in
            let s = layer.state
            if layer is KVCacheSimple {
                return s.map { arr -> MLXArray in
                    guard arr.ndim >= 3 else { return arr }
                    let T = arr.dim(2)
                    if T > P { return arr[.ellipsis, ..<P, 0...] }
                    return detachedArray(arr)
                }
            }
            // RotatingKVCache hands out its live ring buffers, which later decode steps
            // overwrite in place; snapshot them.
            return s.map(detachedArray)
        }
        let metaStates = cache.map { $0.metaState }
        // Materialize all lazy MLX arrays so they survive cache mutations
        let allArrays = states.flatMap { $0 }
        if !allArrays.isEmpty {
            eval(allArrays)
        }
        // An entry the new one dominates goes: a conversation replaces its own previous turn
        // instead of filling the cache. Entries are homogeneous within a run (the generic
        // path refuses recurrent layers), so the new state's kind also describes the entries
        // being compared. The near-prefix rule needs a state that restores at any prefix.
        let exactPrefixOnly = allowRecurrent
            || !Self.canRewindToAnyPrefix(cache: cache, metaStates: metaStates)
        // Read the resumed-from entry before the removal below drops it.
        let carried = allowRecurrent
            ? inheritedCheckpoints(tokens: tokens, resumedFrom: resumedFrom, cache: cache) : []
        let merged = Self.mergedCheckpoints(carried + checkpoints, before: P)
        entries.removeAll {
            Self.isSuperseded($0.tokens, by: tokens, exactPrefixOnly: exactPrefixOnly)
        }
        entries.insert(
            CachedState(tokens: tokens, states: states, metaStates: metaStates, checkpoints: merged),
            at: 0)
        if entries.count > maxEntries { entries.removeLast(entries.count - maxEntries) }
    }

    /// Checkpoints of the entry a restore resumed from, up to `resumedFrom`, plus that
    /// entry's end state when the restore took all of it. Both are valid for `tokens`
    /// because they lie inside the prefix it shares with the entry.
    private func inheritedCheckpoints(
        tokens: [Int], resumedFrom: Int, cache: [KVCache]
    ) -> [RecurrentCheckpoint] {
        guard resumedFrom > 0,
              let source = entries.first(where: {
                  Self.commonPrefixLength($0.tokens, tokens) >= resumedFrom
                      && $0.states.count == cache.count
              })
        else { return [] }
        var inherited = source.checkpoints.filter { $0.position <= resumedFrom }
        if source.tokens.count == resumedFrom {
            var layers: [Int: [MLXArray]] = [:]
            for (i, layer) in cache.enumerated() where layer is MambaCache {
                layers[i] = source.states[i]
            }
            inherited.append(RecurrentCheckpoint(position: resumedFrom, layers: layers))
        }
        return inherited
    }

    /// Ascending, deduplicated checkpoints strictly before `end`, thinned to
    /// `maxCheckpoints`. The first (the anchor after the system prompt) and the newest are
    /// kept; otherwise the checkpoint closest to a neighbour goes, so the spread stays even.
    static func mergedCheckpoints(_ all: [RecurrentCheckpoint], before end: Int) -> [RecurrentCheckpoint] {
        var out: [RecurrentCheckpoint] = []
        for cp in all.sorted(by: { $0.position < $1.position })
        where cp.position > 0 && cp.position < end && cp.position != out.last?.position {
            out.append(cp)
        }
        while out.count > maxCheckpoints {
            let drop = (1..<out.count - 1).min {
                Self.gap(out, $0) < Self.gap(out, $1)
            } ?? 1
            out.remove(at: drop)
        }
        return out
    }

    private static func gap(_ cps: [RecurrentCheckpoint], _ i: Int) -> Int {
        min(cps[i].position - cps[i - 1].position, cps[i + 1].position - cps[i].position)
    }

    /// Drop cached entries under memory pressure: all of them, or all but the most recent.
    /// Returns how many entries were dropped.
    @discardableResult
    func evict(keepMostRecent: Bool) -> Int {
        let keep = keepMostRecent ? 1 : 0
        let dropped = max(0, entries.count - keep)
        if dropped > 0 { entries.removeLast(dropped) }
        return dropped
    }

    /// Find the cached entry with the longest usable common prefix with `newTokens`.
    /// Restores matched KV state, trims any excess — mirrors llama-server behaviour.
    /// Returns the number of matched tokens, or nil on a complete miss.
    func restore(newTokens: [Int], into cache: [KVCache]) -> Int? {
        // MambaCache/RNN states cannot be arbitrarily rolled back or safely saved
        // after the fact without exact sequence-boundary synchronization.
        // Disable prompt caching entirely for hybrid models (e.g. Qwen3Next).
        if cache.contains(where: { $0 is MambaCache }) {
            misses += 1
            return nil
        }

        // ── Recurrent-layer safety gate ──
        // MambaCache (and other recurrent caches) store a 2-D hidden state with no
        // T dimension, so the dim(2) read below would crash. Hybrid Mamba/attention
        // models (Qwen-Next, Mamba-2, etc.) can't be safely prefix-restored because
        // the recurrent hidden state was computed over the WHOLE previous sequence
        // and there is no trim(excess) operator for it. Treat any cache containing
        // a recurrent layer as a miss before we touch anything.
        let hasRecurrentLayer = cache.contains { layer in
            !(layer is KVCacheSimple) && !(String(describing: type(of: layer)).contains("Rotating"))
        }
        if hasRecurrentLayer {
            misses += 1
            return nil
        }
        var best: (index: Int, matchLen: Int)?
        for (i, entry) in entries.enumerated() {
            if let m = usableMatch(entry, newTokens: newTokens, cache: cache),
               m > (best?.matchLen ?? 0)
            {
                best = (i, m)
            }
        }
        guard let (index, matchLen) = best else {
            misses += 1
            return nil
        }
        let cached = entries.remove(at: index)
        entries.insert(cached, at: 0)
        let excess = cached.tokens.count - matchLen
        // Safe to restore: trim won't corrupt any layer. Detach so decode steps on the
        // live cache cannot write through into the saved snapshot.
        for i in 0..<min(cache.count, cached.states.count) {
            var layer = cache[i]
            layer.state = cached.states[i].map(detachedArray)
            layer.metaState = cached.metaStates[i]
        }
        if excess > 0 {
            for layer in cache { layer.trim(excess) }
        }
        hits += 1
        print("[SwiftLM] \u{1F5C2} Prompt cache HIT: \(matchLen)/\(newTokens.count) tokens reused (\(excess > 0 ? "partial" : "full") match)")
        return matchLen
    }

    /// Length of the common prefix between `entry` and `newTokens`, or nil when restoring
    /// that entry into `cache` and trimming the excess would corrupt a layer.
    private func usableMatch(_ entry: CachedState, newTokens: [Int], cache: [KVCache]) -> Int? {
        guard !entry.tokens.isEmpty else { return nil }
        let matchLen = Self.commonPrefixLength(entry.tokens, newTokens)
        guard matchLen > 0 else { return nil }
        // Pre-flight safety check: compute the minimum sequence length across
        // all cached layers. Sliding-window layers (RotatingKVCache) store far
        // fewer tokens than the full prompt (e.g. 1440 vs 5537). If the trim
        // would zero-out any layer, bail BEFORE touching the live cache.
        let excess = entry.tokens.count - matchLen
        if excess > 0 {
            // The state getter stores keys as the first element: [B, H, T, D]
            // dim(2) = T = the number of cached tokens for that layer.
            let minCachedSeqLen = entry.states.map { arrays -> Int in
                guard let firstArray = arrays.first, firstArray.ndim >= 3 else { return 0 }
                return firstArray.dim(2)
            }.min() ?? 0
            if excess >= minCachedSeqLen { return nil }
        }
        // A ring buffer that has evicted tokens (offset > maxSize) cannot be rewound by
        // more than the one slot a full-match replay overwrites: trim(n >= 2) would leave
        // the window pointing at evicted keys. Treat that as a miss.
        let replayExtra = matchLen >= newTokens.count ? 1 : 0
        for i in 0..<min(cache.count, entry.states.count) where cache[i] is RotatingKVCache {
            if Self.ringHasDroppedTokens(metaState: entry.metaStates[i]), excess + replayExtra > 1 {
                return nil
            }
        }
        return matchLen
    }

    /// Hybrid-model restore. Recurrent state cannot be trimmed, only resumed, so a cached
    /// sequence is reusable only if it is an exact prefix of `newTokens` no longer than
    /// `limit`, or (when the prompt diverges from it) if it holds a recurrent checkpoint at
    /// or before the divergence and the attention layers can be rewound to that point. The
    /// entry that resumes the most tokens wins. Returns the resumed length (tokens now in
    /// `cache`), or nil on a miss.
    func restoreExactPrefix(newTokens: [Int], limit: Int, into cache: [KVCache]) -> Int? {
        var best: (index: Int, length: Int, checkpoint: RecurrentCheckpoint?)?
        for (i, e) in entries.enumerated() {
            guard let r = hybridResumePoint(e, newTokens: newTokens, limit: limit, cache: cache),
                  r.length > (best?.length ?? 0)
            else { continue }
            best = (i, r.length, r.checkpoint)
        }
        guard let (index, length, checkpoint) = best else {
            misses += 1
            return nil
        }
        let cached = entries.remove(at: index)
        entries.insert(cached, at: 0)
        for (i, layer) in cache.enumerated() {
            var layer = layer
            layer.state = cached.states[i].map(detachedArray)
            // ArraysCache's metaState setter traps; it carries no metadata to restore.
            if !(layer is MambaCache) { layer.metaState = cached.metaStates[i] }
        }
        if let checkpoint {
            // Recurrent layers jump back to the checkpoint; attention layers drop the
            // positions after it (`hybridResumePoint` checked they can).
            for (i, state) in checkpoint.layers {
                var layer = cache[i]
                layer.state = state.map(detachedArray)
            }
            for layer in cache where !(layer is MambaCache) {
                layer.trim(cached.tokens.count - length)
            }
        }
        hits += 1
        print("[SwiftLM] \u{1F5C2} Prompt cache HIT (hybrid): \(length)/\(newTokens.count) tokens reused"
            + (checkpoint == nil ? "" : " (checkpoint of \(cached.tokens.count))"))
        return length
    }

    /// How many tokens of `entry` a hybrid restore can resume, and the checkpoint to
    /// resume from when that is short of the whole entry. Nil when it cannot.
    private func hybridResumePoint(
        _ entry: CachedState, newTokens: [Int], limit: Int, cache: [KVCache]
    ) -> (length: Int, checkpoint: RecurrentCheckpoint?)? {
        guard !entry.tokens.isEmpty, entry.states.count == cache.count else { return nil }
        if entry.tokens.count <= limit, newTokens.starts(with: entry.tokens) {
            return (entry.tokens.count, nil)
        }
        // Diverged (or longer than `limit`): the newest checkpoint inside the shared prefix.
        let reach = min(Self.commonPrefixLength(entry.tokens, newTokens), limit)
        guard let cp = entry.checkpoints.last(where: { $0.position <= reach }),
              canRewindAttention(entry, cache: cache)
        else { return nil }
        return (cp.position, cp)
    }

    /// Whether every non-recurrent layer of `entry` can be trimmed exactly: a plain KV
    /// cache always can; a sliding-window ring only until it fills (the same predicate as
    /// `RotatingKVCache.isTrimmable(after:)`, read from the saved metaState because the
    /// live cache has not been restored yet).
    private func canRewindAttention(_ entry: CachedState, cache: [KVCache]) -> Bool {
        for (i, layer) in cache.enumerated() {
            if layer is MambaCache || type(of: layer) == KVCacheSimple.self { continue }
            guard layer is RotatingKVCache, entry.metaStates[i].count > 3,
                  let maxSize = Int(entry.metaStates[i][1]), let offset = Int(entry.metaStates[i][3]),
                  offset < maxSize
            else { return false }
        }
        return true
    }

    func stats() -> (hits: Int, misses: Int) { (hits, misses) }
}

/// Where a hybrid (recurrent + attention) model's prompt cache may snapshot: the index
/// of the last `<|im_start|>`, i.e. the start of the turn being generated.
///
/// Everything before it is history that the next agent request re-renders identically.
/// The generation prompt after it (`assistant\n<think>…`) is not always a prefix of
/// its own re-rendered form. Returns nil when the model is not hybrid, the template is
/// not ChatML, or there is no history to cache.
///
/// The attention layers may be KVCacheSimple or, under `--ctx-size`, RotatingKVCache.
/// A ring is safe here even once it has wrapped: this path never trims, it restores the
/// exact snapshot taken at the boundary, and the ring's state + metaState round-trip it.
func hybridCacheBoundary(promptTokens: [Int], imStartId: Int?, cache: [KVCache]) -> Int? {
    guard let imStartId,
          cache.contains(where: { $0 is MambaCache }),
          cache.allSatisfy({
              $0 is MambaCache || type(of: $0) == KVCacheSimple.self
                  || type(of: $0) == RotatingKVCache.self
          }),
          let boundary = promptTokens.lastIndex(of: imStartId), boundary > 0
    else { return nil }
    return boundary
}

/// Prompt positions at which a hybrid prefill from `start` to `boundary` should snapshot
/// its recurrent state: turn starts, so a later prompt that edits history shares a prefix
/// that ends on a turn boundary. A cold prefill (`start == 0`) first takes the turn after
/// the system prompt (the anchor, which survives every later edit to the conversation);
/// after that, a turn start only once `minGap` tokens have passed since the last snapshot
/// (the resume point counts as one), which bounds how much an edit has to re-prefill.
func hybridCheckpointPositions(
    promptTokens: [Int], imStartId: Int?, start: Int, boundary: Int, minGap: Int = 2048
) -> [Int] {
    guard let imStartId else { return [] }
    let turnStarts = promptTokens.indices.filter { promptTokens[$0] == imStartId }
    var positions: [Int] = []
    var last = start
    if start == 0, turnStarts.count > 1, turnStarts[1] < boundary {
        positions.append(turnStarts[1])
        last = turnStarts[1]
    }
    for i in turnStarts where i > last && i < boundary && i - last >= minGap {
        positions.append(i)
        last = i
    }
    return positions
}

/// Detached, evaluated copy of every recurrent layer's state, keyed by layer index. The
/// live arrays are overwritten by the next prefill segment, so they must not be shared.
func recurrentSnapshot(_ cache: [KVCache]) -> [Int: [MLXArray]] {
    var layers: [Int: [MLXArray]] = [:]
    for (i, layer) in cache.enumerated() where layer is MambaCache {
        layers[i] = layer.state.map(detachedArray)
    }
    eval(layers.values.flatMap { $0 })
    return layers
}

/// Copy-on-write snapshot of a cache state array. RotatingKVCache (and the KVCacheSimple
/// setter) update their buffers in place, which would otherwise write through into a
/// saved or restored snapshot that shares them.
func detachedArray(_ a: MLXArray) -> MLXArray {
    a.ndim == 0 ? a : a[0...]
}

/// Slice `text` along the sequence axis, keeping its rank and slicing the mask with it.
/// VLM processors return `[1, T]` tokens, where an axis-0 slice would cut the batch axis.
func sliceText(_ text: LMInput.Text, from start: Int, to end: Int? = nil) -> LMInput.Text {
    let stop = end ?? text.tokens.dim(-1)
    return text.tokens.ndim >= 2 ? text[0..., start ..< stop] : text[start ..< stop]
}

/// Whether `model` is a Qwen3.5/3.6 vision-language load whose text-only requests can resume
/// from the hybrid prompt cache. The exact classes only: subclasses with their own forward
/// have not been verified.
func isQwenHybridVLM(_ model: any LanguageModel) -> Bool {
    type(of: model) == MLXVLM.Qwen35.self || type(of: model) == MLXVLM.Qwen35MoE.self
}

/// The model state that continues a cached text-only prefix on those loads. Without images
/// the M-RoPE position delta is always zero, so it is rebuilt here instead of being cached.
func textOnlyContinuationState() -> LMOutput.State {
    var state = LMOutput.State()
    state[LMOutput.Key<MLXArray>("qwen35.ropeDeltas")] = MLXArray.zeros([1, 1], type: Int32.self)
    return state
}

/// Brings `cache` to `boundary` for a hybrid prompt: restores the longest usable cached
/// prefix, prefills the rest in segments (snapshotting the recurrent layers between them, so
/// a later prompt that edits earlier history can resume from the last snapshot before the
/// edit instead of from zero) and saves the result. `state` is handed to every segment.
func prefillHybridPrompt(
    text: LMInput.Text, promptTokens: [Int], boundary: Int, imStartId: Int?,
    model: any LanguageModel, cache: [KVCache], parameters: GenerateParameters,
    state: LMOutput.State?, promptCache: PromptCache
) async throws {
    let start = await promptCache.restoreExactPrefix(
        newTokens: promptTokens, limit: boundary, into: cache) ?? 0
    guard start < boundary else { return }
    // TokenIterator.init prefills its input into `cache` (same chunking and SSD-streaming
    // error handling as a cold prefill), then samples one token without feeding it back,
    // so the cache ends at exactly its input's end.
    let cuts = hybridCheckpointPositions(
        promptTokens: promptTokens, imStartId: imStartId, start: start, boundary: boundary)
    var checkpoints: [RecurrentCheckpoint] = []
    var from = start
    for stop in cuts + [boundary] {
        _ = try TokenIterator(
            input: LMInput(text: sliceText(text, from: from, to: stop)),
            model: model, cache: cache, state: state, parameters: parameters)
        if stop < boundary {
            checkpoints.append(
                RecurrentCheckpoint(position: stop, layers: recurrentSnapshot(cache)))
        }
        from = stop
    }
    await promptCache.save(
        tokens: Array(promptTokens[..<boundary]), cache: cache, allowRecurrent: true,
        checkpoints: checkpoints, resumedFrom: start)
}

/// Whether the prompt cache must be bypassed for a request.
///
/// VLM/Omni loads are skipped unless their text-only prefix can be continued: Gemma 4's path
/// is stateless, and Qwen3.5 on the hybrid path gets its state back from
/// `textOnlyContinuationState`. Other VLMs need state that the cache does not store.
func shouldSkipPromptCache(
    isMultimodalRequest: Bool, kvBitsSet: Bool, isVLM: Bool, vlmTextCacheSafe: Bool
) -> Bool {
    isMultimodalRequest || kvBitsSet || (isVLM && !vlmTextCacheSafe)
}

/// Where a cache containing sliding-window (RotatingKVCache) layers may snapshot: the
/// start of the turn being generated (last `<|turn>` / `<|im_start|>`), else the end of
/// the prompt. Ring buffers have to be saved synchronously at a known length — after the
/// first decode token the window has already moved on.
func rotatingCacheBoundary(promptTokens: [Int], turnStartIds: [Int?]) -> Int {
    let ids = Set(turnStartIds.compactMap { $0 })
    if let b = promptTokens.lastIndex(where: { ids.contains($0) }), b > 0 { return b }
    return promptTokens.count
}

// ── Request Body Extraction ──────────────────────────────────────────────────

func collectBody(_ request: Request) async throws -> Data {
    var bodyBuffer = try await request.body.collect(upTo: 100 * 1024 * 1024)
    let bodyBytes = bodyBuffer.readBytes(length: bodyBuffer.readableBytes) ?? []
    return Data(bodyBytes)
}

/// The end-of-sequence set the standard path stops on (`buildStopTokenIds` in
/// mlx-swift-lm): the configuration's ids, the tokenizer's EOS and the extra EOS tokens
/// resolved through the tokenizer. DFlash takes it as a list.
func stopTokenIDs(
    eosTokenIDs: Set<Int>, tokenizerEOS: Int?, extraEOSTokens: Set<String>,
    tokenID: (String) -> Int?
) -> [Int] {
    var ids = eosTokenIDs
    if let tokenizerEOS { ids.insert(tokenizerEOS) }
    for token in extraEOSTokens {
        if let id = tokenID(token) { ids.insert(id) }
    }
    return ids.sorted()
}

/// Bridges a DFlash event stream to the `Generation` stream the handlers consume.
///
/// When the consumer stops early — a text-level stop sequence, a client disconnect — the
/// returned stream is torn down, which cancels the bridge task; that ends the DFlash
/// stream and, through its own `onTermination`, the DFlash generation task. Before this
/// the bridge was a bare `Task` nobody cancelled, so the DFlash loop ran on to
/// `max_tokens` after the response had ended and the next request's generation
/// overlapped it (#224).
///
/// Every token goes through `handler`, the same `TokenLoopHandler` the standard path
/// runs its tokens through, so a tool call, a rejected tool call and the model's own
/// stop strings come out the same under `--dflash`. With a bare detokenizer here, a
/// tool call reached the client as plain text. `stopTokenIDs` are the ids DFlash itself
/// stops on; the handler sees them through `onStopToken`, as in the standard loop.
func dflashGenerationStream<Handler: TokenLoopHandler>(
    _ events: AsyncStream<DFlashEvent>,
    tokenLimit: Int,
    stopTokenIDs: Set<Int>,
    handler: Handler
) -> AsyncStream<Generation> where Handler.Output == Generation {
    AsyncStream<Generation> { continuation in
        let bridge = Task { [handler] in
            var handler = handler
            let emit: (sending Generation) -> Bool = { continuation.yield($0); return true }
            let started = Date()
            var promptTokenCount = 0
            var prefillSeconds = 0.0
            var generated = 0
            for await event in events {
                if Task.isCancelled { break }
                switch event {
                case .prefill(let count, let prefillUs):
                    promptTokenCount = count
                    prefillSeconds = prefillUs / 1_000_000.0
                case .prefillProgress(let tokensProcessed, let tokensTotal):
                    forwardPrefillProgress(tokensProcessed, tokensTotal)
                case .token(let tokenID, let generatedTokens, _, _):
                    generated = generatedTokens
                    // A stop id ends the generation whatever the handler answers, as on the
                    // standard path (Evaluate.swift breaks out on any stop id). Otherwise the
                    // committed tokens after it, from the same DFlash block, kept flowing (#265).
                    let isStop = stopTokenIDs.contains(tokenID)
                    let disposition = isStop
                        ? handler.onStopToken(tokenID, logProbabilities: nil, emit: emit)
                        : handler.onToken(tokenID, logProbabilities: nil, emit: emit)
                    if case .more = disposition, !isStop { continue }
                    // The handler ended the generation (one of the model's stop strings):
                    // flush it and close with the counts so far, then cancel this task so
                    // the next wait on `events` cancels the DFlash stream and its producer
                    // stops computing (#224), instead of running on to max_tokens.
                    _ = handler.onGenerationEnd(emit: emit)
                    continuation.yield(handler.infoEvent(GenerateCompletionInfo(
                        promptTokenCount: promptTokenCount,
                        generationTokenCount: generated,
                        promptTime: prefillSeconds,
                        generationTime: max(0, Date().timeIntervalSince(started) - prefillSeconds),
                        stopReason: .stop
                    )))
                    withUnsafeCurrentTask { $0?.cancel() }
                case .summary(let summary):
                    print("[SwiftLM] DFlash summary: \(summary.generationTokens) tokens, \(String(format: "%.1f", summary.tokensPerSecond)) tok/s, acceptance=\(String(format: "%.1f%%", summary.acceptanceRatio * 100)), \(summary.cyclesCompleted) cycles")
                    // Text the handler is still holding (a tag it was watching) goes out
                    // before the end of the generation is announced.
                    _ = handler.onGenerationEnd(emit: emit)
                    // The SSE/non-streaming handlers emit finish_reason, usage and
                    // `[DONE]` from `.info`. Without it, a DFlash run that ends on EOS
                    // or max_tokens (rather than a textual stop sequence) closes the
                    // stream with no `[DONE]` sentinel.
                    let prefillSec = summary.phaseTimingsUs.prefill / 1_000_000.0
                    continuation.yield(handler.infoEvent(GenerateCompletionInfo(
                        promptTokenCount: summary.promptTokenCount,
                        generationTokenCount: summary.generationTokens,
                        promptTime: prefillSec,
                        generationTime: summary.elapsedUs / 1_000_000.0 - prefillSec,
                        stopReason: summary.generationTokens >= tokenLimit ? .length : .stop
                    )))
                }
            }
            continuation.finish()
        }
        continuation.onTermination = { _ in bridge.cancel() }
    }
}

// ── Chat Completions Handler ─────────────────────────────────────────────────

func handleChatCompletion(
    request: Request,
    bodyData: Data,
    config: ServerConfig,
    container: ModelContainer,
    semaphore: AsyncSemaphore,
    stats: ServerStats,
    promptCache: PromptCache,
    draftModelRef: DraftModelRef? = nil,
    numDraftTokens: Int = 4,
    dflashModel: DFlashDraftModel? = nil,
    dflashBlockSize: Int? = nil,
    dflashTargetModel: (any DFlashTargetModel)? = nil,
    mtpAssistant: (any DualModelMTP)? = nil,
    channel: (any Channel)? = nil
) async throws -> Response {
    let chatReq: ChatCompletionRequest
    do {
        chatReq = try JSONDecoder().decode(ChatCompletionRequest.self, from: bodyData)
    } catch let error as DecodingError {
        return invalidRequestResponse(error)
    }
    let isStream = chatReq.stream ?? false
    let jsonMode = chatReq.responseFormat?.type == "json_object"
    let emitPrefillProgress = prefillProgressEnabled(in: request)

    // ── Merge per-request overrides with CLI defaults ──
    let tokenLimit = chatReq.maxTokens ?? chatReq.maxCompletionTokens ?? config.maxTokens
    let temperature = chatReq.temperature.map(Float.init) ?? config.temp
    let topP = chatReq.topP.map(Float.init) ?? config.topP
    let topK = chatReq.topK ?? config.topK ?? 50
    let minP = chatReq.minP.map(Float.init) ?? config.minP ?? 0.0
    let repeatPenalty = chatReq.repetitionPenalty.map(Float.init) ?? config.repeatPenalty
    let stopSequences = (chatReq.stop?.values ?? []) + ["<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<turn|>", "<|tool_response|>"]
    let includeUsage = chatReq.streamOptions?.includeUsage ?? false

    // Log extra sampling params if provided (accepted for API compat, not all are used)
    if chatReq.frequencyPenalty != nil || chatReq.presencePenalty != nil {
        // These are accepted but may not affect generation if MLX doesn't support them
    }

    // ── Validate kv_bits: only nil, 4, and 8 are supported ──
    if let kb = chatReq.kvBits, kb != 4 && kb != 8 {
        let errBody = "{\"error\":{\"message\":\"Invalid kv_bits value \(kb). Supported values are 4 and 8.\",\"type\":\"invalid_request_error\",\"code\":\"invalid_kv_bits\"}}"
        return Response(
            status: .badRequest,
            headers: jsonHeaders(),
            body: .init(byteBuffer: ByteBuffer(string: errBody))
        )
    }

    // ── chat_template_kwargs cannot replace what the server hands the template itself ──
    if let name = reservedTemplateKwarg(in: chatReq.chatTemplateKwargs) {
        let errBody = "{\"error\":{\"message\":\"'chat_template_kwargs.\(name)' is set by the server and cannot be overridden.\",\"type\":\"invalid_request_error\",\"param\":\"chat_template_kwargs.\(name)\"}}"
        return Response(
            status: .badRequest,
            headers: jsonHeaders(),
            body: .init(byteBuffer: ByteBuffer(string: errBody))
        )
    }

    // ── chat_template_kwargs is free-form JSON, but enable_thinking stays a boolean ──
    // It decides the precedence below, so a string or a number there is a client error,
    // answered the way the whole field used to be answered before it took other types.
    if let raw = chatReq.chatTemplateKwargs?["enable_thinking"], !(raw.value is Bool) {
        let errBody = "{\"error\":{\"message\":\"Invalid type for 'chat_template_kwargs.enable_thinking': expected a boolean.\",\"type\":\"invalid_request_error\",\"param\":\"chat_template_kwargs.enable_thinking\"}}"
        return Response(
            status: .badRequest,
            headers: jsonHeaders(),
            body: .init(byteBuffer: ByteBuffer(string: errBody))
        )
    }

    var generateParams = GenerateParameters(
        maxTokens: tokenLimit,
        maxKVSize: config.ctxSize,
        kvBits: chatReq.kvBits,
        temperature: temperature,
        topP: topP,
        topK: topK,
        minP: minP,
        repetitionPenalty: repeatPenalty,
        prefillStepSize: config.prefillSize
    )
    generateParams.prefill.progress = forwardPrefillProgress
    // ── Seed ──
    // The samplers draw from their own RandomState, which only `GenerateParameters.seed`
    // seeds; seeding the global generator alone left the request's `seed` without any
    // effect (#219). The global generator is still seeded for the paths that call
    // MLXRandom directly.
    let seed = samplingSeed(chatReq.seed)
    generateParams.seed = seed
    if let seed { MLXRandom.seed(seed) }
    // Disable cross-dialect recovery: it treats unformatted mentions of other dialects'
    // markers (e.g. `[TOOL_CALLS]` in prose) as incomplete tool calls and drops the rest
    // of the message. Schema typing and declared-tool authorization still apply.
    generateParams.toolCallPolicy = chatToolCallPolicy
    let params = generateParams

    // ── Parse messages with multipart content support (for VLM images) ──
    var chatMessages: [Chat.Message] = []
    var systemPromptText = ""
    for msg in chatReq.messages {
        let chatMsg = msg.toChatMessage()
        chatMessages.append(chatMsg)
        if chatMsg.role == .system {
            systemPromptText += chatMsg.content
        }
    }

    // ── JSON mode: inject system prompt for JSON output ──
    if jsonMode {
        let jsonStr = "You must respond with valid JSON only. No markdown code fences, no explanation text, no preamble. Output raw JSON."
        if !chatMessages.isEmpty && chatMessages[0].role == .system {
            chatMessages[0].content += "\n\n" + jsonStr
        } else {
            chatMessages.insert(.system(jsonStr), at: 0)
        }
        systemPromptText = "JSON_MODE:" + systemPromptText
    }

    // `tool_choice` decides which of the request's tools the model gets to see.
    let offeredTools: [ChatCompletionRequest.ToolDef]?
    do {
        offeredTools = try chatReq.offeredTools()
    } catch let error as DecodingError {
        return invalidRequestResponse(error)
    }
    if chatReq.toolChoice == .required {
        // Nothing here can force a call yet. Say so in the log instead of staying silent.
        print("[SwiftLM] tool_choice \"required\" is not enforced, handling it as \"auto\"")
    }

    // Convert OpenAI tools format → [String: any Sendable] for UserInput
    let toolSpecs: [[String: any Sendable]]? = offeredTools?.map { tool in
        var spec: [String: any Sendable] = ["type": tool.type]
        var fn: [String: any Sendable] = ["name": tool.function.name]
        if let desc = tool.function.description { fn["description"] = desc }
        if let params = tool.function.parameters {
            fn["parameters"] = params.mapValues { $0.value }
        }
        spec["function"] = fn
        return spec
    }

    // ── Acquire slot (concurrency limiter) ──
    let slot = try await acquireGenerationSlot(semaphore: semaphore, stats: stats, channel: channel)
    let genStart = Date()

    // Pass enable_thinking to the Jinja chat template via additionalContext.
    var enableThinking = resolveThinking(
        topLevel: chatReq.enableThinking,
        kwarg: chatReq.chatTemplateKwargs?["enable_thinking"]?.value as? Bool,
        serverFlag: config.thinking)

    // Workaround for Gemma-4 Tool-Call bug (Resolves https://github.com/SharpAI/SwiftLM/issues/69)
    // If tools are present, the Gemma-4 Jinja template appends an anti-thinking prefix
    // (`<|channel>thought\n<channel|>`) when enable_thinking=false. This forcibly suppresses
    // the reasoning channel, flattening the first-token output distribution at the `<|tool_call>`
    // vs `text` decision point, resulting in complete failure (garbage tokens, Korean repeats,
    // or ignoring tools entirely) on vague requests.
    //
    // Fix: Unconditionally enable the thinking channel when tools are provided, giving the
    // Gemma-4 router time to process the system prompt before deciding to emit a tool_call.
    //
    // Coverage details:
    // - Tested Model: `mlx-community/gemma-4-26b-a4b-it-4bit`
    // - Verification: Verified via `run_benchmark.sh` (Test 8) using dynamic `tool_call` regression mapping.
    //                 The test covers vague query fallback (graceful TEXT handling bypassing degeneration)
    //                 and explicit query execution (driven via structured System Prompt conditioning).
    // - Known Limitations: While this logic repairs expected 4-bit decoding structures, evaluating at
    //                    zero-temperature (`temp=0.0`) without active repetition penalties can inherently 
    //                    induce repeating loop failure vectors beyond the purview of this fix.
    if chatReq.enableThinking == nil,
       chatReq.chatTemplateKwargs?["enable_thinking"] == nil,
       toolSpecs?.isEmpty == false,
       await container.configuration.toolCallFormat == .gemma4
    {
        enableThinking = true
    }

    // The Jinja template evaluates `not enable_thinking | default(false)`. If we pass nil instead of
    // true, it evaluates to false and still breaks. We MUST explicitly pass the boolean.
    let templateContext = chatTemplateContext(
        kwargs: chatReq.chatTemplateKwargs, enableThinking: enableThinking)
    let userInput = UserInput(chat: chatMessages, tools: toolSpecs, additionalContext: templateContext)
    print("[Server Debug] Created UserInput with \(userInput.images.count) images and \(userInput.audios.count) audio inputs.")
    let lmInput = try await container.prepare(input: userInput)

    // ── Prompt caching: full token sequence for prefix matching ──
    let promptTokenCount = lmInput.text.tokens.size
    if let rejection = await rejectLongPrompt(
        promptTokens: promptTokenCount, limit: config.maxPromptTokens, slot: slot, stats: stats)
    {
        return rejection
    }
    let promptTokens = lmInput.text.tokens.asArray(Int.self)

    // ── Reasoning budget: per-request `thinking_budget` wins over `--thinking-budget` ──
    let budgetComponents: GenerationComponents?
    do {
        budgetComponents = try thinkingBudgetComponents(
            budget: chatReq.thinkingBudget ?? config.thinkingBudget, enableThinking: enableThinking,
            reasoning: await container.configuration.reasoningConfig,
            tokenizer: await container.tokenizer, parameters: params)
    } catch let error as ThinkingBudgetError {
        print("srv  slot_reject: id 0 | thinking budget: \(error.errorDescription ?? "invalid")")
        await slot.finishStats(fallback: stats)
        slot.release()
        return Response(
            status: .badRequest, headers: jsonHeaders(),
            body: .init(byteBuffer: ByteBuffer(string: thinkingBudgetErrorBody(error))))
    }
    let genComponents = budgetComponents ?? GenerationComponents()
    if budgetComponents != nil, draftModelRef != nil || config.mtp || dflashModel != nil {
        print("[SwiftLM] Warning: the thinking budget is not applied with speculative, MTP or DFlash decoding.")
    }

    // ── Issue #108: does the template leave the thinking block open? ──
    // Qwen3/3.5/3.6 templates append `<think>\n` to the generation prompt when
    // enable_thinking is true, so the model emits reasoning with no opening tag of
    // its own and the parser would misfile all of it as response content. Decoding
    // the prompt tail detects this without hard-coding any particular template:
    // 32 tokens comfortably covers the trailing `<|im_start|>assistant\n<think>\n`
    // while keeping the decode negligible.
    let thinkingPreOpened: Bool
    if enableThinking {
        let tail = await container.tokenizer.decode(tokenIds: Array(promptTokens.suffix(32)), skipSpecialTokens: false)
        thinkingPreOpened = ThinkingStateTracker.opensUnclosedThinkingBlock(tail)
        if thinkingPreOpened {
            print("[SwiftLM] Chat template pre-opened the thinking block — parsing output as reasoning until the closing tag.")
        }
    } else {
        thinkingPreOpened = false
    }

    // llama-server style: announce prefill start
    print("srv  slot_launch: id 0 | prompt=\(promptTokenCount)t | thinking=\(enableThinking) | prefilling...")
    fflush(stdout)
    let prefillStart = Date()

    let modelId = config.modelId

    // ── Generation start (deferred for streaming) ──
    // For streaming responses this closure runs inside the SSE consumer task
    // AFTER the response headers are on the wire, so a long prefill cannot
    // leave the client staring at a silent connection (client idle-timeout →
    // ECONNRESET → retry with an ever-grown payload). Non-streaming awaits it
    // inline, exactly as before. (Body indentation intentionally unchanged.)
    let startGeneration: () async throws -> (AsyncStream<Generation>, (() async -> Void)?) = {
    // ── DFlash block-diffusion speculative decoding ──
    // When --dflash is enabled and both DFlash draft model and target model conform
    // to DFlashTargetModel, we use DFlashRuntime.generate instead of the standard path.
    if let dflashDraft = dflashModel, let targetModel = dflashTargetModel {
        print("[SwiftLM] ⚡ DFlash block-diffusion speculative decoding active")
        print("[SwiftLM] Using speculative decoding: DFlash block-diffusion mode active")
        fflush(stdout)
        // Convert DFlashEvent stream to Generation stream with proper streaming detokenizer
        let dflashTokenizer = await container.tokenizer
        let dflashConfiguration = await container.configuration
        // The token handler the standard path uses (`chatGenerateStream` builds the same
        // one): it turns the model's tool-call protocol into `.toolCall` events, shields
        // inline thinking spans from `ToolCallProcessor` while preserving `<think>`/`</think>`
        // tags for the server's stop checks and thinking splitters, and honours the model's
        // stop strings.
        let dflashHandler = makeChatTokenLoopHandler(
            tokenizer: dflashTokenizer,
            configuration: dflashConfiguration,
            tools: toolSpecs,
            toolCallPolicy: params.toolCallPolicy,
            enableThinking: enableThinking,
            thinkingPreOpened: thinkingPreOpened)
        // The end-of-sequence set the standard path stops on. Without it DFlash ran
        // to max_tokens past `<|im_end|>` (#224). The handler may add ids of its own,
        // as it does in the standard loop.
        let dflashStopTokenIDs = Set(stopTokenIDs(
            eosTokenIDs: dflashConfiguration.eosTokenIds,
            tokenizerEOS: dflashTokenizer.eosTokenId,
            extraEOSTokens: dflashConfiguration.extraEOSTokens,
            tokenID: dflashTokenizer.convertTokenToId)
        ).union(dflashHandler.additionalStopTokenIDs)
        let dflashStream = DFlashRuntime.generate(
            targetModel: targetModel,
            draftModel: dflashDraft,
            promptTokens: promptTokens,
            maxNewTokens: tokenLimit,
            blockTokens: dflashBlockSize,
            stopTokenIDs: Array(dflashStopTokenIDs)
        )
        let genStream = dflashGenerationStream(
            dflashStream, tokenLimit: tokenLimit, stopTokenIDs: dflashStopTokenIDs,
            handler: dflashHandler)

        return (genStream, nil)
    }

    // ── Cache-aware generation (standard path) ──
    let (stream, onPrefillDone) = try await container.perform { context -> (AsyncStream<Generation>, (() async -> Void)?) in
        // Thinking stays inline: `chatGenerateStream` uses `ChatTokenLoopHandler` so
        // non-framed thinking spans bypass `ToolCallProcessor` (preventing stray backticks
        // inside pre-opened `<think>` from swallowing tool calls) while keeping `<think>` /
        // `</think>` inline in `.chunk` for client stop sequences, `ThinkingStateTracker`,
        // and `extractThinkingBlock`, and forwarding `tools` across all cache/draft/MTP paths.
        let cache = try context.model.newCache(parameters: params)

        // ── TurboQuant: enable 3-bit KV compression on every KVCacheSimple layer ──
        // This compresses cache history older than 8192 tokens into 3.5-bit Polar+QJL
        // form, halving KV RAM for long-context (100k+) requests.
        if config.turboKV {
            var enabledLayers = 0
            for layer in cache {
                if let simple = layer as? KVCacheSimple {
                    simple.turboQuantEnabled = true
                    enabledLayers += 1
                }
            }
            if enabledLayers == 0 && !TurboKVNotice.warnedNoLayers {
                // Warn once. A benign race here only means a duplicate log line.
                TurboKVNotice.warnedNoLayers = true
                print("[SwiftLM] ⚠️  --turbo-kv is enabled but this model's cache has no KVCacheSimple layers (\(cache.count) layers, e.g. RotatingKVCache from --ctx-size), so no KV compression is applied.")
            }
        }

        // ── Prompt cache: bypass for multimodal inputs ──
        // The prompt cache only stores KV state for text token sequences. For multimodal
        // requests (image/audio), prepare() must inject the vision/audio feature embeddings
        // before the language model runs. A cache hit would skip that injection, feeding
        // raw <|image|>/<|audio|> token embeddings instead of the projected features.
        let isMultimodalRequest = lmInput.image != nil || lmInput.video != nil || lmInput.audio != nil

        // ── Decision branch ──
        // Speculative decoding is CHECKED FIRST because a cache-hit rollback
        // corrupts the draft model's KV state (draft and main model cycle tokens
        // in lock-step). We'd rather pay the prefill than emit garbage.
        //
        // Skip prompt cache for quantized-KV requests: the prompt cache stores KV state
        // produced with KVCacheSimple; restoring it into a QuantizedKVCache (or vice-versa)
        // is unsafe and produces incorrect results or runtime failures.
        //
        // Skip it for VLM/Omni-loaded models too, with two exceptions. Gemma 4's text-only
        // path is stateless. Qwen3.5/3.6 needs the cached prefix's position state, which is
        // rebuilt for text-only prompts, and only the hybrid path below passes it on, so the
        // skip stays wherever that path would not run. Checked on the model type rather
        // than config.isVision so --audio (OmniModelFactory) loads are covered as well.
        let isVLM = context.model is any VLMModel
        let imStartId = context.tokenizer.convertTokenToId("<|im_start|>")
        let qwenHybridVLM = isQwenHybridVLM(context.model)
            && draftModelRef == nil && !config.mtp && !config.turboKV
            && hybridCacheBoundary(
                promptTokens: promptTokens, imStartId: imStartId, cache: cache) != nil
        let vlmTextCacheSafe = qwenHybridVLM
            || (context.model is MLXVLM.Gemma4 && !config.mtp && mtpAssistant == nil)
        let skipPromptCache = shouldSkipPromptCache(
            isMultimodalRequest: isMultimodalRequest, kvBitsSet: params.kvBits != nil,
            isVLM: isVLM, vlmTextCacheSafe: vlmTextCacheSafe)
        let promptLength = promptTokens.count

        // ── Hybrid (recurrent + attention) prompt cache ──
        // Qwen3.5/3.6-style models pair MambaCache (linear attention) with KVCacheSimple
        // layers (RotatingKVCache under --ctx-size; this path must run before the
        // sliding-window one, which misses on any MambaCache), and the generic path below
        // refuses them: recurrent state cannot be
        // trimmed, and the onPrefillDone save runs once the producer has emitted `.info`.
        // Without this, every agent turn re-prefills the whole conversation. Instead:
        // resume from an exact cached prefix, prefill to the turn boundary, snapshot there
        // synchronously, then generate the few tokens after it.
        let hybridBoundary = (skipPromptCache || draftModelRef != nil || config.mtp || config.turboKV)
            ? nil
            : hybridCacheBoundary(
                promptTokens: promptTokens, imStartId: imStartId, cache: cache)
        // ── Sliding-window (RotatingKVCache) prompt cache ──
        // Same reasoning as the hybrid path: the late save below runs one decode token after
        // the prompt, when the ring buffer no longer lines up with `promptTokens`. Snapshot
        // synchronously at the turn boundary instead.
        let hasRotatingLayer = cache.contains { $0 is RotatingKVCache }
        let rotatingBoundary: Int? = (skipPromptCache || hybridBoundary != nil || draftModelRef != nil
            || config.mtp || config.turboKV || !hasRotatingLayer)
            ? nil
            : rotatingCacheBoundary(
                promptTokens: promptTokens,
                turnStartIds: [
                    context.tokenizer.convertTokenToId("<|turn>"),
                    context.tokenizer.convertTokenToId("<|im_start|>"),
                ])
        // ── Full-attention prompt cache ──
        // Saving once the producer has emitted `.info` misses every request that ends early:
        // a stop sequence or a client disconnect leaves the stream before `.info`, so the
        // next turn re-prefills the whole history (#245). Snapshot at the turn boundary
        // instead, as the paths above do: prefill the prompt but its last token
        // synchronously, save, and let generation feed the last token. No decode step has
        // started, so nothing is writing the cache while it is read. The saved prefix is one
        // token short of the prompt; restore replays that token anyway.
        let saveAtBoundary = !skipPromptCache && hybridBoundary == nil && rotatingBoundary == nil
            && draftModelRef == nil && !config.mtp && !config.turboKV && !hasRotatingLayer
            && promptLength > 1
        func snapshotPrompt(from start: Int) async throws -> Int {
            let boundary = promptLength - 1
            guard saveAtBoundary, start < boundary else { return start }
            _ = try TokenIterator(
                input: LMInput(text: sliceText(lmInput.text, from: start, to: boundary)),
                model: context.model, cache: cache, parameters: params)
            await promptCache.save(tokens: Array(promptTokens[..<boundary]), cache: cache)
            return boundary
        }
        var stream: AsyncStream<Generation>
        if let boundary = hybridBoundary {
            let state = qwenHybridVLM ? textOnlyContinuationState() : nil
            try await prefillHybridPrompt(
                text: lmInput.text, promptTokens: promptTokens, boundary: boundary,
                imStartId: imStartId, model: context.model, cache: cache, parameters: params,
                state: state, promptCache: promptCache)
            stream = try chatGenerateStream(
                input: LMInput(text: sliceText(lmInput.text, from: boundary)),
                cache: cache, state: state, parameters: params, context: context,
                components: genComponents, tools: toolSpecs,
                enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened)
        } else if let boundary = rotatingBoundary {
            var start = await promptCache.restore(newTokens: promptTokens, into: cache) ?? 0
            if start >= promptLength {
                // Full match: replay the last token to get next-token logits.
                start = promptLength - 1
                for layer in cache { layer.trim(1) }
            }
            if start < boundary {
                // TokenIterator.init prefills into `cache` and leaves it at exactly `boundary`.
                _ = try TokenIterator(
                    input: LMInput(text: sliceText(lmInput.text, from: start, to: boundary)),
                    model: context.model, cache: cache, parameters: params)
                await promptCache.save(tokens: Array(promptTokens[..<boundary]), cache: cache)
                start = boundary
            }
            if start >= promptLength {
                // The boundary is the end of the prompt; step back one token (exact on a
                // ring buffer) so there is something to feed.
                start = promptLength - 1
                for layer in cache { layer.trim(1) }
            }
            stream = try chatGenerateStream(
                input: LMInput(text: sliceText(lmInput.text, from: start)),
                cache: cache, parameters: params, context: context, components: genComponents,
                tools: toolSpecs, enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened)
        } else if let draftRef = draftModelRef {
            // Speculative decoding path: draft model generates candidates, main model verifies.
            // Bypass prompt cache to avoid draft/main KV drift on partial-match restores.
            print("[SwiftLM] Using speculative decoding (\(numDraftTokens) draft tokens/round)")
            print("[SwiftLM] Draft model type: \(type(of: draftRef.model))")
            stream = try chatGenerateStream(
                input: lmInput, cache: cache, parameters: params, context: context,
                draftModel: draftRef.model, numDraftTokens: numDraftTokens,
                tools: toolSpecs, enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened
            )
        } else if !skipPromptCache, let cachedCount = await promptCache.restore(newTokens: promptTokens, into: cache) {
            // Cache hit: KV state is pre-populated up to cachedCount tokens.
            // Only compute the remaining (new) tokens.
            var startIndex = cachedCount
            if startIndex >= promptLength {
                // Full match: all tokens are cached. We still need to feed at least
                // the last token so the model can produce next-token logits.
                startIndex = promptLength - 1
                // Trim the KV cache back by 1 to avoid double-counting the replayed token.
                for layer in cache { layer.trim(1) }
            }
            startIndex = try await snapshotPrompt(from: startIndex)
            let trimmedInput = LMInput(text: sliceText(lmInput.text, from: startIndex))
            if config.mtp, let mtpCtx = mtpContext(main: context, assistant: mtpAssistant) {
                stream = try chatGenerateStream(
                    input: trimmedInput, cache: cache, parameters: params, context: mtpCtx,
                    mtp: true, numMTPTokens: config.numMtpTokens,
                    tools: toolSpecs, enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened
                )
            } else {
                stream = try chatGenerateStream(
                    input: trimmedInput, cache: cache, parameters: params, context: context,
                    components: genComponents, tools: toolSpecs,
                    enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened
                )
            }
        } else {
            // Cache miss: process the full prompt.
            if config.mtp, let mtpCtx = mtpContext(main: context, assistant: mtpAssistant) {
                stream = try chatGenerateStream(
                    input: lmInput, cache: cache, parameters: params, context: mtpCtx,
                    mtp: true, numMTPTokens: config.numMtpTokens,
                    tools: toolSpecs, enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened
                )
            } else {
                let start = try await snapshotPrompt(from: 0)
                stream = try chatGenerateStream(
                    input: start == 0 ? lmInput : LMInput(text: sliceText(lmInput.text, from: start)),
                    cache: cache, parameters: params, context: context, components: genComponents,
                    tools: toolSpecs, enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened
                )
            }
        }
        
        // Return a closure that will save the cache state synchronously AFTER
        // the generator stream has evaluated the prefill (on its very first token).
        //
        // ⚠️ TurboQuant guard: when TurboQuant has compressed data, cache.state
        // decodes ALL polar buffers back to full fp16 to create a restorable snapshot.
        // At 100K context this creates a ~37 GB allocation that completely negates
        // the compression savings (52 GB → should be ~20 GB).
        // Skip prompt cache save when any layer has active TurboQuant compression.
        // Short contexts (< turboMinActivationTokens) are unaffected — TurboQuant
        // hasn't compressed anything yet so the state getter is a zero-copy view.
        let turboHasCompressed = cache.contains { layer in
            if let simple = layer as? KVCacheSimple {
                return simple.turboQuantEnabled && simple.compressedOffset > 0
            }
            return false
        }
        let onPrefillDone: (() async -> Void)? = {
            // The hybrid path already saved at its boundary; a save here would capture
            // recurrent state one decode token too late.
            guard hybridBoundary == nil, rotatingBoundary == nil else { return }
            // Saved at the boundary above, before generation started.
            guard !saveAtBoundary else { return }
            // Nothing would ever restore it (see skipPromptCache above).
            guard !skipPromptCache else { return }
            // A ring buffer cannot be snapshotted after the first decode token (the MTP,
            // draft and TurboKV paths land here with rotating layers).
            guard !hasRotatingLayer else { return }
            if turboHasCompressed {
                print("[SwiftLM] 🧠 Skipping prompt cache save — TurboQuant has compressed \(cache.compactMap { ($0 as? KVCacheSimple)?.compressedOffset }.max() ?? 0) tokens. Saving would decode ~37 GB back to fp16.")
            } else if params.kvBits != nil {
                // kv_bits is set: the cache contains QuantizedKVCache layers whose token
                // format is incompatible with the FP16 KVCacheSimple format expected by
                // promptCache.save. Skip saving to prevent unsafe mixed-format restores.
            } else {
                await promptCache.save(tokens: promptTokens, cache: cache)
            }
        }
        return (stream, onPrefillDone)
    }
        return (stream, onPrefillDone)
    }  // end startGeneration

    if isStream {
        return handleChatStreaming(
            startGeneration: startGeneration, modelId: modelId, stopSequences: stopSequences,
            includeUsage: includeUsage, promptTokenCount: promptTokenCount,
            enableThinking: enableThinking, thinkingPreOpened: thinkingPreOpened,
            jsonMode: jsonMode, tokenEcho: config.tokenEcho,
            allowedToolCalls: chatReq.allowedToolCalls, slot: slot,
            stats: stats, genStart: genStart, prefillStart: prefillStart,
            emitPrefillProgress: emitPrefillProgress
        )
    } else {
        // A client may give up during a long answer, and nothing on this path would
        // notice: the SSE path learns of a disconnect from a failed write, but a
        // non-streaming response writes nothing until the end. The generation then ran
        // to max_tokens for nobody and held the slot the whole time (and with the
        // default --parallel 1, every later request behind it).
        return try await cancellingOnClientDisconnect(channel) { [enableThinking, thinkingPreOpened] in
            let (stream, onPrefillDone) = try await startGeneration()
            return try await handleChatNonStreaming(
                stream: stream, modelId: modelId, stopSequences: stopSequences,
                promptTokenCount: promptTokenCount, enableThinking: enableThinking,
                thinkingPreOpened: thinkingPreOpened, jsonMode: jsonMode, tokenEcho: config.tokenEcho,
                allowedToolCalls: chatReq.allowedToolCalls,
                slot: slot, stats: stats, genStart: genStart, prefillStart: prefillStart,
                onPrefillDone: onPrefillDone
            )
        }
    }
}

/// Policy applied to every `/v1/chat/completions` generation path (standard, cache,
/// speculative, MTP, and DFlash). Keeps native schema-typed parsing and declared-tool
/// authorization while disabling cross-dialect recovery so unformatted prose mentions of
/// another dialect's marker (such as `[TOOL_CALLS]`) are not dropped as incomplete calls.
let chatToolCallPolicy = ToolCallPolicy(recovery: .disabled)

/// Incremental filter for model-configured stop strings (such as `<|im_end|>`),
/// retaining only a proper-prefix tail so partial stop strings never leak downstream.
private struct ModelStopStringFilter {
    private let stopStrings: [String]
    private var buffer = ""
    private(set) var isStopped = false

    init(stopStrings: Set<String>) {
        self.stopStrings = stopStrings.filter { !$0.isEmpty }.sorted {
            $0.count == $1.count ? $0 < $1 : $0.count > $1.count
        }
    }

    var isEnabled: Bool { !stopStrings.isEmpty }

    mutating func process(_ chunk: String) -> (text: String?, stopped: Bool) {
        guard !isStopped else { return (nil, true) }
        guard isEnabled else { return (chunk.isEmpty ? nil : chunk, false) }
        buffer += chunk
        if let (prefix, _) = checkStopSequences(buffer, stopSequences: stopStrings) {
            buffer = ""
            isStopped = true
            return (prefix.isEmpty ? nil : prefix, true)
        }
        let holdLength = pendingStopPrefixLength(buffer, stopSequences: stopStrings)
        let emitCount = buffer.count - holdLength
        guard emitCount > 0 else { return (nil, false) }
        let splitIndex = buffer.index(buffer.startIndex, offsetBy: emitCount)
        let emitted = String(buffer[..<splitIndex])
        buffer = String(buffer[splitIndex...])
        return (emitted.isEmpty ? nil : emitted, false)
    }

    mutating func finish() -> String? {
        guard isEnabled, !isStopped, !buffer.isEmpty else { return nil }
        let remaining = buffer
        buffer = ""
        return remaining
    }
}

private extension TokenLoopDisposition {
    var shouldContinueLoop: Bool {
        if case .more = self { return true }
        return false
    }
}

/// Token decoder used ONLY when a non-framed chat format starts inside a template-pre-opened
/// thinking block (`enableThinking && thinkingPreOpened`).
///
/// While inside the pre-opened block, text bypasses `ToolCallProcessor` /
/// `TextToolCallRecoveryScanner` and emits inline in `.chunk` — keeping stray backticks or
/// unclosed code fences from swallowing a subsequent tool call while preserving
/// `ThinkingStateTracker`, `extractThinkingBlock` (including stripping a repeated `<think>`),
/// and client `stop` sequences that equal or span `</think>`.
///
/// Inside the pre-opened block, a framed native tool-call opener (`<tool_call>`,
/// `<|tool_call>`, etc.) only promotes to `ToolCallProcessor` when it forms a real
/// end-of-turn tool call with no closing thinking delimiter outside the frame; prose
/// mentions are released immediately as reasoning, and a `</think>` / `<channel|>` inside
/// an open tool-call argument never splits the call. Once the pre-opened block closes,
/// all remaining text passes straight through to `ToolCallProcessor` with no further
/// think-tag scanning (so opening `<think>` tags inside Mistral, Llama 3, or bare-JSON
/// tool calls or bare-JSON answers are never intercepted or reordered).
struct PreOpenedThinkingToolDecoder {
    private enum Phase {
        case thinking
        case thinkingImplicitCandidate
        case passthrough
    }

    private enum OpenerCheck {
        case matchesOpener
        case needMore
        case notACall
    }

    private enum CandidateInspection {
        case hold(completePrefixEnd: String.Index?, hasTrailingContent: Bool)
        case rejectUpTo(String.Index)
        case closeThinkingAt(String.Index)
    }

    private static let maximumImplicitCandidateBytes = 65_536

    private var detokenizer: any StreamingDetokenizer
    private var stopStringFilter: ModelStopStringFilter
    private let format: ToolCallFormat
    private let parser: any ToolCallParser
    private let toolCallProcessor: ToolCallProcessor
    private let nativeEndTag: String?
    private let implicitEndTag: String?
    private let thinkingTags: [String]

    private var phase: Phase = .thinking
    private var pending = ""
    private var candidate = ""
    private var lastToken: Int = 0

    init(
        tokenizer: any MLXLMCommon.Tokenizer,
        stopStrings: Set<String>,
        format: ToolCallFormat,
        tools: [[String: any Sendable]]?,
        toolCallPolicy: ToolCallPolicy
    ) {
        self.detokenizer = tokenizer.makeStreamingDetokenizer()
        self.stopStringFilter = ModelStopStringFilter(stopStrings: stopStrings)
        self.format = format
        let parser = format.createParser()
        self.parser = parser
        self.toolCallProcessor = ToolCallProcessor(
            format: format, tools: tools, toolCallPolicy: toolCallPolicy)
        let hasFrame = parser.startTag != nil && parser.endTag != nil
        self.implicitEndTag = hasFrame ? parser.startTag : nil
        self.nativeEndTag = hasFrame ? parser.endTag : nil
        self.thinkingTags = ThinkingStateTracker.closeTags + (self.implicitEndTag.map { [$0] } ?? [])
    }

    mutating func onToken(
        _ token: Int,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        lastToken = token
        detokenizer.append(token: token)
        guard let chunk = detokenizer.next() else { return .more }
        return processText(chunk, emit: emit)
    }

    mutating func onGenerationEnd(
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        if !stopStringFilter.isStopped {
            if let text = detokenizer.finish() {
                let disp = processText(text, emit: emit)
                if case .cancelled = disp { return .cancelled }
            }
            if let text = stopStringFilter.finish() {
                let disp = route(text, emit: emit)
                if case .cancelled = disp { return .cancelled }
            }
        }
        return finishState(emit: emit)
    }

    private mutating func processText(
        _ chunk: String,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        let result = stopStringFilter.process(chunk)
        if let text = result.text {
            let disp = route(text, emit: emit)
            if !disp.shouldContinueLoop { return disp }
        }
        return result.stopped ? .stop : .more
    }

    private mutating func route(
        _ text: String,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        guard !text.isEmpty else { return .more }

        switch phase {
        case .passthrough:
            return emitToolOutputs(toolCallProcessor.processChunkOutputs(text), emit: emit)
        case .thinkingImplicitCandidate:
            candidate += text
        case .thinking:
            pending += text
        }

        while true {
            switch phase {
            case .passthrough:
                guard !pending.isEmpty else { return .more }
                let remaining = pending
                pending = ""
                return emitToolOutputs(
                    toolCallProcessor.processChunkOutputs(remaining), emit: emit)

            case .thinking:
                guard !pending.isEmpty else { return .more }
                let closeRange = ThinkingStateTracker.firstRange(
                    in: pending, of: ThinkingStateTracker.closeTags)
                let implicitRange = implicitEndTag.flatMap { pending.range(of: $0) }

                if let closeRange,
                   implicitRange.map({ closeRange.lowerBound <= $0.lowerBound }) ?? true
                {
                    let segment = String(pending[..<closeRange.upperBound])
                    pending.removeSubrange(pending.startIndex..<closeRange.upperBound)
                    guard emit(.chunk(segment, tokenId: lastToken)) else { return .cancelled }
                    phase = .passthrough
                    continue
                }

                if let implicitRange {
                    if implicitRange.lowerBound > pending.startIndex {
                        let before = String(pending[..<implicitRange.lowerBound])
                        guard emit(.chunk(before, tokenId: lastToken)) else { return .cancelled }
                    }
                    candidate = String(pending[implicitRange.lowerBound...])
                    pending = ""
                    phase = .thinkingImplicitCandidate
                    continue
                }

                let holdLen = pendingStopPrefixLength(pending, stopSequences: thinkingTags)
                let emitCount = pending.count - holdLen
                if emitCount > 0 {
                    let split = pending.index(pending.startIndex, offsetBy: emitCount)
                    let safe = String(pending[..<split])
                    pending = String(pending[split...])
                    guard emit(.chunk(safe, tokenId: lastToken)) else { return .cancelled }
                }
                return .more

            case .thinkingImplicitCandidate:
                guard !candidate.isEmpty else {
                    phase = .thinking
                    continue
                }
                // 1. Bound candidate memory; advance past the leading start tag on fallback.
                if candidate.utf8.count > Self.maximumImplicitCandidateBytes {
                    let advance = implicitEndTag.map { min($0.count, candidate.count) } ?? candidate.count
                    let split = candidate.index(candidate.startIndex, offsetBy: advance)
                    let prefix = String(candidate[..<split])
                    pending = String(candidate[split...])
                    candidate = ""
                    guard emit(.chunk(prefix, tokenId: lastToken)) else { return .cancelled }
                    phase = .thinking
                    continue
                }
                // 2. Inspect frame structure BEFORE checking for thinking close tags so a
                //    closing `</think>` / `<channel|>` inside tool-call arguments cannot
                //    split an open tool call.
                switch inspectImplicitCandidate(candidate) {
                case .hold:
                    return .more
                case .closeThinkingAt(let closeEnd):
                    let thinkingText = String(candidate[..<closeEnd])
                    pending = String(candidate[closeEnd...])
                    candidate = ""
                    guard emit(.chunk(thinkingText, tokenId: lastToken)) else { return .cancelled }
                    phase = .passthrough
                    continue
                case .rejectUpTo(let split):
                    let prefix = String(candidate[..<split])
                    pending = String(candidate[split...])
                    candidate = ""
                    if !prefix.isEmpty {
                        guard emit(.chunk(prefix, tokenId: lastToken)) else { return .cancelled }
                    }
                    phase = .thinking
                    continue
                }
            }
        }
    }

    private mutating func finishState(
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        switch phase {
        case .passthrough:
            if !pending.isEmpty {
                let remaining = pending
                pending = ""
                let disp = emitToolOutputs(
                    toolCallProcessor.processChunkOutputs(remaining), emit: emit)
                if !disp.shouldContinueLoop { return disp }
            }
            return emitToolOutputs(toolCallProcessor.processEOSOutputs(), emit: emit)

        case .thinking:
            if !pending.isEmpty {
                let remaining = pending
                pending = ""
                guard emit(.chunk(remaining, tokenId: lastToken)) else { return .cancelled }
            }
            return emitToolOutputs(toolCallProcessor.processEOSOutputs(), emit: emit)

        case .thinkingImplicitCandidate:
            let buffered = candidate
            candidate = ""
            phase = .thinking
            guard !buffered.isEmpty else {
                return emitToolOutputs(toolCallProcessor.processEOSOutputs(), emit: emit)
            }
            switch inspectImplicitCandidate(buffered) {
            case .hold(let completeEnd, let hasTrailing):
                if let completeEnd, !hasTrailing {
                    return promoteImplicitToolCalls(buffered, emit: emit)
                }
                if let completeEnd {
                    if let closeRange = ThinkingStateTracker.firstRange(
                        in: buffered, of: ThinkingStateTracker.closeTags,
                        range: completeEnd..<buffered.endIndex)
                    {
                        return closeThinkingAndFinish(buffered, upTo: closeRange.upperBound, emit: emit)
                    }
                    let callsPart = String(buffered[..<completeEnd])
                    let tailPart = String(buffered[completeEnd...])
                    let disp = promoteImplicitToolCalls(callsPart, emit: emit)
                    if !disp.shouldContinueLoop { return disp }
                    if !tailPart.isEmpty {
                        guard emit(.chunk(tailPart, tokenId: lastToken)) else { return .cancelled }
                    }
                    return .more
                }
                if parser.parse(content: buffered, tools: nil) != nil {
                    return promoteImplicitToolCalls(buffered, emit: emit)
                }
                if let closeRange = ThinkingStateTracker.firstRange(
                    in: buffered, of: ThinkingStateTracker.closeTags)
                {
                    return closeThinkingAndFinish(buffered, upTo: closeRange.upperBound, emit: emit)
                }
                guard emit(.chunk(buffered, tokenId: lastToken)) else { return .cancelled }
                return emitToolOutputs(toolCallProcessor.processEOSOutputs(), emit: emit)

            case .closeThinkingAt(let closeEnd):
                return closeThinkingAndFinish(buffered, upTo: closeEnd, emit: emit)

            case .rejectUpTo:
                if let closeRange = ThinkingStateTracker.firstRange(
                    in: buffered, of: ThinkingStateTracker.closeTags)
                {
                    return closeThinkingAndFinish(buffered, upTo: closeRange.upperBound, emit: emit)
                }
                guard emit(.chunk(buffered, tokenId: lastToken)) else { return .cancelled }
                return emitToolOutputs(toolCallProcessor.processEOSOutputs(), emit: emit)
            }
        }
    }

    private mutating func closeThinkingAndFinish(
        _ text: String,
        upTo closeEnd: String.Index,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        let thinkingPart = String(text[..<closeEnd])
        let afterClose = String(text[closeEnd...])
        guard emit(.chunk(thinkingPart, tokenId: lastToken)) else { return .cancelled }
        phase = .passthrough
        if !afterClose.isEmpty {
            let disp = emitToolOutputs(
                toolCallProcessor.processChunkOutputs(afterClose), emit: emit)
            if !disp.shouldContinueLoop { return disp }
        }
        return emitToolOutputs(toolCallProcessor.processEOSOutputs(), emit: emit)
    }

    private mutating func promoteImplicitToolCalls(
        _ text: String,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        let disp1 = emitToolOutputs(
            toolCallProcessor.processChunkOutputs(text),
            dropWhitespaceOnlyResponse: true, emit: emit)
        if !disp1.shouldContinueLoop { return disp1 }
        return emitToolOutputs(
            toolCallProcessor.processEOSOutputs(),
            dropWhitespaceOnlyResponse: true, emit: emit)
    }

    private func emitToolOutputs(
        _ outputs: [ToolCallProcessor.Output],
        dropWhitespaceOnlyResponse: Bool = false,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        for output in outputs {
            switch output {
            case .response(let response):
                guard !response.isEmpty else { continue }
                if dropWhitespaceOnlyResponse, response.allSatisfy(\.isWhitespace) { continue }
                guard emit(.chunk(response, tokenId: lastToken)) else { return .cancelled }
            case .toolCall(let call):
                guard emit(.toolCall(call)) else { return .cancelled }
            case .rejectedToolCall(let rejection):
                guard emit(.rejectedToolCall(rejection)) else { return .cancelled }
            }
        }
        return .more
    }

    private func checkToolCallOpener(_ body: Substring) -> OpenerCheck {
        let trimmed = body.drop(while: \.isWhitespace)
        guard !trimmed.isEmpty else { return .needMore }
        switch format {
        case .qwen35:
            if trimmed.hasPrefix("<function=") || trimmed.hasPrefix("{") { return .matchesOpener }
            return "<function=".hasPrefix(trimmed) ? .needMore : .notACall
        case .xmlFunction:
            if trimmed.hasPrefix("<function=") { return .matchesOpener }
            return "<function=".hasPrefix(trimmed) ? .needMore : .notACall
        case .json:
            return trimmed.hasPrefix("{") ? .matchesOpener : .notACall
        case .gemma4, .gemma:
            if trimmed.hasPrefix("call:") { return .matchesOpener }
            return "call:".hasPrefix(trimmed) ? .needMore : .notACall
        case .lfm2:
            return trimmed.hasPrefix("[") ? .matchesOpener : .notACall
        default:
            return .matchesOpener
        }
    }

    private func inspectImplicitCandidate(_ text: String) -> CandidateInspection {
        guard let startTag = implicitEndTag, let endTag = nativeEndTag else {
            return .rejectUpTo(text.endIndex)
        }
        var cursor = text.startIndex
        var completePrefixEnd: String.Index? = nil

        while cursor < text.endIndex {
            guard let tokenStart = text[cursor...].firstIndex(where: { !$0.isWhitespace }) else {
                return .hold(completePrefixEnd: completePrefixEnd, hasTrailingContent: false)
            }
            let rest = text[tokenStart...]

            if let closeRange = ThinkingStateTracker.firstRange(
                in: text, of: ThinkingStateTracker.closeTags,
                range: tokenStart..<text.endIndex),
               closeRange.lowerBound == tokenStart
            {
                return .closeThinkingAt(closeRange.upperBound)
            }

            if rest.hasPrefix(startTag) {
                let bodyStart = text.index(tokenStart, offsetBy: startTag.count)
                switch checkToolCallOpener(text[bodyStart...]) {
                case .notACall:
                    return .rejectUpTo(bodyStart)
                case .needMore:
                    return .hold(completePrefixEnd: completePrefixEnd, hasTrailingContent: true)
                case .matchesOpener:
                    var searchFrom = bodyStart
                    var matchedEnd: String.Index? = nil
                    while let endRange = text.range(of: endTag, range: searchFrom..<text.endIndex) {
                        let frame = String(text[tokenStart..<endRange.upperBound])
                        if parser.parse(content: frame, tools: nil) != nil {
                            matchedEnd = endRange.upperBound
                            break
                        }
                        searchFrom = endRange.upperBound
                    }
                    guard let frameEnd = matchedEnd else {
                        return .hold(completePrefixEnd: completePrefixEnd, hasTrailingContent: true)
                    }
                    completePrefixEnd = frameEnd
                    cursor = frameEnd
                }
            } else {
                if completePrefixEnd != nil,
                   startTag.hasPrefix(rest)
                       || ThinkingStateTracker.closeTags.contains(where: { $0.hasPrefix(rest) })
                {
                    return .hold(completePrefixEnd: completePrefixEnd, hasTrailingContent: true)
                }
                return .rejectUpTo(tokenStart)
            }
        }
        return .hold(completePrefixEnd: completePrefixEnd, hasTrailingContent: false)
    }
}

/// Token-loop handler shared by DFlash and `chatGenerateStream`.
///
/// Only engages `PreOpenedThinkingToolDecoder` when a non-framed text format starts inside a
/// template-pre-opened thinking block (`enableThinking && thinkingPreOpened`). Every other
/// request — framed protocols (`.gptOSS`, `.atem`, `.inkling`), non-thinking requests, and
/// non-pre-opened requests (Mistral, Llama 3, bare JSON, self-opened `<think>`) — delegates
/// directly to `TextToolTokenLoopHandler(reasoning: nil)`.
struct ChatTokenLoopHandler: TokenLoopHandler {
    typealias Output = Generation

    private var standardHandler: TextToolTokenLoopHandler?
    private var preOpenedDecoder: PreOpenedThinkingToolDecoder?

    init(
        tokenizer: any MLXLMCommon.Tokenizer,
        configuration: ModelConfiguration,
        tools: [[String: any Sendable]]?,
        toolCallPolicy: ToolCallPolicy = chatToolCallPolicy,
        enableThinking: Bool = false,
        thinkingPreOpened: Bool = false
    ) {
        let format = configuration.toolCallFormat ?? .json
        let isFramedProtocol = (format == .gptOSS || format == .atem || format == .inkling)
        if enableThinking && thinkingPreOpened && !isFramedProtocol {
            self.standardHandler = nil
            self.preOpenedDecoder = PreOpenedThinkingToolDecoder(
                tokenizer: tokenizer,
                stopStrings: configuration.effectiveStopStrings,
                format: format,
                tools: tools,
                toolCallPolicy: toolCallPolicy
            )
        } else {
            self.standardHandler = TextToolTokenLoopHandler(
                tokenizer: tokenizer,
                stopStrings: configuration.effectiveStopStrings,
                format: format,
                tools: tools,
                toolCallPolicy: toolCallPolicy,
                reasoning: nil
            )
            self.preOpenedDecoder = nil
        }
    }

    var additionalStopTokenIDs: Set<Int> { standardHandler?.additionalStopTokenIDs ?? [] }
    var receivesStopTokens: Bool { standardHandler?.receivesStopTokens ?? false }

    mutating func onToken(
        _ token: Int,
        logProbabilities: DeferredTokenLogProbabilities?,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        if standardHandler != nil {
            return standardHandler!.onToken(token, logProbabilities: logProbabilities, emit: emit)
        }
        return preOpenedDecoder!.onToken(token, emit: emit)
    }

    mutating func onStopToken(
        _ token: Int,
        logProbabilities: DeferredTokenLogProbabilities?,
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        if standardHandler != nil {
            return standardHandler!.onStopToken(token, logProbabilities: logProbabilities, emit: emit)
        }
        return .more
    }

    mutating func onGenerationEnd(
        emit: (sending Generation) -> Bool
    ) -> TokenLoopDisposition {
        if standardHandler != nil {
            return standardHandler!.onGenerationEnd(emit: emit)
        }
        return preOpenedDecoder!.onGenerationEnd(emit: emit)
    }

    func infoEvent(_ info: GenerateCompletionInfo) -> Generation {
        if let standardHandler { return standardHandler.infoEvent(info) }
        return .info(info)
    }
}

/// Builds the `ChatTokenLoopHandler` shared by DFlash and `chatGenerateStream`.
func makeChatTokenLoopHandler(
    tokenizer: any MLXLMCommon.Tokenizer,
    configuration: ModelConfiguration,
    tools: [[String: any Sendable]]?,
    toolCallPolicy: ToolCallPolicy = chatToolCallPolicy,
    enableThinking: Bool = false,
    thinkingPreOpened: Bool = false
) -> ChatTokenLoopHandler {
    ChatTokenLoopHandler(
        tokenizer: tokenizer,
        configuration: configuration,
        tools: tools,
        toolCallPolicy: toolCallPolicy,
        enableThinking: enableThinking,
        thinkingPreOpened: thinkingPreOpened
    )
}

/// Builds a `Generation` stream for chat completions using the same `ChatTokenLoopHandler`
/// configuration across standard, block-diffusion, speculative-draft, and MTP paths, carrying
/// `tools` and the caller-resolved inline thinking state across prompt-cache slices.
func chatGenerateStream(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    components: GenerationComponents = .init(),
    draftModel: (any LanguageModel)? = nil,
    numDraftTokens: Int = 2,
    mtp: Bool = false,
    numMTPTokens: Int = 1,
    tools: [[String: any Sendable]]? = nil,
    enableThinking: Bool = false,
    thinkingPreOpened: Bool = false
) throws -> AsyncStream<Generation> {
    let iterator: any TokenIteratorProtocol
    if let draftModel {
        if context.model.capabilities.contains(.blockDiffusion)
            || draftModel.capabilities.contains(.blockDiffusion)
        {
            throw GenerateError.unsupportedSpeculativeDecoding(
                String(describing: type(of: context.model)))
        }
        if let mtpModel = draftModel as? DualModelMTP {
            mtpModel.mainModelRef = context.model as? any BaseLanguageModel
            iterator = try MTPTokenIterator(
                input: input,
                model: mtpModel,
                cache: cache,
                parameters: parameters,
                numMTPTokens: numDraftTokens
            )
        } else {
            iterator = try SpeculativeTokenIterator(
                input: input,
                mainModel: context.model,
                draftModel: draftModel,
                mainCache: cache,
                draftCache: nil,
                mainState: state,
                parameters: parameters,
                numDraftTokens: numDraftTokens,
                components: components
            )
        }
    } else if mtp, let mtpModel = context.model as? (any MTPLanguageModel) {
        iterator = try MTPTokenIterator(
            input: input,
            model: mtpModel,
            cache: cache,
            parameters: parameters,
            numMTPTokens: numMTPTokens
        )
    } else if let diffusionModel = context.model as? (any BlockDiffusionLanguageModel) {
        iterator = try BlockDiffusionTokenIterator(
            input: input,
            model: diffusionModel,
            cache: cache,
            parameters: parameters,
            components: components
        )
    } else {
        iterator = try TokenIterator(
            input: input,
            model: context.model,
            cache: cache,
            state: state,
            parameters: parameters,
            components: components
        )
    }
    let handler = makeChatTokenLoopHandler(
        tokenizer: context.tokenizer,
        configuration: context.configuration,
        tools: tools,
        toolCallPolicy: parameters.toolCallPolicy,
        enableThinking: enableThinking,
        thinkingPreOpened: thinkingPreOpened
    )
    let (stream, _) = generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        handler: handler
    )
    return stream
}

// ── Thinking State Tracker ────────────────────────────────────────────────────

/// Parses the raw token stream from a thinking-capable model and separates
/// <think>…</think> content from the final response content.
/// Matches llama-server's behaviour: thinking tokens → delta.reasoning_content,
/// response tokens → delta.content (content is nil while thinking).
struct ThinkingStateTracker {
    enum Phase { case thinking, responding }
    private(set) var phase: Phase = .responding
    private var buffer = ""  // accumulates chars looking for tag boundaries
    private var atStart = true
    static let thoughtPrefix = "thought\n"

    /// Opening/closing tag spellings, longest-first so `<thinking>` is preferred
    /// over the `<think>` prefix when both could match.
    static let openTags = ["<thinking>", "<think>", "<|channel>thought\n", "<|channel>thought"]
    static let closeTags = ["</thinking>", "</think>", "<channel|>"]

    /// - Parameter startInThinking: true when the chat template already emitted an
    ///   unclosed opening tag at the end of the prompt, so the model's first token
    ///   is reasoning rather than response text (issue #108).
    init(startInThinking: Bool = false) {
        self.phase = startInThinking ? .thinking : .responding
    }

    /// Whether a rendered prompt ends inside an unclosed thinking block.
    ///
    /// Qwen3/3.5/3.6 templates append `<think>\n` to the generation prompt when
    /// enable_thinking is true (and `<think>\n\n</think>\n\n` when it is false), so
    /// the opening tag never appears in the model's own output. Comparing the last
    /// opening tag against the last closing tag distinguishes the two cases.
    static func opensUnclosedThinkingBlock(_ prompt: String) -> Bool {
        func lastRange(of tags: [String]) -> Range<String.Index>? {
            // Latest start wins; on a tie the longest tag wins, so `<thinking>` is
            // never resolved as `<think>` + "ing>" regardless of openTags order.
            tags.compactMap { prompt.range(of: $0, options: .backwards) }
                .max { a, b in
                    a.lowerBound == b.lowerBound
                        ? a.upperBound < b.upperBound
                        : a.lowerBound < b.lowerBound
                }
        }
        guard let lastOpen = lastRange(of: openTags) else { return false }
        if let lastClose = lastRange(of: closeTags), lastClose.lowerBound > lastOpen.lowerBound {
            return false
        }
        // The tag must be the last thing in the prompt. A template that pre-opens always
        // ends `…<|im_start|>assistant\n<think>\n`, whereas a `<think>` mentioned in the
        // conversation itself is followed by more text — and treating that as pre-opened
        // would route the model's entire answer into reasoning_content, leaving content
        // empty (e.g. a user asking "explain the <think> tag").
        return prompt[lastOpen.upperBound...].allSatisfy { $0.isWhitespace }
    }

    /// JSON cleanup can discard leading text before the first chunk reaches us.
    mutating func skipPrefix() { atStart = false }

    /// Feed the next text fragment. Returns (reasoningContent, responseContent)
    /// where either value may be empty but never both non-empty simultaneously.
    mutating func process(_ text: String) -> (reasoning: String, content: String) {
        buffer += text

        // Gemma can emit a bare thought marker. Unlike openTags it only
        // counts at the very start, even if it spans several chunks.
        if atStart && !buffer.isEmpty {
            if buffer.hasPrefix(Self.thoughtPrefix) {
                buffer.removeFirst(Self.thoughtPrefix.count)
                phase = .thinking
            } else if Self.thoughtPrefix.hasPrefix(buffer) {
                return ("", "")
            }
            atStart = false
        }

        var reasoning = ""
        var content = ""

        while !buffer.isEmpty {
            switch phase {
            case .responding:
                let startRange = Self.firstRange(in: buffer, of: Self.openTags)
                if let range = startRange {
                    // Flush text before the tag as response content
                    content += String(buffer[buffer.startIndex..<range.lowerBound])
                    // If the matched tag reaches the buffer boundary and is a proper prefix
                    // of a longer tag (e.g. `<|channel>thought` before `\n` on Gemma 4),
                    // hold only the tag for the next chunk so a trailing `\n` is consumed
                    // as `<|channel>thought\n` rather than leaking into reasoning_content.
                    if range.upperBound == buffer.endIndex,
                       Self.isProperPrefixOfTag(buffer[range], in: Self.openTags)
                    {
                        buffer.removeSubrange(buffer.startIndex..<range.lowerBound)
                        return (reasoning, content)
                    }
                    buffer.removeSubrange(buffer.startIndex..<range.upperBound)
                    phase = .thinking
                } else if isSuffixOfTag(buffer, tags: Self.openTags) {
                    // Partial tag — hold in buffer until we know more
                    return (reasoning, content)
                } else {
                    content += buffer
                    buffer = ""
                }
            case .thinking:
                let endRange = Self.firstRange(in: buffer, of: Self.closeTags)
                if let range = endRange {
                    // Flush reasoning before the closing tag
                    reasoning += String(buffer[buffer.startIndex..<range.lowerBound])
                    if range.upperBound == buffer.endIndex,
                       Self.isProperPrefixOfTag(buffer[range], in: Self.closeTags)
                    {
                        buffer.removeSubrange(buffer.startIndex..<range.lowerBound)
                        return (reasoning, content)
                    }
                    buffer.removeSubrange(buffer.startIndex..<range.upperBound)
                    phase = .responding
                } else if isSuffixOfTag(buffer, tags: Self.closeTags) {
                    // Partial closing tag — hold in buffer
                    return (reasoning, content)
                } else {
                    reasoning += buffer
                    buffer = ""
                }
            }
        }
        return (reasoning, content)
    }

    /// Drains any text still held in the buffer waiting on a partial tag that never
    /// completed. Call once when generation ends, otherwise a response whose final
    /// characters look like the start of a tag (e.g. a trailing "<") is silently
    /// truncated (issue #108).
    ///
    /// If the buffer holds an exact tag retained only to check for a longer spelling
    /// (such as `<|channel>thought` at end of stream), consume it rather than emitting
    /// the raw control marker as ordinary text.
    mutating func flush() -> (reasoning: String, content: String) {
        defer { buffer = "" }
        guard !buffer.isEmpty else { return ("", "") }
        atStart = false  // A tool call can flush a partial "thought" prefix before more text arrives.
        switch phase {
        case .responding:
            if Self.openTags.contains(buffer) {
                phase = .thinking
                return ("", "")
            }
            return ("", buffer)
        case .thinking:
            if Self.closeTags.contains(buffer) {
                phase = .responding
                return ("", "")
            }
            return (buffer, "")
        }
    }

    /// Whether `match` can still extend into a strictly longer tag in `tags`.
    private static func isProperPrefixOfTag(_ match: Substring, in tags: [String]) -> Bool {
        tags.contains { $0.count > match.count && $0.hasPrefix(match) }
    }

    /// Earliest match of any tag in `searchRange` (whole string by default), preferring
    /// the longest tag when several start at the same offset (so `<thinking>` is not
    /// consumed as `<think>` + "ing>" and `<|channel>thought\n` beats `<|channel>thought`).
    static func firstRange(
        in s: String,
        of tags: [String],
        range searchRange: Range<String.Index>? = nil
    ) -> Range<String.Index>? {
        let bounds = searchRange ?? s.startIndex..<s.endIndex
        return tags.compactMap { s.range(of: $0, range: bounds) }.min { a, b in
            a.lowerBound == b.lowerBound ? a.upperBound > b.upperBound : a.lowerBound < b.lowerBound
        }
    }

    private func isSuffixOfTag(_ s: String, tags: [String]) -> Bool {
        for tag in tags {
            for len in stride(from: min(s.count, tag.count), through: 1, by: -1) {
                let tagPrefix = String(tag.prefix(len))
                if s.hasSuffix(tagPrefix) { return true }
            }
        }
        return false
    }
}

// ── Chat Streaming ───────────────────────────────────────────────────────────

/// Tracks prefill progress: whether it is done, and how many tokens have been processed.
/// n_past is updated by activePrefillProgressHook (called from LLMModel.prepare after each chunk)
/// and read by the SSE heartbeat task every 2 s.
actor PrefillState {
    private(set) var done: Bool = false
    private(set) var nPast: Int = 0
    func finish() { done = true }
    // Updates arrive as detached Tasks and can land out of order.
    func update(nPast: Int) { self.nPast = max(self.nPast, nPast) }
}

/// Routes `PrefillParameters.progress` into `activePrefillProgressHook`.
/// Only the LLM `prepare` calls the hook directly; VLM `prepare` reports
/// chunked prefill through `prefill.progress`, so without this the heartbeat's
/// n_past stays 0 on the VLM path. The hook is read at call time, so the
/// per-request hook installed by the streaming handlers is the one that fires.
let forwardPrefillProgress: @Sendable (Int, Int) -> Void = { processed, total in
    activePrefillProgressHook?(processed, total)
}

/// Emits an SSE comment every `interval` until the stream terminates or the task is
/// cancelled.
///
/// Without it a stream can sit silent for minutes on slow hardware: through a long
/// prefill (the progress heartbeat is opt-in) and while a tool call is buffered, since
/// no delta is sent until it parses. Node/Bun clients abort a body idle for ~300 s
/// (`terminated`), and the agent's retry re-pays the whole prefill. SSE parsers ignore
/// comment lines, so this is safe for every client. Each yield is a complete event, so
/// a comment can never land inside another event.
func startSSEKeepalive(
    _ cont: AsyncStream<String>.Continuation, interval: Duration = .seconds(5)
) -> Task<Void, Never> {
    Task {
        while !Task.isCancelled {
            try? await Task.sleep(for: interval)
            guard !Task.isCancelled else { return }
            if case .terminated = cont.yield(": keepalive\r\n\r\n") { return }
        }
    }
}

/// What a JSON-mode stream sends for its buffered opening: the reply itself, unless a
/// complete object is immediately followed (after optional whitespace) by a second `{`;
/// then the first is a hallucinated prefix and only the text from the second `{` on goes
/// out. The earlier rule cut at the second `{` wherever it was, which turned
/// `{"user": {"name": "Bob"}}` into `{"name": "Bob"}}` (#233) and broke valid objects
/// followed by prose containing `{braces}`. Braces inside JSON string literals are ignored
/// via `jsonObjectEnd`.
///
/// Pass `trimTrailingWhitespace: false` for mid-stream flushes so trailing spaces or
/// newlines inside an in-progress JSON string or reasoning span are not lost across the
/// flush boundary.
func jsonModeFlushText(_ buffered: String, trimTrailingWhitespace: Bool = true) -> String {
    let trimmed = trimTrailingWhitespace
        ? buffered.trimmingCharacters(in: .whitespacesAndNewlines)
        : String(buffered.drop(while: \.isWhitespace))
    guard trimmed.hasPrefix("{"), let firstEnd = jsonObjectEnd(in: trimmed, from: trimmed.startIndex) else {
        return trimmed
    }
    let rest = trimmed[firstEnd...].drop(while: \.isWhitespace)
    if rest.first == "{" {
        return String(rest)
    }
    return trimmed
}

/// Cleans a complete non-streaming JSON-mode reply: strips a single outer markdown code
/// fence (and any stray trailing closing fence) without mutating triple backticks inside
/// JSON string values, then drops a hallucinated leading object only when a second complete
/// object accounts for the rest of the reply.
func cleanJSONModeResponse(_ text: String) -> String {
    var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if s.hasPrefix("```") {
        let afterTicks = s.dropFirst(3)
        var strippedOuterFence = false
        if let newline = afterTicks.firstIndex(where: \.isNewline) {
            let info = afterTicks[..<newline].trimmingCharacters(in: .whitespacesAndNewlines)
            if !info.contains(where: { $0 == "{" || $0 == "[" || $0 == "\"" || $0 == ":" }) {
                s = String(afterTicks[afterTicks.index(after: newline)...])
                strippedOuterFence = true
            }
        }
        if !strippedOuterFence {
            if afterTicks.lowercased().hasPrefix("json") {
                let afterLang = afterTicks.dropFirst(4).drop(while: { $0 == " " || $0 == "\t" })
                if afterLang.first == "{" || afterLang.first == "[" {
                    s = String(afterLang)
                    strippedOuterFence = true
                }
            } else if afterTicks.first == "{" || afterTicks.first == "[" {
                s = String(afterTicks)
                strippedOuterFence = true
            }
        }
        if strippedOuterFence {
            s = s.trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }
    // Strip a trailing closing fence even when no opening fence was seen (the template or
    // prompt may have consumed it). A JSON value ends in `}` / `]` / etc., so a trailing
    // run of backticks is never part of a JSON string value.
    if s.hasSuffix("```") {
        s = String(s.dropLast(3)).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    return dropLeadingHallucinatedObject(s)
}

/// The index just after the `}` that closes the JSON object starting at `start`, ignoring
/// braces inside string literals. Returns `nil` when the object never closes.
func jsonObjectEnd(in text: String, from start: String.Index) -> String.Index? {
    // JSON delimiters are individual scalars. A leading combining mark in
    // a string can form one Swift Character with its opening quote.
    let scalars = text.unicodeScalars
    var depth = 0
    var inString = false
    var escaped = false
    var i = start
    while i < scalars.endIndex {
        let ch = scalars[i]
        if inString {
            if escaped {
                escaped = false
            } else if ch == "\\" {
                escaped = true
            } else if ch == "\"" {
                inString = false
            }
        } else {
            switch ch {
            case "\"": inString = true
            case "{": depth += 1
            case "}":
                depth -= 1
                if depth == 0 { return scalars.index(after: i) }
            default: break
            }
        }
        i = scalars.index(after: i)
    }
    return nil
}

/// Drops a hallucinated complete object that precedes the real one in a complete reply.
/// Unlike the streaming opening buffer (`jsonModeFlushText`), the whole reply is known here,
/// so the cut happens only when the text from the second object on is itself one complete
/// object with only whitespace after it. A valid object followed by prose containing braces
/// (`{"a":1}\nNote: use {x}`) is therefore preserved.
func dropLeadingHallucinatedObject(_ text: String) -> String {
    let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard s.hasPrefix("{"), let firstEnd = jsonObjectEnd(in: s, from: s.startIndex) else { return s }
    let rest = s[firstEnd...].drop(while: \.isWhitespace)
    guard rest.first == "{",
          let secondEnd = jsonObjectEnd(in: s, from: rest.startIndex),
          s[secondEnd...].allSatisfy(\.isWhitespace)
    else { return s }
    return String(s[rest.startIndex..<secondEnd])
}

func handleChatStreaming(
    startGeneration: @escaping () async throws -> (AsyncStream<Generation>, (() async -> Void)?),
    modelId: String,
    stopSequences: [String],
    includeUsage: Bool,
    promptTokenCount: Int,
    enableThinking: Bool = false,
    thinkingPreOpened: Bool = false,
    jsonMode: Bool = false,
    tokenEcho: Bool = true,
    allowedToolCalls: Set<String>? = nil,
    slot: GenerationSlot,
    stats: ServerStats,
    genStart: Date,
    prefillStart: Date,
    emitPrefillProgress: Bool
) -> Response {
    let (sseStream, cont) = AsyncStream<String>.makeStream()

    let prefillState = PrefillState()
    // ── Prefill heartbeat (opt-in via X-SwiftLM-Prefill-Progress: true) ──
    // We capture the hook in a local variable so that concurrent requests
    // cannot clobber each other's hook via the global. The global is still
    // written here because LLMModel.prepare() reads it, but the semaphore
    // ensures only one generation runs at a time. Installed BEFORE the
    // response is returned: startGeneration (prefill) runs inside the
    // consumer task below, so the hook is live for the whole prefill.
    var heartbeatTask: Task<Void, Never>? = nil
    activePrefillProgressHook = nil
    if emitPrefillProgress {
        // Hook is scoped to this request: the local prefillState is the only
        // shared state, and it is actor-isolated.
        activePrefillProgressHook = { nPast, _ in
            Task { await prefillState.update(nPast: nPast) }
        }
        heartbeatTask = Task {
            var elapsed = 0
            while await !prefillState.done {
                try? await Task.sleep(for: .seconds(2))
                // Guard against Task cancellation on client disconnect.
                guard !Task.isCancelled else { break }
                if await !prefillState.done {
                    elapsed += 2
                    let nPast = await prefillState.nPast
                    _ = cont.yield(ssePrefillChunk(
                        nPast: nPast,
                        promptTokens: promptTokenCount,
                        elapsedSeconds: elapsed))
                }
            }
        }
    }

    // First byte on the wire before any model work: proves connection
    // liveness so a long prefill cannot trip the client's idle timeout
    // (e.g. Bun fetch's 10s) into an ECONNRESET-and-retry loop.
    cont.yield(": connected\r\n\r\n")
    let keepaliveTask = startSSEKeepalive(cont)

    let consumerTask: Task<Void, Never> = Task {
        let streamId = "chatcmpl-\(UUID().uuidString)"
        let streamCreated = Int(Date().timeIntervalSince1970)
        var hasToolCalls = false
        var toolCallIndex = 0
        var completionTokenCount = 0
        var fullText = ""
        var stopped = false
        var firstToken = true
        var tracker = ThinkingStateTracker(startInThinking: enableThinking && thinkingPreOpened)
        // Count the UTF-8 bytes handed to the thinking tracker, including any
        // partial tag it still holds. Character counts can change when a later
        // chunk extends the last grapheme (e.g. a combining mark after "e").
        var emittedByteCount = 0
        var heldStopTail = ""
        let stopWindow = stopScanWindow(stopSequences)
        // Characters appended since the last stop scan. Usually one chunk, but JSON-mode
        // buffering skips the scan for its first chunks, so they must be covered later.
        var unscannedStopChars = 0
        // Unconditional cleanup: guarantees heartbeat is cancelled and the
        // generation slot is returned on ALL exit paths (normal completion,
        // startGeneration failure, client disconnect, or task cancellation).
        defer {
            keepaliveTask.cancel()
            heartbeatTask?.cancel()
            heartbeatTask = nil
            activePrefillProgressHook = nil
            slot.release()
        }

        // Start generation only now — the response headers are already on the
        // wire, so even a multi-second prefill leaves an idle-timeout-free
        // connection (heartbeat chunks flow if the client opted in).
        let generation: (stream: AsyncStream<Generation>, onPrefillDone: (() async -> Void)?)
        do {
            generation = try await startGeneration()
        } catch {
            _ = cont.yield(sseErrorChunk(error))
            _ = cont.yield("data: [DONE]\r\n\r\n")
            await slot.finishStats(fallback: stats)
            cont.finish()
            return
        }
        let stream = generation.stream
        let onPrefillDone = generation.onPrefillDone

        // ── JSON mode streaming: buffer early tokens to strip hallucinated prefixes ──
        var jsonBuffering = jsonMode
        var jsonBuffer = ""
        func emitStopAndFinish(reasoningText: String, contentText: String) {
            if !reasoningText.isEmpty || !contentText.isEmpty {
                cont.yield(sseChunk(modelId: modelId,
                                    reasoningContent: reasoningText.isEmpty ? nil : reasoningText,
                                    content: contentText.isEmpty ? nil : contentText,
                                    finishReason: nil,
                                    id: streamId, created: streamCreated))
            }
            // Drain anything still held for a partial tag that never completed.
            if enableThinking {
                let (r, c) = tracker.flush()
                if !r.isEmpty || !c.isEmpty {
                    cont.yield(sseChunk(modelId: modelId, reasoningContent: r.isEmpty ? nil : r,
                                        content: c.isEmpty ? nil : c, finishReason: nil,
                                        id: streamId, created: streamCreated))
                }
            }
            cont.yield(sseChunk(modelId: modelId, reasoningContent: nil, content: nil,
                                finishReason: hasToolCalls ? "tool_calls" : "stop",
                                id: streamId, created: streamCreated))
            // Stopping here means `.info` never arrives, so usage is the chunk
            // count: a slight undercount if the decoder buffered any tokens.
            let genDur = Date().timeIntervalSince(genStart)
            let genTokPerSec = genDur > 0 ? Double(completionTokenCount) / genDur : 0
            if includeUsage {
                cont.yield(sseUsageChunk(modelId: modelId, promptTokens: promptTokenCount, completionTokens: completionTokenCount, tokPerSec: genTokPerSec, durationMs: genDur * 1000, id: streamId, created: streamCreated))
            }
            cont.yield("data: [DONE]\r\n\r\n")
            cont.finish()
            stopped = true
        }
        // Hands the buffered text to the client, once: at the flush threshold, on an early
        // stop hit, or at the end of a stream that never reached the threshold. The
        // thresholds count chunks, and a reply that starts with `{` is held by the
        // generator as a possible bare tool call until generation ends, so it usually
        // arrives as one chunk; without the end-of-stream flush a JSON-mode stream carried
        // no content at all (#233).
        //
        // When flushing mid-stream (`holdStopTail == true`), trailing whitespace on non-empty
        // buffered text is preserved so spaces/newlines inside an in-progress JSON string or
        // reasoning block are not dropped across the flush boundary, any ambiguous stop-sequence
        // prefix at the tail is held back in `heldStopTail`, and `fullText` is synced to
        // `cleaned` so post-flush stop checks and `emittedByteCount` stay aligned even when
        // a hallucinated prefix object or leading whitespace was stripped.
        func flushJSONBuffer(holdStopTail: Bool = false) {
            guard jsonBuffering else { return }
            jsonBuffering = false
            let bufferedRaw = jsonBuffer
            var cleaned = jsonModeFlushText(bufferedRaw, trimTrailingWhitespace: !holdStopTail)
            // Terminal trimming can otherwise turn a complete bare marker into "thought".
            if enableThinking, bufferedRaw.hasPrefix(ThinkingStateTracker.thoughtPrefix),
               !cleaned.hasPrefix(ThinkingStateTracker.thoughtPrefix) {
                cleaned = bufferedRaw
            }
            if bufferedRaw.first != cleaned.first { tracker.skipPrefix() }
            jsonBuffer = ""
            fullText = cleaned
            var surviving = cleaned
            heldStopTail = ""
            if holdStopTail {
                if !cleaned.isEmpty {
                    let holdLength = pendingStopPrefixLength(cleaned, stopSequences: stopSequences)
                    surviving = String(cleaned.dropLast(holdLength))
                    heldStopTail = String(cleaned.suffix(holdLength))
                } else {
                    // The buffer was whitespace-only: strip leading whitespace as normal,
                    // keeping only any trailing prefix of a whitespace-led stop sequence.
                    let holdLength = pendingStopPrefixLength(bufferedRaw, stopSequences: stopSequences)
                    if holdLength > 0 {
                        heldStopTail = String(bufferedRaw.suffix(holdLength))
                        fullText = heldStopTail
                    }
                }
            }
            emittedByteCount = surviving.utf8.count
            let (rText, cText) = enableThinking ? tracker.process(surviving) : ("", surviving)
            if !rText.isEmpty || !cText.isEmpty {
                cont.yield(sseChunk(
                    modelId: modelId,
                    reasoningContent: rText.isEmpty ? nil : rText,
                    content: cText.isEmpty ? nil : cText,
                    finishReason: nil,
                    id: streamId, created: streamCreated
                ))
            }
        }
        // Drains any buffered JSON prefix, withheld stop-sequence tail, and partial
        // thinking tag so pending text is emitted in wire order before a tool call
        // or before closing the stream.
        func flushPendingText() {
            flushJSONBuffer()
            if !heldStopTail.isEmpty {
                let (r, c) = enableThinking
                    ? tracker.process(heldStopTail) : ("", heldStopTail)
                heldStopTail = ""
                if !r.isEmpty || !c.isEmpty {
                    cont.yield(sseChunk(modelId: modelId, reasoningContent: r.isEmpty ? nil : r,
                                        content: c.isEmpty ? nil : c, finishReason: nil,
                                        id: streamId, created: streamCreated))
                }
            }
            if enableThinking {
                let (r, c) = tracker.flush()
                if !r.isEmpty || !c.isEmpty {
                    cont.yield(sseChunk(modelId: modelId,
                                        reasoningContent: r.isEmpty ? nil : r,
                                        content: c.isEmpty ? nil : c,
                                        finishReason: nil,
                                        id: streamId, created: streamCreated))
                }
            }
        }

        generationLoop: for await generation in stream {
            if stopped { break }
            switch generation {
            case .chunk(let text, _):
                completionTokenCount += 1
                fullText += text
                unscannedStopChars += text.count
                // GPU yield: prevent Metal from starving macOS WindowServer
                if completionTokenCount % 8 == 0 {
                    try? await Task.sleep(for: .microseconds(50))
                }
                // Signal first token — stops the prefill heartbeat task
                if firstToken {
                    // First decode token: cancel heartbeat and clear the prefill progress hook.
                    heartbeatTask?.cancel()
                    heartbeatTask = nil
                    activePrefillProgressHook = nil
                    await prefillState.finish()
                    let prefillDur = Date().timeIntervalSince(prefillStart)
                    let prefillTokPerSec = prefillDur > 0 ? Double(promptTokenCount) / prefillDur : 0
                    let memSnap = MemoryUtils.snapshot()
                    print("srv  slot update: id 0 | prefill done | n_tokens=\(promptTokenCount), t=\(String(format: "%.2f", prefillDur))s, \(String(format: "%.1f", prefillTokPerSec))t/s | OS_RAM=\(String(format: "%.1f", memSnap.os))GB | MEM_DEMAND=\(String(format: "%.1f", memSnap.demand))GB | GPU_MEM=\(String(format: "%.1f", memSnap.gpu))GB")
                    print("srv  generate: id 0 | ", terminator: "")
                    firstToken = false
                }
                if tokenEcho {
                    print(text, terminator: "")
                    fflush(stdout)
                }

                // ── JSON mode buffering: accumulate early tokens, strip prefix, then flush ──
                if jsonBuffering {
                    jsonBuffer += text
                    let stopHit = checkStopSequences(
                        jsonBuffer, stopSequences: stopSequences, lookback: stopWindow + unscannedStopChars)
                    unscannedStopChars = 0
                    if let (trimmedBuffer, _) = stopHit {
                        jsonBuffer = trimmedBuffer
                        flushJSONBuffer(holdStopTail: false)
                        emitStopAndFinish(reasoningText: "", contentText: "")
                        break generationLoop
                    }
                    let trimmed = jsonBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
                    let enoughTokens = completionTokenCount >= 3
                    let hitMax = completionTokenCount >= 32
                    let hasDoubleBrace = enoughTokens && trimmed.hasPrefix("{") && trimmed.dropFirst().contains("{")
                    if hitMax || hasDoubleBrace {
                        flushJSONBuffer(holdStopTail: true)
                    }
                    continue  // skip normal emit while buffering or just flushed
                }

                // ── Stop sequence check BEFORE feeding the tracker ──
                // The stop sequence itself must never reach the client, so only the
                // slice of this chunk that survives the trim may enter the state
                // machine. (An earlier revision fed the whole chunk first and emitted
                // the tracker's output verbatim, which leaked the stop string and
                // anything after it — review finding on #115. The pre-review code had
                // the opposite bug: its arithmetic assumed everything before this chunk
                // was already emitted, dropping text the tracker was holding.)
                //
                // A stop sequence can also straddle two chunks, in which case this chunk
                // shows no match and its tail is the opening of one. Emitting that tail
                // hands the client the very text it asked to be cut (#126), so the
                // ambiguous suffix is withheld until the next chunk resolves it.
                let stopHit = checkStopSequences(
                    fullText, stopSequences: stopSequences, lookback: stopWindow + unscannedStopChars)
                unscannedStopChars = 0
                var survivingText: String
                if let (trimmedFull, _) = stopHit {
                    // The stop completed. Everything the client is owed is the part of
                    // fullText before it, minus what has already gone out.
                    survivingText = unstreamedTextBeforeStop(trimmedFull, emittedByteCount: emittedByteCount)
                } else {
                    let candidate = heldStopTail + text
                    let holdLength = pendingStopPrefixLength(candidate, stopSequences: stopSequences)
                    survivingText = String(candidate.dropLast(holdLength))
                    heldStopTail = String(candidate.suffix(holdLength))
                }
                emittedByteCount += survivingText.utf8.count

                // ── Route text through thinking state machine ──
                let (reasoningText, contentText) = enableThinking
                    ? tracker.process(survivingText)
                    : ("", survivingText)

                if stopHit != nil {
                    emitStopAndFinish(reasoningText: reasoningText, contentText: contentText)
                    break generationLoop
                } else {
                    // Emit the chunk — reasoning_content and/or content as appropriate
                    let hasReasoning = !reasoningText.isEmpty
                    let hasContent = !contentText.isEmpty
                    if hasReasoning || hasContent {
                        cont.yield(sseChunk(
                            modelId: modelId,
                            reasoningContent: hasReasoning ? reasoningText : nil,
                            content: hasContent ? contentText : nil,
                            finishReason: nil,
                            id: streamId, created: streamCreated
                        ))
                    }
                    // If tracker buffer is holding a partial tag, nothing to emit yet — that's fine.
                }

            case .toolCall(let tc) where allowedToolCalls?.contains(tc.function.name) == false:
                // `tool_choice` ruled this call out: "none", or another function was named.
                // Handled like a rejected call below: logged, not sent.
                print("[SwiftLM] Dropped tool call: tool=\(tc.function.name) is not allowed by tool_choice")

            case .toolCall(let tc):
                if firstToken {
                    heartbeatTask?.cancel()
                    heartbeatTask = nil
                    activePrefillProgressHook = nil
                    await prefillState.finish()
                    firstToken = false
                }
                // Flush any text still buffered before the tool call (JSON prefix buffer,
                // withheld stop-sequence tail, or partial thinking tag) so wire ordering
                // stays intact, and reset the stop-scan window so post-tool text cannot
                // stitch with pre-tool text into a spurious stop-sequence match.
                flushPendingText()
                fullText = ""
                emittedByteCount = 0
                unscannedStopChars = 0
                hasToolCalls = true
                let argsJson = serializeToolCallArgs(tc.function.arguments)
                cont.yield(sseToolCallChunk(modelId: modelId, index: toolCallIndex, name: tc.function.name, arguments: argsJson, id: streamId, created: streamCreated))
                toolCallIndex += 1

            case .rejectedToolCall(let rejection):
                // `.rejectedToolCall` is new as of mlx-swift-lm 348ff97: a tool-call-shaped
                // model output that failed parsing/authorization. There's no OpenAI wire
                // shape for it, so it isn't forwarded to the client — just logged. Per
                // `RejectedToolCall`'s doc comment, never log `rawTextPreview`; it may
                // contain sensitive argument text.
                print("[SwiftLM] Rejected tool call: reason=\(rejection.reason) tool=\(rejection.toolName ?? "?") detail=\(rejection.detail ?? "n/a")")

            case .info(let info):
                // `.info` is the producer's last yield, so the cache is no longer written once
                // it arrives. The prompt is saved here, not on the first chunk: that raced the
                // decode step the producer had already started on the same KVCacheSimple. An
                // early exit (stop sequence, disconnect) never reaches `.info`, so the
                // full-attention path saves at the prompt boundary before generating instead
                // (`saveAtBoundary`); only the paths that still save here skip on early exit.
                // The save does not wait for a chunk: a turn that is only a tool call never
                // yields one, and its prompt is exactly what the next turn of the loop needs.
                if let onPrefillDone { await onPrefillDone() }
                // The chunk count undercounts: tokens the decoder buffers (tool-call
                // bodies, partial text) emit no chunk. `info` carries the real count.
                completionTokenCount = info.generationTokenCount
                heartbeatTask?.cancel()
                heartbeatTask = nil
                activePrefillProgressHook = nil
                await prefillState.finish()
                if !stopped {
                    var reason: String
                    switch info.stopReason {
                    case .length:
                        reason = "length"
                    case .cancelled, .stop:
                        reason = hasToolCalls ? "tool_calls" : "stop"
                    @unknown default:
                        reason = "stop"
                    }
                    // Flush any buffered JSON prefix, withheld stop-sequence tail, or
                    // partial thinking tag before the finish chunk (#108, #233).
                    flushPendingText()
                    cont.yield(sseChunk(modelId: modelId, reasoningContent: nil, content: nil, finishReason: reason, id: streamId, created: streamCreated))
                    let genDur = Date().timeIntervalSince(genStart)
                    let genTokPerSec = genDur > 0 ? Double(completionTokenCount) / genDur : 0
                    if includeUsage {
                        cont.yield(sseUsageChunk(modelId: modelId, promptTokens: promptTokenCount, completionTokens: completionTokenCount, tokPerSec: genTokPerSec, durationMs: genDur * 1000, id: streamId, created: streamCreated))
                    }
                    cont.yield("data: [DONE]\r\n\r\n")
                    cont.finish()
                    // llama-server style: print newline then full response JSON
                    print("")  // end the real-time token stream line
                    let postMemSnap = MemoryUtils.snapshot()
                    print("srv  slot done: id 0 | gen_tokens=\(completionTokenCount) | OS_RAM=\(String(format: "%.1f", postMemSnap.os))GB | MEM_DEMAND=\(String(format: "%.1f", postMemSnap.demand))GB | GPU_MEM=\(String(format: "%.1f", postMemSnap.gpu))GB")
                    let dur = genDur
                    let tokPerSec = genTokPerSec
                    let logContent: Any = hasToolCalls ? NSNull() : fullText
                    let logResp: [String: Any] = [
                        "choices": [[
                            "index": 0,
                            "message": ["role": "assistant", "content": logContent],
                            "finish_reason": reason
                        ]],
                        "usage": [
                            "prompt_tokens": promptTokenCount,
                            "completion_tokens": completionTokenCount,
                            "total_tokens": promptTokenCount + completionTokenCount
                        ],
                        "timings": ["predicted_per_second": tokPerSec]
                    ]
                    if let logData = try? JSONSerialization.data(withJSONObject: logResp),
                       let logStr = String(data: logData, encoding: .utf8) {
                        print("srv  log_server_r: response: \(logStr)")
                        fflush(stdout)
                    }
                }
            default:
                // Events this build does not model (mlx-swift-lm's `.reasoning`, from the 2026-10
                // upstream sync) are ignored: SwiftLM still splits `<think>` out of `.chunk` text itself.
                break
            }
        }
        // Safety net: the tail is normally released in `case .info`, but a stream that
        // ends without one — a generation error, or cancellation mid-decode — would
        // otherwise discard up to maxStopLength-1 characters of real output, any text
        // held in the thinking tracker waiting on a partial tag, and in JSON mode the
        // whole buffered reply.
        if !stopped {
            flushPendingText()
        }
        let duration = Date().timeIntervalSince(genStart)
        await slot.finishStats(fallback: stats, tokens: completionTokenCount, duration: duration)
        cont.finish()
    }
    // If the client disconnects, Hummingbird tears down the response body,
    // terminating sseStream — cancel the consumer so the generation loop stops
    // and the defer above returns the slot instead of finishing a dead download.
    cont.onTermination = { _ in consumerTask.cancel() }
    return Response(
        status: .ok,
        headers: sseHeaders(),
        body: .init(asyncSequence: sseStream.map { ByteBuffer(string: $0) })
    )
}

// ── Chat Non-Streaming ───────────────────────────────────────────────────────

func handleChatNonStreaming(
    stream: AsyncStream<Generation>,
    modelId: String,
    stopSequences: [String],
    promptTokenCount: Int,
    enableThinking: Bool = false,
    thinkingPreOpened: Bool = false,
    jsonMode: Bool = false,
    tokenEcho: Bool = true,
    allowedToolCalls: Set<String>? = nil,
    slot: GenerationSlot,
    stats: ServerStats,
    genStart: Date,
    prefillStart: Date,
    onPrefillDone: (() async -> Void)? = nil
) async throws -> Response {
    var textBeforeTools = ""
    var segment = ""
    var completionTokenCount = 0
    var collectedToolCalls: [ToolCallResponse] = []
    var tcIndex = 0
    var generationStopReason: GenerateStopReason = .stop
    var firstToken = true
    let stopWindow = stopScanWindow(stopSequences)
    generationLoop: for await generation in stream {
        switch generation {
        case .chunk(let text, _):
            segment += text
            completionTokenCount += 1
            // End generation at the first stop sequence, as the streaming path does. The
            // text is trimmed below either way; continuing only spends compute and bills
            // the client for tokens that are discarded. `.info` never arrives on this
            // exit, so the count stays the chunk count.
            if !stopSequences.isEmpty,
               checkStopSequences(segment, stopSequences: stopSequences, lookback: stopWindow + text.count) != nil
            {
                break generationLoop
            }
            // GPU yield: prevent Metal from starving macOS WindowServer
            if completionTokenCount % 8 == 0 {
                try? await Task.sleep(for: .microseconds(50))
            }
            // Real-time stdout: on first token, log prefill completion + start generate line
            if firstToken {
                let prefillDur = Date().timeIntervalSince(prefillStart)
                let prefillTokPerSec = prefillDur > 0 ? Double(promptTokenCount) / prefillDur : 0
                let memSnap = MemoryUtils.snapshot()
                print("srv  slot update: id 0 | prefill done | n_tokens=\(promptTokenCount), t=\(String(format: "%.2f", prefillDur))s, \(String(format: "%.1f", prefillTokPerSec))t/s | OS_RAM=\(String(format: "%.1f", memSnap.os))GB | MEM_DEMAND=\(String(format: "%.1f", memSnap.demand))GB | GPU_MEM=\(String(format: "%.1f", memSnap.gpu))GB")
                print("srv  generate: id 0 | ", terminator: "")
                firstToken = false
            }
            if tokenEcho {
                print(text, terminator: "")
                fflush(stdout)
            }
        case .toolCall(let tc) where allowedToolCalls?.contains(tc.function.name) == false:
            // See the matching comment in `handleChatStreaming`: ruled out by `tool_choice`.
            print("[SwiftLM] Dropped tool call: tool=\(tc.function.name) is not allowed by tool_choice")
        case .toolCall(let tc):
            // As in handleChatStreaming, a stop sequence cannot span an emitted tool call.
            // Keep the text for the response, but start a fresh stop scan after the call.
            textBeforeTools += segment
            segment = ""
            let argsJson = serializeToolCallArgs(tc.function.arguments)
            collectedToolCalls.append(ToolCallResponse(
                id: "call_\(UUID().uuidString.prefix(8))",
                type: "function",
                function: ToolCallFunction(name: tc.function.name, arguments: argsJson)
            ))
            tcIndex += 1
        case .rejectedToolCall(let rejection):
            // See the matching comment in `handleChatStreaming`: log only, no wire shape.
            print("[SwiftLM] Rejected tool call: reason=\(rejection.reason) tool=\(rejection.toolName ?? "?") detail=\(rejection.detail ?? "n/a")")
        case .info(let info):
            // The producer's last yield; see the matching comment in `handleChatStreaming`.
            // The stop-sequence `break` above exits before `.info`; the paths that save at the
            // prompt boundary are unaffected, the others skip the save.
            if let onPrefillDone { await onPrefillDone() }
            generationStopReason = info.stopReason
            completionTokenCount = info.generationTokenCount  // real count; see handleChatStreaming
        default:
            // Events this build does not model (mlx-swift-lm's `.reasoning`, from the 2026-10
            // upstream sync) are ignored: SwiftLM still splits `<think>` out of `.chunk` text itself.
            break
        }
    }
    print("")  // end the real-time token stream line
    let postMemSnap = MemoryUtils.snapshot()
    print("srv  slot done: id 0 | gen_tokens=\(completionTokenCount) | OS_RAM=\(String(format: "%.1f", postMemSnap.os))GB | MEM_DEMAND=\(String(format: "%.1f", postMemSnap.demand))GB | GPU_MEM=\(String(format: "%.1f", postMemSnap.gpu))GB")
    let duration = Date().timeIntervalSince(genStart)
    await slot.finishStats(fallback: stats, tokens: completionTokenCount, duration: duration)
    slot.release()

    // ── Apply stop sequences to the final segment ──
    var finishReason: String
    switch generationStopReason {
    case .length:
        finishReason = "length"
    default:
        finishReason = "stop"
    }
    if let (trimmedText, _) = checkStopSequences(segment, stopSequences: stopSequences) {
        segment = trimmedText
        finishReason = "stop"
    }
    let fullText = textBeforeTools + segment

    // ── Thinking: extract <think>…</think> into reasoning_content ──
    var reasoningContent: String? = nil
    var responseContent = fullText
    if enableThinking {
        print("srv debug: pre-extract fullText=\(fullText.prefix(40).debugDescription)")
        let (extracted, remaining) = extractThinkingBlock(from: fullText, alreadyOpen: thinkingPreOpened)
        print("srv debug: extracted=\(extracted != nil ? "true" : "false"), remaining_len=\(remaining.count)")
        // `remaining` is already `fullText` when no tag was found, and it drops the closing
        // tag when the reasoning was empty (`</think>` first, e.g. a zero thinking budget).
        reasoningContent = extracted
        responseContent = remaining
    }

    // ── JSON mode cleanup ──
    if jsonMode {
        responseContent = cleanJSONModeResponse(responseContent)
    }

    let totalTokens = promptTokenCount + completionTokenCount
    let hasToolCalls = !collectedToolCalls.isEmpty

    let resp = ChatCompletionResponse(
        id: "chatcmpl-\(UUID().uuidString)",
        model: modelId,
        created: Int(Date().timeIntervalSince1970),
        choices: [
            Choice(
                index: 0,
                message: AssistantMessage(
                    role: "assistant",
                    content: responseContent.isEmpty && hasToolCalls ? nil : responseContent,
                    reasoningContent: reasoningContent,
                    toolCalls: hasToolCalls ? collectedToolCalls : nil
                ),
                finishReason: (hasToolCalls && finishReason != "length") ? "tool_calls" : finishReason
            )
        ],
        usage: TokenUsage(promptTokens: promptTokenCount, completionTokens: completionTokenCount, totalTokens: totalTokens),
        timings: ChatCompletionResponse.Timings(
            predictedPerSecond: duration > 0 ? Double(completionTokenCount) / duration : 0,
            predictedN: completionTokenCount,
            predictedMs: duration * 1000
        )
    )
    let encoded = try JSONEncoder().encode(resp)
    // llama-server style: log full response JSON on one line
    if let responseStr = String(data: encoded, encoding: .utf8) {
        print("srv  log_server_r: response: \(responseStr)")
        fflush(stdout)
    }
    return Response(
        status: .ok,
        headers: jsonHeaders(),
        body: .init(byteBuffer: ByteBuffer(data: encoded))
    )
}

/// Returns (thinkingContent, remainingContent) or (nil, original) if no block found.
///
/// - Parameter alreadyOpen: true when the chat template pre-opened the thinking block
///   at the end of the prompt, so `text` starts *inside* the block with no opening tag
///   of its own (issue #108). Everything up to the first closing tag is reasoning.
func extractThinkingBlock(from text: String, alreadyOpen: Bool = false) -> (String?, String) {
    // Prefix-only Gemma-style `thought\n` sits at `startIndex`, so when anchored it
    // always precedes any `<...>` tag that might appear later in the reply.
    let startTag = text.range(of: ThinkingStateTracker.thoughtPrefix, options: .anchored)
        ?? ThinkingStateTracker.firstRange(in: text, of: ThinkingStateTracker.openTags)

    // Template pre-opened the block. Only a tag at the very start means the model
    // re-emitted its own opening tag; a tag further in is the model *talking about* one
    // from inside its reasoning, and deferring to the tag path there silently discarded
    // everything before it. This matches the streaming tracker, which stays in the
    // thinking phase until a closing tag.
    if alreadyOpen, startTag.map({ $0.lowerBound != text.startIndex }) ?? true {
        guard let endRange = ThinkingStateTracker.firstRange(
            in: text, of: ThinkingStateTracker.closeTags)
        else {
            // Still thinking when generation stopped — no response content yet.
            return (text.isEmpty ? nil : text, "")
        }
        let thinking = String(text[text.startIndex..<endRange.lowerBound])
        let remaining = String(text[endRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return (thinking.isEmpty ? nil : thinking, remaining)
    }

    guard let startRange = startTag else {
        return (nil, text)
    }

    let leading = text[text.startIndex..<startRange.lowerBound]
    guard let endRange = ThinkingStateTracker.firstRange(
        in: text,
        of: ThinkingStateTracker.closeTags,
        range: startRange.upperBound..<text.endIndex)
    else {
        // Unclosed thinking block (still thinking when stopped)
        let thinking = String(text[startRange.upperBound...])
        let remaining = String(leading).trimmingCharacters(in: .whitespacesAndNewlines)
        return (thinking.isEmpty ? nil : thinking, remaining)
    }
    let thinking = String(text[startRange.upperBound..<endRange.lowerBound])
    let trailing = text[endRange.upperBound...]
    let remaining = (String(leading) + String(trailing)).trimmingCharacters(in: .whitespacesAndNewlines)
    return (thinking.isEmpty ? nil : thinking, remaining)
}

// ── Text Completions Handler ─────────────────────────────────────────────────

func handleTextCompletion(
    request: Request,
    bodyData: Data,
    config: ServerConfig,
    container: ModelContainer,
    semaphore: AsyncSemaphore,
    stats: ServerStats,
    channel: (any Channel)? = nil
) async throws -> Response {
    let compReq: TextCompletionRequest
    do {
        compReq = try JSONDecoder().decode(TextCompletionRequest.self, from: bodyData)
    } catch let error as DecodingError {
        return invalidRequestResponse(error)
    }
    let isStream = compReq.stream ?? false
    let emitPrefillProgress = prefillProgressEnabled(in: request)

    let tokenLimit = compReq.maxTokens ?? config.maxTokens
    let temperature = compReq.temperature.map(Float.init) ?? config.temp
    let topP = compReq.topP.map(Float.init) ?? config.topP
    let topK = compReq.topK ?? config.topK ?? 50
    let minP = compReq.minP.map(Float.init) ?? config.minP ?? 0.0
    let repeatPenalty = compReq.repetitionPenalty.map(Float.init) ?? config.repeatPenalty
    let stopSequences = compReq.stop?.values ?? []
    let includeUsage = compReq.streamOptions?.includeUsage ?? false

    var generateParams = GenerateParameters(
        maxTokens: tokenLimit,
        maxKVSize: config.ctxSize,
        temperature: temperature,
        topP: topP,
        topK: topK,
        minP: minP,
        repetitionPenalty: repeatPenalty,
        prefillStepSize: config.prefillSize
    )
    generateParams.prefill.progress = forwardPrefillProgress
    // Same seeding as the chat path; see the comment there (#219).
    let seed = samplingSeed(compReq.seed)
    generateParams.seed = seed
    if let seed { MLXRandom.seed(seed) }
    let params = generateParams

    let slot = try await acquireGenerationSlot(semaphore: semaphore, stats: stats, channel: channel)
    let genStart = Date()

    let userInput = UserInput(prompt: compReq.prompt)
    let lmInput = try await container.prepare(input: userInput)

    // ── Get actual prompt token count before generate() to avoid data race ──
    let promptTokenCount = lmInput.text.tokens.size
    if let rejection = await rejectLongPrompt(
        promptTokens: promptTokenCount, limit: config.maxPromptTokens, slot: slot, stats: stats)
    {
        return rejection
    }

    let modelId = config.modelId
    // Thinking stays inline in the completion text; see `withInlineReasoning`.
    let generateText: () async throws -> AsyncStream<Generation> = {
        try await container.perform { context in
            try MLXLMCommon.generate(input: lmInput, parameters: params, context: context.withInlineReasoning)
        }
    }

    if isStream {
        // Deferred: generateText runs prefill; inside the consumer task it
        // happens AFTER the response headers are on the wire (same rationale as
        // the chat path — no silent-prefill idle timeout).
        return handleTextStreaming(
            startGeneration: generateText,
            modelId: modelId, stopSequences: stopSequences,
            promptTokenCount: promptTokenCount, includeUsage: includeUsage,
            slot: slot, stats: stats,
            genStart: genStart, emitPrefillProgress: emitPrefillProgress
        )
    } else {
        // Same as the chat path: stop generating if the client goes away.
        return try await cancellingOnClientDisconnect(channel) {
            let stream = try await generateText()
            return try await handleTextNonStreaming(
                stream: stream, modelId: modelId, stopSequences: stopSequences,
                promptTokenCount: promptTokenCount, slot: slot, stats: stats, genStart: genStart
            )
        }
    }
}

// ── Text Streaming ───────────────────────────────────────────────────────────

func handleTextStreaming(
    startGeneration: @escaping () async throws -> AsyncStream<Generation>,
    modelId: String,
    stopSequences: [String],
    promptTokenCount: Int,
    includeUsage: Bool = false,
    slot: GenerationSlot,
    stats: ServerStats,
    genStart: Date,
    emitPrefillProgress: Bool
) -> Response {
    let (sseStream, cont) = AsyncStream<String>.makeStream()
    let prefillState = PrefillState()
    var heartbeatTask: Task<Void, Never>? = nil
    activePrefillProgressHook = nil
    if emitPrefillProgress {
        activePrefillProgressHook = { nPast, _ in
            Task { await prefillState.update(nPast: nPast) }
        }
        heartbeatTask = Task {
            var elapsed = 0
            while await !prefillState.done {
                try? await Task.sleep(for: .seconds(2))
                guard !Task.isCancelled else { break }
                if await !prefillState.done {
                    elapsed += 2
                    let nPast = await prefillState.nPast
                    _ = cont.yield(ssePrefillChunk(
                        nPast: nPast,
                        promptTokens: promptTokenCount,
                        elapsedSeconds: elapsed))
                }
            }
        }
    }
    // First byte before any model work — same liveness guarantee as the chat path.
    cont.yield(": connected\r\n\r\n")
    let keepaliveTask = startSSEKeepalive(cont)
    let consumerTask: Task<Void, Never> = Task {
        let streamId = "cmpl-\(UUID().uuidString)"
        let streamCreated = Int(Date().timeIntervalSince1970)
        var completionTokenCount = 0
        var fullText = ""
        var stopped = false
        var firstToken = true
        // As in chat, UTF-8 offsets stay valid when a grapheme spans chunks.
        var emittedByteCount = 0
        var heldStopTail = ""
        let stopWindow = stopScanWindow(stopSequences)
        // Unconditional cleanup: cancels the heartbeat and returns the generation
        // slot on ALL exit paths (completion, startGeneration failure, disconnect).
        defer {
            keepaliveTask.cancel()
            heartbeatTask?.cancel()
            heartbeatTask = nil
            activePrefillProgressHook = nil
            slot.release()
        }
        let stream: AsyncStream<Generation>
        do {
            stream = try await startGeneration()
        } catch {
            _ = cont.yield(sseErrorChunk(error))
            _ = cont.yield("data: [DONE]\r\n\r\n")
            await slot.finishStats(fallback: stats)
            cont.finish()
            return
        }
        for await generation in stream {
            if stopped { break }
            switch generation {
            case .chunk(let text, _):
                if firstToken {
                    heartbeatTask?.cancel()
                    heartbeatTask = nil
                    activePrefillProgressHook = nil
                    await prefillState.finish()
                    firstToken = false
                }
                completionTokenCount += 1
                fullText += text
                // GPU yield: prevent Metal from starving macOS WindowServer
                if completionTokenCount % 8 == 0 {
                    try? await Task.sleep(for: .microseconds(50))
                }
                // Keep ambiguous stop prefixes out of the stream (#126, #133).
                // On a match, release only the unsent bytes before the stop.
                if let (trimmedText, _) = checkStopSequences(
                    fullText, stopSequences: stopSequences, lookback: stopWindow + text.count
                ) {
                    let remainder = unstreamedTextBeforeStop(trimmedText, emittedByteCount: emittedByteCount)
                    if !remainder.isEmpty {
                        cont.yield(sseTextChunk(modelId: modelId, text: remainder, finishReason: nil, id: streamId, created: streamCreated))
                    }
                    cont.yield(sseTextChunk(modelId: modelId, text: "", finishReason: "stop", id: streamId, created: streamCreated))
                    if includeUsage {
                        let genDur = Date().timeIntervalSince(genStart)
                        let genTokPerSec = genDur > 0 ? Double(completionTokenCount) / genDur : 0
                        cont.yield(sseUsageChunk(
                            modelId: modelId, promptTokens: promptTokenCount,
                            completionTokens: completionTokenCount, tokPerSec: genTokPerSec,
                            durationMs: genDur * 1000, object: "text_completion",
                            id: streamId, created: streamCreated))
                    }
                    cont.yield("data: [DONE]\r\n\r\n")
                    cont.finish()
                    stopped = true
                } else {
                    let candidate = heldStopTail + text
                    let holdLength = pendingStopPrefixLength(candidate, stopSequences: stopSequences)
                    let releasable = String(candidate.dropLast(holdLength))
                    heldStopTail = String(candidate.suffix(holdLength))
                    if !releasable.isEmpty {
                        emittedByteCount += releasable.utf8.count
                        cont.yield(sseTextChunk(modelId: modelId, text: releasable, finishReason: nil, id: streamId, created: streamCreated))
                    }
                }
            case .toolCall, .rejectedToolCall:
                // Text-completion endpoint: tool calling has no wire representation here.
                break
            case .info(let info):
                // The chunk count undercounts: tokens the decoder buffers (tool-call
                // bodies, partial text) emit no chunk. `info` carries the real count.
                completionTokenCount = info.generationTokenCount
                heartbeatTask?.cancel()
                heartbeatTask = nil
                activePrefillProgressHook = nil
                await prefillState.finish()
                if !stopped {
                    var reason: String
                    switch info.stopReason {
                    case .length:
                        reason = "length"
                    case .cancelled, .stop:
                        reason = "stop"
                    @unknown default:
                        reason = "stop"
                    }
                    if !heldStopTail.isEmpty {
                        cont.yield(sseTextChunk(modelId: modelId, text: heldStopTail, finishReason: nil, id: streamId, created: streamCreated))
                        heldStopTail = ""
                    }
                    cont.yield(sseTextChunk(modelId: modelId, text: "", finishReason: reason, id: streamId, created: streamCreated))
                    if includeUsage {
                        let genDur = Date().timeIntervalSince(genStart)
                        let genTokPerSec = genDur > 0 ? Double(completionTokenCount) / genDur : 0
                        cont.yield(sseUsageChunk(
                            modelId: modelId, promptTokens: promptTokenCount,
                            completionTokens: completionTokenCount, tokPerSec: genTokPerSec,
                            durationMs: genDur * 1000, object: "text_completion",
                            id: streamId, created: streamCreated))
                    }
                    cont.yield("data: [DONE]\r\n\r\n")
                    stopped = true
                    cont.finish()
                }
            default:
                // Events this build does not model (mlx-swift-lm's `.reasoning`, from the 2026-10
                // upstream sync) are ignored: SwiftLM still splits `<think>` out of `.chunk` text itself.
                break
            }
        }
        // The tail never became a stop sequence, so it is ordinary output. Normally
        // released above; this covers a stream that ends without an .info event.
        if !stopped && !heldStopTail.isEmpty {
            cont.yield(sseTextChunk(modelId: modelId, text: heldStopTail, finishReason: nil, id: streamId, created: streamCreated))
            heldStopTail = ""
        }
        let duration = Date().timeIntervalSince(genStart)
        await slot.finishStats(fallback: stats, tokens: completionTokenCount, duration: duration)
        cont.finish()
    }
    cont.onTermination = { _ in consumerTask.cancel() }
    return Response(
        status: .ok,
        headers: sseHeaders(),
        body: .init(asyncSequence: sseStream.map { ByteBuffer(string: $0) })
    )
}

// ── Text Non-Streaming ───────────────────────────────────────────────────────

func handleTextNonStreaming(
    stream: AsyncStream<Generation>,
    modelId: String,
    stopSequences: [String],
    promptTokenCount: Int,
    slot: GenerationSlot,
    stats: ServerStats,
    genStart: Date
) async throws -> Response {
    var fullText = ""
    var completionTokenCount = 0
    var generationStopReason: GenerateStopReason = .stop
    let stopWindow = stopScanWindow(stopSequences)
    generationLoop: for await generation in stream {
        switch generation {
        case .chunk(let text, _):
            fullText += text
            completionTokenCount += 1
            // See handleChatNonStreaming: stop generating at the first stop sequence.
            if !stopSequences.isEmpty,
               checkStopSequences(fullText, stopSequences: stopSequences, lookback: stopWindow + text.count) != nil
            {
                break generationLoop
            }
            // GPU yield: prevent Metal from starving macOS WindowServer
            if completionTokenCount % 8 == 0 {
                try? await Task.sleep(for: .microseconds(50))
            }
        case .info(let info):
            generationStopReason = info.stopReason
            completionTokenCount = info.generationTokenCount  // real count; see handleChatStreaming
        case .toolCall, .rejectedToolCall:
            break
        default:
            // Events this build does not model (mlx-swift-lm's `.reasoning`, from the 2026-10
            // upstream sync) are ignored: SwiftLM still splits `<think>` out of `.chunk` text itself.
            break
        }
    }
    let duration = Date().timeIntervalSince(genStart)
    await slot.finishStats(fallback: stats, tokens: completionTokenCount, duration: duration)
    slot.release()

    // Same mapping as handleChatNonStreaming (#227). This path used to hardcode "stop",
    // so a completion cut off by max_tokens was reported as a natural end; the
    // streaming text path and both chat paths already said "length". A stop sequence
    // still wins below, whatever ended generation.
    var finishReason: String
    switch generationStopReason {
    case .length:
        finishReason = "length"
    default:
        finishReason = "stop"
    }
    if let (trimmedText, _) = checkStopSequences(fullText, stopSequences: stopSequences) {
        fullText = trimmedText
        finishReason = "stop"
    }

    let totalTokens = promptTokenCount + completionTokenCount

    let resp = TextCompletionResponse(
        id: "cmpl-\(UUID().uuidString)",
        model: modelId,
        created: Int(Date().timeIntervalSince1970),
        choices: [
            TextChoice(index: 0, text: fullText, finishReason: finishReason)
        ],
        usage: TokenUsage(promptTokens: promptTokenCount, completionTokens: completionTokenCount, totalTokens: totalTokens),
        timings: ChatCompletionResponse.Timings(
            predictedPerSecond: duration > 0 ? Double(completionTokenCount) / duration : 0,
            predictedN: completionTokenCount,
            predictedMs: duration * 1000
        )
    )
    let encoded = try JSONEncoder().encode(resp)
    return Response(
        status: .ok,
        headers: jsonHeaders(),
        body: .init(byteBuffer: ByteBuffer(data: encoded))
    )
}

// ── AsyncSemaphore — lightweight concurrency limiter ─────────────────────────

actor AsyncSemaphore {
    private enum Waiter {
        case uncancellable(CheckedContinuation<Void, Never>)
        case cancellable(id: UInt64, CheckedContinuation<Void, any Error>)

        func resume() {
            switch self {
            case .uncancellable(let continuation):
                continuation.resume()
            case .cancellable(_, let continuation):
                continuation.resume()
            }
        }
    }

    private let limit: Int
    private var count: Int
    private var waiters: [Waiter] = []
    private var nextWaiterID: UInt64 = 0

    init(limit: Int) {
        self.limit = limit
        self.count = limit
    }

    func wait() async {
        if count > 0 {
            count -= 1
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(.uncancellable(continuation))
        }
    }

    /// Waits for a slot like `wait()`, but removes the queued waiter and throws
    /// `CancellationError` if the calling task is cancelled before acquiring one.
    /// If `signal()` races with cancellation and hands this waiter a permit anyway,
    /// the permit is immediately returned via `signal()` before throwing so no slot
    /// is ever leaked.
    func waitCancellable() async throws {
        try Task.checkCancellation()
        if count > 0 {
            count -= 1
            return
        }
        let id = nextWaiterID
        nextWaiterID &+= 1
        try await withTaskCancellationHandler {
            try await self.suspendCancellable(id: id)
        } onCancel: {
            Task { await self.cancelWaiter(id: id) }
        }
    }

    private func suspendCancellable(id: UInt64) async throws {
        try Task.checkCancellation()
        if count > 0 {
            count -= 1
            return
        }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            if Task.isCancelled {
                continuation.resume(throwing: CancellationError())
            } else {
                waiters.append(.cancellable(id: id, continuation))
            }
        }
        if Task.isCancelled {
            signal()
            throw CancellationError()
        }
    }

    private func cancelWaiter(id: UInt64) {
        guard let index = waiters.firstIndex(where: {
            if case .cancellable(let waiterID, _) = $0 { return waiterID == id }
            return false
        }) else { return }
        let removed = waiters.remove(at: index)
        if case .cancellable(_, let continuation) = removed {
            continuation.resume(throwing: CancellationError())
        }
    }

    func signal() {
        if waiters.isEmpty {
            count = min(count + 1, limit)
        } else {
            let waiter = waiters.removeFirst()
            waiter.resume()
        }
    }
}

/// Acquires a generation slot, aborting early if the client disconnects or the
/// calling task is cancelled while waiting in the semaphore queue. Throwing
/// guarantees no slot was taken and `stats.requestStarted()` was not recorded.
func acquireGenerationSlot(
    semaphore: AsyncSemaphore,
    stats: ServerStats,
    channel: (any Channel)? = nil
) async throws -> GenerationSlot {
    try await cancellingOnClientDisconnect(channel) {
        try await semaphore.waitCancellable()
    }
    await stats.requestStarted()
    return GenerationSlot(semaphore: semaphore, stats: stats)
}

/// Holds one slot acquired from ``AsyncSemaphore`` (and optionally the paired
/// ``ServerStats`` active-request entry) and guarantees each is released/finished
/// exactly once — whichever of an explicit call or `deinit` fires first.
///
/// Without this, any `throw` after `semaphore.wait()` / `stats.requestStarted()`
/// (e.g. `container.prepare` or `startGeneration` failing) skipped the cleanup call
/// sites, permanently leaking the semaphore slot (wedging `--parallel 1`) and the
/// `swiftlm_requests_active` gauge on `/metrics`.
final class GenerationSlot: @unchecked Sendable {
    private let semaphore: AsyncSemaphore
    private let stats: ServerStats?
    private let lock = NSLock()
    private var released = false
    private var statsFinished = false

    init(semaphore: AsyncSemaphore, stats: ServerStats? = nil) {
        self.semaphore = semaphore
        self.stats = stats
    }

    func release() {
        lock.lock()
        let first = !released
        released = true
        lock.unlock()
        guard first else { return }
        // Bind locally: a closure that touches `self.semaphore` would capture
        // `self`, which the runtime rejects (dangling ref) when this is called
        // from `deinit`.
        let sem = semaphore
        Task { await sem.signal() }
    }

    /// Records the request as finished in the slot's `ServerStats` (or `fallback`
    /// when constructed without `stats`), at most once.
    func finishStats(fallback: ServerStats? = nil, tokens: Int = 0, duration: TimeInterval = 0) async {
        guard let target = stats ?? fallback else { return }
        lock.lock()
        let first = !statsFinished
        statsFinished = true
        lock.unlock()
        guard first else { return }
        await target.requestFinished(tokens: tokens, duration: duration)
    }

    deinit {
        release()
        guard let stats else { return }
        lock.lock()
        let first = !statsFinished
        statsFinished = true
        lock.unlock()
        guard first else { return }
        let s = stats
        Task { await s.requestFinished(tokens: 0, duration: 0) }
    }
}

// ── Client disconnect (non-streaming) ─────────────────────────────────────────

/// Request context that keeps the connection's channel. `BasicRequestContext` drops it,
/// and the non-streaming handlers need it to find out when the client goes away.
struct ConnectionRequestContext: RequestContext {
    var coreContext: CoreRequestContextStorage
    let channel: any Channel

    init(source: ApplicationRequestContextSource) {
        coreContext = .init(source: source)
        channel = source.channel
    }
}

/// Reports, once, that the client of a connection has stopped listening.
///
/// Hummingbird enables remote half-closure on its connections, so a client that closes
/// its socket mid-request shows up as `ChannelEvent.inputClosed`, not as a closed
/// channel; a reset shows up as `channelInactive`. The streaming handlers need neither,
/// because their next write fails and tears down the body stream, but a non-streaming
/// handler writes nothing until the end, so this is its only signal.
///
/// Installed at the head of the pipeline for the span of one request and removed after
/// it, so a keep-alive connection closing between requests is not taken for a client
/// abandoning one. Both callbacks run on the channel's event loop, and `fired` is only
/// touched there.
final class ClientDisconnectWatch: ChannelInboundHandler, RemovableChannelHandler, @unchecked Sendable {
    typealias InboundIn = ByteBuffer

    private let onDisconnect: @Sendable () -> Void
    private var fired = false

    init(onDisconnect: @escaping @Sendable () -> Void) {
        self.onDisconnect = onDisconnect
    }

    func userInboundEventTriggered(context: ChannelHandlerContext, event: Any) {
        if (event as? ChannelEvent) == .inputClosed { fire() }
        context.fireUserInboundEventTriggered(event)
    }

    func channelInactive(context: ChannelHandlerContext) {
        fire()
        context.fireChannelInactive()
    }

    private func fire() {
        guard !fired else { return }
        fired = true
        onDisconnect()
    }
}

/// A cancel request that may arrive before the task it is meant for exists.
final class DeferredCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var cancelTask: (@Sendable () -> Void)?

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let cancelTask = self.cancelTask
        lock.unlock()
        cancelTask?()
    }

    func attach<T: Sendable, E: Error>(_ task: Task<T, E>) {
        lock.lock()
        cancelTask = { task.cancel() }
        let cancelled = self.cancelled
        lock.unlock()
        if cancelled { task.cancel() }
    }
}

/// Runs `body`, a non-streaming generation (or queued slot wait), and cancels it if the
/// client disconnects or the calling task is cancelled meanwhile. Cancellation reaches the
/// producer through the generation stream, the same way it does when an SSE consumer is
/// cancelled: the model stops after the token in flight, the handler falls out of its loop
/// and releases the slot, and the response it builds goes to a closed socket. With no
/// channel (tests), `body` just runs.
func cancellingOnClientDisconnect<T: Sendable>(
    _ channel: (any Channel)?, _ body: @escaping @Sendable () async throws -> T
) async throws -> T {
    guard let channel else { return try await body() }
    let cancellation = DeferredCancellation()
    let watch = ClientDisconnectWatch { cancellation.cancel() }
    var watchInstalled = false
    // Installed before the work starts, so a disconnect in between is not missed. If
    // the channel is already closed the install fails, and the client has left.
    do {
        try await channel.pipeline.addHandler(watch, position: .first).get()
        watchInstalled = true
    } catch {
        cancellation.cancel()
    }
    defer {
        if watchInstalled {
            channel.pipeline.removeHandler(watch, promise: nil)
        }
    }
    if cancellation.isCancelled || Task.isCancelled {
        throw CancellationError()
    }
    let work = Task {
        if cancellation.isCancelled { throw CancellationError() }
        return try await body()
    }
    cancellation.attach(work)
    return try await withTaskCancellationHandler {
        try await work.value
    } onCancel: {
        cancellation.cancel()
    }
}

// ── CORS Middleware ───────────────────────────────────────────────────────────

struct CORSMiddleware<Context: RequestContext>: RouterMiddleware {
    let allowedOrigin: String

    func handle(_ request: Request, context: Context, next: (Request, Context) async throws -> Response) async throws -> Response {
        if request.method == .options {
            return Response(
                status: .noContent,
                headers: corsHeaders(for: request)
            )
        }
        var response = try await next(request, context)
        let headers = corsHeaders(for: request)
        for field in headers {
            response.headers.append(field)
        }
        return response
    }

    private func corsHeaders(for request: Request) -> HTTPFields {
        var fields: [HTTPField] = []
        if allowedOrigin == "*" {
            fields.append(HTTPField(name: HTTPField.Name("Access-Control-Allow-Origin")!, value: "*"))
        } else {
            let requestOrigin = request.headers[values: HTTPField.Name("Origin")!].first ?? ""
            if requestOrigin == allowedOrigin {
                fields.append(HTTPField(name: HTTPField.Name("Access-Control-Allow-Origin")!, value: allowedOrigin))
                fields.append(HTTPField(name: HTTPField.Name("Vary")!, value: "Origin"))
            }
        }
        fields.append(HTTPField(name: HTTPField.Name("Access-Control-Allow-Methods")!, value: "GET, POST, OPTIONS"))
        fields.append(HTTPField(name: HTTPField.Name("Access-Control-Allow-Headers")!, value: "Content-Type, Authorization, X-SwiftLM-Prefill-Progress"))
        return HTTPFields(fields)
    }
}

// ── API Key Authentication Middleware ────────────────────────────────────────

struct ApiKeyMiddleware<Context: RequestContext>: RouterMiddleware {
    let apiKey: String

    func handle(_ request: Request, context: Context, next: (Request, Context) async throws -> Response) async throws -> Response {
        // Exempt health and metrics endpoints from auth
        let path = request.uri.path
        if path == "/health" || path == "/metrics" {
            return try await next(request, context)
        }

        // Check Authorization header: "Bearer <key>"
        let authHeader = request.headers[values: .authorization].first ?? ""
        let expectedHeader = "Bearer \(apiKey)"

        if authHeader == expectedHeader || authHeader == apiKey {
            return try await next(request, context)
        }

        // Unauthorized
        let errorPayload = "{\"error\":{\"message\":\"Invalid API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}"
        return Response(
            status: .unauthorized,
            headers: jsonHeaders(),
            body: .init(byteBuffer: ByteBuffer(string: errorPayload))
        )
    }
}

// ── Stop Sequence Detection ──────────────────────────────────────────────────

/// Both streaming handlers release whole scalars. A later chunk may extend a
/// grapheme, but the emitted byte offset must still fall on a scalar boundary.
private func unstreamedTextBeforeStop(_ trimmed: String, emittedByteCount: Int) -> String {
    let tail = trimmed.utf8.dropFirst(emittedByteCount)
    assert(tail.startIndex.samePosition(in: trimmed.unicodeScalars) != nil,
           "Emitted UTF-8 prefix ended inside a Unicode scalar")
    return String(decoding: tail, as: UTF8.self)
}

/// How many trailing characters of `text` must be withheld because they could still turn
/// out to be the opening of a stop sequence.
///
/// The stop check only ever fires on the chunk that *completes* a stop sequence, so a
/// stop split across two chunks had its first part streamed before the match was visible:
/// `stop: ["\nUser:"]` arriving as `"\nUser"` then `":"` sent `"\nUser"` to the client —
/// the exact text the client asked to be cut (#126). Withholding the ambiguous tail until
/// the next chunk resolves it closes that window, at the cost of one chunk of latency on
/// the tail. This mirrors ThinkingStateTracker's partial-tag handling.
///
/// Returns 0 when nothing is ambiguous, so the common case emits immediately.
func pendingStopPrefixLength(_ text: String, stopSequences: [String]) -> Int {
    guard !stopSequences.isEmpty else { return 0 }
    let available = text.count
    var longest = 0
    for stop in stopSequences where !stop.isEmpty {
        let count = stop.count
        // A stop can span chunks even when it is one Character, e.g. CR + LF.
        // Single-byte characters cannot split, so skip the full length as usual.
        let canSplit = stop.utf8.count > count
        let limit = min(available, canSplit ? count : count - 1)
        for length in stride(from: limit, to: longest, by: -1) {
            let prefix = stop.prefix(length)
            if (length < count && text.hasSuffix(prefix)) ||
                (canSplit && endsInsideStopCharacter(text, prefix: prefix)) {
                longest = length
                break
            }
        }
    }
    return longest
}

private func endsInsideStopCharacter(_ text: String, prefix: Substring) -> Bool {
    guard let last = text.last, let target = prefix.last, last != target,
          text.dropLast().hasSuffix(prefix.dropLast()) else { return false }
    if target.isASCII { return last == "\r" && target == "\r\n" }
    // Use canonical decomposition so a split "e" + accent also matches a precomposed stop.
    let expected = String(target).decomposedStringWithCanonicalMapping
    guard expected.unicodeScalars.count > 1 else { return false }
    let received = last.isASCII ? String(last) : String(last).decomposedStringWithCanonicalMapping
    return expected.unicodeScalars.starts(with: received.unicodeScalars)
}

/// The context `generateMTP` should run against, and whether MTP applies at all.
///
/// Two shapes exist. Qwen3.5 and DeepSeek V4 carry MTP heads inside the main checkpoint,
/// so the main context is already an `MTPLanguageModel` and is used as-is. Gemma 4 ships
/// the heads as a separate assistant checkpoint: there the *assistant* is the
/// `MTPLanguageModel`, so it is swapped into a derived context while the tokenizer,
/// processor and configuration — and the KV cache passed alongside — stay the trunk's.
/// That mirrors the reference usage in Gemma4MTPBench, which passes the assistant as the
/// model and the main model's cache.
///
/// Returns nil when MTP does not apply, so callers fall through to plain generation.
func mtpContext(main: ModelContext, assistant: (any DualModelMTP)?) -> ModelContext? {
    if let assistant, let assistantModel = assistant as? (any LanguageModel) {
        return ModelContext(
            configuration: main.configuration,
            model: assistantModel,
            processor: main.processor,
            tokenizer: main.tokenizer
        )
    }
    return main.model is any MTPLanguageModel ? main : nil
}

/// Trims `text` at the earliest stop sequence it contains.
///
/// Earliest *in the text*, not first in the caller's list: returning whichever entry
/// happened to be listed first kept everything between the real stop and that one, so
/// `stop: ["\nUser:", "X"]` against `"abXc\nUser:"` streamed `"abXc"` when the client
/// had asked to stop at `X` (#126).
///
/// `lookback` limits the search to the last `lookback` characters. Streaming callers
/// pass the length of text appended since their last scan plus `stopScanWindow(_:)`:
/// everything before it was already checked without a match, so a new match must end
/// inside the new text.
/// Without it, re-scanning the whole response on every chunk is O(n²). `nil` scans all.
func checkStopSequences(_ text: String, stopSequences: [String], lookback: Int? = nil) -> (String, String)? {
    let searchStart = lookback.flatMap {
        text.index(text.endIndex, offsetBy: -$0, limitedBy: text.startIndex)
    } ?? text.startIndex
    let searched = text[searchStart...]
    var earliest: (index: String.Index, stop: String)?
    for stop in stopSequences where !stop.isEmpty {
        guard let range = searched.range(of: stop) else { continue }
        if earliest == nil || range.lowerBound < earliest!.index {
            earliest = (range.lowerBound, stop)
        }
    }
    guard let earliest else { return nil }
    return (String(text[text.startIndex..<earliest.index]), earliest.stop)
}

/// Whether a chat request thinks: the top-level `enable_thinking` wins, then
/// `chat_template_kwargs.enable_thinking`, then the server's `--thinking` flag.
func resolveThinking(topLevel: Bool?, kwarg: Bool?, serverFlag: Bool) -> Bool {
    topLevel ?? kwarg ?? serverFlag
}

/// The `additionalContext` a chat request hands to its chat template: every
/// `chat_template_kwargs` entry as the client sent it, with `enable_thinking` set to the
/// value the request's precedence rules decided (top-level field, then the kwarg, then the
/// server flag). Templates read their own names here (`thinking`, `reasoning_effort`,
/// `model_identity`, …), so nothing but that one key is interpreted by the server.
/// Nulls inside the values are handled later by `sanitizeForJinja`, as for tools.
func chatTemplateContext(kwargs: [String: AnyCodable]?, enableThinking: Bool) -> [String: any Sendable] {
    var context = AnyCodable.toSendable(kwargs) ?? [:]
    context["enable_thinking"] = enableThinking
    return context
}

/// The names the tokenizer fills in itself when it renders a chat template. Kwargs are
/// merged into the template context after them, so a `chat_template_kwargs` entry with one
/// of these names would replace the conversation, the tool list or the generation prompt
/// flag the server built for the request (#264).
let reservedTemplateKwargs: Set<String> = ["messages", "tools", "add_generation_prompt"]

/// The first reserved name a request's `chat_template_kwargs` uses, if any.
func reservedTemplateKwarg(in kwargs: [String: AnyCodable]?) -> String? {
    kwargs?.keys.sorted().first { reservedTemplateKwargs.contains($0) }
}

/// The sampler seed for a request `seed`. OpenAI's `seed` is a plain integer, so negative
/// values do arrive, and `UInt64(seed)` trapped on them — one such request took the whole
/// server down (#219). Taking the bit pattern keeps every distinct Int a distinct seed.
func samplingSeed(_ requested: Int?) -> UInt64? {
    requested.map { UInt64(bitPattern: Int64($0)) }
}

/// Characters of already-checked text a streaming stop scan must look back over: the
/// longest stop string, plus one because a chunk can merge with the previous character
/// into a single grapheme.
func stopScanWindow(_ stopSequences: [String]) -> Int {
    (stopSequences.map(\.count).max() ?? 0) + 1
}

// ── Helpers ───────────────────────────────────────────────────────────────────

func jsonHeaders() -> HTTPFields {
    HTTPFields([HTTPField(name: .contentType, value: "application/json")])
}

let prefillProgressHeaderName = HTTPField.Name("X-SwiftLM-Prefill-Progress")!

func parseTruthyHeaderValue(_ value: String?) -> Bool {
    guard let value else { return false }
    switch value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "1", "on", "true", "yes":
        return true
    default:
        return false
    }
}

func prefillProgressEnabled(in request: Request) -> Bool {
    parseTruthyHeaderValue(request.headers[values: prefillProgressHeaderName].first)
}

func sseHeaders() -> HTTPFields {
    HTTPFields([
        HTTPField(name: .contentType, value: "text/event-stream"),
        HTTPField(name: .cacheControl, value: "no-cache"),
        HTTPField(name: HTTPField.Name("X-Accel-Buffering")!, value: "no"),
    ])
}

/// OpenAI-shaped `context_length_exceeded` body when `promptTokens` is over the
/// `--max-prompt-tokens` limit, else nil (always nil when no limit is set).
///
/// It uses OpenAI's wording and code so agent clients recognise it and compact
/// their history instead of retrying the same prompt.
func promptTooLongBody(promptTokens: Int, limit: Int?) -> String? {
    guard let limit, promptTokens > limit else { return nil }
    return "{\"error\":{\"message\":\"This model's maximum context length is \(limit) tokens. However, your messages resulted in \(promptTokens) tokens.\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}"
}

/// Components that cap reasoning at `budget` tokens, or nil when no cap applies (no budget,
/// thinking off, or a model that declares no reasoning protocol). Throws `ThinkingBudgetError`
/// for a budget the request cannot honour, e.g. a `max_tokens` too small for the budget plus
/// the answer.
///
/// The transition is `.immediate`: the model's own `</think>` closes the span with no extra
/// text. Qwen3.5 declares no validated hard-budget transition, so this is an opt-in.
func thinkingBudgetComponents(
    budget: Int?, enableThinking: Bool, reasoning: ReasoningConfig?,
    tokenizer: any MLXLMCommon.Tokenizer, parameters: GenerateParameters
) throws -> GenerationComponents? {
    guard let budget, enableThinking, let reasoning else { return nil }
    let configuration = try ThinkingBudgetConfiguration(
        maximumTokenCount: budget, transitionOverride: .immediate)
    let components = try GenerationComponents().applyingThinkingBudget(
        configuration, reasoning: reasoning, tokenizer: tokenizer)
    try components.validate(parameters: parameters)
    return components
}

/// OpenAI-shaped 400 body for a reasoning budget the request cannot honour.
func thinkingBudgetErrorBody(_ error: ThinkingBudgetError) -> String {
    let payload: [String: Any] = ["error": [
        "message": error.errorDescription ?? "Invalid thinking budget.",
        "type": "invalid_request_error",
        "code": "invalid_thinking_budget",
    ]]
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
          let json = String(data: data, encoding: .utf8)
    else {
        return "{\"error\":{\"message\":\"Invalid thinking budget.\",\"type\":\"invalid_request_error\",\"code\":\"invalid_thinking_budget\"}}"
    }
    return json
}

/// Releases the slot and returns a 400 when the prompt is over `--max-prompt-tokens`,
/// else nil. Runs before prefill, so a rejected prompt costs no GPU work.
func rejectLongPrompt(promptTokens: Int, limit: Int?, slot: GenerationSlot, stats: ServerStats) async -> Response? {
    guard let limit, let body = promptTooLongBody(promptTokens: promptTokens, limit: limit) else { return nil }
    print("srv  slot_reject: id 0 | prompt=\(promptTokens)t exceeds max_prompt_tokens=\(limit)")
    await slot.finishStats(fallback: stats)
    slot.release()
    return Response(status: .badRequest, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(string: body)))
}

/// The 400 for a request body that does not decode. OpenAI answers these with
/// `invalid_request_error` and names the offending `param`; the OpenAI SDKs treat a 400
/// as final but retry a 5xx, so answering a decode failure with 500 `server_error` cost
/// every malformed request three attempts and told the client the server was at fault.
func invalidRequestResponse(_ error: DecodingError) -> Response {
    Response(
        status: .badRequest,
        headers: jsonHeaders(),
        body: .init(byteBuffer: ByteBuffer(string: invalidRequestJSON(error)))
    )
}

func invalidRequestJSON(_ error: DecodingError) -> String {
    func dotted(_ path: [CodingKey]) -> String {
        path.map { $0.intValue.map(String.init) ?? $0.stringValue }.joined(separator: ".")
    }
    let message: String
    let path: [CodingKey]
    switch error {
    case .keyNotFound(let key, let context):
        path = context.codingPath + [key]
        message = "Missing required parameter: '\(dotted(path))'."
    case .typeMismatch(_, let context):
        path = context.codingPath
        message = "Invalid type for '\(dotted(path))': \(context.debugDescription)"
    case .valueNotFound(_, let context):
        path = context.codingPath
        message = "Missing value for '\(dotted(path))'."
    case .dataCorrupted(let context):
        path = context.codingPath
        message = context.debugDescription
    @unknown default:
        path = []
        message = String(describing: error)
    }
    var payload: [String: Any] = ["message": message, "type": "invalid_request_error"]
    if !path.isEmpty { payload["param"] = dotted(path) }
    guard let data = try? JSONSerialization.data(withJSONObject: ["error": payload]),
          let json = String(data: data, encoding: .utf8)
    else {
        return "{\"error\":{\"message\":\"invalid request\",\"type\":\"invalid_request_error\"}}"
    }
    return json
}

/// Build an OpenAI-style `{"error":{...}}` body for a server error. The message
/// is JSON-encoded, so quotes, backslashes and newlines in it stay valid JSON.
func errorJSON(_ error: Error) -> String {
    let payload: [String: Any] = ["error": [
        "message": String(describing: error),
        "type": "server_error",
        "code": "internal_error",
    ]]
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
          let json = String(data: data, encoding: .utf8)
    else {
        return "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\",\"code\":\"internal_error\"}}"
    }
    return json
}

/// Build an OpenAI-style SSE `error` event for a failure after the stream's
/// headers are already sent (the client sees HTTP 200).
func sseErrorChunk(_ error: Error) -> String {
    "data: \(errorJSON(error))\r\n\r\n"
}

/// Build a chat.completion.chunk SSE event.
/// - reasoningContent: if non-nil, added to delta as "reasoning_content" (llama-server thinking style)
/// - content: if non-nil, added to delta as "content" (standard response text)
/// Both may be nil simultaneously (used for the final finish_reason chunk).
func sseChunk(
    modelId: String,
    reasoningContent: String?,
    content: String?,
    finishReason: String?,
    id: String = "chatcmpl-\(UUID().uuidString)",
    created: Int = Int(Date().timeIntervalSince1970)
) -> String {
    var deltaObj: [String: Any] = [:]
    // Always include role on the very first chunk when we have content
    if reasoningContent != nil || content != nil {
        deltaObj["role"] = "assistant"
    }
    if let rc = reasoningContent {
        deltaObj["reasoning_content"] = rc
    }
    if let c = content {
        deltaObj["content"] = c
    }
    var choiceObj: [String: Any] = [
        "index": 0,
        "delta": deltaObj,
    ]
    if let finishReason {
        choiceObj["finish_reason"] = finishReason
    }
    let chunk: [String: Any] = [
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": modelId,
        "choices": [choiceObj]
    ]
    let data = try! JSONSerialization.data(withJSONObject: chunk)
    return "data: \(String(data: data, encoding: .utf8)!)\r\n\r\n"
}

/// Prefill-progress heartbeat chunk — emitted every 2s while the server is processing the prompt
/// when explicitly enabled via `X-SwiftLM-Prefill-Progress: true`.
/// It is sent as a named SSE event (`event: prefill_progress`).
/// Format mirrors llama-server's slot_update event:
///   n_past          : tokens evaluated so far (real value from chunked prefill, or 0 for single-chunk)
///   n_prompt_tokens : total prompt token count
///   fraction        : n_past / n_prompt_tokens (0.0–1.0), useful for progress bars
///   elapsed_seconds : wall-clock time since the request started
/// Note: `model` is intentionally omitted — clients can correlate from preceding stream chunks.
/// Note: `on` is accepted as a truthy header value for parity with common reverse proxy conventions.
/// Issue #168: `choices: []` is present so strict OpenAI chunk validators (opencode's
/// ChatCompletionChunk union) accept the payload even when they parse every `data:` line
/// regardless of `event:`. The named event alone was not enough.
func ssePrefillChunk(nPast: Int = 0, promptTokens: Int, elapsedSeconds: Int) -> String {
    let fraction = promptTokens > 0 ? Double(nPast) / Double(promptTokens) : 0.0
    let chunk: [String: Any] = [
        "status": "processing",
        "n_past": nPast,
        "n_prompt_tokens": promptTokens,
        "fraction": fraction,
        "elapsed_seconds": elapsedSeconds,
        "choices": [Any]()
    ]
    let data = try! JSONSerialization.data(withJSONObject: chunk)
    return "event: prefill_progress\r\ndata: \(String(data: data, encoding: .utf8)!)\r\n\r\n"
}

func sseUsageChunk(
    modelId: String,
    promptTokens: Int,
    completionTokens: Int,
    tokPerSec: Double? = nil,
    durationMs: Double? = nil,
    object: String = "chat.completion.chunk",
    id: String = "chatcmpl-\(UUID().uuidString)",
    created: Int = Int(Date().timeIntervalSince1970)
) -> String {
    var usage: [String: Any] = [
        "prompt_tokens": promptTokens,
        "completion_tokens": completionTokens,
        "total_tokens": promptTokens + completionTokens
    ]
    if let tokPerSec, let durationMs {
        usage["timings"] = [
            "predicted_per_second": tokPerSec,
            "predicted_n": completionTokens,
            "predicted_ms": durationMs
        ]
    }
    let chunk: [String: Any] = [
        "id": id,
        "object": object,
        "created": created,
        "model": modelId,
        "choices": [] as [[String: Any]],
        "usage": usage
    ]
    let data = try! JSONSerialization.data(withJSONObject: chunk)
    return "data: \(String(data: data, encoding: .utf8)!)\r\n\r\n"
}

func sseToolCallChunk(
    modelId: String,
    index: Int,
    name: String,
    arguments: String,
    id: String = "chatcmpl-\(UUID().uuidString)",
    created: Int = Int(Date().timeIntervalSince1970)
) -> String {
    let chunk: [String: Any] = [
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": modelId,
        "choices": [[
            "index": 0,
            "delta": [
                "role": "assistant",
                "tool_calls": [[
                    "index": index,
                    "id": "call_\(UUID().uuidString.prefix(8))",
                    "type": "function",
                    "function": [
                        "name": name,
                        "arguments": arguments,
                    ] as [String: Any],
                ] as [String: Any]],
            ] as [String: Any],
        ] as [String: Any]]
    ]
    let data = try! JSONSerialization.data(withJSONObject: chunk)
    return "data: \(String(data: data, encoding: .utf8)!)\r\n\r\n"
}

func sseTextChunk(
    modelId: String,
    text: String,
    finishReason: String?,
    id: String = "cmpl-\(UUID().uuidString)",
    created: Int = Int(Date().timeIntervalSince1970)
) -> String {
    var choiceObj: [String: Any] = [
        "index": 0,
        "text": text,
    ]
    if let finishReason {
        choiceObj["finish_reason"] = finishReason
    }
    let chunk: [String: Any] = [
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": modelId,
        "choices": [choiceObj]
    ]
    let data = try! JSONSerialization.data(withJSONObject: chunk)
    return "data: \(String(data: data, encoding: .utf8)!)\r\n\r\n"
}

func serializeToolCallArgs(_ args: [String: JSONValue]) -> String {
    let anyDict = args.mapValues { $0.anyValue }
    guard let data = try? JSONSerialization.data(withJSONObject: anyDict) else {
        return "{}"
    }
    return String(data: data, encoding: .utf8) ?? "{}"
}

// ── OpenAI-compatible types ───────────────────────────────────────────────────

struct StreamOptions: Decodable {
    let includeUsage: Bool?
    enum CodingKeys: String, CodingKey {
        case includeUsage = "include_usage"
    }
}

struct ResponseFormat: Decodable {
    let type: String
}

struct ChatCompletionRequest: Decodable {
    /// Message content can be a plain string or an array of content parts (text + image_url)
    struct Message: Decodable {
        let role: String
        let content: MessageContent?
        let name: String?
        let tool_calls: [ToolCallResponse]?
        let tool_call_id: String?

        /// Extract plain text from content (handles both string and multipart)
        var textContent: String {
            guard let content = content else { return "" }
            switch content {
            case .string(let s): return s
            case .parts(let parts):
                return parts.compactMap { part in
                    if part.type == "text" { return part.text }
                    return nil
                }.joined(separator: "\n")
            }
        }

        /// Extract images from multipart content (base64 data URIs and HTTP URLs)
        func extractImages() -> [UserInput.Image] {
            guard let content = content, case .parts(let parts) = content else { return [] }
            return parts.compactMap { part -> UserInput.Image? in
                guard part.type == "image_url", let imageUrl = part.imageUrl else { return nil }
                let urlStr = imageUrl.url
                // Handle base64 data URIs: data:image/png;base64,...
                if urlStr.hasPrefix("data:") {
                    guard let commaIdx = urlStr.firstIndex(of: ",") else { return nil }
                    let base64Str = String(urlStr[urlStr.index(after: commaIdx)...])
                    guard let data = Data(base64Encoded: base64Str),
                          let ciImage = CIImage(data: data) else { return nil }
                    return .ciImage(ciImage)
                }
                // Handle HTTP/HTTPS URLs
                if let url = URL(string: urlStr),
                   (url.scheme == "http" || url.scheme == "https") {
                    return .url(url)
                }
                // Handle file URLs
                if let url = URL(string: urlStr) {
                    return .url(url)
                }
                return nil
            }
        }

        /// Extract audio from multipart content
        func extractAudio() -> [UserInput.Audio] {
            guard let content = content, case .parts(let parts) = content else { return [] }
            return parts.compactMap { part -> UserInput.Audio? in
                guard part.type == "input_audio", let audio = part.inputAudio else { return nil }
                
                // Be tolerant of optional data URI prefixes like "data:audio/wav;base64,"
                var base64Str = audio.data
                if base64Str.hasPrefix("data:") {
                    if let commaIdx = base64Str.firstIndex(of: ",") {
                        base64Str = String(base64Str[base64Str.index(after: commaIdx)...])
                    }
                }
                
                if let data = Data(base64Encoded: base64Str, options: .ignoreUnknownCharacters) {
                    return .data(data, format: audio.format)
                } else {
                    print("[Server] Fatal Base64 parse error for audio data!")
                }
                return nil
            }
        }

        /// Convert OpenAI JSON spec message to internal Chat.Message
        func toChatMessage() -> Chat.Message {
            let text = textContent
            let imgs = extractImages()
            let aud = extractAudio()
            
            switch role {
            case "system", "developer":
                return .system(text, images: imgs, audios: aud)
            case "assistant":
                // `Chat.Message.assistant(...)` takes `[ToolCall]?` as of
                // mlx-swift-lm 348ff97 (previously a raw `[[String: any Sendable]]?`
                // dictionary array), and no longer accepts `audios:` — assistant
                // messages don't carry input audio.
                var formattedToolCalls: [ToolCall]? = nil
                if let tc = tool_calls, !tc.isEmpty {
                    formattedToolCalls = tc.map { call in
                        // `call.function.arguments` is the raw JSON-string form (as sent
                        // by an OpenAI-style client); `ToolCall.Function` wants it decoded
                        // into `[String: JSONValue]`. Fall back to an empty dict if it
                        // isn't valid JSON rather than dropping the whole tool call.
                        let argsDict: [String: JSONValue]
                        if let data = call.function.arguments.data(using: .utf8),
                            let decoded = try? JSONDecoder().decode([String: JSONValue].self, from: data)
                        {
                            argsDict = decoded
                        } else {
                            argsDict = [:]
                        }
                        return ToolCall(
                            function: .init(name: call.function.name, arguments: argsDict),
                            id: call.id)
                    }
                }
                return .assistant(text, images: imgs, toolCalls: formattedToolCalls)
            case "tool":
                return .tool(text, id: tool_call_id, name: name)
            default:
                return .user(text, images: imgs, audios: aud)
            }
        }
    }

    /// Message content: either a plain string or structured multipart content
    enum MessageContent: Decodable {
        case string(String)
        case parts([ContentPart])

        init(from decoder: Swift.Decoder) throws {
            let svc = try decoder.singleValueContainer()
            if let str = try? svc.decode(String.self) {
                self = .string(str)
            } else {
                // Propagate the failing part's coding path to the 400 response.
                // Falling back to empty text also lost every valid sibling part.
                self = .parts(try svc.decode([ContentPart].self))
            }
        }
    }

    struct ContentPart: Decodable {
        let type: String
        let text: String?
        let imageUrl: ImageUrlContent?
        let inputAudio: InputAudioContent?

        enum CodingKeys: String, CodingKey {
            case type, text
            case imageUrl = "image_url"
            case inputAudio = "input_audio"
        }

        init(from decoder: Swift.Decoder) throws {
            let fields = try decoder.container(keyedBy: CodingKeys.self)
            let kind = try fields.decode(String.self, forKey: .type)

            // A missing payload for the declared type would silently drop this part.
            func payload<T: Decodable>(_ key: CodingKeys) throws -> T? {
                if key.rawValue == kind {
                    return try fields.decode(T.self, forKey: key)
                }
                return try fields.decodeIfPresent(T.self, forKey: key)
            }

            type = kind
            text = try payload(.text)
            imageUrl = try payload(.imageUrl)
            inputAudio = try payload(.inputAudio)
        }
    }

    struct ImageUrlContent: Decodable {
        let url: String
        let detail: String?
    }

    struct InputAudioContent: Decodable {
        let data: String
        let format: String
    }

    struct ToolDef: Decodable {
        let type: String
        let function: ToolFuncDef
    }
    struct ToolFuncDef: Decodable {
        let name: String
        let description: String?
        let parameters: [String: AnyCodable]?
    }
    let model: String?
    let messages: [Message]
    let stream: Bool?
    let maxTokens: Int?
    /// OpenAI's current name for `max_tokens` (which it deprecated). Clients that send
    /// only this, e.g. pi for any provider it does not recognise, were silently capped
    /// at the server's `--max-tokens` instead.
    let maxCompletionTokens: Int?
    let temperature: Double?
    let topP: Double?
    let topK: Int?
    let minP: Double?
    let repetitionPenalty: Double?
    let frequencyPenalty: Double?
    let presencePenalty: Double?
    let tools: [ToolDef]?
    let toolChoice: ToolChoice?
    let stop: StopSequences?
    let seed: Int?
    let streamOptions: StreamOptions?
    let responseFormat: ResponseFormat?
    /// Per-request Jinja template kwargs, passed to the chat template as sent: any JSON
    /// value, since templates read more than booleans (`{"enable_thinking": false}` for
    /// Qwen3, `{"thinking": true}` for DeepSeek V3.1, `{"reasoning_effort": "high"}` for
    /// gpt-oss). `enable_thinking` keeps its own precedence rules in `handleChatCompletion`.
    let chatTemplateKwargs: [String: AnyCodable]?
    /// Per-request reasoning-token cap; overrides `--thinking-budget`.
    let thinkingBudget: Int?
    /// Top-level thinking override emitted by Aegis-AI gateway
    let enableThinking: Bool?
    /// Number of bits for native MLX quantized KV cache (nil = no quantization).
    /// Only 4 and 8 are supported by the underlying MLX QuantizedKVCache.
    /// Enables `QuantizedKVCache` instead of `KVCacheSimple`.  Separate from `--turbo-kv`.
    let kvBits: Int?

    enum CodingKeys: String, CodingKey {
        case model, messages, stream, temperature, tools, stop, seed
        case maxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case frequencyPenalty = "frequency_penalty"
        case presencePenalty = "presence_penalty"
        case streamOptions = "stream_options"
        case responseFormat = "response_format"
        case chatTemplateKwargs = "chat_template_kwargs"
        case enableThinking = "enable_thinking"
        case thinkingBudget = "thinking_budget"
        case kvBits = "kv_bits"
        case toolChoice = "tool_choice"
    }

    /// The tools this request offers the model once `tool_choice` is applied: none of
    /// them for "none", only the named one for a function choice, all of them otherwise.
    /// A choice that names a function `tools` does not declare is a client error, thrown
    /// as the decode error a bad `tool_choice` value gives so both get the same 400.
    func offeredTools() throws -> [ToolDef]? {
        switch toolChoice {
        case .noTools?:
            return nil
        case .function(let name)?:
            guard let tool = tools?.first(where: { $0.function.name == name }) else {
                throw DecodingError.dataCorrupted(.init(
                    codingPath: [CodingKeys.toolChoice],
                    debugDescription: "Invalid value for 'tool_choice': the function '\(name)' is not in 'tools'."))
            }
            return [tool]
        case .auto?, .required?, nil:
            return tools
        }
    }

    /// The function names a reply may call, or nil when `tool_choice` does not narrow
    /// them. Leaving a tool out of the prompt does not stop a model from calling it,
    /// most of all when the history already holds such calls.
    var allowedToolCalls: Set<String>? {
        switch toolChoice {
        case .noTools?: return []
        case .function(let name)?: return [name]
        case .auto?, .required?, nil: return nil
        }
    }
}

/// OpenAI's `tool_choice`: "none", "auto" or "required", or an object that names one
/// function. The field was not decoded at all, so "none" could still be answered with a
/// tool call and a misspelt value went unnoticed.
enum ToolChoice: Decodable, Equatable {
    /// "none": the model answers in text. Not `.none`, which reads as nil on an optional.
    case noTools
    /// "auto", also what an absent field means: the model decides.
    case auto
    /// "required": accepted and handled like "auto". Nothing here can force a call yet.
    case required
    /// `{"type":"function","function":{"name":"get_weather"}}`: only this function.
    case function(String)

    private struct Named: Decodable {
        struct Function: Decodable { let name: String }
        let type: String
        let function: Function
    }

    init(from decoder: Swift.Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let mode = try? container.decode(String.self) {
            switch mode {
            case "none": self = .noTools
            case "auto": self = .auto
            case "required": self = .required
            default:
                throw DecodingError.dataCorruptedError(
                    in: container,
                    debugDescription: "Invalid value for 'tool_choice': '\(mode)'. Expected \"none\", \"auto\", \"required\" or a function object.")
            }
            return
        }
        let named = try container.decode(Named.self)
        guard named.type == "function" else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Invalid value for 'tool_choice': the object type '\(named.type)' is not supported, only 'function'.")
        }
        self = .function(named.function.name)
    }
}

/// OpenAI's `stop` is "string / array / null": a single sequence may be sent bare, and
/// several clients do. Decoding only the array form answered those requests with a 500.
struct StopSequences: Decodable {
    let values: [String]

    init(from decoder: Swift.Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let single = try? container.decode(String.self) {
            values = [single]
        } else {
            values = try container.decode([String].self)
        }
    }
}

struct TextCompletionRequest: Decodable {
    let model: String?
    let prompt: String
    let stream: Bool?
    let maxTokens: Int?
    let temperature: Double?
    let topP: Double?
    let topK: Int?
    let minP: Double?
    let repetitionPenalty: Double?
    let stop: StopSequences?
    let seed: Int?
    let streamOptions: StreamOptions?

    enum CodingKeys: String, CodingKey {
        case model, prompt, stream, temperature, stop, seed
        case maxTokens = "max_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case streamOptions = "stream_options"
    }
}

struct ChatCompletionResponse: Encodable {
    let id: String
    let object: String = "chat.completion"
    let model: String
    let created: Int
    let choices: [Choice]
    let usage: TokenUsage
    let timings: Timings?

    struct Timings: Encodable {
        let predictedPerSecond: Double
        let predictedN: Int
        let predictedMs: Double

        enum CodingKeys: String, CodingKey {
            case predictedPerSecond = "predicted_per_second"
            case predictedN = "predicted_n"
            case predictedMs = "predicted_ms"
        }
    }
}

struct Choice: Encodable {
    let index: Int
    let message: AssistantMessage
    let finishReason: String

    enum CodingKeys: String, CodingKey {
        case index, message
        case finishReason = "finish_reason"
    }
}

struct AssistantMessage: Encodable {
    let role: String
    let content: String?
    /// Separated reasoning/thinking content (llama-server compatible).
    /// Only present when the model produced a <think>…</think> block.
    let reasoningContent: String?
    let toolCalls: [ToolCallResponse]?

    init(role: String, content: String?, reasoningContent: String? = nil, toolCalls: [ToolCallResponse]? = nil) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls
    }

    enum CodingKeys: String, CodingKey {
        case role, content
        case reasoningContent = "reasoning_content"
        case toolCalls = "tool_calls"
    }
}

struct ToolCallResponse: Codable {
    let id: String
    let type: String
    let function: ToolCallFunction
}

struct ToolCallFunction: Codable {
    let name: String
    let arguments: String
}

struct TextCompletionResponse: Encodable {
    let id: String
    let object: String = "text_completion"
    let model: String
    let created: Int
    let choices: [TextChoice]
    let usage: TokenUsage
    let timings: ChatCompletionResponse.Timings?
}

struct TextChoice: Encodable {
    let index: Int
    let text: String
    let finishReason: String

    enum CodingKeys: String, CodingKey {
        case index, text
        case finishReason = "finish_reason"
    }
}

// AnyCodable: a Sendable-compatible type-erased JSON value.
// `value` stores only Sendable-compatible Foundation types: Bool, Int, Double,
// String, NSNull, [AnyCodable.SendableValue], [String: AnyCodable.SendableValue]
// AnyCodable: a type-erased JSON value that bridges to Foundation types.
// Marked @unchecked Sendable: all stored types (Bool/Int/Double/String/NSNull/
// recursive AnyCodable) are in fact Sendable; `Any` is used for ergonomic storage.
// AnyCodable: type-erased Decodable wrapper over JSON scalars/arrays/objects.
// `value` holds Sendable-safe Foundation types (Bool/Int/Double/String/NSNull + collections).
struct AnyCodable: @unchecked Sendable {
    let value: Any

    static func toSendable(_ dict: [String: AnyCodable]?) -> [String: any Sendable]? {
        guard let dict else { return nil }
        return dict.mapValues { $0.value as any Sendable }
    }
}

extension AnyCodable: Decodable {
    init(from decoder: Swift.Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { value = NSNull(); return }
        if let b = try? c.decode(Bool.self)   { value = b; return }
        if let i = try? c.decode(Int.self)    { value = i; return }
        if let d = try? c.decode(Double.self) { value = d; return }
        if let s = try? c.decode(String.self) { value = s; return }
        if let a = try? c.decode([AnyCodable].self) { value = a.map { $0.value }; return }
        if let o = try? c.decode([String: AnyCodable].self) { value = o.mapValues { $0.value }; return }
        value = NSNull()
    }
}

struct TokenUsage: Encodable {
    let promptTokens: Int
    let completionTokens: Int
    let totalTokens: Int

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
    }
}

// ── ALM Factory & Tokenizer Bridging ──────────────────────────────────────────

public struct ALMUserInputProcessor: UserInputProcessor, @unchecked Sendable {
    let tokenizer: MLXLMCommon.Tokenizer
    let configuration: ModelConfiguration
    let messageGenerator: MessageGenerator
    let fusionProcessor: MultimodalFusionProcessor
    let numAudioEmbeddings: Int

    public init(
        tokenizer: any MLXLMCommon.Tokenizer, configuration: ModelConfiguration,
        messageGenerator: MessageGenerator,
        boaToken: Int = 255010, eoaToken: Int = 255011,
        numAudioEmbeddings: Int = 128
    ) {
        self.tokenizer = tokenizer
        self.configuration = configuration
        self.messageGenerator = messageGenerator
        self.fusionProcessor = MultimodalFusionProcessor(boaToken: boaToken, eoaToken: eoaToken)
        self.numAudioEmbeddings = numAudioEmbeddings
    }

    public func prepare(input: UserInput) throws -> LMInput {
        let messages = messageGenerator.generate(from: input)
        do {
            print("Messages:", messages); let promptTokensInt = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext)
            
            // Check if there is audio to interleave
            if !input.audios.isEmpty {
                print("[ALM] Interleaving Audio Tokens into prompt.")
                // Mock num audio embeddings for now - typically derived from the model or audio lengths
                let rawSequence = fusionProcessor.interleave(
                    textTokens: promptTokensInt,
                    numAudioEmbeddings: numAudioEmbeddings,
                    audioFirst: true
                )
                return LMInput(tokens: MLXArray(rawSequence))
            }
            
            return LMInput(tokens: MLXArray(promptTokensInt))
        } catch MLXLMCommon.TokenizerError.missingChatTemplate {
            let prompt = messages.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
            let promptTokens = tokenizer.encode(text: prompt)
            return LMInput(tokens: MLXArray(promptTokens))
        }
    }
}

// `class X: ModelFactory` (the constrained `GenericModelFactory<ModelContext,
// ModelContainer>` typealias) is no longer a legal inheritance clause as of
// mlx-swift-lm 348ff97 — a class can't inherit from a protocol type that
// supplies primary associated-type arguments. Upstream's own factories
// (`LLMModelFactory`, `VLMModelFactory`) switched to conforming to the
// unconstrained `GenericModelFactory` protocol directly, letting `ContextType`/
// `ContainerType` be inferred as `ModelContext`/`ModelContainer` from the
// `_load`/`_wrap` implementations below; do the same here.
public final class ALMModelFactory: GenericModelFactory, @unchecked Sendable {
    public static let shared = ALMModelFactory()
    public let typeRegistry: ModelTypeRegistry = LLMTypeRegistry.shared
    public let modelRegistry: AbstractModelRegistry = LLMRegistry.shared
    
    public init() {}

    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContext {
        let context = try await LLMModelFactory.shared._load(configuration: configuration, tokenizerLoader: tokenizerLoader)
        
        let tokens = OmniModelFactory.extractMultimodalTokens(configuration: configuration)
        let messageGenerator = DefaultMessageGenerator()
        let processor = ALMUserInputProcessor(
            tokenizer: context.tokenizer,
            configuration: context.configuration,
            messageGenerator: messageGenerator,
            boaToken: tokens.boa,
            eoaToken: tokens.eoa,
            numAudioEmbeddings: tokens.numAudio
        )
        
        return .init(
            configuration: context.configuration,
            model: context.model,
            processor: processor,
            tokenizer: context.tokenizer
        )
    }
}

public struct OmniUserInputProcessor: UserInputProcessor, @unchecked Sendable {
    let vlmProcessor: any UserInputProcessor
    let fusionProcessor: MultimodalFusionProcessor
    let numAudioEmbeddings: Int
    
    public init(vlmProcessor: any UserInputProcessor, boaToken: Int = 255010, eoaToken: Int = 255011, numAudioEmbeddings: Int = 128) {
        self.vlmProcessor = vlmProcessor
        self.fusionProcessor = MultimodalFusionProcessor(boaToken: boaToken, eoaToken: eoaToken)
        self.numAudioEmbeddings = numAudioEmbeddings
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        // Run standard VLM image substitution & image array processing
        let vlmInput = try await vlmProcessor.prepare(input: input)
        
        let tokens = vlmInput.text.tokens.asArray(Int.self)
        
        // If the VLM processor already natively extracted and processed the audio, do NOT mangle its layout with dummy interleaving!
        if vlmInput.audio != nil {
            return vlmInput
        }
        
        if !input.audios.isEmpty && !tokens.isEmpty {
            print("[Omni] Interleaving Audio Tokens into VLM prompt structure.")
            let rawSequence = fusionProcessor.interleave(
                textTokens: tokens,
                numAudioEmbeddings: numAudioEmbeddings,
                audioFirst: false // Append audio after vision context typically
            )
            return LMInput(text: .init(tokens: MLXArray(rawSequence)), image: vlmInput.image, audio: vlmInput.audio)
        }
        
        return vlmInput
    }
}

// See the comment on `ALMModelFactory` above: conform to the unconstrained
// `GenericModelFactory` protocol, not the constrained `ModelFactory` typealias.
public final class OmniModelFactory: GenericModelFactory, @unchecked Sendable {
    public static let shared = OmniModelFactory()
    public let typeRegistry: ModelTypeRegistry = VLMTypeRegistry.shared
    public let modelRegistry: AbstractModelRegistry = VLMRegistry.shared
    
    public init() {}

    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContext {
        let vlmContext = try await VLMModelFactory.shared._load(configuration: configuration, tokenizerLoader: tokenizerLoader)
        let tokens = OmniModelFactory.extractMultimodalTokens(configuration: configuration)
        let omniProcessor = OmniUserInputProcessor(
            vlmProcessor: vlmContext.processor,
            boaToken: tokens.boa,
            eoaToken: tokens.eoa,
            numAudioEmbeddings: tokens.numAudio
        )
        
        return .init(
            configuration: vlmContext.configuration,
            model: vlmContext.model,
            processor: omniProcessor,
            tokenizer: vlmContext.tokenizer
        )
    }

    @available(*, deprecated, message: "Use extractMultimodalTokens(configuration:).numAudio instead")
    public static func extractNumAudioEmbeddings(configuration: ResolvedModelConfiguration) -> Int {
        extractMultimodalTokens(configuration: configuration).numAudio
    }

    public static func extractMultimodalTokens(configuration: ResolvedModelConfiguration) -> (numAudio: Int, boa: Int, eoa: Int) {
        let configurationURL = configuration.modelDirectory.appending(component: "config.json")
        var numAudio = 128
        var boa = 255010
        var eoa = 255011
        
        if let data = try? Data(contentsOf: configurationURL),
           let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            
            // Extract num_audio_embeddings
            if let subsampling = dict["subsampling_conv_channels"] as? [Int] {
                numAudio = subsampling.first ?? 128
            } else if let audioConfig = dict["audio_config"] as? [String: Any],
               let embeddings = audioConfig["num_audio_embeddings"] as? Int {
                numAudio = embeddings
            }
            
            // Extract BOA/EOA tokens
            if let b = dict["boa_token_id"] as? Int { boa = b }
            else if let b = (dict["audio_config"] as? [String: Any])?["boa_token_id"] as? Int { boa = b }
            
            if let e = dict["eoa_token_id"] as? Int { eoa = e }
            else if let e = (dict["audio_config"] as? [String: Any])?["eoa_token_id"] as? Int { eoa = e }
        }
        return (numAudio, boa, eoa)
    }
}
