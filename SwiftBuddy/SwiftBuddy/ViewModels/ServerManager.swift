import CoreFoundation
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore
import ServiceLifecycle
#if canImport(MLXInferenceCore)
import MLXInferenceCore
#endif

struct ServerStartupConfiguration: Codable, Equatable, Sendable {
    var autoStart: Bool = true
    var host: String = "127.0.0.1"
    var port: Int = 5413
    var parallelSlots: Int = 1
    var corsOrigin: String = ""
    var apiKey: String = ""

    private static let storageKey = "swiftlm.server.startupConfiguration"

    var normalized: ServerStartupConfiguration {
        var copy = self
        copy.host = copy.host.trimmingCharacters(in: .whitespacesAndNewlines)
        if copy.host.isEmpty { copy.host = "127.0.0.1" }
        copy.port = min(max(copy.port, 1), 65_535)
        copy.parallelSlots = max(copy.parallelSlots, 1)
        copy.corsOrigin = copy.corsOrigin.trimmingCharacters(in: .whitespacesAndNewlines)
        copy.apiKey = copy.apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        return copy
    }

    static func load() -> ServerStartupConfiguration {
        guard let data = UserDefaults.standard.data(forKey: storageKey),
              let decoded = try? JSONDecoder().decode(ServerStartupConfiguration.self, from: data) else {
            return ServerStartupConfiguration()
        }
        return decoded.normalized
    }

    func save() {
        guard let data = try? JSONEncoder().encode(normalized) else { return }
        UserDefaults.standard.set(data, forKey: Self.storageKey)
    }
}

private var swiftBuddyJSONHeaders: HTTPFields {
    HTTPFields([HTTPField(name: .contentType, value: "application/json")])
}

private func swiftBuddyJSONString(_ value: String) -> String {
    guard let data = try? JSONEncoder().encode(value),
          let string = String(data: data, encoding: .utf8) else {
        return "\"\""
    }
    return string
}

private func swiftBuddyInvalidRequest(_ message: String, param: String? = nil) -> Response {
    let parameter = param.map { #","param":\#(swiftBuddyJSONString($0))"# } ?? ""
    let body = #"{"error":{"message":\#(swiftBuddyJSONString(message)),"type":"invalid_request_error"\#(parameter)}}"#
    return Response(status: .badRequest, headers: swiftBuddyJSONHeaders,
                    body: .init(byteBuffer: ByteBuffer(string: body)))
}

/// Decode only the generation options this endpoint implements. Other OpenAI
/// fields remain available to the existing message and compatibility handling.
private struct SwiftBuddyGenerationOptions: Decodable {
    private enum CodingKeys: String, CodingKey {
        case temperature, seed, stop, stream
        case responseFormat = "response_format"
        case topP = "top_p", topK = "top_k", minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case maxTokens = "max_tokens", maxCompletionTokens = "max_completion_tokens"
    }

    struct InvalidField: Error {
        let name: String
    }

    let temperature: Float?
    let topP: Float?
    let topK: Int?
    let minP: Float?
    let repetitionPenalty: Double?
    let maxTokens: Int?
    let maxCompletionTokens: Int?
    let seed: Int?
    let stop: [String]
    let stream: Bool
    let responseFormat: ResponseFormat?

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        func decode<T: Decodable>(_ type: T.Type, _ key: CodingKeys) throws -> T? {
            do { return try values.decodeIfPresent(type, forKey: key) }
            catch { throw InvalidField(name: key.rawValue) }
        }
        func float(_ key: CodingKeys) throws -> Float? {
            let value = try decode(Float.self, key)
            if let value, !value.isFinite { throw InvalidField(name: key.rawValue) }
            return value
        }
        do {
            responseFormat = try values.decodeIfPresent(ResponseFormat.self, forKey: .responseFormat)
        } catch let DecodingError.typeMismatch(_, context) {
            throw InvalidField(name: context.codingPath.map(\.stringValue).joined(separator: "."))
        } catch let DecodingError.valueNotFound(_, context) {
            throw InvalidField(name: context.codingPath.map(\.stringValue).joined(separator: "."))
        } catch let DecodingError.keyNotFound(key, context) {
            throw InvalidField(name: (context.codingPath + [key]).map(\.stringValue).joined(separator: "."))
        } catch {
            throw InvalidField(name: CodingKeys.responseFormat.rawValue)
        }
        temperature = try float(.temperature)
        topP = try float(.topP)
        topK = try decode(Int.self, .topK)
        let decodedMinP = try decode(Double.self, .minP)
        if let decodedMinP, !decodedMinP.isFinite || !(0...1).contains(decodedMinP) {
            throw InvalidField(name: CodingKeys.minP.rawValue)
        }
        minP = decodedMinP.map(Float.init)
        // The CLI decodes Double? and converts to Float for GenerateParameters.
        // Preserve its optional decoding and allow the same numeric range.
        repetitionPenalty = try values.decodeIfPresent(Double.self, forKey: .repetitionPenalty)
        maxTokens = try decode(Int.self, .maxTokens)
        maxCompletionTokens = try decode(Int.self, .maxCompletionTokens)
        seed = try decode(Int.self, .seed)
        stop = try decode(StopSequences.self, .stop)?.values ?? []
        // Match the CLI's strict optional Boolean decoding without NSNumber bridging.
        stream = try values.decodeIfPresent(Bool.self, forKey: .stream) ?? false
    }

    func apply(to config: inout GenerationConfig) {
        if let temperature { config.temperature = temperature }
        if let topP { config.topP = topP }
        if let topK { config.topK = topK }
        if let minP { config.minP = minP }
        if let repetitionPenalty { config.repetitionPenalty = Float(repetitionPenalty) }
        if let limit = maxTokens ?? maxCompletionTokens { config.maxTokens = limit }
        if let seed { config.seed = UInt64(bitPattern: Int64(seed)) }
    }
}

private struct SwiftBuddyCORSMiddleware<Context: RequestContext>: RouterMiddleware {
    let allowedOrigin: String

    func handle(_ request: Request, context: Context, next: (Request, Context) async throws -> Response) async throws -> Response {
        if request.method == .options {
            return Response(status: .noContent, headers: corsHeaders(for: request))
        }

        var response = try await next(request, context)
        for field in corsHeaders(for: request) {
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

private struct SwiftBuddyAPIKeyMiddleware<Context: RequestContext>: RouterMiddleware {
    let apiKey: String

    func handle(_ request: Request, context: Context, next: (Request, Context) async throws -> Response) async throws -> Response {
        let path = request.uri.path
        if path == "/health" || path == "/metrics" {
            return try await next(request, context)
        }

        let authHeader = request.headers[values: .authorization].first ?? ""
        if authHeader == "Bearer \(apiKey)" || authHeader == apiKey {
            return try await next(request, context)
        }

        return Response(
            status: .unauthorized,
            headers: swiftBuddyJSONHeaders,
            body: .init(byteBuffer: ByteBuffer(string: #"{"error":{"message":"Invalid API key","type":"invalid_request_error","code":"invalid_api_key"}}"#))
        )
    }
}

/// Coordinates graceful shutdown of a single `ServerManager` run so `stop()` and
/// `restart(engine:)` release Hummingbird's listening socket cleanly before a subsequent
/// `start(...)` binds again, with a bounded fallback cancellation if a client holds a
/// connection open.
private final class ServerRun: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    private var finished = false
    private var serviceGroup: ServiceGroup?
    private var task: Task<Void, Never>?
    private var forceCancelWatchdog: Task<Void, Never>?

    var isStopped: Bool {
        lock.withLock { stopped }
    }

    func setTask(_ task: Task<Void, Never>) {
        lock.withLock {
            self.task = task
        }
    }

    /// Registers `group` immediately before `group.run()`. Returns `false` if
    /// `requestStop()` was already called so the caller skips binding the socket.
    func attach(_ group: ServiceGroup) -> Bool {
        lock.withLock {
            if stopped { return false }
            serviceGroup = group
            return true
        }
    }

    /// Cancels any pending fallback watchdog once the server task exits.
    func markFinished() {
        let watchdog: Task<Void, Never>? = lock.withLock {
            finished = true
            serviceGroup = nil
            let existing = forceCancelWatchdog
            forceCancelWatchdog = nil
            return existing
        }
        watchdog?.cancel()
    }

    func requestStop(gracePeriodNanoseconds: UInt64 = 2_000_000_000) {
        let (group, runningTask, shouldWatch): (ServiceGroup?, Task<Void, Never>?, Bool) = lock.withLock {
            if stopped { return (nil, nil, false) }
            stopped = true
            let existingGroup = serviceGroup
            serviceGroup = nil
            return (existingGroup, task, !finished && task != nil)
        }

        if let group {
            Task.detached {
                await group.triggerGracefulShutdown()
            }
        }

        if shouldWatch, let runningTask {
            let watchdog = Task.detached {
                try? await Task.sleep(nanoseconds: gracePeriodNanoseconds)
                guard !Task.isCancelled else { return }
                runningTask.cancel()
            }
            let cancelImmediately: Bool = lock.withLock {
                if finished { return true }
                forceCancelWatchdog = watchdog
                return false
            }
            if cancelImmediately {
                watchdog.cancel()
            }
        }
    }
}

@MainActor
final class ServerManager: ObservableObject {
    @Published var isOnline = false
    @Published var host: String = "127.0.0.1"
    @Published var port: Int = 5413
    @Published private(set) var startupConfiguration: ServerStartupConfiguration
    @Published private(set) var runningConfiguration: ServerStartupConfiguration?
    @Published private(set) var restartRequired = false

    private let persistConfiguration: (ServerStartupConfiguration) -> Void
    /// Maximum time `stop()` / `restart(engine:)` waits for graceful shutdown before
    /// force-cancelling stuck client connections (e.g. an active SSE stream).
    var shutdownGracePeriodNanoseconds: UInt64 = 2_000_000_000
    private var activeRun: ServerRun?
    private var task: Task<Void, Never>?
    /// Previously stopped server task that must finish releasing its listening socket
    /// before a subsequent `start(...)` binds (avoids `EADDRINUSE` during same-port restarts).
    private var retiringTask: Task<Void, Never>?
    /// Monotonic token incremented on every `start` and `stop` so an unwinding prior run
    /// cannot clobber a newer run's `isOnline` or `runningConfiguration` state.
    private var runID: UInt64 = 0

    init(
        configuration: ServerStartupConfiguration? = nil,
        persistConfiguration: @escaping (ServerStartupConfiguration) -> Void = { $0.save() }
    ) {
        let resolved = (configuration ?? ServerStartupConfiguration.load()).normalized
        self.persistConfiguration = persistConfiguration
        self.startupConfiguration = resolved
        self.host = resolved.host
        self.port = resolved.port
    }

    /// Resolves the model ID reported by `/v1/models` and `/v1/chat/completions`.
    /// Preserves `loadedModelId` while the engine is `.generating` so `/v1/models` polls
    /// and concurrent FIFO-queued completions still report the loaded model instead of
    /// falling back to `"none"` / `"local"`, while keeping the fallback during `.idle`,
    /// `.downloading`, `.loading`, and `.error`.
    nonisolated static func activeModelId(
        state: ModelState,
        loadedModelId: String?,
        fallback: String
    ) -> String {
        switch state {
        case .ready(let id):
            return id
        case .generating:
            return loadedModelId ?? fallback
        case .idle, .downloading, .loading, .error:
            return fallback
        }
    }

    private struct InvalidMessageContent: LocalizedError {
        let messageIndex: Int

        var errorDescription: String? {
            "Invalid content in message at index \(messageIndex)"
        }
    }

    nonisolated static func parseContent(_ content: Any?, messageIndex: Int) throws -> String {
        guard let content, !(content is NSNull) else { return "" }
        if let text = content as? String { return text }

        let invalidContent = InvalidMessageContent(messageIndex: messageIndex)
        guard let parts = content as? [Any] else { throw invalidContent }
        return try parts.compactMap { part -> String? in
            guard let fields = part as? [String: Any], let type = fields["type"] as? String else {
                throw invalidContent
            }
            guard type == "text" else { return nil }
            guard let text = fields["text"] as? String else { throw invalidContent }
            return text
        }.joined(separator: "\n")
    }

    nonisolated static func makeRouter(
        configuration: ServerStartupConfiguration,
        modelState: @escaping @Sendable () async -> (ModelState, String?),
        loadConfig: @escaping @Sendable () -> GenerationConfig = { GenerationConfig.load() },
        generate: @escaping @Sendable ([ChatMessage], GenerationConfig) -> AsyncStream<GenerationToken>,
        generateWithTools: (@Sendable ([ChatMessage], GenerationConfig, [[String: any Sendable]]?, BuddyThinkingRequest) -> AsyncStream<GenerationToken>)? = nil
    ) -> Router<BasicRequestContext> {
        let router = Router()

        if !configuration.corsOrigin.isEmpty {
            router.add(middleware: SwiftBuddyCORSMiddleware(allowedOrigin: configuration.corsOrigin))
        }

        if !configuration.apiKey.isEmpty {
            router.add(middleware: SwiftBuddyAPIKeyMiddleware(apiKey: configuration.apiKey))
        }

        router.get("/health") { _, _ -> Response in
            let body = """
            {"status":"ok","message":"SwiftBuddy Local Server","host":\(swiftBuddyJSONString(configuration.host)),"port":\(configuration.port),"parallel":\(configuration.parallelSlots),"cors":\(swiftBuddyJSONString(configuration.corsOrigin.isEmpty ? "disabled" : configuration.corsOrigin)),"auth":"\(configuration.apiKey.isEmpty ? "disabled" : "enabled")"}
            """
            let buffer = ByteBuffer(string: body)
            return Response(status: .ok, headers: swiftBuddyJSONHeaders, body: .init(byteBuffer: buffer))
        }

        // ── /v1/models ─────────────────────────────────────────
        router.get("/v1/models") { _, _ -> Response in
            let (state, loadedModelId) = await modelState()
            let modelId = Self.activeModelId(
                state: state,
                loadedModelId: loadedModelId,
                fallback: "none"
            )
            // Use swiftBuddyJSONString to safely escape the model ID —
            // model IDs with slashes (e.g. "mlx-community/Qwen3") are safe,
            // but quotes or control chars would break the JSON structure.
            let body = "{\"object\":\"list\",\"data\":[{\"id\":\(swiftBuddyJSONString(modelId)),\"object\":\"model\",\"owned_by\":\"swiftbuddy\"}]}"
            return Response(status: .ok, headers: swiftBuddyJSONHeaders,
                            body: .init(byteBuffer: ByteBuffer(string: body)))
        }

        // ── /v1/chat/completions (OpenAI-compatible, streaming + non-streaming) ──
        router.post("/v1/chat/completions") { request, _ -> Response in
            // 1. Parse body
            guard let bodyData = try? await request.body.collect(upTo: 4 * 1024 * 1024) else {
                return swiftBuddyInvalidRequest("Invalid JSON body")
            }
            let data = Data(buffer: bodyData)
            let options: SwiftBuddyGenerationOptions
            do {
                options = try JSONDecoder().decode(SwiftBuddyGenerationOptions.self, from: data)
            } catch let error as SwiftBuddyGenerationOptions.InvalidField {
                return swiftBuddyInvalidRequest("Invalid value for '\(error.name)'",
                    param: error.name.hasPrefix("response_format") ? error.name : nil)
            } catch DecodingError.typeMismatch(_, let context) where context.codingPath.last?.stringValue == "stream" {
                return swiftBuddyInvalidRequest("Invalid type for 'stream': \(context.debugDescription)", param: "stream")
            } catch DecodingError.typeMismatch(_, let context) where context.codingPath.last?.stringValue == "repetition_penalty" {
                return swiftBuddyInvalidRequest("Invalid type for 'repetition_penalty': \(context.debugDescription)", param: "repetition_penalty")
            } catch {
                return swiftBuddyInvalidRequest("Invalid JSON body")
            }
            guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return swiftBuddyInvalidRequest("Invalid JSON body")
            }

            let streamRequested = options.stream

            let tools: [[String: any Sendable]]?
            let allowedToolCalls: Set<String>?
            let thinking: BuddyThinkingRequest
            do {
                let toolOptions = try JSONDecoder().decode(BuddyToolOptions.self, from: data)
                tools = try toolOptions.selectedTools()
                allowedToolCalls = toolOptions.allowedToolCalls
                thinking = toolOptions.thinking
            } catch {
                return swiftBuddyInvalidRequest("Invalid tools or tool_choice")
            }
            // 2. Map messages
            guard let messages = json["messages"] as? [Any] else {
                return swiftBuddyInvalidRequest("'messages' must be an array")
            }
            var chatMessages: [ChatMessage] = []
            for (index, value) in messages.enumerated() {
                guard let message = value as? [String: Any] else {
                    return swiftBuddyInvalidRequest("Message at index \(index) must be an object")
                }
                guard let role = message["role"] as? String else {
                    return swiftBuddyInvalidRequest("Invalid role in message at index \(index)")
                }
                let content: String
                do {
                    content = try Self.parseContent(message["content"], messageIndex: index)
                } catch {
                    return swiftBuddyInvalidRequest(error.localizedDescription)
                }
                let metadata: BuddyHistoryMetadata
                do {
                    metadata = try JSONDecoder().decode(BuddyHistoryMetadata.self, from: JSONSerialization.data(withJSONObject: message)
                    )
                } catch {
                    return swiftBuddyInvalidRequest("Invalid tool metadata in message at index \(index)")
                }
                let canonical: ChatMessage.Role
                switch role {
                case "system", "developer": canonical = .system
                case "assistant": canonical = .assistant
                case "tool": canonical = .tool
                default: canonical = .user
                }
                chatMessages.append(ChatMessage(role: canonical, content: content,
                    toolCalls: metadata.tool_calls, toolCallID: metadata.tool_call_id, name: metadata.name))
            }
            let jsonMode = options.responseFormat?.type == "json_object"
            if jsonMode {
                if chatMessages.first?.role == .system {
                    chatMessages[0].content += "\n\n" + JSONModeSupport.instruction
                } else {
                    chatMessages.insert(.system(JSONModeSupport.instruction), at: 0)
                }
            }

            // 3. Build request config from persisted user defaults + per-request overrides
            var reqConfig = loadConfig()
            options.apply(to: &reqConfig)
            // OpenAI frequency/presence penalties remain separate from repetition_penalty.

            let (state, loadedModelId) = await modelState()
            let modelId = Self.activeModelId(
                state: state,
                loadedModelId: loadedModelId,
                fallback: "local"
            )
            let reqId   = "chatcmpl-\(UUID().uuidString.prefix(8))"
            let created = Int(Date().timeIntervalSince1970)
            // Escape model ID once — used in both streaming and non-streaming paths.
            // Slashes in HF model IDs (e.g. "mlx-community/Qwen3") are safe inside
            // JSON strings, but quotes/control chars in custom model names would break.
            let escapedModelId = swiftBuddyJSONString(modelId)

            let structured = json["tools"] != nil || json["tool_choice"] != nil || chatMessages.contains {
                $0.role == .tool || $0.toolCalls != nil || $0.toolCallID != nil || $0.name != nil
            }
            let tokens: AsyncStream<GenerationToken>
            if structured, let generateWithTools {
                tokens = generateWithTools(chatMessages, reqConfig, tools, thinking)
            } else {
                tokens = generate(chatMessages, reqConfig)
            }
            if streamRequested {
                // ── SSE streaming ───────────────────────────────────
                var sseHeaders = HTTPFields()
                sseHeaders.append(HTTPField(name: .contentType, value: "text/event-stream; charset=utf-8"))
                sseHeaders.append(HTTPField(name: HTTPField.Name("Cache-Control")!, value: "no-cache"))
                sseHeaders.append(HTTPField(name: HTTPField.Name("X-Accel-Buffering")!, value: "no"))

                let sseStream = Self.makeSSEStream(
                    tokenStream: tokens,
                    reqId: reqId,
                    created: created,
                    escapedModelId: escapedModelId,
                    stopSequences: options.stop + chatStopMarkers,
                    jsonMode: jsonMode,
                    allowedToolCalls: allowedToolCalls,
                    includeAssistantRole: structured
                )
                return Response(status: .ok, headers: sseHeaders,
                                body: .init(asyncSequence: sseStream))

            } else {
                // ── Non-streaming: collect full response ────────────
                var fullText = ""
                var matcher = StopSequenceMatcher(options.stop + chatStopMarkers)
                var calls: [BuddyToolCall] = []
                var length = false
                var iterator = tokens.makeAsyncIterator()
                while let token = await iterator.next() {
                    if token.finishReason == .length { length = true; continue }
                    if let call = token.toolCall {
                        guard allowedToolCalls?.contains(call.function.name) != false else { continue }
                        fullText += matcher.finish()
                        matcher = StopSequenceMatcher(options.stop + chatStopMarkers)
                        calls.append(call)
                        continue
                    }
                    fullText += matcher.append(token.text)
                    if matcher.matched {
                        await Self.cancelTokenStream(tokens)
                        break
                    }
                }
                fullText += matcher.finish()
                if jsonMode { fullText = JSONModeSupport.cleanJSONModeResponse(fullText) }
                guard let body = try? BuddyCompletionWire.completion(id: reqId, model: modelId, created: created, text: fullText, calls: calls, length: length) else {
                    return swiftBuddyInvalidRequest("Unable to encode completion")
                }
                var buffer = ByteBufferAllocator().buffer(capacity: body.count)
                buffer.writeBytes(body)
                return Response(status: .ok, headers: swiftBuddyJSONHeaders,
                                body: .init(byteBuffer: buffer))
            }
        }

        return router
    }

    func start(engine: InferenceEngine) {
        start(
            modelState: {
                await MainActor.run { (engine.state, engine.loadedModelId) }
            },
            generate: { messages, config in
                engine.generate(messages: messages, config: config)
            },
            generateWithTools: { messages, config, tools, thinking in
                engine.generate(messages: messages, config: config, tools: tools, structuredHistory: true, thinkingRequest: thinking)
            }
        )
    }

    func start(
        modelState: @escaping @Sendable () async -> (ModelState, String?),
        generate: @escaping @Sendable ([ChatMessage], GenerationConfig) -> AsyncStream<GenerationToken>,
        generateWithTools: (@Sendable ([ChatMessage], GenerationConfig, [[String: any Sendable]]?, BuddyThinkingRequest) -> AsyncStream<GenerationToken>)? = nil
    ) {
        guard task == nil else { return }
        let configuration = startupConfiguration.normalized
        runID &+= 1
        let currentRunID = runID
        let previousTask = retiringTask
        retiringTask = nil
        let run = ServerRun()
        activeRun = run

        let newTask = Task.detached { [weak self] in
            defer { run.markFinished() }

            // Wait for any stopping prior server to release its listening socket before binding.
            await previousTask?.value
            guard !run.isStopped, !Task.isCancelled else { return }

            let router = Self.makeRouter(
                configuration: configuration,
                modelState: modelState,
                generate: generate,
                generateWithTools: generateWithTools
            )

            let app = Application(
                router: router,
                configuration: .init(address: .hostname(configuration.host, port: configuration.port)),
                onServerRunning: { [weak self] _ in
                    await self?.markOnline(runID: currentRunID, configuration: configuration)
                }
            )

            let serviceGroup = ServiceGroup(
                services: [app],
                gracefulShutdownSignals: [],
                logger: app.logger
            )
            guard run.attach(serviceGroup) else { return }

            do {
                try await serviceGroup.run()
            } catch {
                if !run.isStopped && !(error is CancellationError) && !Task.isCancelled {
                    print("Server failed: \(error)")
                    ConsoleLog.shared.error("Server failed: \(error.localizedDescription)")
                }
            }

            await self?.markOfflineIfCurrent(runID: currentRunID)
        }
        run.setTask(newTask)
        task = newTask
    }

    private func markOnline(runID: UInt64, configuration: ServerStartupConfiguration) {
        guard self.runID == runID else { return }
        self.isOnline = true
        self.host = configuration.host
        self.port = configuration.port
        self.runningConfiguration = configuration
        self.restartRequired = self.startupConfiguration != configuration
        ConsoleLog.shared.info("Server online at http://\(configuration.host):\(configuration.port)")
    }

    private func markOfflineIfCurrent(runID: UInt64) {
        guard self.runID == runID else { return }
        self.activeRun = nil
        self.task = nil
        self.isOnline = false
        self.runningConfiguration = nil
        self.restartRequired = false
    }

    @discardableResult
    func saveStartupConfiguration(_ configuration: ServerStartupConfiguration) -> Bool {
        let normalized = configuration.normalized
        let changed = normalized != startupConfiguration
        startupConfiguration = normalized
        host = normalized.host
        port = normalized.port
        persistConfiguration(normalized)
        restartRequired = isOnline && runningConfiguration != nil && runningConfiguration != normalized
        if changed {
            ConsoleLog.shared.info("Server startup configuration saved")
        }
        return changed
    }

    func restart(engine: InferenceEngine) {
        stop()
        start(engine: engine)
    }

    // JSON-safe escape for token text using JSONEncoder so ALL control chars
    // (U+0000–U+001F) are correctly escaped, not just \n/\r/\t.
    private nonisolated static func jsonEscape(_ s: String) -> String {
        guard let data = try? JSONEncoder().encode(s),
              let raw = String(data: data, encoding: .utf8) else { return "\"\"" }
        // JSONEncoder wraps in outer quotes — strip them for inline interpolation
        return String(raw.dropFirst().dropLast())
    }

    /// Wraps an `InferenceEngine` token stream as OpenAI-compatible SSE `ByteBuffer` chunks,
    /// cancelling the consuming `Task` when the response stream terminates (e.g. client
    /// disconnect) so the underlying FIFO queue ticket is released immediately instead of
    /// blocking subsequent requests.
    nonisolated static func makeSSEStream(
        tokenStream: AsyncStream<GenerationToken>,
        reqId: String,
        created: Int,
        escapedModelId: String,
        stopSequences: [String] = [],
        jsonMode: Bool = false,
        allowedToolCalls: Set<String>? = nil,
        includeAssistantRole: Bool = false
    ) -> AsyncStream<ByteBuffer> {
        AsyncStream<ByteBuffer> { cont in
            let task = Task {
                var matcher = StopSequenceMatcher(stopSequences)
                var jsonBuffer = ""
                var bufferingJSON = jsonMode
                var tokenCount = 0
                var stoppedInJSONBuffer = false
                var toolIndex = 0
                var length = false
                var sentRole = false
                var iterator = tokenStream.makeAsyncIterator()
                func emit(_ text: String) -> Bool {
                    guard !text.isEmpty else { return true }
                    let role = includeAssistantRole && !sentRole ? #""role":"assistant","# : ""
                    sentRole = true
                    let chunk = "{\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(escapedModelId),\"choices\":[{\"index\":0,\"delta\":{\(role)\"content\":\"\(Self.jsonEscape(text))\"},\"finish_reason\":null}]}"
                    if case .terminated = cont.yield(ByteBuffer(string: "data: \(chunk)\n\n")) { return false }
                    return true
                }
                while let token = await iterator.next() {
                    guard !Task.isCancelled else { break }
                    if token.finishReason == .length { length = true; continue }
                    if let call = token.toolCall {
                        guard allowedToolCalls?.contains(call.function.name) != false else { continue }
                        // A structured call closes the current text segment. Release any
                        // withheld text before sending the indexed call delta.
                        if bufferingJSON {
                            _ = emit(JSONModeSupport.jsonModeFlushText(jsonBuffer))
                            jsonBuffer = ""
                            bufferingJSON = false
                        }
                        _ = emit(matcher.finish())
                        matcher = StopSequenceMatcher(stopSequences)
                        let delta = BuddyCompletionWire.callDelta(call, index: toolIndex, includeRole: !sentRole)
                        sentRole = true
                        let model = (try? JSONDecoder().decode(String.self, from: Data(escapedModelId.utf8))) ?? "local"
                        if let data = try? BuddyCompletionWire.chunk(id: reqId, model: model, created: created, delta: delta),
                           let json = String(data: data, encoding: .utf8) {
                            if case .terminated = cont.yield(ByteBuffer(string: "data: \(json)\n\n")) { break }
                        }
                        toolIndex += 1
                        continue
                    }
                    tokenCount += 1
                    if bufferingJSON {
                        // Scan the raw opening before withholding a stop prefix. The raw
                        // text also determines when the opening reaches the flush threshold.
                        jsonBuffer += token.text
                        if let (prefix, _) = checkStopSequences(jsonBuffer, stopSequences: stopSequences) {
                            _ = emit(JSONModeSupport.jsonModeFlushText(prefix))
                            jsonBuffer = ""
                            stoppedInJSONBuffer = true
                            await Self.cancelTokenStream(tokenStream)
                            break
                        }
                        let trimmed = jsonBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
                        let doubleBrace = tokenCount >= 3 && trimmed.hasPrefix("{") && trimmed.dropFirst().contains("{")
                        if tokenCount >= 32 || doubleBrace {
                            bufferingJSON = false
                            let cleaned = JSONModeSupport.jsonModeFlushText(jsonBuffer, trimTrailingWhitespace: false)
                            let hold = pendingStopPrefixLength(cleaned.isEmpty ? jsonBuffer : cleaned, stopSequences: stopSequences)
                            let source = cleaned.isEmpty ? jsonBuffer : cleaned
                            let suffix = String(source.suffix(hold))
                            // Seed the ordinary stop matcher with the withheld suffix.
                            _ = matcher.append(suffix)
                            guard emit(String(cleaned.dropLast(cleaned.isEmpty ? 0 : hold))) else { break }
                            jsonBuffer = ""
                        }
                    } else {
                        let text = matcher.append(token.text)
                        guard emit(text) else { break }
                    }
                    if matcher.matched {
                        await Self.cancelTokenStream(tokenStream)
                        break
                    }
                }
                if !Task.isCancelled {
                    let tail = matcher.finish()
                    if bufferingJSON {
                        jsonBuffer += tail
                        _ = emit(JSONModeSupport.jsonModeFlushText(jsonBuffer))
                    } else {
                        _ = emit(tail)
                    }
                    if length {
                        let delta = includeAssistantRole && !sentRole ? #"{"role":"assistant"}"# : "{}"
                        let final = "{\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(escapedModelId),\"choices\":[{\"index\":0,\"delta\":\(delta),\"finish_reason\":\"length\"}]}"
                        cont.yield(ByteBuffer(string: "data: \(final)\n\n"))
                    } else if toolIndex > 0 {
                        let final = "{\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(escapedModelId),\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}"
                        cont.yield(ByteBuffer(string: "data: \(final)\n\n"))
                    } else if includeAssistantRole || stoppedInJSONBuffer || matcher.matched {
                        let delta = includeAssistantRole && !sentRole ? #"{"role":"assistant"}"# : "{}"
                        let final = "{\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(escapedModelId),\"choices\":[{\"index\":0,\"delta\":\(delta),\"finish_reason\":\"stop\"}]}"
                        cont.yield(ByteBuffer(string: "data: \(final)\n\n"))
                    }
                    cont.yield(ByteBuffer(string: "data: [DONE]\n\n"))
                }
                cont.finish()
            }
            cont.onTermination = { _ in
                task.cancel()
            }
        }
    }

    /// Cancelling a pending AsyncStream read invokes the producer's termination
    /// handler, which releases the engine's generation ticket. Use a separate
    /// cancelled task so the response task can still send its final SSE events.
    private nonisolated static func cancelTokenStream(_ stream: AsyncStream<GenerationToken>) async {
        await Task.detached {
            var iterator = stream.makeAsyncIterator()
            withUnsafeCurrentTask { $0?.cancel() }
            _ = await iterator.next()
        }.value
    }

    func stop() {
        runID &+= 1
        activeRun?.requestStop(gracePeriodNanoseconds: shutdownGracePeriodNanoseconds)
        activeRun = nil
        if let running = task {
            // `start(...)` transfers any prior `retiringTask` into the new task and clears
            // `retiringTask` before setting `task` on @MainActor, so `running` already awaits
            // any earlier shutdown and `retiringTask` is guaranteed nil here.
            assert(retiringTask == nil, "task and retiringTask must never be simultaneously non-nil")
            retiringTask = running
            task = nil
        }
        isOnline = false
        runningConfiguration = nil
        restartRequired = false
    }

    /// Waits for any running or stopping server task to finish releasing its listening socket.
    func waitForShutdown() async {
        let pendingRetiring = retiringTask
        let pendingTask = task
        await pendingRetiring?.value
        await pendingTask?.value
    }
}
