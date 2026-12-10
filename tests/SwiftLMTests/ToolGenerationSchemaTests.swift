import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
@testable import SwiftLM

// MARK: - Tool schemas reach every generation path, and tool-role messages keep `name`
//
// `handleChatCompletion` built `toolSpecs` (already narrowed by `tool_choice`) and passed
// it to `UserInput` and the DFlash handler, but omitted `tools:` on all 7 standard,
// hybrid, rotating, speculative-draft and MTP `MLXLMCommon.generate`/`generateMTP` calls.
// Without `tools:`:
//   - Qwen3.5 / XML-function parsers leave every integer/number/boolean/array/object
//     argument as a raw JSON string (`"10"`, `"true"`, `"[1, 2]"`);
//   - GLM-4's markerless `name\n{json}` scanner stays disabled;
//   - undeclared tool names emitted under `tool_choice: "auto"` (or omitted) slip through
//     as live `tool_calls` instead of being rejected by `ToolCallProcessor`.
//
// Separately, `ChatCompletionRequest.Message` did not decode `name`, dropping it when
// converting `role: "tool"` messages into `Chat.Message.tool(...)` for templates that
// render `message.name` (e.g. Gemma 4, Onyx).
final class ToolGenerationSchemaTests: XCTestCase {

    // MARK: - Deterministic scripted model + byte tokenizer (no weights downloaded)

    private static let eosTokenID = 256
    private static let imStartTokenID = 257
    private static let vocabSize = 258

    private struct ByteTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            let bytes = tokenIds.compactMap { id -> UInt8? in
                guard (0 ... 255).contains(id) else { return nil }
                return UInt8(id)
            }
            return String(decoding: bytes, as: UTF8.self)
        }
        func convertTokenToId(_ token: String) -> Int? {
            if token == "<|im_start|>" { return ToolGenerationSchemaTests.imStartTokenID }
            guard token.utf8.count == 1 else { return nil }
            return token.utf8.first.map(Int.init)
        }
        func convertIdToToken(_ id: Int) -> String? {
            if id == ToolGenerationSchemaTests.imStartTokenID { return "<|im_start|>" }
            guard (0 ... 255).contains(id) else { return nil }
            return String(decoding: [UInt8(id)], as: UTF8.self)
        }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var eosTokenId: Int? { ToolGenerationSchemaTests.eosTokenID }
        var unknownToken: String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            // Two `<|im_start|>` markers ensure `hybridCacheBoundary` and
            // `rotatingCacheBoundary` find a non-zero turn boundary.
            [
                ToolGenerationSchemaTests.imStartTokenID, 65, 66,
                ToolGenerationSchemaTests.imStartTokenID, 67, 68,
            ]
        }
    }

    private struct SimpleProcessor: UserInputProcessor, @unchecked Sendable {
        let tokenizer: any MLXLMCommon.Tokenizer
        func prepare(input: UserInput) throws -> LMInput {
            let messages = DefaultMessageGenerator().generate(from: input)
            let ids = try tokenizer.applyChatTemplate(
                messages: messages, tools: input.tools, additionalContext: input.additionalContext)
            return LMInput(tokens: MLXArray(ids.map(Int32.init)))
        }
    }

    private enum CacheMode {
        case simple
        case hybrid
        case rotating
    }

    /// Emits a scripted byte sequence followed by EOS, keyed purely on cache position so
    /// cold prefill, warm prompt-cache hits, hybrid/rotating boundaries, speculative
    /// verification and MTP rounds all produce identical deterministic tokens.
    private class ScriptedLanguageModel: Module, LanguageModel, @unchecked Sendable {
        let promptLength: Int
        let scriptedTokens: [Int]
        let cacheMode: CacheMode

        init(output: String, promptLength: Int = 6, cacheMode: CacheMode = .simple) {
            self.promptLength = promptLength
            self.scriptedTokens = output.utf8.map(Int.init) + [ToolGenerationSchemaTests.eosTokenID]
            self.cacheMode = cacheMode
            super.init()
        }

        func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
            switch cacheMode {
            case .simple:
                return [KVCacheSimple()]
            case .hybrid:
                return [KVCacheSimple(), MambaCache()]
            case .rotating:
                return [RotatingKVCache(maxSize: 256, keep: 0, step: 4)]
            }
        }

        func prepare(
            _ input: LMInput, cache: [any KVCache], state: LMOutput.State?,
            prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func logitsFor(startOffset: Int, seqLen: Int, stepOffset: Int = 0) -> MLXArray {
            let vocab = ToolGenerationSchemaTests.vocabSize
            var flat = [Float](repeating: -100, count: seqLen * vocab)
            for i in 0 ..< seqLen {
                let pos = startOffset + i
                let outIdx = pos - (promptLength - 1) + stepOffset
                let token: Int
                if outIdx < 0 {
                    token = 0
                } else if outIdx < scriptedTokens.count {
                    token = scriptedTokens[outIdx]
                } else {
                    token = ToolGenerationSchemaTests.eosTokenID
                }
                flat[i * vocab + token] = 100
            }
            return MLXArray(flat, [1, seqLen, vocab])
        }

        func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
            let seqLen = inputs.ndim >= 2 ? inputs.dim(1) : inputs.dim(0)
            let startOffset = cache?.first?.offset ?? 0
            if let cache {
                for layer in cache {
                    if let mamba = layer as? MambaCache {
                        mamba.state = [
                            MLXArray.zeros([1, 2, 2], dtype: .float32),
                            MLXArray.zeros([1, 1, 2, 2], dtype: .float32),
                        ]
                        mamba.offset += seqLen
                    } else {
                        let zeros = MLXArray.zeros([1, 1, seqLen, 2], dtype: .float32)
                        _ = layer.update(keys: zeros, values: zeros)
                    }
                }
            }
            return logitsFor(startOffset: startOffset, seqLen: seqLen)
        }
    }

    private final class ScriptedMTPLanguageModel: ScriptedLanguageModel, MTPLanguageModel, @unchecked Sendable {
        func callMTP(_ inputs: MLXArray, cache: [any KVCache]?, mtpCaches: [[any KVCache]]?) -> [MLXArray] {
            let seqLen = inputs.ndim >= 2 ? inputs.dim(1) : inputs.dim(0)
            let startOffset = cache?.first?.offset ?? 0
            let main = callAsFunction(inputs, cache: cache)
            let draft1 = logitsFor(startOffset: startOffset, seqLen: seqLen, stepOffset: 1)
            return [main, draft1]
        }
    }

    // MARK: - Helpers

    private final class BodySink: @unchecked Sendable {
        var data = Data()
    }

    private struct CollectingWriter: ResponseBodyWriter {
        let sink: BodySink
        mutating func write(_ buffer: ByteBuffer) async throws {
            sink.data.append(contentsOf: buffer.readableBytesView)
        }
        consuming func finish(_ trailingHeaders: HTTPFields?) async throws {}
    }

    private func makeContainer(
        model: any LanguageModel,
        format: ToolCallFormat
    ) -> ModelContainer {
        let tokenizer = ByteTokenizer()
        let configuration = ModelConfiguration(
            id: "test-model",
            eosTokenIds: [Self.eosTokenID],
            toolCallFormat: format
        )
        let processor = SimpleProcessor(tokenizer: tokenizer)
        let context = ModelContext(
            configuration: configuration,
            model: model,
            processor: processor,
            tokenizer: tokenizer
        )
        return ModelContainer(context: context)
    }

    private func makeServerConfig(mtp: Bool = false) -> ServerConfig {
        ServerConfig(
            modelId: "test-model", maxTokens: 512, ctxSize: nil, temp: 0, topP: 1,
            topK: nil, minP: nil, repeatPenalty: nil, thinking: false, thinkingBudget: nil,
            maxPromptTokens: nil, promptCacheEntries: 2, tokenEcho: false, isVision: false,
            prefillSize: 512, turboKV: false, mtp: mtp, numMtpTokens: mtp ? 1 : 0,
            mtpAssistantModel: nil)
    }

    private func runChat(
        bodyJSON: String,
        container: ModelContainer,
        config: ServerConfig? = nil,
        promptCache: PromptCache = PromptCache(),
        draftModelRef: DraftModelRef? = nil
    ) async throws -> Data {
        let request = Request(
            head: HTTPRequest(method: .post, scheme: "http", authority: "localhost", path: "/v1/chat/completions"),
            body: .init(buffer: ByteBuffer()))
        let response = try await handleChatCompletion(
            request: request,
            bodyData: Data(bodyJSON.utf8),
            config: config ?? makeServerConfig(),
            container: container,
            semaphore: AsyncSemaphore(limit: 1),
            stats: ServerStats(),
            promptCache: promptCache,
            draftModelRef: draftModelRef,
            numDraftTokens: 2
        )
        XCTAssertEqual(response.status, .ok)
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        return sink.data
    }

    private func parseNonStreamingToolCalls(_ data: Data) throws -> (calls: [(name: String, args: [String: Any])], finishReason: String?) {
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let rawCalls = (message["tool_calls"] as? [[String: Any]]) ?? []
        let parsed = try rawCalls.map { tc -> (String, [String: Any]) in
            let fn = try XCTUnwrap(tc["function"] as? [String: Any])
            let name = try XCTUnwrap(fn["name"] as? String)
            let argsStr = try XCTUnwrap(fn["arguments"] as? String)
            let args = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(argsStr.utf8)) as? [String: Any])
            return (name, args)
        }
        return (parsed, choice["finish_reason"] as? String)
    }

    private func parseStreamingToolCalls(_ data: Data) throws -> (calls: [(name: String, args: [String: Any])], finishReason: String?) {
        var calls: [(String, [String: Any])] = []
        var finishReason: String?
        for raw in String(decoding: data, as: UTF8.self).components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data: {") else { continue }
            let event = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            if let reason = choice["finish_reason"] as? String { finishReason = reason }
            if let delta = choice["delta"] as? [String: Any],
               let rawCalls = delta["tool_calls"] as? [[String: Any]]
            {
                for tc in rawCalls {
                    let fn = try XCTUnwrap(tc["function"] as? [String: Any])
                    let name = try XCTUnwrap(fn["name"] as? String)
                    let argsStr = try XCTUnwrap(fn["arguments"] as? String)
                    let args = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(argsStr.utf8)) as? [String: Any])
                    calls.append((name, args))
                }
            }
        }
        return (calls, finishReason)
    }

    private func assertJSONBool(_ value: Any?, equals expected: Bool, _ message: String = "", file: StaticString = #filePath, line: UInt = #line) {
        guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
            XCTFail("expected JSON boolean \(expected), got \(String(describing: value)) \(message)", file: file, line: line)
            return
        }
        XCTAssertEqual(number.boolValue, expected, message, file: file, line: line)
    }

    private func assertJSONInt(_ value: Any?, equals expected: Int, _ message: String = "", file: StaticString = #filePath, line: UInt = #line) {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else {
            XCTFail("expected JSON integer \(expected), got \(String(describing: value)) \(message)", file: file, line: line)
            return
        }
        XCTAssertEqual(number.intValue, expected, message, file: file, line: line)
    }

    private let readFileRequestBodyTemplate: (Bool) -> String = { stream in
        """
        {
          "model": "test-model",
          "stream": \(stream),
          "temperature": 0,
          "messages": [{"role": "user", "content": "read README"}],
          "tools": [{
            "type": "function",
            "function": {
              "name": "read_file",
              "parameters": {
                "type": "object",
                "properties": {
                  "path": {"type": "string"},
                  "code": {"type": "string"},
                  "offset": {"type": "integer"},
                  "ratio": {"type": "number"},
                  "include_hidden": {"type": "boolean"},
                  "lines": {"type": "array", "items": {"type": "integer"}},
                  "meta": {"type": "object"}
                }
              }
            }
          }]
        }
        """
    }

    private let qwenXMLReadFileOutput =
        "<tool_call><function=read_file>"
        + "<parameter=path>README.md</parameter>"
        + "<parameter=code>01234</parameter>"
        + "<parameter=offset>10</parameter>"
        + "<parameter=ratio>1.5</parameter>"
        + "<parameter=include_hidden>true</parameter>"
        + "<parameter=lines>[1, 2]</parameter>"
        + "<parameter=meta>{\"a\": 1}</parameter>"
        + "</function></tool_call>"

    private func assertTypedReadFileCall(
        _ parsed: (calls: [(name: String, args: [String: Any])], finishReason: String?),
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(parsed.finishReason, "tool_calls", context, file: file, line: line)
        XCTAssertEqual(parsed.calls.count, 1, context, file: file, line: line)
        guard let call = parsed.calls.first else { return }
        XCTAssertEqual(call.name, "read_file", context, file: file, line: line)
        XCTAssertEqual(call.args["path"] as? String, "README.md", context, file: file, line: line)
        XCTAssertEqual(call.args["code"] as? String, "01234", "string-typed digits must stay string (\(context))", file: file, line: line)
        assertJSONInt(call.args["offset"], equals: 10, "integer parameter must not stay string (\(context))", file: file, line: line)
        XCTAssertEqual((call.args["ratio"] as? Double) ?? -1, 1.5, accuracy: 1e-6, context, file: file, line: line)
        assertJSONBool(call.args["include_hidden"], equals: true, "boolean parameter must not stay string (\(context))", file: file, line: line)
        XCTAssertEqual(call.args["lines"] as? [Int], [1, 2], "array parameter must be parsed (\(context))", file: file, line: line)
        let meta = call.args["meta"] as? [String: Any]
        assertJSONInt(meta?["a"], equals: 1, "object parameter must be parsed (\(context))", file: file, line: line)
    }

    // MARK: - 1. Qwen3.5 XML typed parameter coercion (standard path, non-streaming & streaming)

    func testQwen35XMLToolArgumentsUseDeclaredSchemaTypes() async throws {
        for stream in [false, true] {
            let model = ScriptedLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .simple)
            let container = makeContainer(model: model, format: .qwen35)
            let data = try await runChat(bodyJSON: readFileRequestBodyTemplate(stream), container: container)
            let parsed = stream ? try parseStreamingToolCalls(data) : try parseNonStreamingToolCalls(data)
            assertTypedReadFileCall(parsed, context: "standard cache-miss stream=\(stream)")
        }
    }

    // MARK: - 2. GLM-4 markerless named-JSON detection requires `tools`

    func testGLM4MarkerlessNamedJSONToolCallIsDetected() async throws {
        let model = ScriptedLanguageModel(
            output: "get_weather\n{\"city\": \"Tokyo\", \"days\": 3}",
            cacheMode: .simple)
        let container = makeContainer(model: model, format: .glm4)
        let body = """
        {
          "model": "test-model",
          "temperature": 0,
          "messages": [{"role": "user", "content": "Tokyo weather"}],
          "tools": [{
            "type": "function",
            "function": {
              "name": "get_weather",
              "parameters": {
                "type": "object",
                "properties": {
                  "city": {"type": "string"},
                  "days": {"type": "integer"}
                }
              }
            }
          }]
        }
        """
        let data = try await runChat(bodyJSON: body, container: container)
        let parsed = try parseNonStreamingToolCalls(data)
        XCTAssertEqual(parsed.finishReason, "tool_calls")
        XCTAssertEqual(parsed.calls.count, 1, "GLM-4 markerless named JSON call must be detected")
        XCTAssertEqual(parsed.calls.first?.name, "get_weather")
        XCTAssertEqual(parsed.calls.first?.args["city"] as? String, "Tokyo")
        assertJSONInt(parsed.calls.first?.args["days"], equals: 3)
    }

    // MARK: - 3. Undeclared tool names are rejected when `tools` is supplied

    func testUndeclaredToolCallIsRejectedWhenToolsAreDeclared() async throws {
        let model = ScriptedLanguageModel(
            output: "<tool_call><function=undeclared_fn><parameter=x>1</parameter></function></tool_call>",
            cacheMode: .simple)
        let container = makeContainer(model: model, format: .qwen35)
        let body = """
        {
          "model": "test-model",
          "temperature": 0,
          "messages": [{"role": "user", "content": "hi"}],
          "tools": [{
            "type": "function",
            "function": {
              "name": "get_weather",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
          }]
        }
        """
        let data = try await runChat(bodyJSON: body, container: container)
        let parsed = try parseNonStreamingToolCalls(data)
        XCTAssertTrue(parsed.calls.isEmpty, "undeclared tool call must not be emitted to the client")
        XCTAssertEqual(parsed.finishReason, "stop")
    }

    // MARK: - 4. Every non-DFlash cache & decoding path forwards `tools`

    func testPromptCacheHitPathForwardsToolSchemas() async throws {
        let model = ScriptedLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .simple)
        let container = makeContainer(model: model, format: .qwen35)
        let promptCache = PromptCache()
        // First request warms the prompt cache; second takes the cache-hit branch.
        _ = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false), container: container, promptCache: promptCache)
        let data = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false), container: container, promptCache: promptCache)
        let stats = await promptCache.stats()
        XCTAssertEqual(stats.hits, 1, "second request must hit the prompt cache")
        assertTypedReadFileCall(try parseNonStreamingToolCalls(data), context: "standard cache-hit")
    }

    func testHybridCachePathForwardsToolSchemas() async throws {
        let model = ScriptedLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .hybrid)
        let container = makeContainer(model: model, format: .qwen35)
        let data = try await runChat(bodyJSON: readFileRequestBodyTemplate(false), container: container)
        assertTypedReadFileCall(try parseNonStreamingToolCalls(data), context: "hybrid cache")
    }

    func testRotatingCachePathForwardsToolSchemas() async throws {
        let model = ScriptedLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .rotating)
        let container = makeContainer(model: model, format: .qwen35)
        let data = try await runChat(bodyJSON: readFileRequestBodyTemplate(false), container: container)
        assertTypedReadFileCall(try parseNonStreamingToolCalls(data), context: "rotating cache")
    }

    func testSpeculativeDraftPathForwardsToolSchemas() async throws {
        let mainModel = ScriptedLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .simple)
        let draftModel = ScriptedLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .simple)
        let mainContainer = makeContainer(model: mainModel, format: .qwen35)
        let draftContainer = makeContainer(model: draftModel, format: .qwen35)
        let draftRef = await draftContainer.extractDraftModel()
        let data = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false), container: mainContainer, draftModelRef: draftRef)
        assertTypedReadFileCall(try parseNonStreamingToolCalls(data), context: "speculative draft")
    }

    func testMTPMissAndHitPathsForwardToolSchemas() async throws {
        let model = ScriptedMTPLanguageModel(output: qwenXMLReadFileOutput, cacheMode: .simple)
        let container = makeContainer(model: model, format: .qwen35)
        let promptCache = PromptCache()
        let config = makeServerConfig(mtp: true)

        // First call: MTP cache miss (saves prompt in onPrefillDone).
        let missData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false), container: container, config: config,
            promptCache: promptCache)
        assertTypedReadFileCall(try parseNonStreamingToolCalls(missData), context: "MTP cache-miss")

        // Second call: MTP cache hit.
        let hitData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false), container: container, config: config,
            promptCache: promptCache)
        let stats = await promptCache.stats()
        XCTAssertEqual(stats.hits, 1, "second MTP request must hit the prompt cache")
        assertTypedReadFileCall(try parseNonStreamingToolCalls(hitData), context: "MTP cache-hit")
    }

    // MARK: - 5. `tool_choice` narrowing + `"none"` end-to-end

    func testNamedToolChoiceNarrowsSchemasAndAuthorizesOnlyChosenTool() async throws {
        let body = """
        {
          "model": "test-model",
          "temperature": 0,
          "messages": [{"role": "user", "content": "hi"}],
          "tools": [
            {
              "type": "function",
              "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"days": {"type": "integer"}}}
              }
            },
            {
              "type": "function",
              "function": {
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"utc_offset": {"type": "integer"}}}
              }
            }
          ],
          "tool_choice": {"type": "function", "function": {"name": "get_time"}}
        }
        """
        let allowedModel = ScriptedLanguageModel(
            output: "<tool_call><function=get_time><parameter=utc_offset>9</parameter></function></tool_call>")
        let allowedData = try await runChat(
            bodyJSON: body, container: makeContainer(model: allowedModel, format: .qwen35))
        let allowedParsed = try parseNonStreamingToolCalls(allowedData)
        XCTAssertEqual(allowedParsed.calls.count, 1)
        XCTAssertEqual(allowedParsed.calls.first?.name, "get_time")
        assertJSONInt(allowedParsed.calls.first?.args["utc_offset"], equals: 9)

        let disallowedModel = ScriptedLanguageModel(
            output: "<tool_call><function=get_weather><parameter=days>2</parameter></function></tool_call>")
        let disallowedData = try await runChat(
            bodyJSON: body, container: makeContainer(model: disallowedModel, format: .qwen35))
        let disallowedParsed = try parseNonStreamingToolCalls(disallowedData)
        XCTAssertTrue(disallowedParsed.calls.isEmpty)
        XCTAssertEqual(disallowedParsed.finishReason, "stop")
    }

    func testToolChoiceNoneSuppressesToolCallsAndNullSchemaDefaultsKeepTyping() async throws {
        // tool_choice: "none" must still keep tool calls out of the reply.
        let noneBody = """
        {
          "model": "test-model",
          "temperature": 0,
          "messages": [{"role": "user", "content": "hi"}],
          "tools": [{"type": "function", "function": {"name": "get_weather"}}],
          "tool_choice": "none"
        }
        """
        let noneModel = ScriptedLanguageModel(
            output: "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>")
        let noneData = try await runChat(
            bodyJSON: noneBody, container: makeContainer(model: noneModel, format: .qwen35))
        let noneParsed = try parseNonStreamingToolCalls(noneData)
        XCTAssertTrue(noneParsed.calls.isEmpty)
        XCTAssertEqual(noneParsed.finishReason, "stop")

        // A JSON `null` inside a tool schema (decoded as `NSNull` by `AnyCodable`, #168)
        // must not break schema-typed parsing in `ToolCallProcessor`.
        let nullDefaultBody = """
        {
          "model": "test-model",
          "temperature": 0,
          "messages": [{"role": "user", "content": "hi"}],
          "tools": [{
            "type": "function",
            "function": {
              "name": "read_file",
              "parameters": {
                "type": "object",
                "properties": {
                  "offset": {"type": "integer", "default": null}
                }
              }
            }
          }]
        }
        """
        let nullDefaultModel = ScriptedLanguageModel(
            output: "<tool_call><function=read_file><parameter=offset>42</parameter></function></tool_call>")
        let nullDefaultData = try await runChat(
            bodyJSON: nullDefaultBody, container: makeContainer(model: nullDefaultModel, format: .qwen35))
        let nullDefaultParsed = try parseNonStreamingToolCalls(nullDefaultData)
        XCTAssertEqual(nullDefaultParsed.calls.count, 1)
        assertJSONInt(nullDefaultParsed.calls.first?.args["offset"], equals: 42)
    }

    // MARK: - 6. `role: "tool"` message forwards optional `name`

    func testToolRoleMessageForwardsOptionalNameToChatMessage() throws {
        let json = """
        {
          "messages": [
            {"role": "tool", "name": "get_weather", "tool_call_id": "call_1", "content": "18C"},
            {"role": "tool", "tool_call_id": "call_2", "content": "done"}
          ]
        }
        """
        let req = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
        let generator = DefaultMessageGenerator()

        let withName = generator.generate(message: req.messages[0].toChatMessage())
        XCTAssertEqual(withName["role"] as? String, "tool")
        XCTAssertEqual(withName["content"] as? String, "18C")
        XCTAssertEqual(withName["tool_call_id"] as? String, "call_1")
        XCTAssertEqual(withName["name"] as? String, "get_weather")

        let withoutName = generator.generate(message: req.messages[1].toChatMessage())
        XCTAssertEqual(withoutName["tool_call_id"] as? String, "call_2")
        XCTAssertNil(withoutName["name"], "absent name must stay omitted")
    }
}
