import XCTest
import Foundation
@testable import DFlash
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
        let promptSuffix: String
        init(promptSuffix: String = "") {
            self.promptSuffix = promptSuffix
        }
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
            ] + promptSuffix.utf8.map(Int.init)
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
        format: ToolCallFormat,
        promptSuffix: String = "",
        reasoningConfig: ReasoningConfig? = nil
    ) -> ModelContainer {
        let tokenizer = ByteTokenizer(promptSuffix: promptSuffix)
        let configuration = ModelConfiguration(
            id: "test-model",
            eosTokenIds: [Self.eosTokenID],
            toolCallFormat: format,
            reasoningConfig: reasoningConfig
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

    private func makeServerConfig(mtp: Bool = false, thinking: Bool = false) -> ServerConfig {
        ServerConfig(
            modelId: "test-model", maxTokens: 512, ctxSize: nil, temp: 0, topP: 1,
            topK: nil, minP: nil, repeatPenalty: nil, thinking: thinking, thinkingBudget: nil,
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

    // MARK: - 7. Recovery policy & pre-opened thinking regressions (normal & DFlash paths)

    private struct StreamSummary {
        var reasoningChunks: [String] = []
        var contentChunks: [String] = []
        var calls: [(name: String, args: [String: Any])] = []
        var finishReason: String?
    }

    private func parseStreamSummary(_ data: Data) throws -> StreamSummary {
        var summary = StreamSummary()
        for raw in String(decoding: data, as: UTF8.self).components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data: {") else { continue }
            let event = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            if let reason = choice["finish_reason"] as? String { summary.finishReason = reason }
            guard let delta = choice["delta"] as? [String: Any] else { continue }
            if let reasoning = delta["reasoning_content"] as? String {
                summary.reasoningChunks.append(reasoning)
            }
            if let content = delta["content"] as? String {
                summary.contentChunks.append(content)
            }
            if let rawCalls = delta["tool_calls"] as? [[String: Any]] {
                for tc in rawCalls {
                    let fn = try XCTUnwrap(tc["function"] as? [String: Any])
                    let name = try XCTUnwrap(fn["name"] as? String)
                    let argsStr = try XCTUnwrap(fn["arguments"] as? String)
                    let args = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(argsStr.utf8)) as? [String: Any])
                    summary.calls.append((name, args))
                }
            }
        }
        return summary
    }

    private func makeDFlashEventStream(for text: String, tokenizer: ByteTokenizer) -> AsyncStream<DFlashEvent> {
        let (events, continuation) = AsyncStream<DFlashEvent>.makeStream()
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        for (idx, id) in ids.enumerated() {
            continuation.yield(.token(tokenID: id, generatedTokens: idx + 1, acceptanceRatio: 0, cyclesCompleted: 1))
        }
        continuation.yield(.summary(DFlashSummary(
            elapsedUs: 1_000, promptTokenCount: 6, generatedTokenIDs: ids,
            acceptedFromDraft: 0, acceptanceRatio: 0, blockTokens: 16, cyclesCompleted: 1,
            phaseTimingsUs: .init(prefill: 0, draft: 0, verify: 0, replay: 0))))
        continuation.finish()
        return events
    }

    private let readFileToolSpecs: [[String: any Sendable]] = [[
        "type": "function",
        "function": [
            "name": "read_file",
            "parameters": [
                "type": "object",
                "properties": [
                    "path": ["type": "string"] as [String: any Sendable],
                    "code": ["type": "string"] as [String: any Sendable],
                    "offset": ["type": "integer"] as [String: any Sendable],
                    "ratio": ["type": "number"] as [String: any Sendable],
                    "include_hidden": ["type": "boolean"] as [String: any Sendable],
                    "lines": ["type": "array", "items": ["type": "integer"] as [String: any Sendable]] as [String: any Sendable],
                    "meta": ["type": "object"] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]]

    /// Stray backtick or unclosed code fence inside a template-pre-opened `<think>` block
    /// must not put `TextToolCallRecoveryScanner` into a code context that swallows the
    /// tool call after `</think>` — including across cold boundary-sliced prefills and
    /// warm prompt-cache hits, and even when `reasoningConfig` is nil on the model config.
    func testStrayBacktickAndUnclosedFenceInPreOpenedThinkPreserveToolCall() async throws {
        let preOpen = "<think>\n"
        let inputs: [(label: String, output: String, expectedReasoning: String)] = [
            (
                "stray-backtick",
                """
                The user typed a stray ` character.
                </think>

                <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>
                """,
                "The user typed a stray ` character."
            ),
            (
                "unclosed-fence",
                """
                Inspecting snippet:
                ```
                raw code without closing fence
                </think>

                <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>
                """,
                "Inspecting snippet:\n```\nraw code without closing fence"
            ),
        ]

        for (label, output, expectedReasoning) in inputs {
            for configuredReasoning in [QwenReasoningProtocol.qwen35 as ReasoningConfig?, nil] {
                let model = ScriptedLanguageModel(
                    output: output,
                    promptLength: 6 + preOpen.utf8.count,
                    cacheMode: .simple)
                let container = makeContainer(
                    model: model, format: .qwen35, promptSuffix: preOpen,
                    reasoningConfig: configuredReasoning)
                let promptCache = PromptCache()

                // First call: non-streaming cold miss (saveAtBoundary slices input to 1 token).
                let nonStreamData = try await runChat(
                    bodyJSON: readFileRequestBodyTemplate(false),
                    container: container,
                    config: makeServerConfig(thinking: true),
                    promptCache: promptCache)
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: nonStreamData) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let message = try XCTUnwrap(choice["message"] as? [String: Any])
                let parsed = try parseNonStreamingToolCalls(nonStreamData)
                let tag = "\(label), configured=\(configuredReasoning != nil)"
                XCTAssertEqual(parsed.finishReason, "tool_calls", tag)
                XCTAssertEqual(parsed.calls.count, 1, tag)
                XCTAssertEqual(parsed.calls.first?.name, "read_file", tag)
                XCTAssertEqual(parsed.calls.first?.args["path"] as? String, "a", tag)
                XCTAssertEqual(message["reasoning_content"] as? String, expectedReasoning, tag)
                XCTAssertNil(message["content"], "XML tool call must not leak into content (\(tag))")

                // Second call: streaming warm cache hit (also slices input to 1 token).
                let streamData = try await runChat(
                    bodyJSON: readFileRequestBodyTemplate(true),
                    container: container,
                    config: makeServerConfig(thinking: true),
                    promptCache: promptCache)
                let stats = await promptCache.stats()
                XCTAssertEqual(stats.hits, 1, "second request must hit the prompt cache (\(tag))")
                let streamed = try parseStreamSummary(streamData)
                XCTAssertEqual(streamed.finishReason, "tool_calls", "stream \(tag)")
                XCTAssertEqual(streamed.calls.count, 1, "stream \(tag)")
                XCTAssertEqual(streamed.calls.first?.name, "read_file", "stream \(tag)")
                XCTAssertEqual(streamed.calls.first?.args["path"] as? String, "a", "stream \(tag)")
                XCTAssertEqual(streamed.reasoningChunks.joined(), expectedReasoning, "stream \(tag)")
                XCTAssertTrue(streamed.contentChunks.isEmpty, "stream \(tag) leaked content: \(streamed.contentChunks)")
            }
        }
    }

    /// Gemma 4 pre-opens `<|channel>thought\n`, which `TextToolCallRecoveryScanner` does
    /// not recognize as a reasoning tag; splitting via `ReasoningConfig.gemma4` keeps a
    /// stray backtick inside thinking from swallowing the `<|tool_call>` block.
    func testGemma4StrayBacktickInPreOpenedThoughtChannelPreservesToolCall() async throws {
        let preOpen = "<|channel>thought\n"
        let output = "The user typed a stray ` character.<channel|>\n<|tool_call>call:read_file{path:<|\"|>a<|\"|>}<tool_call|>"
        let model = ScriptedLanguageModel(
            output: output,
            promptLength: 6 + preOpen.utf8.count,
            cacheMode: .simple)
        let container = makeContainer(
            model: model, format: .gemma4, promptSuffix: preOpen,
            reasoningConfig: .gemma4)
        let data = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: container,
            config: makeServerConfig(thinking: true))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let parsed = try parseNonStreamingToolCalls(data)
        XCTAssertEqual(parsed.finishReason, "tool_calls")
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "read_file")
        XCTAssertEqual(parsed.calls.first?.args["path"] as? String, "a")
        XCTAssertEqual(message["reasoning_content"] as? String, "The user typed a stray ` character.")
        XCTAssertNil(message["content"])
    }

    /// Unformatted prose mentioning another dialect's marker (such as Mistral's
    /// `[TOOL_CALLS]`) must pass through verbatim when tools are declared, on both
    /// non-streaming and streaming paths.
    func testAlternateDialectMarkerMentionInProseIsNotTruncated() async throws {
        let prose = "Mistral prefixes calls with [TOOL_CALLS] before the arguments."
        for stream in [false, true] {
            let model = ScriptedLanguageModel(output: prose, cacheMode: .simple)
            let container = makeContainer(model: model, format: .qwen35)
            let data = try await runChat(bodyJSON: readFileRequestBodyTemplate(stream), container: container)
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.contentChunks.joined(), prose)
                XCTAssertTrue(summary.calls.isEmpty)
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let message = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(message["content"] as? String, prose)
                XCTAssertNil(message["tool_calls"])
                XCTAssertEqual(choice["finish_reason"] as? String, "stop")
            }
        }
    }

    /// DFlash uses `makeChatTokenLoopHandler` with `chatToolCallPolicy` and `chatReasoningParameter`.
    /// Verify both regressions (stray backtick in pre-opened `<think>` and `[TOOL_CALLS]` prose),
    /// typed parameter coercion, and undeclared-tool rejection through `dflashGenerationStream`
    /// plus `handleChatNonStreaming` / `handleChatStreaming`.
    func testDFlashPathMatchesRecoveryPolicyReasoningSplitTypingAndAuthorization() async throws {
        let tokenizer = ByteTokenizer()
        let config = ModelConfiguration(
            id: "test-model",
            eosTokenIds: [Self.eosTokenID],
            toolCallFormat: .qwen35,
            reasoningConfig: QwenReasoningProtocol.qwen35)

        func runDFlash(
            output: String,
            enableThinking: Bool,
            preOpenedTag: String?,
            stream: Bool
        ) async throws -> Data {
            let reasoning = chatReasoningParameter(
                enableThinking: enableThinking,
                configured: config.reasoningConfig,
                preOpenedTag: preOpenedTag)
            let handler = makeChatTokenLoopHandler(
                tokenizer: tokenizer,
                configuration: config,
                tools: readFileToolSpecs,
                toolCallPolicy: chatToolCallPolicy,
                reasoning: reasoning)
            let events = makeDFlashEventStream(for: output, tokenizer: tokenizer)
            let genStream = dflashGenerationStream(
                events, tokenLimit: 512, stopTokenIDs: [Self.eosTokenID], handler: handler)
            let semaphore = AsyncSemaphore(limit: 1)
            await semaphore.wait()
            let slot = GenerationSlot(semaphore: semaphore)
            let response: Response
            if stream {
                response = handleChatStreaming(
                    startGeneration: { (genStream, nil) },
                    modelId: "test-model", stopSequences: [], includeUsage: false,
                    promptTokenCount: 6, enableThinking: enableThinking,
                    thinkingPreOpened: preOpenedTag != nil,
                    decoderSplitsReasoning: reasoning != nil,
                    tokenEcho: false, slot: slot, stats: ServerStats(),
                    genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
            } else {
                response = try await handleChatNonStreaming(
                    stream: genStream,
                    modelId: "test-model", stopSequences: [],
                    promptTokenCount: 6, enableThinking: enableThinking,
                    thinkingPreOpened: preOpenedTag != nil,
                    decoderSplitsReasoning: reasoning != nil,
                    tokenEcho: false, slot: slot, stats: ServerStats(),
                    genStart: Date(), prefillStart: Date())
            }
            let sink = BodySink()
            try await response.body.write(CollectingWriter(sink: sink))
            return sink.data
        }

        // 1. Stray backtick in pre-opened `<think>` -> parsed `read_file` call (non-streaming & streaming).
        let backtickOutput = """
        The user typed a stray ` character.
        </think>

        <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>
        """
        let backtickNonStream = try await runDFlash(
            output: backtickOutput, enableThinking: true, preOpenedTag: "<think>", stream: false)
        let backtickParsed = try parseNonStreamingToolCalls(backtickNonStream)
        XCTAssertEqual(backtickParsed.finishReason, "tool_calls")
        XCTAssertEqual(backtickParsed.calls.count, 1)
        XCTAssertEqual(backtickParsed.calls.first?.name, "read_file")
        XCTAssertEqual(backtickParsed.calls.first?.args["path"] as? String, "a")
        let backtickJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: backtickNonStream) as? [String: Any])
        let backtickMsg = try XCTUnwrap(((backtickJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertEqual(backtickMsg["reasoning_content"] as? String, "The user typed a stray ` character.")
        XCTAssertNil(backtickMsg["content"])

        let backtickStream = try await runDFlash(
            output: backtickOutput, enableThinking: true, preOpenedTag: "<think>", stream: true)
        let backtickSummary = try parseStreamSummary(backtickStream)
        XCTAssertEqual(backtickSummary.finishReason, "tool_calls")
        XCTAssertEqual(backtickSummary.calls.count, 1)
        XCTAssertEqual(backtickSummary.calls.first?.name, "read_file")
        XCTAssertEqual(backtickSummary.calls.first?.args["path"] as? String, "a")
        XCTAssertEqual(backtickSummary.reasoningChunks.joined(), "The user typed a stray ` character.")
        XCTAssertTrue(backtickSummary.contentChunks.isEmpty)

        // 2. Unformatted `[TOOL_CALLS]` prose -> full text preserved.
        let prose = "Mistral prefixes calls with [TOOL_CALLS] before the arguments."
        let proseData = try await runDFlash(
            output: prose, enableThinking: false, preOpenedTag: nil, stream: false)
        let proseJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: proseData) as? [String: Any])
        let proseChoice = try XCTUnwrap((proseJSON["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual((proseChoice["message"] as? [String: Any])?["content"] as? String, prose)
        XCTAssertEqual(proseChoice["finish_reason"] as? String, "stop")

        // 3. Typed schema parameters preserved under `recovery: .disabled`.
        let typedData = try await runDFlash(
            output: qwenXMLReadFileOutput, enableThinking: false, preOpenedTag: nil, stream: false)
        assertTypedReadFileCall(try parseNonStreamingToolCalls(typedData), context: "DFlash typed params")

        // 4. Undeclared tool names still rejected under `recovery: .disabled`.
        let undeclaredData = try await runDFlash(
            output: "<tool_call><function=undeclared_fn><parameter=x>1</parameter></function></tool_call>",
            enableThinking: false, preOpenedTag: nil, stream: false)
        let undeclaredParsed = try parseNonStreamingToolCalls(undeclaredData)
        XCTAssertTrue(undeclaredParsed.calls.isEmpty)
        XCTAssertEqual(undeclaredParsed.finishReason, "stop")
    }

    /// When the decoder splits reasoning into `.reasoning` events, plain answers, empty
    /// thinking blocks (e.g. `thinking_budget = 0`), and stop sequences inside reasoning
    /// must stay accurate on both streaming and non-streaming paths.
    func testDecoderSplitReasoningHandlesPlainAnswersEmptyBlocksAndStopSequences() async throws {
        let preOpen = "<think>\n"
        let plainBody = """
        {"model":"test-model","stream":false,"temperature":0,"messages":[{"role":"user","content":"hi"}]}
        """
        let plainStreamBody = """
        {"model":"test-model","stream":true,"temperature":0,"messages":[{"role":"user","content":"hi"}]}
        """

        // Plain answer after pre-opened reasoning must not be re-routed into reasoning_content.
        for stream in [false, true] {
            let model = ScriptedLanguageModel(
                output: "step 1\n</think>\n\nFinal answer.",
                promptLength: 6 + preOpen.utf8.count)
            let container = makeContainer(
                model: model, format: .qwen35, promptSuffix: preOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35)
            let data = try await runChat(
                bodyJSON: stream ? plainStreamBody : plainBody,
                container: container,
                config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.reasoningChunks.joined(), "step 1")
                XCTAssertEqual(summary.contentChunks.joined(), "Final answer.")
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                XCTAssertEqual(msg["reasoning_content"] as? String, "step 1")
                XCTAssertEqual(msg["content"] as? String, "Final answer.")
            }
        }

        // Empty pre-opened block (`</think>\n\n9 sheep are left.`) yields nil reasoning_content.
        let emptyModel = ScriptedLanguageModel(
            output: "</think>\n\n9 sheep are left.",
            promptLength: 6 + preOpen.utf8.count)
        let emptyContainer = makeContainer(
            model: emptyModel, format: .qwen35, promptSuffix: preOpen,
            reasoningConfig: QwenReasoningProtocol.qwen35)
        let emptyData = try await runChat(
            bodyJSON: plainBody, container: emptyContainer, config: makeServerConfig(thinking: true))
        let emptyJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: emptyData) as? [String: Any])
        let emptyMsg = try XCTUnwrap(((emptyJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertNil(emptyMsg["reasoning_content"])
        XCTAssertEqual(emptyMsg["content"] as? String, "9 sheep are left.")

        // Stop sequence inside `.reasoning` trims cleanly on both streaming and non-streaming.
        let stopOutput = "plan before STOP after</think>\nignored"
        for stream in [false, true] {
            let stopModel = ScriptedLanguageModel(
                output: stopOutput,
                promptLength: 6 + preOpen.utf8.count)
            let stopContainer = makeContainer(
                model: stopModel, format: .qwen35, promptSuffix: preOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35)
            let stopBody = """
            {"model":"test-model","stream":\(stream),"temperature":0,"stop":["STOP"],"messages":[{"role":"user","content":"hi"}]}
            """
            let data = try await runChat(
                bodyJSON: stopBody, container: stopContainer, config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.reasoningChunks.joined(), "plan before ")
                XCTAssertTrue(summary.contentChunks.isEmpty)
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(msg["reasoning_content"] as? String, "plan before ")
                XCTAssertEqual(msg["content"] as? String, "")
                XCTAssertEqual(choice["finish_reason"] as? String, "stop")
            }
        }
    }

    /// Verifies JSON streaming behaviour directly:
    /// - Without `tools`, `{…}` and `[…]` stream incrementally (no `TextToolCallRecoveryScanner`).
    /// - With `tools`, `mlx-swift-lm` `d99ccfa8`'s `TextToolCallRecoveryScanner` still buffers
    ///   `.opaqueJSONValue` (`{`, `[`, `"`) until closing even under `recovery: .disabled`, and
    ///   flushes the complete JSON payload intact.
    func testJSONStreamingBehaviorWithoutAndWithDeclaredTools() async throws {
        let noToolsStreamBody = """
        {"model":"test-model","stream":true,"temperature":0,"messages":[{"role":"user","content":"json"}]}
        """
        for payload in [
            #"{"status":"ok","items":[1,2,3],"note":"hello world"}"#,
            #"["alpha","beta","gamma","delta"]"#,
        ] {
            let plainModel = ScriptedLanguageModel(output: payload, cacheMode: .simple)
            let plainData = try await runChat(
                bodyJSON: noToolsStreamBody,
                container: makeContainer(model: plainModel, format: .qwen35))
            let plainSummary = try parseStreamSummary(plainData)
            XCTAssertEqual(plainSummary.contentChunks.joined(), payload)
            XCTAssertGreaterThan(
                plainSummary.contentChunks.count, 1,
                "without tools, JSON payload '\(payload)' must stream incrementally")

            let withToolsModel = ScriptedLanguageModel(output: payload, cacheMode: .simple)
            let withToolsData = try await runChat(
                bodyJSON: readFileRequestBodyTemplate(true),
                container: makeContainer(model: withToolsModel, format: .qwen35))
            let withToolsSummary = try parseStreamSummary(withToolsData)
            XCTAssertEqual(withToolsSummary.contentChunks.joined(), payload)
            XCTAssertTrue(withToolsSummary.calls.isEmpty)
            XCTAssertEqual(withToolsSummary.finishReason, "stop")
        }
    }
}
