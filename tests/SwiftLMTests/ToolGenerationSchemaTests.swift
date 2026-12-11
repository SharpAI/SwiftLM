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
    private static let harmonyStartID = 258
    private static let harmonyChannelID = 259
    private static let harmonyMessageID = 260
    private static let harmonyEndID = 261
    private static let harmonyCallID = 262
    private static let harmonyReturnID = 263
    private static let harmonyConstrainID = 264
    private static let vocabSize = 265

    private static let harmonyControlTokens: [String: Int] = [
        "<|start|>": harmonyStartID,
        "<|channel|>": harmonyChannelID,
        "<|message|>": harmonyMessageID,
        "<|end|>": harmonyEndID,
        "<|call|>": harmonyCallID,
        "<|return|>": harmonyReturnID,
        "<|constrain|>": harmonyConstrainID,
    ]
    private static let harmonyTokenStrings: [Int: String] = Dictionary(
        uniqueKeysWithValues: harmonyControlTokens.map { ($1, $0) })

    private struct ByteTokenizer: MLXLMCommon.Tokenizer {
        let promptSuffix: String
        init(promptSuffix: String = "") {
            self.promptSuffix = promptSuffix
        }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            var out = ""
            var bytes: [UInt8] = []
            func flushBytes() {
                if !bytes.isEmpty {
                    out += String(decoding: bytes, as: UTF8.self)
                    bytes.removeAll(keepingCapacity: true)
                }
            }
            for id in tokenIds {
                if (0 ... 255).contains(id) {
                    bytes.append(UInt8(id))
                } else if !skipSpecialTokens, let special = ToolGenerationSchemaTests.harmonyTokenStrings[id] {
                    flushBytes()
                    out += special
                }
            }
            flushBytes()
            return out
        }
        func convertTokenToId(_ token: String) -> Int? {
            if token == "<|im_start|>" { return ToolGenerationSchemaTests.imStartTokenID }
            if let harmonyID = ToolGenerationSchemaTests.harmonyControlTokens[token] { return harmonyID }
            guard token.utf8.count == 1 else { return nil }
            return token.utf8.first.map(Int.init)
        }
        func convertIdToToken(_ id: Int) -> String? {
            if id == ToolGenerationSchemaTests.imStartTokenID { return "<|im_start|>" }
            if let special = ToolGenerationSchemaTests.harmonyTokenStrings[id] { return special }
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

        init(tokenIDs: [Int], promptLength: Int = 6, cacheMode: CacheMode = .simple) {
            self.promptLength = promptLength
            self.scriptedTokens = tokenIDs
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
                "The user typed a stray ` character.\n"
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
                "Inspecting snippet:\n```\nraw code without closing fence\n"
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
                XCTAssertEqual(
                    streamed.contentChunks.joined().trimmingCharacters(in: .whitespacesAndNewlines),
                    "",
                    "stream \(tag) leaked non-whitespace content: \(streamed.contentChunks)")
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

    /// DFlash uses `makeChatTokenLoopHandler` with `chatToolCallPolicy` and inline thinking
    /// shielding. Verify stray backticks in pre-opened `<think>`, `[TOOL_CALLS]` prose,
    /// prose `<tool_call>` mentions, unclosed-thinking real tool calls, typed parameters,
    /// and undeclared-tool rejection through `dflashGenerationStream`.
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
            thinkingPreOpened: Bool,
            stream: Bool
        ) async throws -> Data {
            let handler = makeChatTokenLoopHandler(
                tokenizer: tokenizer,
                configuration: config,
                tools: readFileToolSpecs,
                toolCallPolicy: chatToolCallPolicy,
                enableThinking: enableThinking,
                thinkingPreOpened: thinkingPreOpened)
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
                    thinkingPreOpened: thinkingPreOpened,
                    tokenEcho: false, slot: slot, stats: ServerStats(),
                    genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
            } else {
                response = try await handleChatNonStreaming(
                    stream: genStream,
                    modelId: "test-model", stopSequences: [],
                    promptTokenCount: 6, enableThinking: enableThinking,
                    thinkingPreOpened: thinkingPreOpened,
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
            output: backtickOutput, enableThinking: true, thinkingPreOpened: true, stream: false)
        let backtickParsed = try parseNonStreamingToolCalls(backtickNonStream)
        XCTAssertEqual(backtickParsed.finishReason, "tool_calls")
        XCTAssertEqual(backtickParsed.calls.count, 1)
        XCTAssertEqual(backtickParsed.calls.first?.name, "read_file")
        XCTAssertEqual(backtickParsed.calls.first?.args["path"] as? String, "a")
        let backtickJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: backtickNonStream) as? [String: Any])
        let backtickMsg = try XCTUnwrap(((backtickJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertEqual(backtickMsg["reasoning_content"] as? String, "The user typed a stray ` character.\n")
        XCTAssertNil(backtickMsg["content"])

        let backtickStream = try await runDFlash(
            output: backtickOutput, enableThinking: true, thinkingPreOpened: true, stream: true)
        let backtickSummary = try parseStreamSummary(backtickStream)
        XCTAssertEqual(backtickSummary.finishReason, "tool_calls")
        XCTAssertEqual(backtickSummary.calls.count, 1)
        XCTAssertEqual(backtickSummary.calls.first?.name, "read_file")
        XCTAssertEqual(backtickSummary.calls.first?.args["path"] as? String, "a")
        XCTAssertEqual(backtickSummary.reasoningChunks.joined(), "The user typed a stray ` character.\n")
        XCTAssertEqual(
            backtickSummary.contentChunks.joined().trimmingCharacters(in: .whitespacesAndNewlines),
            "")

        // 2. Unformatted `[TOOL_CALLS]` prose -> full text preserved.
        let prose = "Mistral prefixes calls with [TOOL_CALLS] before the arguments."
        let proseData = try await runDFlash(
            output: prose, enableThinking: false, thinkingPreOpened: false, stream: false)
        let proseJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: proseData) as? [String: Any])
        let proseChoice = try XCTUnwrap((proseJSON["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual((proseChoice["message"] as? [String: Any])?["content"] as? String, prose)
        XCTAssertEqual(proseChoice["finish_reason"] as? String, "stop")

        // 3. Typed schema parameters preserved under `recovery: .disabled`.
        let typedData = try await runDFlash(
            output: qwenXMLReadFileOutput, enableThinking: false, thinkingPreOpened: false, stream: false)
        assertTypedReadFileCall(try parseNonStreamingToolCalls(typedData), context: "DFlash typed params")

        // 4. Undeclared tool names still rejected under `recovery: .disabled`.
        let undeclaredData = try await runDFlash(
            output: "<tool_call><function=undeclared_fn><parameter=x>1</parameter></function></tool_call>",
            enableThinking: false, thinkingPreOpened: false, stream: false)
        let undeclaredParsed = try parseNonStreamingToolCalls(undeclaredData)
        XCTAssertTrue(undeclaredParsed.calls.isEmpty)
        XCTAssertEqual(undeclaredParsed.finishReason, "stop")

        // 5. Prose `<tool_call>` mention inside thinking stays in reasoning; real call with no `</think>` parses.
        let mentionData = try await runDFlash(
            output: "The user asks about the <tool_call> tag. It wraps a call.\n</think>\n\nIt wraps a function call.",
            enableThinking: true, thinkingPreOpened: true, stream: false)
        let mentionJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: mentionData) as? [String: Any])
        let mentionMsg = try XCTUnwrap(((mentionJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertEqual(
            mentionMsg["reasoning_content"] as? String,
            "The user asks about the <tool_call> tag. It wraps a call.\n")
        XCTAssertEqual(mentionMsg["content"] as? String, "It wraps a function call.")
        XCTAssertNil(mentionMsg["tool_calls"])

        let unclosedCallData = try await runDFlash(
            output: "Checking file.\n" + qwenXMLReadFileOutput,
            enableThinking: true, thinkingPreOpened: true, stream: false)
        let unclosedCallJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: unclosedCallData) as? [String: Any])
        let unclosedCallMsg = try XCTUnwrap(((unclosedCallJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        assertTypedReadFileCall(try parseNonStreamingToolCalls(unclosedCallData), context: "DFlash unclosed think call")
        XCTAssertEqual(unclosedCallMsg["reasoning_content"] as? String, "Checking file.\n")
        XCTAssertNil(unclosedCallMsg["content"])
    }

    /// Plain answers, empty thinking blocks (e.g. `thinking_budget = 0`), and stop
    /// sequences inside inline thinking stay accurate on both streaming and non-streaming.
    func testInlineThinkingShieldHandlesPlainAnswersEmptyBlocksAndStopSequences() async throws {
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
                XCTAssertEqual(summary.reasoningChunks.joined(), "step 1\n")
                XCTAssertEqual(summary.contentChunks.joined(), "\n\nFinal answer.")
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                XCTAssertEqual(msg["reasoning_content"] as? String, "step 1\n")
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

    // MARK: - 8. Implicit tool-call delimiters, Harmony stops, `</think>` stops & repeated `<think>`

    /// Mentioning `<tool_call>` or `<|tool_call>` in prose (or rehearsing a call before
    /// `</think>`) inside thinking must NOT terminate reasoning early or leak `</think>`
    /// into `content`.
    func testMentioningToolCallTagInsideThinkingDoesNotEndReasoningEarly() async throws {
        // 1. Qwen prose mention inside pre-opened `<think>\n`, both with and without `tools`,
        //    non-streaming and streaming.
        let qwenPreOpen = "<think>\n"
        let qwenProse = """
        The user asks about the <tool_call> tag. It wraps a call.
        </think>

        It wraps a function call.
        """
        let plainNonStreamBody = """
        {"model":"test-model","stream":false,"temperature":0,"messages":[{"role":"user","content":"What does the <tool_call> tag do?"}]}
        """
        let plainStreamBody = """
        {"model":"test-model","stream":true,"temperature":0,"messages":[{"role":"user","content":"What does the <tool_call> tag do?"}]}
        """

        for withTools in [false, true] {
            for stream in [false, true] {
                let model = ScriptedLanguageModel(
                    output: qwenProse,
                    promptLength: 6 + qwenPreOpen.utf8.count)
                let container = makeContainer(
                    model: model, format: .qwen35, promptSuffix: qwenPreOpen,
                    reasoningConfig: QwenReasoningProtocol.qwen35)
                let body = withTools
                    ? readFileRequestBodyTemplate(stream)
                    : (stream ? plainStreamBody : plainNonStreamBody)
                let data = try await runChat(
                    bodyJSON: body, container: container, config: makeServerConfig(thinking: true))
                let tag = "qwen prose mention withTools=\(withTools) stream=\(stream)"
                if stream {
                    let summary = try parseStreamSummary(data)
                    XCTAssertEqual(
                        summary.reasoningChunks.joined(),
                        "The user asks about the <tool_call> tag. It wraps a call.\n", tag)
                    XCTAssertEqual(
                        summary.contentChunks.joined(),
                        "\n\nIt wraps a function call.", tag)
                    XCTAssertFalse(summary.contentChunks.joined().contains("</think>"), tag)
                    XCTAssertTrue(summary.calls.isEmpty, tag)
                    XCTAssertEqual(summary.finishReason, "stop", tag)
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                    let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                    XCTAssertEqual(
                        msg["reasoning_content"] as? String,
                        "The user asks about the <tool_call> tag. It wraps a call.\n", tag)
                    XCTAssertEqual(msg["content"] as? String, "It wraps a function call.", tag)
                    XCTAssertNil(msg["tool_calls"], tag)
                    XCTAssertEqual(choice["finish_reason"] as? String, "stop", tag)
                }
            }
        }

        // 2. Gemma 4 prose mention of `<|tool_call>` inside pre-opened `<|channel>thought\n`.
        let gemmaPreOpen = "<|channel>thought\n"
        let gemmaProse = "The user asks about the <|tool_call> tag. It wraps a call.\n<channel|>\n\nIt wraps a function call."
        for stream in [false, true] {
            let model = ScriptedLanguageModel(
                output: gemmaProse,
                promptLength: 6 + gemmaPreOpen.utf8.count)
            let container = makeContainer(
                model: model, format: .gemma4, promptSuffix: gemmaPreOpen,
                reasoningConfig: .gemma4)
            let data = try await runChat(
                bodyJSON: readFileRequestBodyTemplate(stream),
                container: container,
                config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(
                    summary.reasoningChunks.joined(),
                    "The user asks about the <|tool_call> tag. It wraps a call.\n")
                XCTAssertEqual(summary.contentChunks.joined(), "\n\nIt wraps a function call.")
                XCTAssertTrue(summary.calls.isEmpty)
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(
                    msg["reasoning_content"] as? String,
                    "The user asks about the <|tool_call> tag. It wraps a call.\n")
                XCTAssertEqual(msg["content"] as? String, "It wraps a function call.")
                XCTAssertNil(msg["tool_calls"])
            }
        }

        // 3. A rehearsed complete `<tool_call>...</tool_call>` inside a closed thinking block
        //    stays inert in reasoning_content and must not fire a phantom tool call.
        let rehearsed = """
        An example call is <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>, which reads a file.
        </think>

        Use read_file with a path argument.
        """
        for stream in [false, true] {
            let model = ScriptedLanguageModel(
                output: rehearsed,
                promptLength: 6 + qwenPreOpen.utf8.count)
            let container = makeContainer(
                model: model, format: .qwen35, promptSuffix: qwenPreOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35)
            let data = try await runChat(
                bodyJSON: readFileRequestBodyTemplate(stream),
                container: container,
                config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(
                    summary.reasoningChunks.joined(),
                    "An example call is <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>, which reads a file.\n")
                XCTAssertEqual(summary.contentChunks.joined(), "\n\nUse read_file with a path argument.")
                XCTAssertTrue(summary.calls.isEmpty, "rehearsed call inside closed thinking must not execute")
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(
                    msg["reasoning_content"] as? String,
                    "An example call is <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>, which reads a file.\n")
                XCTAssertEqual(msg["content"] as? String, "Use read_file with a path argument.")
                XCTAssertNil(msg["tool_calls"])
            }
        }
    }

    /// A model that starts a real tool call directly from an unclosed thinking block
    /// (without emitting `</think>` or `<channel|>`) must still have its call(s) parsed
    /// with full schema typing and declared-tool authorization.
    func testRealToolCallWithoutClosingThinkStillParses() async throws {
        let qwenPreOpen = "<think>\n"

        // 1. Qwen thinking prose + real typed tool call with no `</think>` (non-streaming & streaming).
        let qwenWithThought = "I should inspect README.md first.\n" + qwenXMLReadFileOutput
        for stream in [false, true] {
            let model = ScriptedLanguageModel(
                output: qwenWithThought,
                promptLength: 6 + qwenPreOpen.utf8.count)
            let container = makeContainer(
                model: model, format: .qwen35, promptSuffix: qwenPreOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35)
            let data = try await runChat(
                bodyJSON: readFileRequestBodyTemplate(stream),
                container: container,
                config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                assertTypedReadFileCall((summary.calls, summary.finishReason), context: "unclosed think stream")
                XCTAssertEqual(summary.reasoningChunks.joined(), "I should inspect README.md first.\n")
                XCTAssertTrue(summary.contentChunks.isEmpty)
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                assertTypedReadFileCall(try parseNonStreamingToolCalls(data), context: "unclosed think non-stream")
                XCTAssertEqual(msg["reasoning_content"] as? String, "I should inspect README.md first.\n")
                XCTAssertNil(msg["content"])
            }
        }

        // 2. Immediate real tool call right inside pre-opened `<think>\n` with no reasoning & no `</think>`.
        let immediateModel = ScriptedLanguageModel(
            output: qwenXMLReadFileOutput,
            promptLength: 6 + qwenPreOpen.utf8.count)
        let immediateData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: makeContainer(
                model: immediateModel, format: .qwen35, promptSuffix: qwenPreOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35),
            config: makeServerConfig(thinking: true))
        let immediateJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: immediateData) as? [String: Any])
        let immediateMsg = try XCTUnwrap(((immediateJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        assertTypedReadFileCall(try parseNonStreamingToolCalls(immediateData), context: "immediate unclosed think")
        XCTAssertNil(immediateMsg["reasoning_content"])
        XCTAssertNil(immediateMsg["content"])

        // 3. Prose mention of `<tool_call>` followed later by a real call with no `</think>`.
        let mentionThenCall = """
        The user asked about the <tool_call> tag; let me read the docs first.
        <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>
        """
        let mentionModel = ScriptedLanguageModel(
            output: mentionThenCall,
            promptLength: 6 + qwenPreOpen.utf8.count)
        let mentionData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: makeContainer(
                model: mentionModel, format: .qwen35, promptSuffix: qwenPreOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35),
            config: makeServerConfig(thinking: true))
        let mentionJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: mentionData) as? [String: Any])
        let mentionMsg = try XCTUnwrap(((mentionJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        let mentionParsed = try parseNonStreamingToolCalls(mentionData)
        XCTAssertEqual(mentionParsed.finishReason, "tool_calls")
        XCTAssertEqual(mentionParsed.calls.count, 1)
        XCTAssertEqual(mentionParsed.calls.first?.name, "read_file")
        XCTAssertEqual(mentionParsed.calls.first?.args["path"] as? String, "a")
        XCTAssertEqual(
            mentionMsg["reasoning_content"] as? String,
            "The user asked about the <tool_call> tag; let me read the docs first.\n")
        XCTAssertNil(mentionMsg["content"])

        // 4. Two consecutive real tool calls with no `</think>`.
        let twoCalls = """
        Checking both files.
        <tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>
        <tool_call><function=read_file><parameter=path>b</parameter></function></tool_call>
        """
        let twoModel = ScriptedLanguageModel(
            output: twoCalls,
            promptLength: 6 + qwenPreOpen.utf8.count)
        let twoData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: makeContainer(
                model: twoModel, format: .qwen35, promptSuffix: qwenPreOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35),
            config: makeServerConfig(thinking: true))
        let twoParsed = try parseNonStreamingToolCalls(twoData)
        XCTAssertEqual(twoParsed.finishReason, "tool_calls")
        XCTAssertEqual(twoParsed.calls.map { $0.args["path"] as? String }, ["a", "b"])

        // 5. Undeclared tool call with no `</think>` is still rejected.
        let undeclaredOutput = "Trying unknown.\n<tool_call><function=undeclared_fn><parameter=x>1</parameter></function></tool_call>"
        let undeclaredModel = ScriptedLanguageModel(
            output: undeclaredOutput,
            promptLength: 6 + qwenPreOpen.utf8.count)
        let undeclaredData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: makeContainer(
                model: undeclaredModel, format: .qwen35, promptSuffix: qwenPreOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35),
            config: makeServerConfig(thinking: true))
        let undeclaredParsed = try parseNonStreamingToolCalls(undeclaredData)
        XCTAssertTrue(undeclaredParsed.calls.isEmpty)
        XCTAssertEqual(undeclaredParsed.finishReason, "stop")

        // 6. Gemma 4 real `<|tool_call>` with no `<channel|>` (non-streaming & streaming).
        let gemmaPreOpen = "<|channel>thought\n"
        let gemmaOutput = "Let me check the file.\n<|tool_call>call:read_file{path:<|\"|>a<|\"|>,offset:10}<tool_call|>"
        for stream in [false, true] {
            let model = ScriptedLanguageModel(
                output: gemmaOutput,
                promptLength: 6 + gemmaPreOpen.utf8.count)
            let container = makeContainer(
                model: model, format: .gemma4, promptSuffix: gemmaPreOpen,
                reasoningConfig: .gemma4)
            let data = try await runChat(
                bodyJSON: readFileRequestBodyTemplate(stream),
                container: container,
                config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.finishReason, "tool_calls")
                XCTAssertEqual(summary.calls.count, 1)
                XCTAssertEqual(summary.calls.first?.name, "read_file")
                XCTAssertEqual(summary.calls.first?.args["path"] as? String, "a")
                assertJSONInt(summary.calls.first?.args["offset"], equals: 10)
                XCTAssertEqual(summary.reasoningChunks.joined(), "Let me check the file.\n")
                XCTAssertTrue(summary.contentChunks.isEmpty)
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                let parsed = try parseNonStreamingToolCalls(data)
                XCTAssertEqual(parsed.finishReason, "tool_calls")
                XCTAssertEqual(parsed.calls.count, 1)
                XCTAssertEqual(parsed.calls.first?.name, "read_file")
                XCTAssertEqual(parsed.calls.first?.args["path"] as? String, "a")
                assertJSONInt(parsed.calls.first?.args["offset"], equals: 10)
                XCTAssertEqual(msg["reasoning_content"] as? String, "Let me check the file.\n")
                XCTAssertNil(msg["content"])
            }
        }
    }

    /// Framed protocols (gpt-oss / Harmony) emit `.reasoning` events for their analysis
    /// channel. Client `stop` sequences (such as `["\n\n"]`) must apply only to the final
    /// answer, never to the analysis channel.
    func testClientStopSequencesDoNotFireInsideHarmonyReasoning() async throws {
        func harmonyTokens(analysis: String, finalAnswer: String) -> [Int] {
            var ids: [Int] = [Self.harmonyChannelID]
            ids.append(contentsOf: "analysis".utf8.map(Int.init))
            ids.append(Self.harmonyMessageID)
            ids.append(contentsOf: analysis.utf8.map(Int.init))
            ids.append(Self.harmonyEndID)
            ids.append(Self.harmonyStartID)
            ids.append(contentsOf: "assistant".utf8.map(Int.init))
            ids.append(Self.harmonyChannelID)
            ids.append(contentsOf: "final".utf8.map(Int.init))
            ids.append(Self.harmonyMessageID)
            ids.append(contentsOf: finalAnswer.utf8.map(Int.init))
            ids.append(Self.harmonyReturnID)
            return ids
        }

        // Case 1: `\n\n` appears inside analysis, final answer has no `\n\n` -> full answer returned.
        let tokens1 = harmonyTokens(
            analysis: "First paragraph\n\nSecond paragraph",
            finalAnswer: "Final answer.")
        for stream in [false, true] {
            let model = ScriptedLanguageModel(tokenIDs: tokens1)
            let container = makeContainer(model: model, format: .gptOSS)
            let body = """
            {"model":"test-model","stream":\(stream),"temperature":0,"stop":["\\n\\n"],"messages":[{"role":"user","content":"hi"}]}
            """
            let data = try await runChat(
                bodyJSON: body, container: container, config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.contentChunks.joined(), "Final answer.", "stop must not fire inside Harmony analysis")
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(msg["content"] as? String, "Final answer.", "stop must not fire inside Harmony analysis")
                XCTAssertEqual(choice["finish_reason"] as? String, "stop")
            }
        }

        // Case 2: `\n\n` appears in both analysis and final -> stops at the `\n\n` in final.
        let tokens2 = harmonyTokens(
            analysis: "Step 1\n\nStep 2",
            finalAnswer: "First line\n\nSecond line")
        for stream in [false, true] {
            let model = ScriptedLanguageModel(tokenIDs: tokens2)
            let container = makeContainer(model: model, format: .gptOSS)
            let body = """
            {"model":"test-model","stream":\(stream),"temperature":0,"stop":["\\n\\n"],"messages":[{"role":"user","content":"hi"}]}
            """
            let data = try await runChat(
                bodyJSON: body, container: container, config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.contentChunks.joined(), "First line")
                XCTAssertEqual(summary.finishReason, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(msg["content"] as? String, "First line")
                XCTAssertEqual(choice["finish_reason"] as? String, "stop")
            }
        }
    }

    /// Client stop sequences that equal or span `</think>` must still match because
    /// thinking tags remain inline in `.chunk` before the server's stop check runs.
    func testClientStopSequenceMatchingOrSpanningClosingThinkTag() async throws {
        let preOpen = "<think>\n"
        let output = "step 1\n</think>\n\nFinal answer."
        let cases: [(stopJSON: String, expectedReasoning: String)] = [
            (#""</think>""#, "step 1\n"),
            (#""1\n</think>\n\nFin""#, "step "),
        ]
        for (stopJSON, expectedReasoning) in cases {
            for stream in [false, true] {
                let model = ScriptedLanguageModel(
                    output: output,
                    promptLength: 6 + preOpen.utf8.count)
                let container = makeContainer(
                    model: model, format: .qwen35, promptSuffix: preOpen,
                    reasoningConfig: QwenReasoningProtocol.qwen35)
                let body = """
                {"model":"test-model","stream":\(stream),"temperature":0,"stop":[\(stopJSON)],"messages":[{"role":"user","content":"hi"}]}
                """
                let data = try await runChat(
                    bodyJSON: body, container: container, config: makeServerConfig(thinking: true))
                let tag = "stop=\(stopJSON) stream=\(stream)"
                if stream {
                    let summary = try parseStreamSummary(data)
                    XCTAssertEqual(summary.reasoningChunks.joined(), expectedReasoning, tag)
                    XCTAssertTrue(summary.contentChunks.isEmpty, tag)
                    XCTAssertEqual(summary.finishReason, "stop", tag)
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                    let msg = try XCTUnwrap(choice["message"] as? [String: Any])
                    XCTAssertEqual(msg["reasoning_content"] as? String, expectedReasoning, tag)
                    XCTAssertEqual(msg["content"] as? String, "", tag)
                    XCTAssertEqual(choice["finish_reason"] as? String, "stop", tag)
                }
            }
        }
    }

    /// With a pre-opened block, if the model repeats `<think>`, non-streaming
    /// `reasoning_content` strips the leading `<think>` tag just as `extractThinkingBlock`
    /// does on `main`, while still shielding any stray backtick before a tool call.
    func testPreOpenedBlockStripsRepeatedLeadingThinkTagNonStreaming() async throws {
        let preOpen = "<think>\n"
        let plainBody = """
        {"model":"test-model","stream":false,"temperature":0,"messages":[{"role":"user","content":"hi"}]}
        """

        let plainModel = ScriptedLanguageModel(
            output: "<think>step 1</think>\nFinal answer.",
            promptLength: 6 + preOpen.utf8.count)
        let plainData = try await runChat(
            bodyJSON: plainBody,
            container: makeContainer(
                model: plainModel, format: .qwen35, promptSuffix: preOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35),
            config: makeServerConfig(thinking: true))
        let plainJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: plainData) as? [String: Any])
        let plainMsg = try XCTUnwrap(((plainJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertEqual(plainMsg["reasoning_content"] as? String, "step 1")
        XCTAssertEqual(plainMsg["content"] as? String, "Final answer.")

        let backtickModel = ScriptedLanguageModel(
            output: "<think>stray ` character</think>\n<tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>",
            promptLength: 6 + preOpen.utf8.count)
        let backtickData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: makeContainer(
                model: backtickModel, format: .qwen35, promptSuffix: preOpen,
                reasoningConfig: QwenReasoningProtocol.qwen35),
            config: makeServerConfig(thinking: true))
        let backtickJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: backtickData) as? [String: Any])
        let backtickMsg = try XCTUnwrap(((backtickJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        let backtickParsed = try parseNonStreamingToolCalls(backtickData)
        XCTAssertEqual(backtickMsg["reasoning_content"] as? String, "stray ` character")
        XCTAssertNil(backtickMsg["content"])
        XCTAssertEqual(backtickParsed.finishReason, "tool_calls")
        XCTAssertEqual(backtickParsed.calls.count, 1)
        XCTAssertEqual(backtickParsed.calls.first?.name, "read_file")
        XCTAssertEqual(backtickParsed.calls.first?.args["path"] as? String, "a")
    }

    /// A literal `<think>` inside a tool-call parameter value must stay part of the tool
    /// argument rather than hijacking the decoder into thinking mode.
    func testLiteralThinkTagInsideToolArgumentIsNotTreatedAsThinking() async throws {
        let output = "<tool_call><function=read_file><parameter=path>docs/<think>.md</parameter></function></tool_call>"
        let model = ScriptedLanguageModel(output: output, cacheMode: .simple)
        let container = makeContainer(
            model: model, format: .qwen35, reasoningConfig: QwenReasoningProtocol.qwen35)
        let data = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: container,
            config: makeServerConfig(thinking: true))
        let parsed = try parseNonStreamingToolCalls(data)
        XCTAssertEqual(parsed.finishReason, "tool_calls")
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "read_file")
        XCTAssertEqual(parsed.calls.first?.args["path"] as? String, "docs/<think>.md")
    }

    // MARK: - 9. Review 7608100226 regressions (think tags in args, NemotronH, bare JSON order)

    private let writeFileRequestBodyTemplate: (Bool) -> String = { stream in
        """
        {
          "model": "test-model",
          "stream": \(stream),
          "temperature": 0,
          "messages": [{"role": "user", "content": "write notes"}],
          "tools": [{
            "type": "function",
            "function": {
              "name": "write_file",
              "parameters": {
                "type": "object",
                "properties": {
                  "content": {"type": "string"}
                }
              }
            }
          }]
        }
        """
    }

    /// Opening `<think>` inside tool-call arguments must never hijack parsing into thinking
    /// mode — for formats without a start/end tag pair (Mistral, Llama 3), bare JSON calls,
    /// and after a pre-opened thinking block closes, on both streaming and non-streaming.
    func testOpeningThinkTagInsideToolCallArgumentsIsPreserved() async throws {
        let unpreOpenedCases: [(label: String, format: ToolCallFormat, output: String)] = [
            (
                "mistral",
                .mistral,
                #"[TOOL_CALLS]write_file[ARGS]{"content": "use <think> here"}"#
            ),
            (
                "llama3",
                .llama3,
                #"<|python_tag|>{"name": "write_file", "arguments": {"content": "use <think> here"}}"#
            ),
            (
                "bare-json",
                .json,
                #"{"name": "write_file", "arguments": {"content": "use <think> here"}}"#
            ),
        ]

        for (label, format, output) in unpreOpenedCases {
            for stream in [false, true] {
                let model = ScriptedLanguageModel(output: output, cacheMode: .simple)
                let container = makeContainer(model: model, format: format)
                let data = try await runChat(
                    bodyJSON: writeFileRequestBodyTemplate(stream),
                    container: container,
                    config: makeServerConfig(thinking: true))
                let tag = "\(label) stream=\(stream)"
                if stream {
                    let summary = try parseStreamSummary(data)
                    XCTAssertEqual(summary.finishReason, "tool_calls", tag)
                    XCTAssertEqual(summary.calls.count, 1, tag)
                    XCTAssertEqual(summary.calls.first?.name, "write_file", tag)
                    XCTAssertEqual(summary.calls.first?.args["content"] as? String, "use <think> here", tag)
                    XCTAssertTrue(summary.reasoningChunks.isEmpty, "\(tag) leaked reasoning: \(summary.reasoningChunks)")
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                    let parsed = try parseNonStreamingToolCalls(data)
                    XCTAssertEqual(parsed.finishReason, "tool_calls", tag)
                    XCTAssertEqual(parsed.calls.count, 1, tag)
                    XCTAssertEqual(parsed.calls.first?.name, "write_file", tag)
                    XCTAssertEqual(parsed.calls.first?.args["content"] as? String, "use <think> here", tag)
                    XCTAssertNil(msg["reasoning_content"], tag)
                }
            }
        }

        // Same after a pre-opened `<think>\n` block closes: once past `</think>`, bare JSON
        // and Mistral calls containing `<think>` in arguments must still parse cleanly.
        let preOpen = "<think>\n"
        for (label, format, callText) in [
            ("post-think-bare-json", ToolCallFormat.json, #"{"name": "write_file", "arguments": {"content": "use <think> here"}}"#),
            ("post-think-mistral", ToolCallFormat.mistral, #"[TOOL_CALLS]write_file[ARGS]{"content": "use <think> here"}"#),
        ] {
            let output = "plan\n</think>\n" + callText
            for stream in [false, true] {
                let model = ScriptedLanguageModel(
                    output: output, promptLength: 6 + preOpen.utf8.count, cacheMode: .simple)
                let container = makeContainer(model: model, format: format, promptSuffix: preOpen)
                let data = try await runChat(
                    bodyJSON: writeFileRequestBodyTemplate(stream),
                    container: container,
                    config: makeServerConfig(thinking: true))
                let tag = "\(label) stream=\(stream)"
                if stream {
                    let summary = try parseStreamSummary(data)
                    XCTAssertEqual(summary.finishReason, "tool_calls", tag)
                    XCTAssertEqual(summary.calls.count, 1, tag)
                    XCTAssertEqual(summary.calls.first?.name, "write_file", tag)
                    XCTAssertEqual(summary.calls.first?.args["content"] as? String, "use <think> here", tag)
                    XCTAssertEqual(summary.reasoningChunks.joined(), "plan\n", tag)
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                    let parsed = try parseNonStreamingToolCalls(data)
                    XCTAssertEqual(parsed.finishReason, "tool_calls", tag)
                    XCTAssertEqual(parsed.calls.count, 1, tag)
                    XCTAssertEqual(parsed.calls.first?.name, "write_file", tag)
                    XCTAssertEqual(parsed.calls.first?.args["content"] as? String, "use <think> here", tag)
                    XCTAssertEqual(msg["reasoning_content"] as? String, "plan\n", tag)
                }
            }
        }
    }

    /// A closing `</think>` or `<channel|>` inside tool-call arguments of an unclosed-thinking
    /// call (streamed byte-by-byte across every tag boundary) must NOT split the tool call.
    func testClosingThinkTagInsideUnclosedThinkingToolCallArguments() async throws {
        struct CaseSpec {
            let label: String
            let format: ToolCallFormat
            let preOpen: String
            let reasoningConfig: ReasoningConfig?
            let output: String
            let expectedReasoning: String?
            let expectedContentArg: String
        }

        let cases: [CaseSpec] = [
            CaseSpec(
                label: "qwen35-xml-immediate",
                format: .qwen35,
                preOpen: "<think>\n",
                reasoningConfig: QwenReasoningProtocol.qwen35,
                output: "<tool_call><function=write_file><parameter=content>strip the </think> tag</parameter></function></tool_call>",
                expectedReasoning: nil,
                expectedContentArg: "strip the </think> tag"
            ),
            CaseSpec(
                label: "qwen35-xml-with-thought",
                format: .qwen35,
                preOpen: "<think>\n",
                reasoningConfig: QwenReasoningProtocol.qwen35,
                output: "Updating docs.\n<tool_call><function=write_file><parameter=content>strip the </think> tag</parameter></function></tool_call>",
                expectedReasoning: "Updating docs.\n",
                expectedContentArg: "strip the </think> tag"
            ),
            CaseSpec(
                label: "json-format",
                format: .json,
                preOpen: "<think>\n",
                reasoningConfig: QwenReasoningProtocol.qwen3,
                output: #"<tool_call>{"name": "write_file", "arguments": {"content": "strip the </think> tag"}}</tool_call>"#,
                expectedReasoning: nil,
                expectedContentArg: "strip the </think> tag"
            ),
            CaseSpec(
                label: "gemma4-channel",
                format: .gemma4,
                preOpen: "<|channel>thought\n",
                reasoningConfig: .gemma4,
                output: "Updating docs.\n<|tool_call>call:write_file{content:<|\"|>strip the <channel|> tag<|\"|>}<tool_call|>",
                expectedReasoning: "Updating docs.\n",
                expectedContentArg: "strip the <channel|> tag"
            ),
        ]

        for spec in cases {
            for stream in [false, true] {
                let model = ScriptedLanguageModel(
                    output: spec.output,
                    promptLength: 6 + spec.preOpen.utf8.count,
                    cacheMode: .simple)
                let container = makeContainer(
                    model: model, format: spec.format, promptSuffix: spec.preOpen,
                    reasoningConfig: spec.reasoningConfig)
                let data = try await runChat(
                    bodyJSON: writeFileRequestBodyTemplate(stream),
                    container: container,
                    config: makeServerConfig(thinking: true))
                let tag = "\(spec.label) stream=\(stream)"
                if stream {
                    let summary = try parseStreamSummary(data)
                    XCTAssertEqual(summary.finishReason, "tool_calls", tag)
                    XCTAssertEqual(summary.calls.count, 1, tag)
                    XCTAssertEqual(summary.calls.first?.name, "write_file", tag)
                    XCTAssertEqual(summary.calls.first?.args["content"] as? String, spec.expectedContentArg, tag)
                    XCTAssertEqual(summary.reasoningChunks.joined(), spec.expectedReasoning ?? "", tag)
                    XCTAssertTrue(summary.contentChunks.isEmpty, "\(tag) leaked content: \(summary.contentChunks)")
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                    let parsed = try parseNonStreamingToolCalls(data)
                    XCTAssertEqual(parsed.finishReason, "tool_calls", tag)
                    XCTAssertEqual(parsed.calls.count, 1, tag)
                    XCTAssertEqual(parsed.calls.first?.name, "write_file", tag)
                    XCTAssertEqual(parsed.calls.first?.args["content"] as? String, spec.expectedContentArg, tag)
                    XCTAssertEqual(msg["reasoning_content"] as? String, spec.expectedReasoning, tag)
                    XCTAssertNil(msg["content"], tag)
                }
            }
        }
    }

    /// NemotronH declares a `ReasoningConfig` with empty `implicitEndDelimiters` while using
    /// `.xmlFunction` (`<tool_call>` / `</tool_call>`). A real call emitted without `</think>`
    /// must still parse, while a prose mention of `<tool_call>` stays in reasoning.
    func testNemotronHUnclosedThinkingToolCallAndProseMention() async throws {
        let nemotronReasoning = ReasoningConfig(
            startDelimiter: "<think>", endDelimiter: "</think>",
            promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true))
        XCTAssertTrue(nemotronReasoning.implicitEndDelimiters.isEmpty)
        let preOpen = "<think>\n"

        // 1. Real call without `</think>` (non-streaming & streaming).
        let callOutput = "Checking file.\n<tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>"
        for stream in [false, true] {
            let model = ScriptedLanguageModel(
                output: callOutput, promptLength: 6 + preOpen.utf8.count)
            let container = makeContainer(
                model: model, format: .xmlFunction, promptSuffix: preOpen,
                reasoningConfig: nemotronReasoning)
            let data = try await runChat(
                bodyJSON: readFileRequestBodyTemplate(stream),
                container: container,
                config: makeServerConfig(thinking: true))
            if stream {
                let summary = try parseStreamSummary(data)
                XCTAssertEqual(summary.finishReason, "tool_calls")
                XCTAssertEqual(summary.calls.count, 1)
                XCTAssertEqual(summary.calls.first?.name, "read_file")
                XCTAssertEqual(summary.calls.first?.args["path"] as? String, "a")
                XCTAssertEqual(summary.reasoningChunks.joined(), "Checking file.\n")
                XCTAssertTrue(summary.contentChunks.isEmpty)
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                let parsed = try parseNonStreamingToolCalls(data)
                XCTAssertEqual(parsed.finishReason, "tool_calls")
                XCTAssertEqual(parsed.calls.count, 1)
                XCTAssertEqual(parsed.calls.first?.name, "read_file")
                XCTAssertEqual(parsed.calls.first?.args["path"] as? String, "a")
                XCTAssertEqual(msg["reasoning_content"] as? String, "Checking file.\n")
                XCTAssertNil(msg["content"])
            }
        }

        // 2. Prose mention of `<tool_call>` inside thinking still stays in reasoning.
        let proseOutput = "The user asks about the <tool_call> tag.\n</think>\n\nIt wraps a call."
        let proseModel = ScriptedLanguageModel(
            output: proseOutput, promptLength: 6 + preOpen.utf8.count)
        let proseData = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: makeContainer(
                model: proseModel, format: .xmlFunction, promptSuffix: preOpen,
                reasoningConfig: nemotronReasoning),
            config: makeServerConfig(thinking: true))
        let proseJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: proseData) as? [String: Any])
        let proseMsg = try XCTUnwrap(((proseJSON["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertEqual(proseMsg["reasoning_content"] as? String, "The user asks about the <tool_call> tag.\n")
        XCTAssertEqual(proseMsg["content"] as? String, "It wraps a call.")
        XCTAssertNil(proseMsg["tool_calls"])
    }

    /// A bare-JSON answer containing `"<think>"` with `tools` declared must never emit
    /// `"<think>..."` ahead of the buffered JSON prefix (matching `main`'s wire order on
    /// both streaming and non-streaming, with and without a prior pre-opened thinking block).
    func testBareJSONAnswerContainingThinkTagPreservesOutputOrder() async throws {
        let payload = #"{"note": "use <think> here"}"#

        // 1. Not pre-opened: `TextToolTokenLoopHandler` / `ToolCallProcessor` buffers the
        //    JSON value intact and emits `{"note": "use <think> here"}` in source order.
        for format in [ToolCallFormat.json, .qwen35] {
            for stream in [false, true] {
                let model = ScriptedLanguageModel(output: payload, cacheMode: .simple)
                let container = makeContainer(model: model, format: format)
                let data = try await runChat(
                    bodyJSON: readFileRequestBodyTemplate(stream),
                    container: container,
                    config: makeServerConfig(thinking: true))
                let tag = "bare-json format=\(format) stream=\(stream)"
                if stream {
                    // Verify SSE wire order: content prefix `{"note": "use ` must arrive
                    // BEFORE reasoning ` here"}` (never reordered).
                    var orderedKinds: [(kind: String, text: String)] = []
                    for raw in String(decoding: data, as: UTF8.self).components(separatedBy: "\n") {
                        let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard line.hasPrefix("data: {") else { continue }
                        let event = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
                        guard let choice = (event["choices"] as? [[String: Any]])?.first,
                              let delta = choice["delta"] as? [String: Any]
                        else { continue }
                        if let c = delta["content"] as? String { orderedKinds.append(("content", c)) }
                        if let r = delta["reasoning_content"] as? String { orderedKinds.append(("reasoning", r)) }
                    }
                    XCTAssertGreaterThanOrEqual(orderedKinds.count, 2, tag)
                    XCTAssertEqual(orderedKinds.first?.kind, "content", "JSON prefix must arrive before <think> (\(tag)): \(orderedKinds)")
                    XCTAssertEqual(orderedKinds.filter { $0.kind == "content" }.map(\.text).joined(), #"{"note": "use "#, tag)
                    XCTAssertEqual(orderedKinds.filter { $0.kind == "reasoning" }.map(\.text).joined(), #" here"}"#, tag)
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
                    // Matches `extractThinkingBlock(from: "{\"note\": \"use <think> here\"}", alreadyOpen: false)` on `main`.
                    XCTAssertEqual(msg["content"] as? String, #"{"note": "use"#, tag)
                    XCTAssertEqual(msg["reasoning_content"] as? String, #" here"}"#, tag)
                    XCTAssertNil(msg["tool_calls"], tag)
                }
            }
        }

        // 2. After a pre-opened `<think>\n` block closes: bare-JSON answer containing
        //    `"<think>"` must likewise stay in exact wire order (no reordering).
        let preOpen = "<think>\n"
        let afterPreOpen = "plan\n</think>\n" + payload
        let model = ScriptedLanguageModel(
            output: afterPreOpen, promptLength: 6 + preOpen.utf8.count, cacheMode: .simple)
        let container = makeContainer(
            model: model, format: .json, promptSuffix: preOpen,
            reasoningConfig: QwenReasoningProtocol.qwen3)
        let data = try await runChat(
            bodyJSON: readFileRequestBodyTemplate(false),
            container: container,
            config: makeServerConfig(thinking: true))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let msg = try XCTUnwrap(((json["choices"] as? [[String: Any]])?.first)?["message"] as? [String: Any])
        XCTAssertEqual(msg["reasoning_content"] as? String, "plan\n")
        XCTAssertEqual(msg["content"] as? String, payload)
        XCTAssertNil(msg["tool_calls"])
    }
}
