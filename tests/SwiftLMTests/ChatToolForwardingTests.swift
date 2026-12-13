import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
@testable import SwiftLM
@testable import MLXInferenceCore

/// Chat generation passes the request's tool schemas to the library, and the library reads the
/// model's reasoning itself. These tests drive `handleChatCompletion` end to end with a scripted
/// model, so no weights are needed: the model emits a fixed byte string, and what reaches the
/// client shows how the server routed it.
final class ChatToolForwardingTests: XCTestCase {

    // MARK: - Scripted model

    private static let eosTokenID = 256
    private static let vocabSize = 257

    /// Records the messages the chat template was given, so a test can read what survived.
    private final class MessageLog: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [[[String: any Sendable]]] = []
        func record(_ messages: [[String: any Sendable]]) {
            lock.lock(); defer { lock.unlock() }
            stored.append(messages)
        }
        var all: [[[String: any Sendable]]] {
            lock.lock(); defer { lock.unlock() }
            return stored
        }
    }

    private struct ByteTokenizer: MLXLMCommon.Tokenizer {
        let promptSuffix: String
        let log: MessageLog
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            String(decoding: tokenIds.filter { (0 ... 255).contains($0) }.map(UInt8.init), as: UTF8.self)
        }
        func convertTokenToId(_ token: String) -> Int? {
            guard token.utf8.count == 1 else { return nil }
            return token.utf8.first.map(Int.init)
        }
        func convertIdToToken(_ id: Int) -> String? {
            guard (0 ... 255).contains(id) else { return nil }
            return String(decoding: [UInt8(id)], as: UTF8.self)
        }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var eosTokenId: Int? { ChatToolForwardingTests.eosTokenID }
        var unknownToken: String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            log.record(messages)
            return [65, 66, 67, 68, 69, 70] + promptSuffix.utf8.map(Int.init)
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

    private enum CacheMode { case simple, hybrid, rotating }

    /// Emits the scripted bytes and then EOS, keyed on cache position alone so a cold prefill, a
    /// warm cache hit and a speculative round all produce the same tokens.
    private final class ScriptedModel: Module, LanguageModel, @unchecked Sendable {
        let promptLength: Int
        let script: [Int]
        let cacheMode: CacheMode

        init(output: String, promptLength: Int, cacheMode: CacheMode = .simple) {
            self.promptLength = promptLength
            self.script = output.utf8.map(Int.init) + [ChatToolForwardingTests.eosTokenID]
            self.cacheMode = cacheMode
            super.init()
        }

        func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
            switch cacheMode {
            case .simple: return [KVCacheSimple()]
            case .hybrid: return [KVCacheSimple(), MambaCache()]
            case .rotating: return [RotatingKVCache(maxSize: 256, keep: 0, step: 4)]
            }
        }

        func prepare(
            _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult { .tokens(input.text) }

        func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
            let seqLen = inputs.ndim >= 2 ? inputs.dim(1) : inputs.dim(0)
            let start = cache?.first?.offset ?? 0
            for layer in cache ?? [] {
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
            var flat = [Float](repeating: -100, count: seqLen * ChatToolForwardingTests.vocabSize)
            for i in 0 ..< seqLen {
                let index = start + i - (promptLength - 1)
                let token = index < 0 ? 0 : (index < script.count ? script[index] : ChatToolForwardingTests.eosTokenID)
                flat[i * ChatToolForwardingTests.vocabSize + token] = 100
            }
            return MLXArray(flat, [1, seqLen, ChatToolForwardingTests.vocabSize])
        }
    }

    // MARK: - Harness

    private final class BodySink: @unchecked Sendable { var data = Data() }

    private struct CollectingWriter: ResponseBodyWriter {
        let sink: BodySink
        mutating func write(_ buffer: ByteBuffer) async throws {
            sink.data.append(contentsOf: buffer.readableBytesView)
        }
        consuming func finish(_ trailingHeaders: HTTPFields?) async throws {}
    }

    /// A chat request's observable outcome.
    private struct Outcome {
        var toolCalls: [(name: String, args: [String: Any])] = []
        var finishReason: String?
        var content = ""
        var reasoning = ""
        var completionTokens = 0
    }

    private let thinkOn = #""chat_template_kwargs": {"enable_thinking": true},"#

    private func makeContainer(
        output: String, format: ToolCallFormat, promptSuffix: String = "",
        reasoning: ReasoningConfig? = nil, cacheMode: CacheMode = .simple, log: MessageLog = MessageLog()
    ) -> ModelContainer {
        let tokenizer = ByteTokenizer(promptSuffix: promptSuffix, log: log)
        let promptLength = 6 + promptSuffix.utf8.count
        let configuration = ModelConfiguration(
            id: "test-model", eosTokenIds: [Self.eosTokenID], toolCallFormat: format,
            reasoningConfig: reasoning)
        return ModelContainer(
            context: ModelContext(
                configuration: configuration,
                model: ScriptedModel(output: output, promptLength: promptLength, cacheMode: cacheMode),
                processor: SimpleProcessor(tokenizer: tokenizer), tokenizer: tokenizer))
    }

    private let config = ServerConfig(
        modelId: "test-model", maxTokens: 512, ctxSize: nil, temp: 0, topP: 1,
        topK: nil, minP: nil, repeatPenalty: nil, thinking: false, thinkingBudget: nil,
        maxPromptTokens: nil, promptCacheEntries: 2, tokenEcho: false, isVision: false,
        prefillSize: 512, turboKV: false, mtp: false, numMtpTokens: 0, mtpAssistantModel: nil)

    private func body(stream: Bool, extra: String = "", messages: String? = nil, stop: String = "") -> String {
        """
        {"model": "test-model", "stream": \(stream), "temperature": 0, \(extra) \(stop)
         "messages": \(messages ?? #"[{"role": "user", "content": "read README"}]"#),
         "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {
           "type": "object", "properties": {
             "path": {"type": "string"}, "code": {"type": "string"}, "offset": {"type": "integer"},
             "include_hidden": {"type": "boolean"}, "lines": {"type": "array", "items": {"type": "integer"}}}}}}]}
        """
    }

    private func run(
        _ bodyJSON: String, container: ModelContainer, promptCache: PromptCache = PromptCache(),
        draft: DraftModelRef? = nil, stream: Bool
    ) async throws -> Outcome {
        let request = Request(
            head: HTTPRequest(method: .post, scheme: "http", authority: "localhost", path: "/v1/chat/completions"),
            body: .init(buffer: ByteBuffer()))
        let response = try await handleChatCompletion(
            request: request, bodyData: Data(bodyJSON.utf8), config: config, container: container,
            semaphore: AsyncSemaphore(limit: 1), stats: ServerStats(), promptCache: promptCache,
            draftModelRef: draft, numDraftTokens: 2)
        XCTAssertEqual(response.status, .ok)
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        return try stream ? parseStream(sink.data) : parseWhole(sink.data)
    }

    private func call(_ function: [String: Any]) throws -> (name: String, args: [String: Any]) {
        let name = try XCTUnwrap(function["name"] as? String)
        let raw = try XCTUnwrap(function["arguments"] as? String)
        let args = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any])
        return (name, args)
    }

    private func parseWhole(_ data: Data) throws -> Outcome {
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        var outcome = Outcome()
        outcome.finishReason = choice["finish_reason"] as? String
        outcome.content = message["content"] as? String ?? ""
        outcome.reasoning = message["reasoning_content"] as? String ?? ""
        outcome.completionTokens = (json["usage"] as? [String: Any])?["completion_tokens"] as? Int ?? 0
        for raw in message["tool_calls"] as? [[String: Any]] ?? [] {
            outcome.toolCalls.append(try call(try XCTUnwrap(raw["function"] as? [String: Any])))
        }
        return outcome
    }

    private func parseStream(_ data: Data) throws -> Outcome {
        var outcome = Outcome()
        for raw in String(decoding: data, as: UTF8.self).components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data: {") else { continue }
            let event = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            if let reason = choice["finish_reason"] as? String { outcome.finishReason = reason }
            guard let delta = choice["delta"] as? [String: Any] else { continue }
            outcome.content += delta["content"] as? String ?? ""
            outcome.reasoning += delta["reasoning_content"] as? String ?? ""
            for raw in delta["tool_calls"] as? [[String: Any]] ?? [] {
                outcome.toolCalls.append(try call(try XCTUnwrap(raw["function"] as? [String: Any])))
            }
        }
        return outcome
    }

    private let qwenCall =
        "<tool_call><function=read_file><parameter=path>README.md</parameter>"
        + "<parameter=code>01234</parameter><parameter=offset>10</parameter>"
        + "<parameter=include_hidden>true</parameter><parameter=lines>[1, 2]</parameter>"
        + "</function></tool_call>"

    private func assertTypedCall(_ outcome: Outcome, _ context: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(outcome.finishReason, "tool_calls", context, file: file, line: line)
        XCTAssertEqual(outcome.toolCalls.count, 1, context, file: file, line: line)
        guard let call = outcome.toolCalls.first else { return }
        XCTAssertEqual(call.name, "read_file", context, file: file, line: line)
        XCTAssertEqual(call.args["path"] as? String, "README.md", context, file: file, line: line)
        XCTAssertEqual(call.args["code"] as? String, "01234", "a string parameter keeps its digits (\(context))", file: file, line: line)
        XCTAssertEqual((call.args["offset"] as? NSNumber)?.intValue, 10, "an integer parameter is a number (\(context))", file: file, line: line)
        XCTAssertEqual((call.args["include_hidden"] as? NSNumber)?.boolValue, true, context, file: file, line: line)
        XCTAssertEqual(call.args["lines"] as? [Int], [1, 2], context, file: file, line: line)
    }

    // MARK: - Tools reach every generation path

    func testDeclaredSchemaTypesTheArgumentsStreamingAndNot() async throws {
        for stream in [false, true] {
            let container = makeContainer(output: qwenCall, format: .qwen35)
            assertTypedCall(try await run(body(stream: stream), container: container, stream: stream), "stream=\(stream)")
        }
    }

    func testPromptCacheHitHybridAndRotatingPathsAlsoGetTheSchemas() async throws {
        let cache = PromptCache()
        let container = makeContainer(output: qwenCall, format: .qwen35)
        _ = try await run(body(stream: false), container: container, promptCache: cache, stream: false)
        assertTypedCall(
            try await run(body(stream: false), container: container, promptCache: cache, stream: false), "cache hit")
        let stats = await cache.stats()
        XCTAssertEqual(stats.hits, 1, "the second request must take the cache-hit path")

        for mode in [CacheMode.hybrid, .rotating] {
            let outcome = try await run(
                body(stream: false), container: makeContainer(output: qwenCall, format: .qwen35, cacheMode: mode),
                stream: false)
            assertTypedCall(outcome, "\(mode)")
        }
    }

    func testSpeculativeDraftPathGetsTheSchemas() async throws {
        let main = makeContainer(output: qwenCall, format: .qwen35)
        let draft = await makeContainer(output: qwenCall, format: .qwen35).extractDraftModel()
        assertTypedCall(try await run(body(stream: false), container: main, draft: draft, stream: false), "speculative")
    }

    func testMarkerlessNamedJSONCallIsFoundForGLM4() async throws {
        let container = makeContainer(output: "read_file\n{\"path\": \"README.md\", \"offset\": 3}", format: .glm4)
        let outcome = try await run(body(stream: false), container: container, stream: false)
        XCTAssertEqual(outcome.finishReason, "tool_calls")
        XCTAssertEqual(outcome.toolCalls.first?.name, "read_file")
        XCTAssertEqual((outcome.toolCalls.first?.args["offset"] as? NSNumber)?.intValue, 3)
    }

    func testUndeclaredToolIsNotHandedToTheClient() async throws {
        let container = makeContainer(
            output: "<tool_call><function=delete_everything><parameter=x>1</parameter></function></tool_call>",
            format: .qwen35)
        let outcome = try await run(body(stream: false), container: container, stream: false)
        XCTAssertTrue(outcome.toolCalls.isEmpty)
        XCTAssertEqual(outcome.finishReason, "stop")
    }

    func testToolMessageKeepsItsNameForTheTemplate() async throws {
        let log = MessageLog()
        let container = makeContainer(output: "done", format: .qwen35, log: log)
        let messages = """
        [{"role": "user", "content": "go"},
         {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "read_file", "arguments": "{\\"path\\": \\"a\\"}"}}]},
         {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "file text"}]
        """
        _ = try await run(body(stream: false, messages: messages), container: container, stream: false)
        let tool = log.all.flatMap { $0 }.first { ($0["role"] as? String) == "tool" }
        XCTAssertEqual(tool?["name"] as? String, "read_file")
    }

    // MARK: - Reasoning is read by the library and comes back inline

    private let thinkTags = ReasoningConfig.thinkTagsWithEnableThinking

    func testThinkingTheTemplateOpenedStaysReasoningAndABacktickDoesNotHideTheCall() async throws {
        let output = "I'll check the `config file.\n</think>\n\n" + qwenCall
        for stream in [false, true] {
            let container = makeContainer(
                output: output, format: .qwen35, promptSuffix: "<think>\n", reasoning: thinkTags)
            let outcome = try await run(body(stream: stream, extra: thinkOn), container: container, stream: stream)
            assertTypedCall(outcome, "stream=\(stream)")
            XCTAssertTrue(outcome.reasoning.contains("`config file."), "the thought stays reasoning (stream=\(stream))")
            XCTAssertFalse(outcome.content.contains("tool_call"), "no call markup in the answer (stream=\(stream))")
        }
    }

    func testReasoningAndAnswerAreSplitAtTheClosingTag() async throws {
        for stream in [false, true] {
            let container = makeContainer(
                output: "plan it</think>The answer.", format: .qwen35, promptSuffix: "<think>\n", reasoning: thinkTags)
            let outcome = try await run(body(stream: stream, extra: thinkOn), container: container, stream: stream)
            XCTAssertEqual(outcome.reasoning.trimmingCharacters(in: .whitespacesAndNewlines), "plan it", "stream=\(stream)")
            XCTAssertEqual(outcome.content.trimmingCharacters(in: .whitespacesAndNewlines), "The answer.", "stream=\(stream)")
        }
    }

    func testAThoughtTheModelOpensItselfIsSplitToo() async throws {
        let container = makeContainer(
            output: "<think>plan it</think>The answer.", format: .qwen35, reasoning: thinkTags)
        let outcome = try await run(body(stream: false, extra: thinkOn), container: container, stream: false)
        XCTAssertEqual(outcome.reasoning.trimmingCharacters(in: .whitespacesAndNewlines), "plan it")
        XCTAssertEqual(outcome.content.trimmingCharacters(in: .whitespacesAndNewlines), "The answer.")
    }

    func testACallStartedWithoutClosingTheThoughtIsStillMade() async throws {
        var config = thinkTags
        config.implicitEndDelimiters = ["<tool_call>"]
        for stream in [false, true] {
            let container = makeContainer(
                output: "I should read it.\n" + qwenCall, format: .qwen35, promptSuffix: "<think>\n", reasoning: config)
            let outcome = try await run(body(stream: stream, extra: thinkOn), container: container, stream: stream)
            assertTypedCall(outcome, "stream=\(stream)")
            XCTAssertTrue(outcome.reasoning.contains("I should read it."), "stream=\(stream)")
        }
    }

    func testAStopSequenceThatIsTheClosingTagStillStopsThere() async throws {
        let container = makeContainer(
            output: "plan it</think>The answer.", format: .qwen35, promptSuffix: "<think>\n", reasoning: thinkTags)
        let outcome = try await run(
            body(stream: false, extra: thinkOn, stop: #""stop": ["</think>"],"#), container: container, stream: false)
        XCTAssertEqual(outcome.finishReason, "stop")
        XCTAssertFalse(outcome.content.contains("The answer."), "generation ended at the tag")
        // The thought arrives as six reasoning events (the library joins " i" into one); the
        // re-inlined `<think>` and `</think>` are not generated tokens and must not be counted.
        XCTAssertEqual(outcome.completionTokens, 6)
    }

    func testAModelWithoutAReasoningProtocolIsUntouched() async throws {
        let container = makeContainer(output: "<think>plan it</think>The answer.", format: .qwen35)
        let outcome = try await run(body(stream: false, extra: thinkOn), container: container, stream: false)
        XCTAssertEqual(outcome.reasoning.trimmingCharacters(in: .whitespacesAndNewlines), "plan it")
        XCTAssertEqual(outcome.content.trimmingCharacters(in: .whitespacesAndNewlines), "The answer.")
    }
}

