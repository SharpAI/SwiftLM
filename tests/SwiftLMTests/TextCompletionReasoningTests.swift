import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLXLLM
import MLXLMCommon
import NIOCore
@testable import SwiftLM

/// `/v1/completions` reads only `.chunk`. A model whose configuration carries a reasoning protocol (LFM2.5
/// reasoning checkpoints and qwen4_exp get one from mlx-swift-lm) sends thinking as `.reasoning` instead,
/// so the handler has to generate without the protocol or the text is lost.
///
/// Runs on the committed `dense` fixture (random weights), so no download is needed.
final class TextCompletionReasoningTests: XCTestCase {

    /// Every token reads "x" except 7, which reads "<think>": the prompt ends with it, so with a reasoning
    /// protocol all of the output counts as thinking.
    private struct LetterTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [5, 6, 7] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { $0 == 7 ? "<think>" : "x" }.joined()
        }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [5, 6, 7] }
    }

    private struct LetterTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer { LetterTokenizer() }
    }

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

    private func completionBody(stream: Bool) async throws -> String {
        let fixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("fixtures/dense")
        let container = try await LLMModelFactory.shared.loadContainer(
            from: fixture, using: LetterTokenizerLoader())
        await container.update {
            $0.configuration.reasoningConfig = ReasoningConfig(
                startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .alwaysOn)
        }
        let config = ServerConfig(
            modelId: "dense", maxTokens: 6, ctxSize: nil, temp: 0, topP: 1, topK: nil, minP: nil,
            repeatPenalty: nil, thinking: false, thinkingBudget: nil, maxPromptTokens: nil,
            promptCacheEntries: 1, tokenEcho: false, isVision: false, prefillSize: 512, turboKV: false,
            mtp: false, numMtpTokens: 0, mtpAssistantModel: nil)
        let request = Request(
            head: HTTPRequest(method: .post, scheme: "http", authority: "localhost", path: "/v1/completions"),
            body: .init(buffer: ByteBuffer()))
        let body = #"{"prompt":"hi","max_tokens":6,"temperature":0,"stream":\#(stream)}"#
        let response = try await handleTextCompletion(
            request: request, bodyData: Data(body.utf8), config: config, container: container,
            semaphore: AsyncSemaphore(limit: 1), stats: ServerStats())
        XCTAssertEqual(response.status, .ok)
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        return String(decoding: sink.data, as: UTF8.self)
    }

    func testNonStreamingCompletionKeepsTheText() async throws {
        let body = try await completionBody(stream: false)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any])
        let choice = try XCTUnwrap((object["choices"] as? [[String: Any]])?.first)
        XCTAssertFalse((choice["text"] as? String ?? "").isEmpty, "completion text was lost: \(body)")
    }

    func testStreamingCompletionKeepsTheText() async throws {
        let body = try await completionBody(stream: true)
        let text = body.components(separatedBy: "\n")
            .compactMap { $0.hasPrefix("data: {") ? Data($0.dropFirst(6).utf8) : nil }
            .compactMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            .compactMap { ($0["choices"] as? [[String: Any]])?.first?["text"] as? String }
            .joined()
        XCTAssertFalse(text.isEmpty, "completion text was lost: \(body)")
    }
}
