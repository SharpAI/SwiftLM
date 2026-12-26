import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLXLMCommon
import NIOCore
@testable import SwiftLM

final class StreamingToolCallOrderingTests: XCTestCase {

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

    private func acquiredSlot() async -> GenerationSlot {
        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        return GenerationSlot(semaphore: semaphore)
    }

    private func makeStream(_ events: [Generation]) -> AsyncStream<Generation> {
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        for event in events {
            continuation.yield(event)
        }
        continuation.finish()
        return stream
    }

    private func collectSSEJSON(from response: Response) async throws -> [[String: Any]] {
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        var payloads: [[String: Any]] = []
        for raw in String(decoding: sink.data, as: UTF8.self).components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data: {") else { continue }
            let obj = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            payloads.append(obj)
        }
        return payloads
    }

    private func collectJSON(from response: Response) async throws -> [String: Any] {
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: sink.data) as? [String: Any])
    }

    private func weatherCall(id: String? = nil) -> ToolCall {
        ToolCall(function: .init(name: "get_weather", arguments: ["city": "Tokyo"]), id: id)
    }

    private func completionInfo(tokens: Int = 5, stopReason: GenerateStopReason = .stop) -> GenerateCompletionInfo {
        GenerateCompletionInfo(
            promptTokenCount: 4, generationTokenCount: tokens,
            promptTime: 0, generationTime: 0, stopReason: stopReason)
    }

    func testOnlyTheFirstChatDeltaCarriesTheAssistantRole() async throws {
        // An immediate stop can make the finish chunk the only choice the client sees.
        let cases: [(String, [Generation])] = [
            ("empty", [.info(completionInfo(tokens: 0))]),
            ("split stop", [.chunk("E", tokenId: 0), .chunk("ND", tokenId: 1)]),
            ("text", [.chunk("one", tokenId: 0), .chunk(" two", tokenId: 1), .info(completionInfo())]),
            ("tools", [.toolCall(weatherCall()), .toolCall(weatherCall()), .info(completionInfo())]),
            ("mixed", [.chunk("Checking", tokenId: 0), .toolCall(weatherCall()), .info(completionInfo())]),
        ]
        for (label, events) in cases {
            let stream = makeStream(events)
            let slot = await acquiredSlot()
            let response = handleChatStreaming(
                startGeneration: { (stream, nil) }, modelId: "test-model",
                stopSequences: ["END"], includeUsage: true, promptTokenCount: 4,
                tokenEcho: false, slot: slot, stats: ServerStats(),
                genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
            let frames = try await collectSSEJSON(from: response)
            let deltas = frames.compactMap { frame -> [String: Any]? in
                let choice = (frame["choices"] as? [[String: Any]])?.first
                return choice?["delta"] as? [String: Any]
            }
            XCTAssertEqual(deltas.first?["role"] as? String, "assistant", label)
            XCTAssertTrue(deltas.dropFirst().allSatisfy { $0["role"] == nil }, label)
        }
    }

    // MARK: - Tool-call IDs are independent of the completion ID

    func testStreamingPreservesToolCallIDAndFillsMissingID() async throws {
        let stream = makeStream([
            .toolCall(weatherCall(id: "AbC123Zx9")),
            .toolCall(weatherCall()),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: [], includeUsage: false, promptTokenCount: 4,
            tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)
        let calls = events.compactMap { event -> [String: Any]? in
            let choice = (event["choices"] as? [[String: Any]])?.first
            let delta = choice?["delta"] as? [String: Any]
            return (delta?["tool_calls"] as? [[String: Any]])?.first
        }
        XCTAssertEqual(calls.compactMap { $0["index"] as? Int }, [0, 1])
        XCTAssertEqual(calls.first?["id"] as? String, "AbC123Zx9")
        XCTAssertEqual((calls.last?["id"] as? String)?.hasPrefix("call_"), true)
    }

    func testNonStreamingPreservesToolCallIDAndFillsEmptyID() async throws {
        let stream = makeStream([
            .toolCall(weatherCall(id: "AbC123Zx9")),
            .toolCall(weatherCall(id: "")),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = try await handleChatNonStreaming(
            stream: stream, modelId: "test-model", stopSequences: [],
            promptTokenCount: 4, tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date())
        let body = try await collectJSON(from: response)
        let choice = try XCTUnwrap((body["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls.first?["id"] as? String, "AbC123Zx9")
        XCTAssertEqual((calls.last?["id"] as? String)?.hasPrefix("call_"), true)
    }

    // MARK: - Pre-tool-call text must flush before tool_calls

    func testStreamingFlushesHeldStopTailBeforeToolCallAndResetsStopWindow() async throws {
        let stream = makeStream([
            .chunk("Checking <", tokenId: 0),
            .toolCall(weatherCall()),
            .chunk("|im_end|>", tokenId: 0),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: ["<|im_end|>"], includeUsage: false, promptTokenCount: 4,
            tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)

        var timeline: [String] = []
        var finishReason: String?
        for event in events {
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            let delta = choice["delta"] as? [String: Any] ?? [:]
            if let content = delta["content"] as? String { timeline.append("content:\(content)") }
            if let calls = delta["tool_calls"] as? [[String: Any]], !calls.isEmpty {
                timeline.append("tool_call")
            }
            if let reason = choice["finish_reason"] as? String { finishReason = reason }
        }

        let toolIndex = try XCTUnwrap(timeline.firstIndex(of: "tool_call"), "expected tool_call in \(timeline)")
        let beforeTool = timeline[..<toolIndex]
            .compactMap { $0.hasPrefix("content:") ? String($0.dropFirst(8)) : nil }
            .joined()
        let afterTool = timeline[(toolIndex + 1)...]
            .compactMap { $0.hasPrefix("content:") ? String($0.dropFirst(8)) : nil }
            .joined()
        XCTAssertEqual(beforeTool, "Checking <", "held stop prefix must flush before tool_call")
        XCTAssertEqual(afterTool, "|im_end|>", "post-tool text must not combine with pre-tool tail into a false stop")
        XCTAssertEqual(finishReason, "tool_calls")
    }

    func testNonStreamingStopCannotSpanAToolCall() async throws {
        let stream = makeStream([
            .chunk("Checking <", tokenId: 0),
            .toolCall(weatherCall()),
            .chunk("|im_end|>", tokenId: 1),
            .chunk(" done", tokenId: 2),
            .info(completionInfo(tokens: 17, stopReason: .length)),
        ])
        let slot = await acquiredSlot()
        let response = try await handleChatNonStreaming(
            stream: stream, modelId: "test-model", stopSequences: ["<|im_end|>"],
            promptTokenCount: 4, tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date())
        let body = try await collectJSON(from: response)
        let choice = try XCTUnwrap((body["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "Checking <|im_end|> done")
        XCTAssertEqual(choice["finish_reason"] as? String, "length")
        XCTAssertEqual((body["usage"] as? [String: Any])?["completion_tokens"] as? Int, 17)
    }

    func testNonStreamingRealStopAfterToolCallsStillTrims() async throws {
        let stream = makeStream([
            .chunk("first EN", tokenId: 0),
            .toolCall(weatherCall()),
            .chunk("D second ", tokenId: 1),
            .toolCall(weatherCall()),
            .chunk("last E", tokenId: 2),
            .chunk("ND ignored", tokenId: 3),
            .info(completionInfo(stopReason: .length)),
        ])
        let slot = await acquiredSlot()
        let response = try await handleChatNonStreaming(
            stream: stream, modelId: "test-model", stopSequences: ["END"],
            promptTokenCount: 4, tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date())
        let body = try await collectJSON(from: response)
        let choice = try XCTUnwrap((body["choices"] as? [[String: Any]])?.first)
        let message = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "first END second last ")
        XCTAssertEqual((message["tool_calls"] as? [[String: Any]])?.count, 2)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
    }

    func testRealStopSequenceAfterToolCallStillStopsAndTrimsRemainder() async throws {
        let stream = makeStream([
            .chunk("Checking <", tokenId: 0),
            .toolCall(weatherCall()),
            .chunk("after<|", tokenId: 0),
            .chunk("im_end|>ignored", tokenId: 0),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: ["<|im_end|>"], includeUsage: false, promptTokenCount: 4,
            tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)

        var timeline: [String] = []
        var finishReason: String?
        for event in events {
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            let delta = choice["delta"] as? [String: Any] ?? [:]
            if let content = delta["content"] as? String { timeline.append("content:\(content)") }
            if let calls = delta["tool_calls"] as? [[String: Any]], !calls.isEmpty {
                timeline.append("tool_call")
            }
            if let reason = choice["finish_reason"] as? String { finishReason = reason }
        }

        let toolIndex = try XCTUnwrap(timeline.firstIndex(of: "tool_call"), "expected tool_call in \(timeline)")
        let beforeTool = timeline[..<toolIndex]
            .compactMap { $0.hasPrefix("content:") ? String($0.dropFirst(8)) : nil }
            .joined()
        let afterTool = timeline[(toolIndex + 1)...]
            .compactMap { $0.hasPrefix("content:") ? String($0.dropFirst(8)) : nil }
            .joined()
        XCTAssertEqual(beforeTool, "Checking <")
        XCTAssertEqual(afterTool, "after")
        XCTAssertEqual(finishReason, "tool_calls")
    }

    func testStreamingFlushesPartialThinkingTagBeforeToolCall() async throws {
        let stream = makeStream([
            .chunk("Plan: check x <", tokenId: 0),
            .toolCall(weatherCall()),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: [], includeUsage: false, promptTokenCount: 4,
            enableThinking: true, thinkingPreOpened: true,
            tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)

        var timeline: [String] = []
        for event in events {
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            let delta = choice["delta"] as? [String: Any] ?? [:]
            if let reasoning = delta["reasoning_content"] as? String {
                timeline.append("reasoning:\(reasoning)")
            }
            if let calls = delta["tool_calls"] as? [[String: Any]], !calls.isEmpty {
                timeline.append("tool_call")
            }
        }

        let toolIndex = try XCTUnwrap(timeline.firstIndex(of: "tool_call"), "expected tool_call in \(timeline)")
        let reasoningBefore = timeline[..<toolIndex]
            .compactMap { $0.hasPrefix("reasoning:") ? String($0.dropFirst(10)) : nil }
            .joined()
        XCTAssertEqual(reasoningBefore, "Plan: check x <", "partial thinking text must flush before tool_call")
    }

    func testStreamingFlushesJSONBufferBeforeToolCall() async throws {
        let stream = makeStream([
            .chunk("checking", tokenId: 0),
            .toolCall(weatherCall()),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: [], includeUsage: false, promptTokenCount: 4,
            jsonMode: true, tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)

        var timeline: [String] = []
        for event in events {
            guard let choice = (event["choices"] as? [[String: Any]])?.first else { continue }
            let delta = choice["delta"] as? [String: Any] ?? [:]
            if let content = delta["content"] as? String { timeline.append("content:\(content)") }
            if let calls = delta["tool_calls"] as? [[String: Any]], !calls.isEmpty {
                timeline.append("tool_call")
            }
        }

        XCTAssertEqual(timeline, ["content:checking", "tool_call"])
    }

    // MARK: - finish_reason parity with tool calls

    func testStopSequenceAfterToolCallPreservesToolCallsFinishReason() async throws {
        let stream = makeStream([
            .toolCall(weatherCall()),
            .chunk("<|im_end|>", tokenId: 0),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: ["<|im_end|>"], includeUsage: false, promptTokenCount: 4,
            tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)
        let finishReason = events.compactMap {
            (($0["choices"] as? [[String: Any]])?.first)?["finish_reason"] as? String
        }.last
        XCTAssertEqual(finishReason, "tool_calls")
    }

    func testNonStreamingLengthTruncationAfterToolCallPreservesLengthFinishReason() async throws {
        let nonStreamSlot = await acquiredSlot()
        let nonStreamResp = try await handleChatNonStreaming(
            stream: makeStream([.toolCall(weatherCall()), .info(completionInfo(stopReason: .length))]),
            modelId: "test-model", stopSequences: [], promptTokenCount: 4,
            tokenEcho: false, slot: nonStreamSlot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date())
        let body = try await collectJSON(from: nonStreamResp)
        let nonStreamChoice = try XCTUnwrap((body["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(nonStreamChoice["finish_reason"] as? String, "length")

        let streamSlot = await acquiredSlot()
        let streamResp = handleChatStreaming(
            startGeneration: { (self.makeStream([.toolCall(self.weatherCall()), .info(self.completionInfo(stopReason: .length))]), nil) },
            modelId: "test-model", stopSequences: [], includeUsage: false, promptTokenCount: 4,
            tokenEcho: false, slot: streamSlot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: streamResp)
        let streamFinish = events.compactMap {
            (($0["choices"] as? [[String: Any]])?.first)?["finish_reason"] as? String
        }.last
        XCTAssertEqual(streamFinish, "length")
    }

    // MARK: - Consistent chunk ID and created timestamp across a stream

    func testChatStreamingChunksShareSingleIDAndCreatedTimestamp() async throws {
        let stream = makeStream([
            .chunk("<think>step</think>hello ", tokenId: 0),
            .chunk("world", tokenId: 0),
            .toolCall(weatherCall()),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model",
            stopSequences: [], includeUsage: true, promptTokenCount: 4,
            enableThinking: true, tokenEcho: false, slot: slot, stats: ServerStats(),
            genStart: Date(), prefillStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)
        XCTAssertGreaterThanOrEqual(events.count, 5)
        let ids = Set(events.compactMap { $0["id"] as? String })
        let createds = Set(events.compactMap { $0["created"] as? Int })
        XCTAssertEqual(ids.count, 1, "all chat SSE chunks in one stream must share one id, got: \(ids)")
        XCTAssertEqual(ids.first?.hasPrefix("chatcmpl-"), true)
        XCTAssertEqual(createds.count, 1, "all chat SSE chunks in one stream must share one created timestamp")
    }

    func testTextStreamingChunksShareSingleIDAndCreatedTimestamp() async throws {
        let stream = makeStream([
            .chunk("hello ", tokenId: 0),
            .chunk("world", tokenId: 0),
            .info(completionInfo()),
        ])
        let slot = await acquiredSlot()
        let response = handleTextStreaming(
            startGeneration: { stream }, modelId: "test-model",
            stopSequences: [], promptTokenCount: 4,
            slot: slot, stats: ServerStats(), genStart: Date(), emitPrefillProgress: false)
        let events = try await collectSSEJSON(from: response)
        XCTAssertGreaterThanOrEqual(events.count, 3)
        let ids = Set(events.compactMap { $0["id"] as? String })
        let createds = Set(events.compactMap { $0["created"] as? Int })
        XCTAssertEqual(ids.count, 1, "all text SSE chunks in one stream must share one id, got: \(ids)")
        XCTAssertEqual(ids.first?.hasPrefix("cmpl-"), true)
        XCTAssertEqual(createds.count, 1, "all text SSE chunks in one stream must share one created timestamp")
    }
}
