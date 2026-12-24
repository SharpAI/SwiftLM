import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLXLMCommon
import NIOCore
@testable import SwiftLM

// MARK: - Streaming /v1/completions SSE framing, post-.info guard, and stream_options.include_usage
//
// Drives `handleTextStreaming` directly with synthetic `Generation` streams (no model needed),
// matching `StreamingToolCallOrderingTests` and `TextCompletionFinishReasonTests`.
final class TextCompletionStreamingTests: XCTestCase {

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

    private struct SyntheticError: Error, CustomStringConvertible {
        let description = "synthetic start failure"
    }

    private func collectSSE(from response: Response) async throws -> String {
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        return String(decoding: sink.data, as: UTF8.self)
    }

    private func parseDataFrames(_ raw: String) throws -> [[String: Any]] {
        var frames: [[String: Any]] = []
        for frame in raw.components(separatedBy: "\r\n\r\n") {
            guard frame.hasPrefix("data: ") else { continue }
            let payload = String(frame.dropFirst(6))
            if payload == "[DONE]" { continue }
            let obj = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any],
                "failed to parse SSE frame: \(payload)")
            frames.append(obj)
        }
        return frames
    }

    private func info(stopReason: GenerateStopReason, tokens: Int, promptTokens: Int = 5) -> Generation {
        .info(GenerateCompletionInfo(
            promptTokenCount: promptTokens, generationTokenCount: tokens,
            promptTime: 0, generationTime: 0, stopReason: stopReason))
    }

    private func runTextStream(
        events: [Generation],
        stop: [String] = [],
        promptTokens: Int = 5,
        includeUsage: Bool = false
    ) async throws -> (raw: String, stats: ServerStats) {
        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let stats = ServerStats()
        await stats.requestStarted()
        let slot = GenerationSlot(semaphore: semaphore, stats: stats)

        let response = handleTextStreaming(
            startGeneration: {
                let (stream, cont) = AsyncStream<Generation>.makeStream()
                for event in events { cont.yield(event) }
                cont.finish()
                return stream
            },
            modelId: "test-model",
            stopSequences: stop,
            promptTokenCount: promptTokens,
            includeUsage: includeUsage,
            slot: slot,
            stats: stats,
            genStart: Date(),
            emitPrefillProgress: false
        )
        let raw = try await collectSSE(from: response)
        return (raw, stats)
    }

    func testTextCompletionRequestDecodesStreamOptions() throws {
        let withTrue = try JSONDecoder().decode(
            TextCompletionRequest.self,
            from: Data(#"{"prompt":"hi","stream":true,"stream_options":{"include_usage":true}}"#.utf8))
        XCTAssertEqual(withTrue.streamOptions?.includeUsage, true)

        let withFalse = try JSONDecoder().decode(
            TextCompletionRequest.self,
            from: Data(#"{"prompt":"hi","stream":true,"stream_options":{"include_usage":false}}"#.utf8))
        XCTAssertEqual(withFalse.streamOptions?.includeUsage, false)

        let absent = try JSONDecoder().decode(
            TextCompletionRequest.self,
            from: Data(#"{"prompt":"hi"}"#.utf8))
        XCTAssertNil(absent.streamOptions)
    }

    func testTextStreamingDoneTerminatorUsesCRLF() async throws {
        // Normal .info path
        let (normal, _) = try await runTextStream(events: [
            .chunk("hello", tokenId: 1),
            info(stopReason: .stop, tokens: 1),
        ])
        XCTAssertTrue(normal.hasSuffix("data: [DONE]\r\n\r\n"),
                      "normal stream must end with CRLF [DONE], got: \(normal.debugDescription)")
        XCTAssertFalse(normal.contains("data: [DONE]\n\n"))

        // Early stop-sequence path
        let (stopped, _) = try await runTextStream(
            events: [
                .chunk("hello<|end|>extra", tokenId: 1),
                info(stopReason: .stop, tokens: 1),
            ],
            stop: ["<|end|>"]
        )
        XCTAssertTrue(stopped.hasSuffix("data: [DONE]\r\n\r\n"),
                      "stop-sequence stream must end with CRLF [DONE], got: \(stopped.debugDescription)")
        XCTAssertFalse(stopped.contains("data: [DONE]\n\n"))

        // startGeneration error path
        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let stats = ServerStats()
        await stats.requestStarted()
        let slot = GenerationSlot(semaphore: semaphore, stats: stats)
        let errResp = handleTextStreaming(
            startGeneration: { throw SyntheticError() },
            modelId: "test-model",
            stopSequences: [],
            promptTokenCount: 5,
            includeUsage: true,
            slot: slot,
            stats: stats,
            genStart: Date(),
            emitPrefillProgress: false
        )
        let errSSE = try await collectSSE(from: errResp)
        XCTAssertTrue(errSSE.hasSuffix("data: [DONE]\r\n\r\n"),
                      "error stream must end with CRLF [DONE], got: \(errSSE.debugDescription)")
        XCTAssertFalse(errSSE.contains("data: [DONE]\n\n"))
    }

    func testTextStreamingIncludeUsageOnNormalCompletion() async throws {
        let (raw, _) = try await runTextStream(
            events: [
                .chunk("Hello", tokenId: 1),
                .chunk(" world", tokenId: 2),
                info(stopReason: .stop, tokens: 7, promptTokens: 11),
            ],
            promptTokens: 11,
            includeUsage: true
        )
        XCTAssertTrue(raw.hasSuffix("data: [DONE]\r\n\r\n"))
        let frames = try parseDataFrames(raw)
        XCTAssertEqual(frames.count, 4, "expected 2 text chunks + finish chunk + usage chunk")

        // Every chunk including the usage chunk shares one cmpl-... id, created, and text_completion object.
        let ids = Set(frames.compactMap { $0["id"] as? String })
        let createds = Set(frames.compactMap { $0["created"] as? Int })
        let objects = Set(frames.compactMap { $0["object"] as? String })
        XCTAssertEqual(ids.count, 1)
        XCTAssertTrue(ids.first?.hasPrefix("cmpl-") == true)
        XCTAssertEqual(createds.count, 1)
        XCTAssertEqual(objects, ["text_completion"])

        let finishChoices = try XCTUnwrap(frames[2]["choices"] as? [[String: Any]])
        XCTAssertEqual(finishChoices.first?["finish_reason"] as? String, "stop")

        let usageFrame = frames[3]
        XCTAssertEqual((usageFrame["choices"] as? [Any])?.count, 0)
        let usage = try XCTUnwrap(usageFrame["usage"] as? [String: Any])
        XCTAssertEqual(usage["prompt_tokens"] as? Int, 11)
        XCTAssertEqual(usage["completion_tokens"] as? Int, 7, "must use info.generationTokenCount")
        XCTAssertEqual(usage["total_tokens"] as? Int, 18)
        XCTAssertNotNil(usage["timings"] as? [String: Any])
    }

    func testTextStreamingIncludeUsageOnLengthTruncation() async throws {
        let (raw, _) = try await runTextStream(
            events: [
                .chunk("cut", tokenId: 1),
                info(stopReason: .length, tokens: 4, promptTokens: 6),
            ],
            promptTokens: 6,
            includeUsage: true
        )
        let frames = try parseDataFrames(raw)
        let finishChoices = try XCTUnwrap(frames[frames.count - 2]["choices"] as? [[String: Any]])
        XCTAssertEqual(finishChoices.first?["finish_reason"] as? String, "length")
        let usage = try XCTUnwrap(frames.last?["usage"] as? [String: Any])
        XCTAssertEqual(usage["prompt_tokens"] as? Int, 6)
        XCTAssertEqual(usage["completion_tokens"] as? Int, 4)
        XCTAssertEqual(usage["total_tokens"] as? Int, 10)
    }

    func testSplitCRLFStopDoesNotSendTheCarriageReturn() async throws {
        let (raw, _) = try await runTextStream(
            events: [
                .chunk("one\r", tokenId: 1),
                .chunk("two\r", tokenId: 2),
                .chunk("\nignored", tokenId: 3),
            ],
            stop: ["\r\n"]
        )
        let choices = try parseDataFrames(raw).compactMap { ($0["choices"] as? [[String: Any]])?.first }
        XCTAssertEqual(choices.compactMap { $0["text"] as? String }.joined(), "one\rtwo")
        XCTAssertEqual(choices.compactMap { $0["finish_reason"] as? String }, ["stop"])
    }

    func testStopAfterSplitCRLFPreservesTextBeforeStop() async throws {
        let (raw, _) = try await runTextStream(
            events: [
                .chunk("line\r", tokenId: 1),
                .chunk("\n", tokenId: 2),
                .chunk("X<END>ignored", tokenId: 3),
            ],
            stop: ["<END>"]
        )
        let choices = try parseDataFrames(raw).compactMap { ($0["choices"] as? [[String: Any]])?.first }
        XCTAssertEqual(choices.compactMap { $0["text"] as? String }.joined(), "line\r\nX")
        XCTAssertEqual(choices.compactMap { $0["finish_reason"] as? String }, ["stop"])
    }

    func testTextStreamingIncludeUsageOnStopSequence() async throws {
        let (raw, _) = try await runTextStream(
            events: [
                .chunk("alpha", tokenId: 1),
                .chunk("<|en", tokenId: 2),
                .chunk("d|>tail", tokenId: 3),
                // Distinct info token count so the test proves the stop-sequence path uses
                // completionTokenCount (3 chunks) rather than info.generationTokenCount (9).
                info(stopReason: .stop, tokens: 9, promptTokens: 8),
            ],
            stop: ["<|end|>"],
            promptTokens: 8,
            includeUsage: true
        )
        XCTAssertTrue(raw.hasSuffix("data: [DONE]\r\n\r\n"))
        let frames = try parseDataFrames(raw)
        XCTAssertEqual(frames.count, 3, "expected text chunk 'alpha' + finish chunk + usage chunk")
        let textChoices = try XCTUnwrap(frames[0]["choices"] as? [[String: Any]])
        XCTAssertEqual(textChoices.first?["text"] as? String, "alpha")
        let finishChoices = try XCTUnwrap(frames[1]["choices"] as? [[String: Any]])
        XCTAssertEqual(finishChoices.first?["finish_reason"] as? String, "stop")

        let usageFrame = frames[2]
        XCTAssertEqual(usageFrame["object"] as? String, "text_completion")
        XCTAssertEqual(usageFrame["id"] as? String, frames[0]["id"] as? String)
        XCTAssertEqual(usageFrame["created"] as? Int, frames[0]["created"] as? Int)
        XCTAssertEqual((usageFrame["choices"] as? [Any])?.count, 0)
        let usage = try XCTUnwrap(usageFrame["usage"] as? [String: Any])
        XCTAssertEqual(usage["prompt_tokens"] as? Int, 8)
        XCTAssertEqual(usage["completion_tokens"] as? Int, 3,
                       "stop-sequence usage must report chunk count (3), not info.generationTokenCount (9)")
        XCTAssertEqual(usage["total_tokens"] as? Int, 11)
    }

    func testTextStreamingOmitsUsageWhenDisabled() async throws {
        let (raw, _) = try await runTextStream(
            events: [
                .chunk("ok", tokenId: 1),
                info(stopReason: .stop, tokens: 1),
            ],
            includeUsage: false
        )
        let frames = try parseDataFrames(raw)
        XCTAssertEqual(frames.count, 2)
        XCTAssertTrue(frames.allSatisfy { $0["usage"] == nil })
    }

    func testTextStreamingStopsProcessingAfterInfo() async throws {
        // A trailing chunk arriving after `.info` must neither leak onto the wire nor
        // inflate completionTokenCount recorded into ServerStats.
        let (raw, stats) = try await runTextStream(
            events: [
                .chunk("ok", tokenId: 1),
                info(stopReason: .stop, tokens: 1),
                .chunk("leaked", tokenId: 2),
            ],
            stop: ["<|end|>"]
        )
        XCTAssertFalse(raw.contains("leaked"), "trailing chunk after .info must not be emitted")
        let snap = await stats.snapshot()
        XCTAssertEqual(snap.tokensGenerated, 1, "trailing chunk after .info must not inflate token stats")
    }

    func testTextStreamingErrorPathOmitsUsageChunk() async throws {
        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let stats = ServerStats()
        await stats.requestStarted()
        let slot = GenerationSlot(semaphore: semaphore, stats: stats)

        let response = handleTextStreaming(
            startGeneration: { throw SyntheticError() },
            modelId: "test-model",
            stopSequences: [],
            promptTokenCount: 5,
            includeUsage: true,
            slot: slot,
            stats: stats,
            genStart: Date(),
            emitPrefillProgress: false
        )
        let raw = try await collectSSE(from: response)
        XCTAssertTrue(raw.hasSuffix("data: [DONE]\r\n\r\n"))
        let frames = try parseDataFrames(raw)
        XCTAssertEqual(frames.count, 1, "error path must emit only the error frame and no usage chunk")
        XCTAssertNotNil(frames[0]["error"])
        XCTAssertTrue(frames.allSatisfy { $0["usage"] == nil },
                      "error path must not emit a usage chunk even when includeUsage is true")
    }
}
