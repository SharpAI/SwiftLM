import Foundation
import HTTPTypes
import Hummingbird
import MLXLMCommon
import NIOCore
import XCTest
@testable import SwiftLM

// MARK: - Post-loop safety net for ThinkingStateTracker on streaming chat paths
//
// When a generation stream ends without emitting `.info` (for example after an error
// or mid-decode cancellation), `handleChatStreaming` flushes `jsonBuffer` and
// `heldStopTail` after the `for await` loop. Because both paths feed `tracker.process`,
// and `tracker` may also already be holding a partial-tag suffix (such as a trailing
// "<" or "</"), `tracker.flush()` must also run in the post-loop safety net so held
// content or reasoning is not silently dropped.
final class ThinkingStreamSafetyNetTests: XCTestCase {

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

    private func streamDeltas(
        for events: [Generation],
        stopSequences: [String] = [],
        enableThinking: Bool = true,
        thinkingPreOpened: Bool = false,
        jsonMode: Bool = false
    ) async throws -> (reasoning: String, content: String) {
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        for event in events { continuation.yield(event) }
        continuation.finish()

        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let slot = GenerationSlot(semaphore: semaphore)
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) },
            modelId: "test-model",
            stopSequences: stopSequences,
            includeUsage: false,
            promptTokenCount: 3,
            enableThinking: enableThinking,
            thinkingPreOpened: thinkingPreOpened,
            jsonMode: jsonMode,
            tokenEcho: false,
            slot: slot,
            stats: ServerStats(),
            genStart: Date(),
            prefillStart: Date(),
            emitPrefillProgress: false
        )

        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        let body = String(decoding: sink.data, as: UTF8.self)

        var reasoning = ""
        var content = ""
        for raw in body.components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data: {") else { continue }
            let event = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            let choices = try XCTUnwrap(event["choices"] as? [[String: Any]])
            guard let delta = choices.first?["delta"] as? [String: Any] else { continue }
            if let r = delta["reasoning_content"] as? String { reasoning += r }
            if let c = delta["content"] as? String { content += c }
        }
        return (reasoning, content)
    }

    /// Response text held on a trailing partial-tag suffix (`<`) must be flushed even
    /// when the generation stream ends without `.info`.
    func testHeldContentPartialTagIsFlushedWithoutInfo() async throws {
        let result = try await streamDeltas(for: [
            .chunk("the value of x <", tokenId: 1),
        ])
        XCTAssertEqual(result.reasoning, "")
        XCTAssertEqual(result.content, "the value of x <")
    }

    /// Reasoning held on a trailing partial closing-tag suffix (`</`) must be flushed
    /// to `reasoning_content` when a pre-opened stream ends without `.info`.
    func testHeldReasoningPartialTagIsFlushedWithoutInfo() async throws {
        let result = try await streamDeltas(
            for: [.chunk("still thinking </", tokenId: 1)],
            thinkingPreOpened: true
        )
        XCTAssertEqual(result.reasoning, "still thinking </")
        XCTAssertEqual(result.content, "")
    }

    /// A stop holdback tail that starts with `<` (e.g. matching stop `"<END>"`) is fed
    /// into `tracker.process` in the post-loop safety net; `tracker.flush()` must release it.
    func testHeldStopTailMatchingTagPrefixIsFlushedWithoutInfo() async throws {
        let result = try await streamDeltas(
            for: [.chunk("score <", tokenId: 1)],
            stopSequences: ["<END>"]
        )
        XCTAssertEqual(result.reasoning, "")
        XCTAssertEqual(result.content, "score <")
    }

    /// JSON-mode buffering combined with thinking mode feeds `tracker.process` in the
    /// safety net; text ending in `<` must still be drained when `.info` never arrives.
    func testJSONModeBufferEndingInTagPrefixIsFlushedWithoutInfo() async throws {
        let result = try await streamDeltas(
            for: [.chunk("{\"expr\": \"a <", tokenId: 1)],
            jsonMode: true
        )
        XCTAssertEqual(result.reasoning, "")
        XCTAssertEqual(result.content, "{\"expr\": \"a <")
    }
}
