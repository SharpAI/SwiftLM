import MLXInferenceCore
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

    // A bare Gemma marker, unlike the full channel tag, is only special at offset zero.
    func testLeadingThoughtMarkerAcrossChunks() async throws {
        let result = try await streamDeltas(
            for: [
                .chunk("thou", tokenId: 1),
                .chunk("ght", tokenId: 2),
                .chunk("\n", tokenId: 3),
                .chunk("plan<channel|>answer", tokenId: 4),
            ],
            stopSequences: ["\nEND"]
        )
        XCTAssertEqual(result.reasoning, "plan")
        XCTAssertEqual(result.content, "answer")
    }

    func testLeadingThoughtMarkerWithPreOpenedPrompt() async throws {
        let result = try await streamDeltas(
            for: [.chunk("thought\nplan<channel|>answer", tokenId: 1)],
            thinkingPreOpened: true
        )
        XCTAssertEqual(result.reasoning, "plan")
        XCTAssertEqual(result.content, "answer")
    }

    func testJSONWhitespaceDoesNotTurnLiteralThoughtIntoAMarker() async throws {
        let result = try await streamDeltas(
            for: [.chunk(" thought\nliteral</think>{\"ok\":true}", tokenId: 1)],
            thinkingPreOpened: true,
            jsonMode: true
        )
        XCTAssertEqual(result.reasoning, "thought\nliteral")
        XCTAssertEqual(result.content, "{\"ok\":true}")
    }

    func testJSONWhitespaceOnlyFlushDoesNotResetThoughtAnchor() async throws {
        let spaces = (1...32).map { Generation.chunk(" ", tokenId: $0) }
        let result = try await streamDeltas(
            for: spaces + [.chunk("th", tokenId: 33), .chunk("ought\nliteral", tokenId: 34)],
            jsonMode: true
        )
        XCTAssertEqual(result.reasoning, "")
        XCTAssertEqual(result.content, "thought\nliteral")
    }

    func testJSONStopHoldKeepsBareMarkerAtOffsetZero() async throws {
        let empty = (1...31).map { Generation.chunk("", tokenId: $0) }
        let result = try await streamDeltas(
            for: empty + [.chunk("thought\n", tokenId: 32), .chunk("plan</think>ok", tokenId: 33)],
            stopSequences: ["thought\nEND"],
            jsonMode: true
        )
        XCTAssertEqual(result.reasoning, "plan")
        XCTAssertEqual(result.content, "ok")
    }

    func testBareMarkerBeforeToolCallInJSONMode() async throws {
        let result = try await streamDeltas(
            for: [
                .chunk("thought\n", tokenId: 1),
                .toolCall(.init(function: .init(name: "echo", arguments: [:]))),
                .chunk("plan<channel|>{\"ok\":true}", tokenId: 2),
            ],
            jsonMode: true
        )
        XCTAssertEqual(result.reasoning, "plan")
        XCTAssertEqual(result.content, "{\"ok\":true}")
    }

    func testLeadingThoughtMarkerAfterInitialToolCall() async throws {
        let result = try await streamDeltas(for: [
            .toolCall(.init(function: .init(name: "echo", arguments: [:]))),
            .chunk("th", tokenId: 1),
            .chunk("ought\nplan<channel|>answer", tokenId: 2),
        ])
        XCTAssertEqual(result.reasoning, "plan")
        XCTAssertEqual(result.content, "answer")
    }

    func testFlushedPartialMarkerConsumesStartBeforeToolCall() async throws {
        let result = try await streamDeltas(for: [
            .chunk("th", tokenId: 1),
            .toolCall(.init(function: .init(name: "echo", arguments: [:]))),
            .chunk("thought\nliteral", tokenId: 2),
        ])
        XCTAssertEqual(result.reasoning, "")
        XCTAssertEqual(result.content, "ththought\nliteral")
    }

    func testIncompleteAndMidReplyThoughtMarkersStayLiteral() async throws {
        let partial = try await streamDeltas(for: [.chunk("thought", tokenId: 1)])
        XCTAssertEqual(partial.content, "thought")

        let prose = try await streamDeltas(for: [
            .chunk("th", tokenId: 1),
            .chunk("e next ", tokenId: 2),
            .chunk("thought\ncontinues", tokenId: 3),
        ])
        XCTAssertEqual(prose.reasoning, "")
        XCTAssertEqual(prose.content, "the next thought\ncontinues")
    }

    func testExplicitChannelBlocksAfterVisibleProse() async throws {
        let text = "<|channel>thought\nfirst<channel|>Visible<|channel>thought\nsecond<channel|>Answer"
        let extracted = extractThinkingBlock(from: text)
        XCTAssertEqual(extracted.0, "firstsecond")
        XCTAssertEqual(extracted.1, "VisibleAnswer")
        let result = try await streamDeltas(for: [
            .chunk("<|channel>thought\nfirst<channel|>Visible<|chan", tokenId: 1),
            .chunk("nel>thought\nsecond<channel|>Answer", tokenId: 2),
        ])
        XCTAssertEqual(result.reasoning, "firstsecond")
        XCTAssertEqual(result.content, "VisibleAnswer")
    }

    func testWhitespaceBetweenThinkingBlocksPreservesStreamWhitespace() async throws {
        let text = "<think>a</think>\n<think>b</think>answer"
        let extracted = extractThinkingBlock(from: text)
        XCTAssertEqual(extracted.0, "ab")
        XCTAssertEqual(extracted.1, "answer")
        let result = try await streamDeltas(for: [.chunk(text, tokenId: 1)])
        XCTAssertEqual(result.reasoning, "ab")
        XCTAssertEqual(result.content, "\nanswer")
    }

    func testStreamingContinuesToRouteInterleavedThinking() async throws {
        let result = try await streamDeltas(for: [
            .chunk("<think>draft</think>Checking…", tokenId: 1),
            .chunk("<think>private second pass</think>Answer", tokenId: 2),
        ])
        XCTAssertEqual(result.reasoning, "draftprivate second pass")
        XCTAssertEqual(result.content, "Checking…Answer")
    }

    /// Exercise the real SSE handler at every split, including a natural EOF
    /// without an info event, against the non-streaming extraction contract.
    func testThinkingParityForRepeatedOpenersAndMultipleBlocks() async throws {
        let cases: [(String, Bool, String, String)] = [
            ("<think>first</think><thinking>second</thinking>AB", true, "firstsecond", "AB"),
            ("<|channel>thought\nplan<channel|>answer", true, "plan", "answer"),
            ("thought\nplan<channel|>answer", false, "plan", "answer"),
            ("<think>unfinished </", true, "unfinished </", ""),
        ]
        for (text, preOpened, expectedReasoning, expectedContent) in cases {
            let extracted = extractThinkingBlock(from: text, alreadyOpen: preOpened)
            XCTAssertEqual(extracted.0 ?? "", expectedReasoning, text)
            XCTAssertEqual(extracted.1, expectedContent, text)
            for split in text.indices {
                let chunks = [String(text[..<split]), String(text[split...])]
                let events = chunks.enumerated().map { Generation.chunk($0.element, tokenId: $0.offset + 1) }
                let result = try await streamDeltas(for: events, thinkingPreOpened: preOpened)
                XCTAssertEqual(result.reasoning, expectedReasoning, "\(text) at \(split)")
                XCTAssertEqual(result.content, expectedContent, "\(text) at \(split)")
            }
        }
    }

    // MARK: - Split prefix-of-longer-tag handling (Gemma 4 `<|channel>thought` + `\n`)

    /// Gemma 4 tokenizes `<|channel>thought\n` across chunk boundaries (`<|channel>`,
    /// `thought`, `\n`). Matching `<|channel>thought` eagerly at the buffer end must not
    /// leak the following `\n` into `reasoning_content`.
    func testGemmaChannelThoughtSplitBeforeNewlineConsumesNewline() {
        var tracker = ThinkingStateTracker(startInThinking: false)
        var reasoning = ""
        var content = ""
        for chunk in ["<|channel>", "thought", "\n", "step 1", "<channel|>", "answer"] {
            let (r, c) = tracker.process(chunk)
            reasoning += r
            content += c
        }
        let (fr, fc) = tracker.flush()
        reasoning += fr
        content += fc

        XCTAssertEqual(reasoning, "step 1")
        XCTAssertEqual(content, "answer")
    }

    /// Text preceding a held prefix-tag at the buffer end is emitted immediately while
    /// the tag waits for the next chunk to disambiguate `<|channel>thought\n`.
    func testGemmaChannelThoughtSplitWithLeadingContentPreservesContentAndConsumesNewline() {
        var tracker = ThinkingStateTracker(startInThinking: false)
        let first = tracker.process("Hello <|channel>thought")
        XCTAssertEqual(first.reasoning, "")
        XCTAssertEqual(first.content, "Hello ")

        let second = tracker.process("\nstep 1<channel|> world")
        let flushed = tracker.flush()
        XCTAssertEqual(second.reasoning + flushed.reasoning, "step 1")
        XCTAssertEqual(first.content + second.content + flushed.content, "Hello  world")
    }

    /// When `<|channel>thought` is followed by non-newline text or an immediate closer,
    /// the shorter opener still takes effect cleanly.
    func testGemmaChannelThoughtWithoutFollowingNewlineStillOpensThinking() {
        var tracker = ThinkingStateTracker(startInThinking: false)
        var reasoning = ""
        var content = ""
        for chunk in ["<|channel>", "thought", " step 1", "<channel|>", "answer"] {
            let (r, c) = tracker.process(chunk)
            reasoning += r
            content += c
        }
        let (fr, fc) = tracker.flush()
        XCTAssertEqual(reasoning + fr, " step 1")
        XCTAssertEqual(content + fc, "answer")

        var emptyTracker = ThinkingStateTracker(startInThinking: false)
        let a = emptyTracker.process("<|channel>thought")
        let b = emptyTracker.process("<channel|>answer")
        let c = emptyTracker.flush()
        XCTAssertEqual(a.reasoning + b.reasoning + c.reasoning, "")
        XCTAssertEqual(a.content + b.content + c.content, "answer")
    }

    /// If the stream ends immediately after a held `<|channel>thought` opener, `flush()`
    /// must consume the opener instead of leaking the raw control marker into `content`.
    func testGemmaChannelThoughtAtEndOfStreamDoesNotLeakControlTag() {
        var tracker = ThinkingStateTracker(startInThinking: false)
        let first = tracker.process("prefix ")
        let second = tracker.process("<|channel>thought")
        let flushed = tracker.flush()

        XCTAssertEqual(first.content + second.content + flushed.content, "prefix ")
        XCTAssertEqual(first.reasoning + second.reasoning + flushed.reasoning, "")
        XCTAssertEqual(tracker.phase, .thinking)
    }

    /// End-to-end streaming chat test for split Gemma 4 `<|channel>thought` + `\n`,
    /// including when stop-sequence holdback delays the `\n` chunk.
    func testHandleChatStreamingGemmaChannelThoughtSplitAcrossChunks() async throws {
        let info = GenerateCompletionInfo(
            promptTokenCount: 3,
            generationTokenCount: 6,
            promptTime: 0.01,
            generationTime: 0.02,
            stopReason: .stop
        )
        let events: [Generation] = [
            .chunk("<|channel>", tokenId: 1),
            .chunk("thought", tokenId: 2),
            .chunk("\n", tokenId: 3),
            .chunk("step 1", tokenId: 4),
            .chunk("<channel|>", tokenId: 5),
            .chunk("answer", tokenId: 6),
            .info(info),
        ]

        let plain = try await streamDeltas(for: events)
        XCTAssertEqual(plain.reasoning, "step 1")
        XCTAssertEqual(plain.content, "answer")

        let withStop = try await streamDeltas(for: events, stopSequences: ["\nEND"])
        XCTAssertEqual(withStop.reasoning, "step 1")
        XCTAssertEqual(withStop.content, "answer")
    }
}
