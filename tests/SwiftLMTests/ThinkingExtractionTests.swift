import Foundation
import HTTPTypes
import Hummingbird
import MLXLMCommon
import NIOCore
import XCTest
@testable import SwiftLM

// MARK: - Non-streaming thinking-block extraction bounds and tag-order tests
//
// `extractThinkingBlock` previously chained `text.range(of: ...)` with `??` in a
// fixed tag order and searched for the closing tag from `text.startIndex` rather than
// after the opening tag. That caused:
//   1. A fatal Swift range trap (`Range requires lowerBound <= upperBound`) whenever a
//      closing tag appeared before an opening tag (or when a higher-priority opening tag
//      like `<thinking>` appeared in the answer after an earlier `<think>…</think>`).
//   2. Mis-matched tag boundaries whenever a later tag had higher `??` precedence than
//      an earlier one (e.g., `</thinking>` in the answer beating the block's `</think>`).
//   3. Dropped leading content before a mid-response opening tag.
final class ThinkingExtractionTests: XCTestCase {

    // ═══════════════════════════════════════════════════════════════════
    // MARK: - 1. Out-of-order tags must never trap
    // ═══════════════════════════════════════════════════════════════════

    /// A closing tag appearing before an unclosed opening tag used to trap on
    /// `text[startRange.upperBound..<endRange.lowerBound]` because `endRange` was
    /// searched from `text.startIndex` instead of after `startRange.upperBound`.
    func testClosingTagBeforeUnclosedOpeningTagDoesNotCrash() {
        let text = "Close with </think> after <think>."
        let (thinking, remaining) = extractThinkingBlock(from: text)
        XCTAssertEqual(thinking, ".")
        XCTAssertEqual(remaining, "Close with </think> after")

        let atEnd = extractThinkingBlock(from: "Close with </think> after <think>")
        XCTAssertNil(atEnd.0)
        XCTAssertEqual(atEnd.1, "Close with </think> after")
    }

    /// A closing tag mentioned before a complete `<think>…</think>` block must be left
    /// in the response while the closing tag *after* `<think>` terminates the block.
    func testClosingTagBeforeCompleteBlockMatchesFollowingClosingTag() {
        let text = "Note: </think> closes a block.\n<think>real reasoning</think>\nFinal answer."
        let (thinking, remaining) = extractThinkingBlock(from: text)
        XCTAssertEqual(thinking, "real reasoning")
        XCTAssertEqual(remaining, "Note: </think> closes a block.\n\nFinal answer.")
    }

    // ═══════════════════════════════════════════════════════════════════
    // MARK: - 2. Earliest match wins (longest on tie)
    // ═══════════════════════════════════════════════════════════════════

    /// An earlier `<think>…</think>` block must win over a `<thinking>` mentioned later
    /// in the answer (previously `<thinking>` won via `??`, producing `start > end`).
    func testEarlierThinkBlockBeatsLaterThinkingMention() {
        let text = "<think>step 1</think>\nYou can also use <thinking> tags."
        let (thinking, remaining) = extractThinkingBlock(from: text)
        XCTAssertEqual(thinking, "step 1")
        XCTAssertEqual(remaining, "You can also use <thinking> tags.")
    }

    /// The earliest closing tag after the opening tag must close the block even when a
    /// `</thinking>` tag appears later in the answer.
    func testEarlierCloseTagBeatsLaterThinkingCloseMention() {
        let text = "<think>step 1</think>\nMentioning </thinking> in the answer."
        let (thinking, remaining) = extractThinkingBlock(from: text)
        XCTAssertEqual(thinking, "step 1")
        XCTAssertEqual(remaining, "Mentioning </thinking> in the answer.")
    }

    /// Pre-opened path (`alreadyOpen: true`): the earliest closing tag must close the
    /// block rather than a later `</thinking>` mention.
    func testPreOpenedEarlierCloseTagBeatsLaterThinkingCloseMention() {
        let text = "step 1</think>\nMentioning </thinking> in the answer."
        let (thinking, remaining) = extractThinkingBlock(from: text, alreadyOpen: true)
        XCTAssertEqual(thinking, "step 1")
        XCTAssertEqual(remaining, "Mentioning </thinking> in the answer.")
    }

    /// Pre-opened path where the model re-emitted `<think>` at `startIndex`, followed by
    /// a `<thinking>` mention in the answer: the leading `<think>` must still be stripped
    /// rather than leaking into `reasoning_content`.
    func testPreOpenedLeadingOpenTagBeatsLaterThinkingMention() {
        let text = "<think>step 1</think>\nAlso see <thinking>."
        let (thinking, remaining) = extractThinkingBlock(from: text, alreadyOpen: true)
        XCTAssertEqual(thinking, "step 1")
        XCTAssertEqual(remaining, "Also see <thinking>.")
    }

    /// Gemma channel markers: at the same offset `<|channel>thought\n` wins over its
    /// shorter prefix, while an earlier `<|channel>thought` wins over a later `\n` form.
    func testGemmaChannelMarkersPreferLongestAtTieAndEarliestAcrossOffsets() {
        let sameOffset = extractThinkingBlock(from: "<|channel>thought\nplan<channel|>\nAnswer")
        XCTAssertEqual(sameOffset.0, "plan")
        XCTAssertEqual(sameOffset.1, "Answer")

        let earlierShort = extractThinkingBlock(
            from: "<|channel>thought plan<channel|>\nExample: <|channel>thought\n")
        XCTAssertEqual(earlierShort.0, " plan")
        XCTAssertEqual(earlierShort.1, "Example: <|channel>thought")
    }

    /// A prefix-only `thought\n` marker starts at `startIndex`, so it must beat a `<think>`
    /// tag mentioned later in the reply instead of trapping against `<channel|>`.
    func testPrefixThoughtMarkerBeatsLaterThinkTag() {
        let text = "thought\nplan<channel|>\nMentioning <think> tags."
        let (thinking, remaining) = extractThinkingBlock(from: text)
        XCTAssertEqual(thinking, "plan")
        XCTAssertEqual(remaining, "Mentioning <think> tags.")
    }

    // ═══════════════════════════════════════════════════════════════════
    // MARK: - 3. Leading response content preservation
    // ═══════════════════════════════════════════════════════════════════

    func testLeadingContentBeforeMidResponseBlockIsPreserved() {
        let closed = extractThinkingBlock(from: "Sure!\n<think>check</think>\n42")
        XCTAssertEqual(closed.0, "check")
        XCTAssertEqual(closed.1, "Sure!\n\n42")

        let unclosed = extractThinkingBlock(from: "Sure!\n<think>still checking")
        XCTAssertEqual(unclosed.0, "still checking")
        XCTAssertEqual(unclosed.1, "Sure!")

        let leadingWhitespace = extractThinkingBlock(from: "  \n<think>check</think>\n42")
        XCTAssertEqual(leadingWhitespace.0, "check")
        XCTAssertEqual(leadingWhitespace.1, "42")
    }

    // ═══════════════════════════════════════════════════════════════════
    // MARK: - 4. Handler-level non-streaming integration
    // ═══════════════════════════════════════════════════════════════════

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

    private func nonStreamingMessage(
        for text: String,
        thinkingPreOpened: Bool
    ) async throws -> (reasoning: String?, content: String?) {
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        continuation.yield(.chunk(text, tokenId: 1))
        continuation.yield(.info(GenerateCompletionInfo(
            promptTokenCount: 3, generationTokenCount: 1,
            promptTime: 0, generationTime: 0, stopReason: .stop)))
        continuation.finish()

        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let slot = GenerationSlot(semaphore: semaphore)
        let response = try await handleChatNonStreaming(
            stream: stream,
            modelId: "test-model",
            stopSequences: [],
            promptTokenCount: 3,
            enableThinking: true,
            thinkingPreOpened: thinkingPreOpened,
            jsonMode: false,
            tokenEcho: false,
            slot: slot,
            stats: ServerStats(),
            genStart: Date(),
            prefillStart: Date()
        )

        XCTAssertEqual(response.status, .ok)
        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        let payload = try XCTUnwrap(
            JSONSerialization.jsonObject(with: sink.data) as? [String: Any])
        let choices = try XCTUnwrap(payload["choices"] as? [[String: Any]])
        let message = try XCTUnwrap(choices.first?["message"] as? [String: Any])
        return (message["reasoning_content"] as? String, message["content"] as? String)
    }

    func testLiteralXMLExampleDoesNotHideLaterChannelBlock() {
        let result = extractThinkingBlock(
            from: "<think>first</think>See <thinking> and </thinking>.<|channel>thought\nsecond<channel|>Answer")
        XCTAssertEqual(result.0, "firstsecond")
        XCTAssertEqual(result.1, "See <thinking> and </thinking>.Answer")
    }

    func testManyConsecutiveThinkingBlocks() {
        let text = String(repeating: "<think>x</think>", count: 128) + "answer"
        let result = extractThinkingBlock(from: text)
        XCTAssertEqual(result.0, String(repeating: "x", count: 128))
        XCTAssertEqual(result.1, "answer")
    }

    func testLaterChannelUsesItsOwnClosingDelimiter() {
        let result = extractThinkingBlock(
            from: "<think>first</think>Visible<|channel>thought\nsecond </think> still private<channel|>Answer")
        XCTAssertEqual(result.0, "firstsecond </think> still private")
        XCTAssertEqual(result.1, "VisibleAnswer")
    }

    func testIncompleteChannelExampleAfterLiteralXMLStaysVisible() {
        let result = extractThinkingBlock(
            from: "<think>first</think>See <thinking> and </thinking>.<|channel>thought\nunfinished")
        XCTAssertEqual(result.0, "first")
        XCTAssertEqual(result.1, "See <thinking> and </thinking>.<|channel>thought\nunfinished")
    }

    func testHandleChatNonStreamingCollectsMultipleThinkingBlocks() async throws {
        let result = try await nonStreamingMessage(
            for: "<think>first</think><thinking>second</thinking>AB",
            thinkingPreOpened: true)
        XCTAssertEqual(result.reasoning, "firstsecond")
        XCTAssertEqual(result.content, "AB")
    }

    func testHandleChatNonStreamingReturnsExpectedReasoningAndContent() async throws {
        let selfOpened = try await nonStreamingMessage(
            for: "<think>step 1</think>\nSee <thinking> and </thinking>.",
            thinkingPreOpened: false)
        XCTAssertEqual(selfOpened.reasoning, "step 1")
        XCTAssertEqual(selfOpened.content, "See <thinking> and </thinking>.")

        let preOpened = try await nonStreamingMessage(
            for: "step 1</think>\nSee </thinking>.",
            thinkingPreOpened: true)
        XCTAssertEqual(preOpened.reasoning, "step 1")
        XCTAssertEqual(preOpened.content, "See </thinking>.")
    }
}
