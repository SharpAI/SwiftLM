import MLXInferenceCore
import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLXLMCommon
import NIOCore
@testable import SwiftLM

// MARK: - JSON mode on the streaming chat path (#233)
//
// JSON-mode output is buffered so a hallucinated prefix object can be dropped before
// anything reaches the client. The buffer used to be flushed only from inside a chunk,
// once 32 chunks had arrived or a second `{` showed up, and never when the stream ended.
// A reply that starts with `{` is held by the generator as a possible bare tool call and
// arrives as one chunk, so in practice a JSON-mode stream sent nothing. These drive the
// handler with a synthetic generation stream, no model needed.
final class JSONModeStreamTests: XCTestCase {

    // MARK: The prefix rule

    func testFlatObjectIsUntouched() {
        XCTAssertEqual(jsonModeFlushText("{\"ok\": true}"), "{\"ok\": true}")
    }

    /// The old rule cut at the second `{` wherever it was, so a nested object lost its
    /// outer key and kept an unbalanced brace.
    func testNestedObjectIsNotCutAtItsInnerBrace() {
        let nested = "{\"user\": {\"name\": \"Bob\"}}"
        XCTAssertEqual(jsonModeFlushText(nested), nested)
        let list = "{\"items\": [{\"id\": 1}, {\"id\": 2}]}"
        XCTAssertEqual(jsonModeFlushText(list), list)
    }

    /// The reason the buffer exists: a complete object before the reply is dropped.
    func testClosedPrefixObjectIsDropped() {
        XCTAssertEqual(jsonModeFlushText("{\"thought\": \"ok\"}\n{\"answer\": 1}"), "{\"answer\": 1}")
        XCTAssertEqual(jsonModeFlushText("{}{\"answer\": 1}"), "{\"answer\": 1}")
    }

    func testOpenObjectAndNonObjectTextPassThroughTrimmed() {
        XCTAssertEqual(jsonModeFlushText("  {\"a\": {\"b\": "), "{\"a\": {\"b\":")
        XCTAssertEqual(jsonModeFlushText("```json\n{\"a\": 1}\n"), "```json\n{\"a\": 1}")
    }

    // MARK: The handler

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

    private func info(stopReason: GenerateStopReason, tokens: Int) -> Generation {
        .info(GenerateCompletionInfo(
            promptTokenCount: 3, generationTokenCount: tokens,
            promptTime: 0, generationTime: 0, stopReason: stopReason))
    }

    private func chunks(_ pieces: [String]) -> [Generation] {
        pieces.enumerated().map { .chunk($1, tokenId: $0 + 1) }
    }

    private struct StreamResult {
        var contentDeltas: [String] = []
        var reasoningDeltas: [String] = []
        var finishReasons: [String] = []
        var sawUsage = false
    }

    /// Streams `events` through the chat handler and parses content, reasoning, finish reasons,
    /// and usage presence.
    private func runStream(
        for events: [Generation],
        jsonMode: Bool = true,
        stopSequences: [String] = [],
        enableThinking: Bool = false,
        includeUsage: Bool = false
    ) async throws -> StreamResult {
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        for event in events { continuation.yield(event) }
        continuation.finish()

        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let slot = GenerationSlot(semaphore: semaphore)
        let response = handleChatStreaming(
            startGeneration: { (stream, nil) }, modelId: "test-model", stopSequences: stopSequences,
            includeUsage: includeUsage, promptTokenCount: 3, enableThinking: enableThinking,
            jsonMode: jsonMode, tokenEcho: false,
            slot: slot, stats: ServerStats(), genStart: Date(), prefillStart: Date(),
            emitPrefillProgress: false)

        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        let body = String(decoding: sink.data, as: UTF8.self)
        var result = StreamResult()
        for raw in body.components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data: {") else { continue }
            let event = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any])
            if event["usage"] != nil {
                result.sawUsage = true
            }
            let choices = try XCTUnwrap(event["choices"] as? [[String: Any]])
            if let first = choices.first {
                if let delta = first["delta"] as? [String: Any] {
                    if let text = delta["content"] as? String {
                        result.contentDeltas.append(text)
                    }
                    if let reasoning = delta["reasoning_content"] as? String {
                        result.reasoningDeltas.append(reasoning)
                    }
                }
                if let reason = first["finish_reason"] as? String {
                    result.finishReasons.append(reason)
                }
            }
        }
        return result
    }

    /// Streams `events` through the chat handler and returns the content deltas it put
    /// on the wire, in order.
    private func contentDeltas(for events: [Generation], jsonMode: Bool = true) async throws -> [String] {
        try await runStream(for: events, jsonMode: jsonMode).contentDeltas
    }

    func testLeadingMarkInsideStringDoesNotSplitTheObject() async throws {
        // The combining acute accent joins the opening quote into one Swift
        // Character. The adjacent braces are both part of the string value.
        let pieces = ["{\"mark\":\"", "\u{301}}{", "keep\",\"ok\":true}"]
        let deltas = try await contentDeltas(for: chunks(pieces))
        XCTAssertEqual(deltas.joined(), pieces.joined())
    }

    /// The bug itself: a reply shorter than the flush threshold, delivered as one chunk,
    /// never reached the client.
    func testReplyShorterThanTheFlushThresholdIsSentWhenTheStreamEnds() async throws {
        let deltas = try await contentDeltas(for: [
            .chunk("{\"ok\": true}", tokenId: 1), info(stopReason: .stop, tokens: 5),
        ])
        XCTAssertEqual(deltas.joined(), "{\"ok\": true}")
    }

    /// A stream that ends without `.info` (an error, a cancelled decode) keeps what it had.
    func testBufferIsSentWhenTheStreamEndsWithoutInfo() async throws {
        let deltas = try await contentDeltas(for: [.chunk("{\"ok\": true}", tokenId: 1)])
        XCTAssertEqual(deltas.joined(), "{\"ok\": true}")
    }

    /// With per-token delivery the second `{` of a nested object used to trigger the
    /// prefix cut, so the client saw `{"name": "Bob"}}`.
    func testNestedObjectArrivingPerTokenIsForwardedWhole() async throws {
        let pieces = ["{\"", "user", "\": {\"", "name", "\": \"", "Bob", "\"}}"]
        let deltas = try await contentDeltas(for: chunks(pieces) + [info(stopReason: .stop, tokens: pieces.count)])
        XCTAssertEqual(deltas.joined(), "{\"user\": {\"name\": \"Bob\"}}")
    }

    /// What the buffer is for, unchanged: a closed object ahead of the reply is dropped.
    func testHallucinatedPrefixObjectIsStillDropped() async throws {
        let pieces = ["{\"", "note", "\": 1}", "{\"", "answer", "\": 2}"]
        let deltas = try await contentDeltas(for: chunks(pieces) + [info(stopReason: .stop, tokens: pieces.count)])
        XCTAssertEqual(deltas.joined(), "{\"answer\": 2}")
    }

    func testPrependScalarBeforeClosingQuoteInStreamedPrefix() async throws {
        // U+0600 joins the closing quote into one Character across chunks.
        let answer = "{\"answer\":2}"
        let pieces = ["{\"note\":\"abc\u{600}", "\"}\n", answer]
        let deltas = try await contentDeltas(for: chunks(pieces))
        XCTAssertEqual(deltas.joined(), answer)
    }

    func testOutsideJSONModeTheChunkIsForwardedAsIs() async throws {
        let deltas = try await contentDeltas(
            for: [.chunk("{\"ok\": true}", tokenId: 1), info(stopReason: .stop, tokens: 5)],
            jsonMode: false)
        XCTAssertEqual(deltas, ["{\"ok\": true}"])
    }

    func testStopSplitInsideItsLastGraphemeWithholdsTheWholePrefix() async throws {
        let result = try await runStream(
            for: chunks(["answer<👨", "\u{200D}👩", "\u{200D}👧ignored"]),
            jsonMode: false, stopSequences: ["<👨‍👩‍👧"])
        XCTAssertEqual(result.contentDeltas.joined(), "answer")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    func testSplitAccentMatchesPrecomposedStop() async throws {
        let result = try await runStream(
            for: chunks(["Cafe", "\u{301}ignored"]), jsonMode: false, stopSequences: ["é"])
        XCTAssertEqual(result.contentDeltas.joined(), "Caf")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    func testStopAfterSplitGraphemePreservesCombiningMark() async throws {
        let result = try await runStream(
            for: chunks(["Cafe", "\u{301}!<END>ignored"]),
            jsonMode: false, stopSequences: ["<END>"])
        XCTAssertEqual(result.contentDeltas.joined(), "Cafe\u{301}!")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    func testStopAfterSplitGraphemeAndHeldPrefixWithThinking() async throws {
        // The first accent extends a reasoning chunk. The second breaks a held
        // <EN prefix, so the final "!" is still owed when the real stop arrives.
        let pieces = ["<think>Cafe", "\u{301}</think>", "Cafe<EN", "\u{301}", "D>", "!<END>ignored"]
        let result = try await runStream(
            for: chunks(pieces), jsonMode: false, stopSequences: ["<END>"], enableThinking: true)
        XCTAssertEqual(result.reasoningDeltas.joined(), "Cafe\u{301}")
        XCTAssertEqual(result.contentDeltas.first, "Cafe")
        XCTAssertEqual(result.contentDeltas.joined(), "Cafe<EN\u{301}D>!")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    // MARK: Stop sequences while buffering JSON mode

    func testStopAfterJSONFlushPreservesCombiningMark() async throws {
        // Flush the second object with a multibyte prefix before the accent arrives.
        let pieces = ["{}", "{\"city\":", "\"東京 Cafe", "\u{301}\"}<END>ignored"]
        let result = try await runStream(for: chunks(pieces), stopSequences: ["<END>"])
        XCTAssertEqual(result.contentDeltas.joined(), "{\"city\":\"東京 Cafe\u{301}\"}")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    /// A stop sequence arriving inside a short JSON-mode reply (before the 32-chunk flush
    /// threshold) must trim the response, report `finish_reason: "stop"` (even if the
    /// producer later hit `.length`), include usage when requested, and stop consuming.
    func testStopSequenceInsideShortJSONBufferIsTrimmedAndStopsEarly() async throws {
        let result = try await runStream(
            for: [
                .chunk("{\"ok\": true}", tokenId: 1),
                .chunk("<|im_end|>trailing", tokenId: 2),
                .chunk("should-not-emit", tokenId: 3),
                info(stopReason: .length, tokens: 3),
            ],
            stopSequences: ["<|im_end|>"],
            includeUsage: true)
        XCTAssertEqual(result.contentDeltas.joined(), "{\"ok\": true}")
        XCTAssertEqual(result.finishReasons, ["stop"])
        XCTAssertTrue(result.sawUsage)
    }

    /// A stop sequence split across multiple chunks while still inside the JSON buffer
    /// must not leak its prefix or trailing text.
    func testStopSequenceSplitAcrossChunksInsideJSONBufferIsTrimmed() async throws {
        let result = try await runStream(
            for: chunks(["{\"a\": ", "1}\nUs", "er: next"]) + [info(stopReason: .stop, tokens: 3)],
            stopSequences: ["\nUser:"])
        XCTAssertEqual(result.contentDeltas.joined(), "{\"a\": 1}")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    /// When a hallucinated prefix object precedes the real JSON and a stop sequence arrives
    /// inside the same buffered prefix, both the hallucinated object and the stop tail are removed.
    func testHallucinatedPrefixBeforeStopInsideJSONBufferIsStillDropped() async throws {
        let result = try await runStream(
            for: [.chunk("{\"thought\": 1}{\"ok\": true}STOPjunk", tokenId: 1), info(stopReason: .stop, tokens: 1)],
            stopSequences: ["STOP"])
        XCTAssertEqual(result.contentDeltas.joined(), "{\"ok\": true}")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    /// When `hasDoubleBrace` triggers a mid-stream JSON buffer flush on chunk 3 and the tail
    /// is an ambiguous prefix of a stop sequence completed on chunk 4, the prefix must be
    /// withheld across the flush boundary so neither the prefix nor the stop reaches the client.
    func testStopSequenceStraddlingDoubleBraceFlushBoundaryIsNotLeaked() async throws {
        let pieces = ["{\"note\": 1}", "{\"answer\": 2}", "\nEN", "D extra"]
        let result = try await runStream(
            for: chunks(pieces) + [info(stopReason: .stop, tokens: pieces.count)],
            stopSequences: ["\nEND"])
        XCTAssertEqual(result.contentDeltas.joined(), "{\"answer\": 2}")
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    /// A false-alarm stop prefix held at the JSON buffer flush boundary must be released
    /// once a later chunk disambiguates it, or when the stream ends without completing the stop.
    func testFalseAlarmStopPrefixAtDoubleBraceFlushIsNotDropped() async throws {
        let disambiguated = try await runStream(
            for: chunks(["{\"note\": 1}", "{\"answer\": \"hi", "\nEN", "TER\"}"]) + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["\nEND"])
        XCTAssertEqual(disambiguated.contentDeltas.joined(), "{\"answer\": \"hi\nENTER\"}")
        XCTAssertEqual(disambiguated.finishReasons, ["stop"])

        let atEOF = try await runStream(
            for: chunks(["{\"note\": 1}", "{\"answer\": \"hi", "\nEN"]) + [info(stopReason: .stop, tokens: 3)],
            stopSequences: ["\nEND"])
        XCTAssertEqual(atEOF.contentDeltas.joined(), "{\"answer\": \"hi\nEN")
        XCTAssertEqual(atEOF.finishReasons, ["stop"])
    }

    /// When the 32-chunk flush cap triggers mid-stream and a stop sequence straddles chunks
    /// 32 and 33, the stop prefix must not leak out of the flushed buffer.
    func testStopSequenceStraddling32ChunkFlushBoundaryIsNotLeaked() async throws {
        var pieces = ["{\"items\": ["]
        for i in 0..<30 {
            pieces.append("\(i), ")
        }
        pieces.append("30]}<|im_")  // chunk 32: hits 32-chunk cap with ambiguous stop tail
        pieces.append("end|>junk")  // chunk 33: completes stop sequence
        let expected = "{\"items\": [" + (0..<30).map { "\($0), " }.joined() + "30]}"
        let result = try await runStream(
            for: chunks(pieces) + [info(stopReason: .stop, tokens: pieces.count)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(result.contentDeltas.joined(), expected)
        XCTAssertEqual(result.finishReasons, ["stop"])
    }

    /// The flush trims trailing whitespace from the buffered text. A stop sequence that
    /// starts with whitespace (`"\n\n"`, `"\nUser:"`) whose first character is the last one in
    /// the buffer must still be held back across the flush boundary, otherwise the rest of
    /// the stop sequence arrives in a later chunk with nothing to match against.
    func testWhitespaceLedStopSequenceStraddlingDoubleBraceFlushIsNotLeaked() async throws {
        let pieces = ["{\"note\": 1}", "{\"answer\": 2}", "\n", "\nextra"]
        let result = try await runStream(
            for: chunks(pieces) + [info(stopReason: .stop, tokens: pieces.count)],
            stopSequences: ["\n\n"])
        XCTAssertEqual(result.contentDeltas.joined(), "{\"answer\": 2}")
        XCTAssertEqual(result.finishReasons, ["stop"])

        let user = try await runStream(
            for: chunks(["{\"note\": 1}", "{\"answer\": 2}", "\n", "User: next"])
                + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["\nUser:"])
        XCTAssertEqual(user.contentDeltas.joined(), "{\"answer\": 2}")
        XCTAssertEqual(user.finishReasons, ["stop"])

        // A false alarm must still release the held whitespace.
        let falseAlarm = try await runStream(
            for: chunks(["{\"note\": 1}", "{\"answer\": \"hi", "\n", "there\"}"])
                + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["\n\n"])
        XCTAssertEqual(falseAlarm.contentDeltas.joined(), "{\"answer\": \"hi\nthere\"}")
    }

    /// With thinking enabled in JSON mode, a stop sequence inside the buffer must still split
    /// reasoning from JSON content and drain any partial tag held by `ThinkingStateTracker`.
    func testStopSequenceInsideJSONBufferWithThinkingSplitsAndDrainsTracker() async throws {
        let split = try await runStream(
            for: [.chunk("<think>plan</think>{\"ok\":true}<|im_end|>junk", tokenId: 1)],
            stopSequences: ["<|im_end|>"],
            enableThinking: true)
        XCTAssertEqual(split.reasoningDeltas.joined(), "plan")
        XCTAssertEqual(split.contentDeltas.joined(), "{\"ok\":true}")
        XCTAssertEqual(split.finishReasons, ["stop"])

        let partialTag = try await runStream(
            for: [.chunk("<think>plan<STOPignored", tokenId: 1)],
            stopSequences: ["STOP"],
            enableThinking: true)
        XCTAssertEqual(partialTag.reasoningDeltas.joined(), "plan<")
        XCTAssertEqual(partialTag.contentDeltas.joined(), "")
        XCTAssertEqual(partialTag.finishReasons, ["stop"])
    }

    // MARK: Mid-stream flush whitespace & trailing prose with braces

    /// A mid-stream flush at `hasDoubleBrace` must preserve trailing whitespace on the flush
    /// chunk even when no stop sequence begins with whitespace (the default). Trimming the
    /// buffer end mid-stream silently glued adjacent words together inside JSON strings.
    func testMidStreamDoubleBraceFlushPreservesTrailingWhitespaceWithoutWhitespaceStop() async throws {
        let nested = try await runStream(
            for: chunks(["{\"user\": ", "{\"name\": ", "\"Jane ", "Doe\"}}"])
                + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(nested.contentDeltas.joined(), "{\"user\": {\"name\": \"Jane Doe\"}}")
        XCTAssertEqual(nested.finishReasons, ["stop"])

        let newline = try await runStream(
            for: chunks(["{\"note\": 1}", "{\"answer\": \"hi", "\n", "there\"}"])
                + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(newline.contentDeltas.joined(), "{\"answer\": \"hi\nthere\"}")
        XCTAssertEqual(newline.finishReasons, ["stop"])

        // Preserving trailing whitespace must keep `fullText` and `emittedTextCount` aligned
        // for a stop sequence arriving in a later chunk.
        let laterStop = try await runStream(
            for: chunks(["{\"user\": ", "{\"name\": ", "\"Jane ", "Doe\"}}<|im_end|>tail"])
                + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(laterStop.contentDeltas.joined(), "{\"user\": {\"name\": \"Jane Doe\"}}")
        XCTAssertEqual(laterStop.finishReasons, ["stop"])
    }

    /// The 32-chunk flush cap can fire in the middle of a JSON string or a thinking block;
    /// trailing whitespace on chunk 32 must survive into the next chunk.
    func testMidStream32ChunkFlushPreservesTrailingWhitespaceInContentAndThinking() async throws {
        var jsonPieces = ["{\"text\": \""]
        for i in 0..<30 {
            jsonPieces.append("w\(i) ")
        }
        jsonPieces.append("hello ")  // chunk 32: hits 32-chunk cap with trailing space
        jsonPieces.append("world\"}")
        let expectedJSON = "{\"text\": \"" + (0..<30).map { "w\($0) " }.joined() + "hello world\"}"
        let jsonResult = try await runStream(
            for: chunks(jsonPieces) + [info(stopReason: .stop, tokens: jsonPieces.count)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(jsonResult.contentDeltas.joined(), expectedJSON)
        XCTAssertEqual(jsonResult.finishReasons, ["stop"])

        var thinkPieces = ["<think>"]
        for i in 0..<30 {
            thinkPieces.append("s\(i) ")
        }
        thinkPieces.append("step ")  // chunk 32: hits 32-chunk cap mid-reasoning with trailing space
        thinkPieces.append("done</think>{\"ok\":true}")
        let expectedReasoning = (0..<30).map { "s\($0) " }.joined() + "step done"
        let thinkResult = try await runStream(
            for: chunks(thinkPieces) + [info(stopReason: .stop, tokens: thinkPieces.count)],
            stopSequences: ["<|im_end|>"],
            enableThinking: true)
        XCTAssertEqual(thinkResult.reasoningDeltas.joined(), expectedReasoning)
        XCTAssertEqual(thinkResult.contentDeltas.joined(), "{\"ok\":true}")
        XCTAssertEqual(thinkResult.finishReasons, ["stop"])
    }

    /// A whitespace-only buffer hitting the 32-chunk cap must not emit leading whitespace,
    /// while still holding only the trailing prefix of any whitespace-led stop sequence.
    func testMidStream32ChunkWhitespaceOnlyBufferDoesNotEmitLeadingWhitespace() async throws {
        let leadingOnly = Array(repeating: " ", count: 32) + ["{\"ok\":true}"]
        let normal = try await runStream(
            for: chunks(leadingOnly) + [info(stopReason: .stop, tokens: leadingOnly.count)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(normal.contentDeltas.joined(), "{\"ok\":true}")
        XCTAssertEqual(normal.finishReasons, ["stop"])

        let stopLed = Array(repeating: " ", count: 31) + ["\n", "User: next"]
        let stopped = try await runStream(
            for: chunks(stopLed) + [info(stopReason: .stop, tokens: stopLed.count)],
            stopSequences: ["\nUser:"])
        XCTAssertEqual(stopped.contentDeltas.joined(), "")
        XCTAssertEqual(stopped.finishReasons, ["stop"])
    }

    /// Matching non-streaming `dropLeadingHallucinatedObject`: a valid JSON object followed
    /// by non-whitespace prose containing `{` must not discard the valid object and emit
    /// from the prose brace onward.
    func testValidObjectFollowedByProseWithBraceIsNotDestroyedInFlushAndStream() async throws {
        let text = "{\"a\": 1}\nNote: use {braces}"
        XCTAssertEqual(jsonModeFlushText(text), text)

        let streamed = try await runStream(
            for: chunks(["{\"a\": 1}", "\nNote: ", "use {braces}", " here"])
                + [info(stopReason: .stop, tokens: 4)],
            stopSequences: ["<|im_end|>"])
        XCTAssertEqual(streamed.contentDeltas.joined(), "{\"a\": 1}\nNote: use {braces} here")
        XCTAssertEqual(streamed.finishReasons, ["stop"])
    }
}
