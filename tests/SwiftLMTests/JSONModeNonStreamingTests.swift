import Foundation
import HTTPTypes
import Hummingbird
import MLXLMCommon
import NIOCore
import XCTest
@testable import SwiftLM

// MARK: - JSON mode on the non-streaming chat path and string-aware brace tracking
//
// `handleChatNonStreaming(jsonMode: true)` previously ran global `.replacingOccurrences`
// for ```json / ``` across the entire response, corrupting markdown code fences inside
// JSON string values, leaving uppercase/CRLF outer fences invalid, and omitting the
// hallucinated-prefix cleanup used on the streaming path. Meanwhile `jsonModeFlushText`
// counted `{` / `}` without skipping JSON string literals, splitting valid objects that
// contain an unbalanced `}` inside a string before a nested object.
final class JSONModeNonStreamingTests: XCTestCase {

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

    private func info(stopReason: GenerateStopReason = .stop, tokens: Int = 4) -> Generation {
        .info(GenerateCompletionInfo(
            promptTokenCount: 3, generationTokenCount: tokens,
            promptTime: 0, generationTime: 0, stopReason: stopReason))
    }

    private func respond(
        text: String,
        jsonMode: Bool = true,
        enableThinking: Bool = false,
        stopReason: GenerateStopReason = .stop,
        stopSequences: [String] = []
    ) async throws -> (content: String, reasoning: String?) {
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        continuation.yield(.chunk(text, tokenId: 1))
        continuation.yield(info(stopReason: stopReason))
        continuation.finish()

        let semaphore = AsyncSemaphore(limit: 1)
        await semaphore.wait()
        let slot = GenerationSlot(semaphore: semaphore)
        let response = try await handleChatNonStreaming(
            stream: stream,
            modelId: "test-model",
            stopSequences: stopSequences,
            promptTokenCount: 3,
            enableThinking: enableThinking,
            jsonMode: jsonMode,
            tokenEcho: false,
            slot: slot,
            stats: ServerStats(),
            genStart: Date(),
            prefillStart: Date()
        )

        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        let top = try XCTUnwrap(JSONSerialization.jsonObject(with: sink.data) as? [String: Any])
        let choices = try XCTUnwrap(top["choices"] as? [[String: Any]])
        let message = try XCTUnwrap(choices.first?["message"] as? [String: Any])
        let content = try XCTUnwrap(message["content"] as? String)
        let reasoning = message["reasoning_content"] as? String
        return (content, reasoning)
    }

    func testJSONPrefixBeforeCombiningMarkValueIsDropped() async throws {
        let object = "{\"mark\":\"\u{301}\"}"
        let result = try await respond(text: "{\"example\":0}\n" + object)
        XCTAssertEqual(result.content, object)
    }

    func testCombiningMarkInDroppedJSONPrefix() async throws {
        let prefix = "{\"mark\":\"\u{301}\"}"
        let answer = "{\"answer\":2}"
        let result = try await respond(text: prefix + "\n" + answer)
        XCTAssertEqual(result.content, answer)
    }

    /// Valid JSON containing markdown fences inside string values must never be mutated.
    func testRawJSONWithEmbeddedMarkdownCodeFenceIsPreserved() async throws {
        let swiftFence = #"{"language":"swift","snippet":"```swift\nlet x = 1\n```"}"#
        let swiftResult = try await respond(text: swiftFence)
        XCTAssertEqual(swiftResult.content, swiftFence)
        let swiftObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(swiftResult.content.utf8)) as? [String: String])
        XCTAssertEqual(swiftObj["snippet"], "```swift\nlet x = 1\n```")

        let nestedJSONFence = #"{"example":"```json\n{\"a\":1}\n```"}"#
        let nestedResult = try await respond(text: nestedJSONFence)
        XCTAssertEqual(nestedResult.content, nestedJSONFence)
        let nestedObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(nestedResult.content.utf8)) as? [String: String])
        XCTAssertEqual(nestedObj["example"], "```json\n{\"a\":1}\n```")
    }

    /// Only the outer markdown fence may be removed; triple backticks inside JSON strings survive.
    func testOuterMarkdownFenceStrippedWhilePreservingInnerBackticks() async throws {
        let innerJSON = #"{"snippet":"```py\nprint(1)\n```"}"#
        let wrapped = "```json\n\(innerJSON)\n```"
        let result = try await respond(text: wrapped)
        XCTAssertEqual(result.content, innerJSON)
        let obj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(result.content.utf8)) as? [String: String])
        XCTAssertEqual(obj["snippet"], "```py\nprint(1)\n```")
    }

    /// Outer fence variants (uppercase JSON, CRLF, padded info line, bare fence, inline fence).
    func testOuterFenceVariantsUppercaseCRLFAndInline() async throws {
        let inputs = [
            "```JSON\r\n{\"ok\":true}\r\n```",
            "```json   \n{\"ok\":true}\n```",
            "```\n{\"ok\":true}\n```",
            "```json{\"ok\":true}```",
            "```{\"ok\":true}```",
            "```json\n{\"ok\":true}```",
        ]
        for input in inputs {
            let result = try await respond(text: input)
            XCTAssertEqual(result.content, "{\"ok\":true}", "input: \(input.debugDescription)")
        }
    }

    /// Parity with streaming JSON mode (#233): drop a hallucinated leading object before the reply.
    func testHallucinatedLeadingObjectIsDroppedInNonStreamingJSONMode() async throws {
        let raw = try await respond(text: "{\"thought\":\"ok\"}\n{\"answer\":42}")
        XCTAssertEqual(raw.content, "{\"answer\":42}")

        let fenced = try await respond(text: "```json\n{\"thought\":\"ok\"}\n{\"answer\":42}\n```")
        XCTAssertEqual(fenced.content, "{\"answer\":42}")
    }

    /// Unbalanced braces inside JSON string values must not cause `jsonModeFlushText` or
    /// non-streaming JSON cleanup to slice a valid object in half.
    func testBracesInsideJSONStringsDoNotTriggerFalseSplitInFlushAndNonStreaming() async throws {
        let withBrace = #"{"brace":"}","nested":{"x":1}}"#
        XCTAssertEqual(jsonModeFlushText(withBrace), withBrace)
        let nonStreamBrace = try await respond(text: withBrace)
        XCTAssertEqual(nonStreamBrace.content, withBrace)

        let withEscaped = #"{"escaped":"\\\"}","nested":{"x":1}}"#
        XCTAssertEqual(jsonModeFlushText(withEscaped), withEscaped)
        let nonStreamEscaped = try await respond(text: withEscaped)
        XCTAssertEqual(nonStreamEscaped.content, withEscaped)
    }

    /// With thinking enabled, reasoning is extracted first and outer JSON fences are stripped
    /// without corrupting embedded backticks.
    func testThinkingExtractedBeforeJSONModeFenceStripping() async throws {
        let innerJSON = #"{"code":"```sh\necho hi\n```"}"#
        let raw = "<think>plan</think>\n```json\n\(innerJSON)\n```"
        let result = try await respond(text: raw, jsonMode: true, enableThinking: true)
        XCTAssertEqual(result.reasoning, "plan")
        XCTAssertEqual(result.content, innerJSON)
        let obj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(result.content.utf8)) as? [String: String])
        XCTAssertEqual(obj["code"], "```sh\necho hi\n```")
    }

    /// Outside JSON mode, markdown fences in assistant replies stay verbatim.
    func testNonJSONModeLeavesMarkdownFencesUntouched() async throws {
        let fenced = "```json\n{\"ok\":true}\n```"
        let result = try await respond(text: fenced, jsonMode: false)
        XCTAssertEqual(result.content, fenced)
    }

    /// A valid object followed by prose containing braces must keep the object (review #291).
    func testValidObjectFollowedByProseWithBraceKeepsTheObject() async throws {
        let text = "{\"a\":1}\nNote: use {braces}"
        XCTAssertEqual(cleanJSONModeResponse(text), text)
        let result = try await respond(text: text)
        XCTAssertEqual(result.content, text)
    }

    /// Fenced object followed by prose containing braces must keep the object (review #291).
    func testFencedObjectFollowedByProseWithBraceKeepsTheObject() async throws {
        let raw = "```json\n{\"a\":1}\n```\nLet me know if {you} need more"
        let cleaned = cleanJSONModeResponse(raw)
        XCTAssertTrue(cleaned.hasPrefix("{\"a\":1}"), "lost the object: \(cleaned.debugDescription)")
        let result = try await respond(text: raw)
        XCTAssertEqual(result.content, cleaned)
    }

    /// A closing fence with no opening fence (consumed by prompt/template) is still stripped.
    func testClosingFenceWithoutOpeningFenceIsStripped() async throws {
        XCTAssertEqual(cleanJSONModeResponse("{\"a\":1}\n```"), "{\"a\":1}")
        XCTAssertEqual(cleanJSONModeResponse("{\"a\":1}\n```\n"), "{\"a\":1}")
        let result = try await respond(text: "{\"a\":1}\n```")
        XCTAssertEqual(result.content, "{\"a\":1}")
    }

    /// Trailing fence stripping must not disturb triple backticks inside JSON string values.
    func testClosingFenceStripDoesNotTouchBackticksInsideStrings() {
        let text = #"{"snippet":"```swift\nlet x = 1\n```"}"#
        XCTAssertEqual(cleanJSONModeResponse(text), text)
    }

    /// Hallucinated leading object is dropped only when the second object completes the reply.
    func testHallucinatedLeadingObjectIsDroppedOnlyWhenSecondObjectEndsReply() {
        XCTAssertEqual(
            cleanJSONModeResponse("{\"thought\":\"ok\"}\n{\"answer\":42}"),
            "{\"answer\":42}")
        let withTrailingProse = "{\"thought\":\"ok\"}\n{\"answer\":42}\nNote: done"
        XCTAssertEqual(cleanJSONModeResponse(withTrailingProse), withTrailingProse)
    }

    func testPaddedInlineAndRepeatedFencesInNonStreamingResponse() async throws {
        let payload = #"{"code":"```json\n{}\n```"}"#
        let inputs = [
            "```   \t\(payload)\n```",
            "```json\n\(payload)\n```\n```",
            "Here is the result:\n```json\n\(payload)\n```\nDone.",
        ]
        for input in inputs {
            XCTAssertEqual(cleanJSONModeResponse(input), payload)
            let result = try await respond(text: input)
            XCTAssertEqual(result.content, payload)
        }
    }

    func testFenceCleanupDoesNotExtractAmbiguousOrMalformedReplies() {
        let inputs = [
            "  ``` jsonish { \"a\": 1 } ```  ",
            "```json\n{\"a\":1}\n```\n```json\n{\"b\":2}\n```",
            "Here is the result: {\"a\":1}",
            "```json\n{\"a\":}\n```",
            "```json\n{\"a\":1}\n{\"b\":2}\n{\"c\":3}\n```",
            "Here: ```json\n{\"a\":1}\n``` then {\"b\":2}",
            "```json\n{\"a\":1}\n````",
        ]
        for input in inputs {
            XCTAssertEqual(cleanJSONModeResponse(input), input.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let raw = #"{"text":"```json ```","nested":{"a":1}}"#
        XCTAssertEqual(cleanJSONModeResponse(raw), raw)
    }

    func testRepeatedBareClosingFencesAndLanguageTags() {
        let payload = #"{"code":"```json\n```"}"#
        XCTAssertEqual(cleanJSONModeResponse("\(payload)\n```\n  ```"), payload)
        XCTAssertEqual(cleanJSONModeResponse("```python\n\(payload)\n```"), payload)
        XCTAssertEqual(cleanJSONModeResponse("```JSON\r\n\(payload)\r\n```"), payload)
        let prose = "\(payload)\n```\nMore text"
        XCTAssertEqual(cleanJSONModeResponse(prose), prose)
    }

    func testScalarFencesRespectQuotedStrings() {
        let values = ["true", "null", "42", #""literal ``` and \"quote\"""#]
        for value in values {
            XCTAssertEqual(cleanJSONModeResponse("```json\n\(value)\n```"), value)
            XCTAssertEqual(cleanJSONModeResponse("```\n\(value)\n```"), value)
            XCTAssertEqual(cleanJSONModeResponse("\(value)\n```\n```"), value)
        }
        XCTAssertEqual(cleanJSONModeResponse("```true\n```"), "true")
    }

    func testFencedObjectWithSurroundingJSONFragmentsIsPreserved() {
        let inputs = [
            "true\n```json\n{\"a\":1}\n```",
            "```json\n{\"a\":1}\n```\n\"second\"",
            "42\n```json\n{\"a\":1}\n```",
            "```json\n{\"a\":1}\n```\nnull",
            "Note:\ntrue\n```json\n{\"a\":1}\n```",
            "```json\n{\"a\":1}\n```\n42\nDone.",
            "```json\n{\"a\":1}\n``` json\nunfinished",
            "```json\n{\"a\":1}```\n``` json\nunfinished",
        ]
        for input in inputs {
            XCTAssertEqual(cleanJSONModeResponse(input), input)
        }
    }

    func testTaggedOpeningAndAmbiguousTwoObjectProseArePreserved() {
        let tagged = "```json\n{\"a\":1}\n```json\nunfinished"
        let prose = "```json\n{\"a\":1}\n{\"b\":2}\n```\nDone."
        XCTAssertEqual(cleanJSONModeResponse(tagged), tagged)
        XCTAssertEqual(cleanJSONModeResponse(prose), prose)
        XCTAssertEqual(cleanJSONModeResponse("```json\n{\"a\":1}\n{\"b\":2}\n```"), "{\"b\":2}")
    }

    func testUnfinishedFencedObjectInNonStreamingResponse() async throws {
        // Preserve the partial payload when the token limit is reached.
        let payload = "{\n  \"city\": \"Paris\",\n  \"country\": \"France\",\n  \"population\": "
        let result = try await respond(text: "```json\n" + payload, stopReason: .length)
        XCTAssertEqual(result.content, payload)
        let withTicks = "{\"snippet\":\"```swift"
        XCTAssertEqual(cleanJSONModeResponse("```json\n" + withTicks, truncated: true), withTicks)
    }

    func testUnfinishedFenceCleanupPreservesAmbiguousReplies() {
        let inputs = [
            "Note:\n```json\n{\"a\":",
            "```json\n{\"a\": ]",
            "```json\n{\"a\": 1, }",
            "```json\n{\"a\": 1}\n```json\nunfinished",
            "```json\n{\"a\":\n```json\nunfinished",
            "```json\n{\"a\": \"unfinished\n```json\nunfinished",
        ]
        for input in inputs {
            XCTAssertEqual(cleanJSONModeResponse(input), input)
        }
    }

    func testRecordedLengthStoppedFencedObject() async throws {
        let recorded = #"""
        ```json
        {
          "city": "Paris",
          "country": "France",
          "population": 2480000,
          "gdp_per_head": 12000,
          "economy": "industrial",
          "language": "French",
          "timezone": "Europe/Paris",
          "weather": "sunny",
          "transportation": "bicycle",
          "food": "vegetarian",
          "education": "high",
          "crime": "low",
          "crime_rate": "low",
          "health
        """#
        let payload = String(recorded.dropFirst("```json\n".count))
        let length = try await respond(text: recorded, stopReason: .length)
        XCTAssertEqual(length.content, payload)
        let natural = try await respond(text: recorded)
        XCTAssertEqual(natural.content, recorded)
        let stopped = try await respond(text: recorded + "STOP", stopReason: .length, stopSequences: ["STOP"])
        XCTAssertEqual(stopped.content, recorded)
    }

    func testLengthStoppedMalformedContainersRemainUntouched() {
        let inputs = [
            #"```json{"a": Note: incomplete"#,
            #"```json{"a":"bad\q"#,
            "```json\n{\"a\":\"unfinished\n",
            "```json\n{\"a\":\n```json\nunfinished",
            "Note:\n```json\n{\"a\":",
        ]
        for input in inputs {
            XCTAssertEqual(cleanJSONModeResponse(input, truncated: true), input.trimmingCharacters(in: .whitespacesAndNewlines))
        }
    }

    func testFencedTrailingCommasArePreserved() {
        let inputs = [
            "```json\n{\"a\": 1, }",
            "```json\n{\"a\": [1,\n  ]}\n```",
            "```json\n[{\"a\": 1,\n  }]\n```",
        ]
        for input in inputs {
            XCTAssertEqual(cleanJSONModeResponse(input, truncated: true), input)
        }
        let quoted = #"{"a":"comma, } and , ]"}"#
        XCTAssertEqual(cleanJSONModeResponse("```json\n\(quoted)\n```"), quoted)
    }

}
