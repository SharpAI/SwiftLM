import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerContentPartsTests: XCTestCase {
    func testRouterKeepsRepetitionPenaltySeparateFromOpenAIPenalties() async throws {
        let cases: [(fields: String, expected: Float)] = [
            ("", 1.27),
            (#", "frequency_penalty": 0"#, 1.27),
            (#", "frequency_penalty": 0.7, "presence_penalty": 0.4"#, 1.27),
            (#", "repetition_penalty": true"#, 1.27),
            (#", "repetition_penalty": false"#, 1.27),
            (#", "repetition_penalty": 0"#, 0),
            (#", "repetition_penalty": 1"#, 1),
            (#", "repetition_penalty": 1.42"#, 1.42),
            (#", "frequency_penalty": -0.5, "presence_penalty": 0.2, "repetition_penalty": 1.18"#, 1.18)
        ]
        for stream in [false, true] {
            for (fields, expected) in cases {
                let recorder = GenerationRecorder()
                let body = #"{"stream":\#(stream),"messages":[{"role":"user","content":"Hi"}]\#(fields)}"#
                let response = try await postCompletion(body, recorder: recorder, repetitionPenalty: 1.27)
                XCTAssertEqual(response.status, .ok, body)
                let penalties = recorder.penalties
                XCTAssertEqual(penalties.count, 1, body)
                XCTAssertEqual(try XCTUnwrap(penalties.first), expected, accuracy: 1e-4, body)
            }
        }
    }

    func testStringContentIsUnchanged() throws {
        let content = "  First line\nSecond line  "

        XCTAssertEqual(try ServerManager.parseContent(content, messageIndex: 0), content)
        XCTAssertEqual(try ServerManager.parseContent("", messageIndex: 0), "")
    }

    func testMissingNullAndEmptyArrayContentAreEmpty() throws {
        XCTAssertEqual(try ServerManager.parseContent(nil, messageIndex: 0), "")
        XCTAssertEqual(try ServerManager.parseContent(NSNull(), messageIndex: 0), "")
        XCTAssertEqual(try ServerManager.parseContent([Any](), messageIndex: 0), "")
    }

    func testSingleTextPart() throws {
        let parts = [["type": "text", "text": "hi"]]

        XCTAssertEqual(try ServerManager.parseContent(parts, messageIndex: 0), "hi")
    }

    func testTextPartsKeepOrderWhitespaceAndEmptyText() throws {
        let parts = [
            ["type": "text", "text": "  zulu\t"],
            ["type": "text", "text": ""],
            ["type": "text", "text": "\talpha  "],
            ["type": "text", "text": ""]
        ]

        XCTAssertEqual(try ServerManager.parseContent(parts, messageIndex: 0), "  zulu\t\n\n\talpha  \n")
    }

    func testUnicodeAndCombiningMarksRemainUnchanged() throws {
        let parts = [
            ["type": "text", "text": "你好 👋🏽"],
            ["type": "text", "text": "Cafe\u{0301}"]
        ]

        let content = try ServerManager.parseContent(parts, messageIndex: 0)

        XCTAssertEqual(Array(content.utf8), Array("你好 👋🏽\nCafe\u{0301}".utf8))
    }

    func testMixedContentJoinsOnlyTextParts() throws {
        let parts: [[String: Any]] = [
            ["type": "text", "text": "before"],
            ["type": "image_url", "image_url": ["url": "data:image/png;base64,AA=="]],
            ["type": "input_audio", "input_audio": ["data": "AA==", "format": "wav"]],
            ["type": "future_type", "text": "ignored"],
            ["type": "input_text", "text": "ignored input_text"],
            ["type": "Text", "text": "ignored Text"],
            ["type": "text", "text": "after"]
        ]

        XCTAssertEqual(try ServerManager.parseContent(parts, messageIndex: 0), "before\nafter")
    }

    func testImageOnlyContentIsEmpty() throws {
        let parts: [[String: Any]] = [["type": "image_url", "image_url": ["url": "data:image/png;base64,AA=="]]]

        XCTAssertEqual(try ServerManager.parseContent(parts, messageIndex: 0), "")
    }

    func testRejectsMalformedContentWithMessageIndex() {
        let cases: [(String, Any)] = [
            ("number content", 42),
            ("boolean content", true),
            ("object content", ["type": "text", "text": "hi"]),
            ("string array element", ["text"]),
            ("number array element", [42]),
            ("boolean array element", [true]),
            ("null array element", [NSNull()]),
            ("array array element", [["text"]]),
            ("missing part type", [["text": "hi"]]),
            ("null part type", [["type": NSNull()]]),
            ("non-string part type", [["type": 42]]),
            ("missing text", [["type": "text"]]),
            ("null text", [["type": "text", "text": NSNull()] as [String: Any]]),
            ("non-string text", [["type": "text", "text": 42] as [String: Any]])
        ]

        for (description, content) in cases {
            XCTAssertThrowsError(try ServerManager.parseContent(content, messageIndex: 37), description) { error in
                XCTAssertTrue(error.localizedDescription.contains("37"), "\(description): \(error.localizedDescription)")
            }
        }
    }

    func testRouterPassesArrayContentAndRolesToGenerateInOrder() async throws {
        for stream in [false, true] {
            let recorder = GenerationRecorder()
            let response = try await postCompletion("""
                {
                  "stream": \(stream),
                  "messages": [
                    {"role":"system","content":[{"type":"text","text":"System instructions"}]},
                    {"role":"developer","content":[{"type":"text","text":"Developer instructions"}]},
                    {"role":"user","content":[
                      {"type":"text","text":"  Describe "},
                      {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
                      {"type":"text","text":" this image  "}
                    ]},
                    {"role":"assistant","content":[{"type":"text","text":"Assistant reply"}]},
                    {"role":"tool","content":[{"type":"text","text":"Tool result"}]},
                    {"role":"custom","content":[{"type":"text","text":"Unknown role"}]}
                  ]
                }
                """, recorder: recorder)

            let context = "stream=\(stream)"
            XCTAssertEqual(response.status, .ok, context)
            if stream {
                XCTAssertEqual(response.headers[.contentType], "text/event-stream; charset=utf-8", context)
                XCTAssertTrue(String(buffer: response.body).hasSuffix("data: [DONE]\n\n"), context)
            } else {
                XCTAssertEqual(response.headers[.contentType], "application/json", context)
            }

            let calls = recorder.calls
            XCTAssertEqual(calls.count, 1, context)
            let messages = try XCTUnwrap(calls.first, context)
            XCTAssertEqual(messages.map(\.role), [.system, .system, .user, .assistant, .tool, .user], context)
            XCTAssertEqual(messages.map(\.content), [
                "System instructions", "Developer instructions", "  Describe \n this image  ",
                "Assistant reply", "Tool result", "Unknown role"
            ], context)
        }
    }

    func testRouterPassesStringNullAndMissingContentToGenerateInOrder() async throws {
        for stream in [false, true] {
            let recorder = GenerationRecorder()
            let response = try await postCompletion("""
                {
                  "stream": \(stream),
                  "messages": [
                    {"role":"user","content":"  Plain string  "},
                    {"role":"assistant","content":null},
                    {"role":"tool"}
                  ]
                }
                """, recorder: recorder)

            let context = "stream=\(stream)"
            XCTAssertEqual(response.status, .ok, context)
            let calls = recorder.calls
            XCTAssertEqual(calls.map { $0.map(\.role) }, [[.user, .assistant, .tool]], context)
            XCTAssertEqual(calls.map { $0.map(\.content) }, [["  Plain string  ", "", ""]], context)
        }
    }

    func testRouterAcceptsEmptyMessagesArray() async throws {
        for stream in [false, true] {
            let recorder = GenerationRecorder()
            let body = #"{"stream":\#(stream),"messages":[]}"#
            let response = try await postCompletion(body, recorder: recorder)

            XCTAssertEqual(response.status, .ok, body)
            XCTAssertEqual(recorder.calls, [[]], body)
        }
    }

    func testRouterRejectsInvalidMessageArraysAndReportsFirstInvalidMessage() async throws {
        let valid = #"{"role":"user","content":"Valid message"}"#
        let invalidContent = #"{"role":"user","content":42}"#
        let cases: [(messages: String?, errorMessage: String)] = [
            (nil, "'messages' must be an array"),
            (#""hi""#, "'messages' must be an array"),
            (#"["hi"]"#, "Message at index 0 must be an object"),
            ("[\(valid),null]", "Message at index 1 must be an object"),
            ("[\(invalidContent),null]", "Invalid content in message at index 0"),
            ("[\(valid),\(valid),\(invalidContent),\(valid),\(valid)]", "Invalid content in message at index 2")
        ]

        for stream in [false, true] {
            for (messages, errorMessage) in cases {
                let messagesField = messages.map { #", "messages":\#($0)"# } ?? ""
                let body = #"{"stream":\#(stream)\#(messagesField)}"#
                try await assertInvalidRequest(body, message: errorMessage)
            }
        }
    }

    func testRouterRejectsMalformedContentBeforeGeneration() async throws {
        let invalidContents = [
            "42", "true", #"{"type":"text","text":"object"}"#,
            #"[{"type":"text","text":"valid"},null]"#,
            #"[{"text":"missing type"}]"#, #"[{"type":42}]"#,
            #"[{"type":"text"}]"#, #"[{"type":"text","text":null}]"#, #"[{"type":"text","text":false}]"#
        ]

        for stream in [false, true] {
            for content in invalidContents {
                let body = """
                    {
                      "stream": \(stream),
                      "messages": [
                        {"role":"user","content":"Valid first message"},
                        {"role":"user","content":\(content)}
                      ]
                    }
                    """
                try await assertInvalidRequest(body, message: "Invalid content in message at index 1")
            }
        }
    }

    func testRouterStillRequiresConfiguredAPIKeyForArrayContent() async throws {
        let recorder = GenerationRecorder()
        let body = #"{"messages":[{"role":"user","content":[{"type":"text","text":"Authenticated request"}]}]}"#

        let denied = try await postCompletion(body, recorder: recorder, apiKey: "test-key")
        XCTAssertEqual(denied.status, .unauthorized)
        XCTAssertTrue(recorder.calls.isEmpty)

        let allowed = try await postCompletion(body, recorder: recorder, apiKey: "test-key", authorization: "Bearer test-key")
        XCTAssertEqual(allowed.status, .ok)
        XCTAssertEqual(recorder.calls.map { $0.map(\.content) }, [["Authenticated request"]])
    }

    private func assertInvalidRequest(
        _ body: String,
        message: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws {
        let recorder = GenerationRecorder()
        let response = try await postCompletion(body, recorder: recorder)

        XCTAssertEqual(response.status, .badRequest, body, file: file, line: line)
        XCTAssertEqual(response.headers[.contentType], "application/json", body, file: file, line: line)
        XCTAssertTrue(recorder.calls.isEmpty, body, file: file, line: line)
        let data = Data(response.body.readableBytesView)
        let payload = try JSONDecoder().decode([String: [String: String]].self, from: data)
        let expected = ["error": ["message": message, "type": "invalid_request_error"]]
        XCTAssertEqual(payload, expected, body, file: file, line: line)
    }

    private func postCompletion(
        _ body: String,
        recorder: GenerationRecorder,
        apiKey: String = "",
        authorization: String? = nil,
        repetitionPenalty: Float = GenerationConfig.default.repetitionPenalty
    ) async throws -> TestResponse {
        let router = ServerManager.makeRouter(
            configuration: ServerStartupConfiguration(apiKey: apiKey),
            modelState: { (.ready(modelId: "test-model"), nil) },
            loadConfig: { GenerationConfig(repetitionPenalty: repetitionPenalty) },
            generate: { messages, config in
                recorder.record(messages, config: config)
                return AsyncStream { $0.finish() }
            }
        )
        let app = Application(router: router)

        return try await app.test(.router) { client in
            var headers: HTTPFields = [.contentType: "application/json"]
            headers[.authorization] = authorization
            return try await client.executeRequest(
                uri: "/v1/chat/completions",
                method: .post,
                headers: headers,
                body: ByteBuffer(string: body)
            )
        }
    }

    private final class GenerationRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var recordedCalls: [[ChatMessage]] = []
        private var recordedPenalties: [Float] = []

        var calls: [[ChatMessage]] {
            lock.withLock { recordedCalls }
        }

        var penalties: [Float] {
            lock.withLock { recordedPenalties }
        }

        func record(_ messages: [ChatMessage], config: GenerationConfig) {
            lock.withLock {
                recordedCalls.append(messages)
                recordedPenalties.append(config.repetitionPenalty)
            }
        }
    }
}
