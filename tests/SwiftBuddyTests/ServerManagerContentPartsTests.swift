import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerContentPartsTests: XCTestCase {
    func testRouterAppliesGenerationOptionsInBothResponseModes() async throws {
        let defaults = GenerationConfig(maxTokens: 123, temperature: 0.7, topP: 0.8,
                                        topK: 17, minP: 0.12, seed: 42)
        for stream in [false, true] {
            let cases: [(String, Int, Float, Float, Int, Float, UInt64?)] = [
                ("", 123, 0.7, 0.8, 17, 0.12, 42),
                (#", "temperature":null,"top_p":null,"top_k":null,"min_p":null,"max_tokens":null,"max_completion_tokens":null,"seed":null"#, 123, 0.7, 0.8, 17, 0.12, 42),
                (#", "temperature":0,"top_p":0,"top_k":0,"min_p":0,"max_completion_tokens":0,"seed":0"#, 0, 0, 0, 0, 0, 0),
                (#", "min_p":1"#, 123, 0.7, 0.8, 17, 1, 42),
                (#", "max_tokens":7,"max_completion_tokens":9,"seed":-1,"top_k":3,"min_p":0.25"#, 7, 0.7, 0.8, 3, 0.25, UInt64.max),
                (#", "max_tokens":null,"max_completion_tokens":9,"seed":-9223372036854775808"#, 9, 0.7, 0.8, 17, 0.12, UInt64(1) << 63)
            ]
            for (fields, limit, temperature, topP, topK, minP, seed) in cases {
                let recorder = GenerationRecorder()
                let body = #"{"stream":\#(stream),"messages":[{"role":"user","content":"Hi"}]\#(fields)}"#
                let response = try await postCompletion(body, recorder: recorder, defaults: defaults)
                XCTAssertEqual(response.status, .ok, body)
                let config = try XCTUnwrap(recorder.configs.first, body)
                XCTAssertEqual(recorder.configs.count, 1, body)
                XCTAssertEqual(config.maxTokens, limit, body)
                XCTAssertEqual(config.temperature, temperature, accuracy: 0.0001, body)
                XCTAssertEqual(config.topP, topP, accuracy: 0.0001, body)
                XCTAssertEqual(config.topK, topK, body)
                XCTAssertEqual(config.minP, minP, accuracy: 0.0001, body)
                XCTAssertEqual(config.seed, seed, body)
            }
        }
    }

    func testRouterRejectsMalformedGenerationOptionsBeforeGeneration() async throws {
        for stream in [false, true] {
            for field in ["temperature", "top_p", "max_tokens", "max_completion_tokens", "top_k", "min_p", "seed"] {
                let invalid = ["true", "false", #""1""#, "[]", "{}", "1e100"]
                for value in invalid {
                    let body = #"{"stream":\#(stream),"messages":[],"\#(field)":\#(value)}"#
                    try await assertInvalidRequest(body, message: "Invalid value for '\(field)'")
                }
            }
            for field in ["max_tokens", "max_completion_tokens", "top_k", "seed"] {
                let body = #"{"stream":\#(stream),"messages":[],"\#(field)":1.5}"#
                try await assertInvalidRequest(body, message: "Invalid value for '\(field)'")
            }
            let shadowed = #"{"stream":\#(stream),"messages":[],"max_tokens":2,"max_completion_tokens":false}"#
            try await assertInvalidRequest(shadowed, message: "Invalid value for 'max_completion_tokens'")
            for value in ["-0.1", "-0.00000001", "1.00000001", "1.1"] {
                let body = #"{"stream":\#(stream),"messages":[],"min_p":\#(value)}"#
                try await assertInvalidRequest(body, message: "Invalid value for 'min_p'")
            }
        }
    }

    func testRouterKeepsRepetitionPenaltySeparateFromOpenAIPenalties() async throws {
        let cases: [(fields: String, expected: Float)] = [
            ("", 1.27),
            (#", "frequency_penalty": 0"#, 1.27),
            (#", "frequency_penalty": 0.7, "presence_penalty": 0.4"#, 1.27),
            (#", "repetition_penalty": null"#, 1.27),
            (#", "repetition_penalty": 0"#, 0),
            (#", "repetition_penalty": 1"#, 1),
            (#", "repetition_penalty": -1"#, -1),
            (#", "repetition_penalty": 0.5"#, 0.5),
            (#", "repetition_penalty": 1e100"#, .infinity),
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
                let actual = try XCTUnwrap(penalties.first)
                if expected.isFinite {
                    XCTAssertEqual(actual, expected, accuracy: 1e-4, body)
                } else {
                    XCTAssertEqual(actual, expected, body)
                }
            }
        }
    }

    func testRouterRejectsInvalidRepetitionPenaltyBeforeGeneration() async throws {
        // Decode with the CLI's optional Double type to obtain Foundation's exact
        // debug description for each JSON type on the current OS.
        struct CLIOption: Decodable {
            let repetition_penalty: Double?
        }
        for stream in [false, true] {
            for value in ["true", "false", #""1.2""#, "[]", "{}"] {
                let body = #"{"stream":\#(stream),"messages":[{"role":"user","content":"Hi"}],"repetition_penalty":\#(value)}"#
                let debugDescription: String
                do {
                    _ = try JSONDecoder().decode(CLIOption.self, from: Data(body.utf8))
                    XCTFail("Expected CLI decoding to reject \(value)")
                    continue
                } catch DecodingError.typeMismatch(_, let context) {
                    XCTAssertEqual(context.codingPath.last?.stringValue, "repetition_penalty")
                    debugDescription = context.debugDescription
                }
                let recorder = GenerationRecorder()
                let response = try await postCompletion(body, recorder: recorder)
                XCTAssertEqual(response.status, .badRequest, body)
                XCTAssertEqual(response.headers[.contentType], "application/json", body)
                XCTAssertTrue(recorder.calls.isEmpty, body)
                let payload = try JSONDecoder().decode([String: [String: String]].self,
                    from: Data(response.body.readableBytesView))
                XCTAssertEqual(payload, ["error": [
                    "message": "Invalid type for 'repetition_penalty': \(debugDescription)",
                    "type": "invalid_request_error", "param": "repetition_penalty"
                ]], body)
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
        repetitionPenalty: Float = GenerationConfig.default.repetitionPenalty,
        defaults: GenerationConfig? = nil
    ) async throws -> TestResponse {
        let router = ServerManager.makeRouter(
            configuration: ServerStartupConfiguration(apiKey: apiKey),
            modelState: { (.ready(modelId: "test-model"), nil) },
            loadConfig: { defaults ?? GenerationConfig(repetitionPenalty: repetitionPenalty) },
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
        private var recordedConfigs: [GenerationConfig] = []

        var calls: [[ChatMessage]] {
            lock.withLock { recordedCalls }
        }

        var penalties: [Float] {
            lock.withLock { recordedConfigs.map(\.repetitionPenalty) }
        }

        var configs: [GenerationConfig] {
            lock.withLock { recordedConfigs }
        }

        func record(_ messages: [ChatMessage], config: GenerationConfig) {
            lock.withLock {
                recordedCalls.append(messages)
                recordedConfigs.append(config)
            }
        }
    }
}
