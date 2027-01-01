import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerResponseFormatTests: XCTestCase {
    private final class Recorder: @unchecked Sendable {
        private let lock = NSLock()
        private var recorded: [[ChatMessage]] = []
        private var cancelled = false
        func record(_ messages: [ChatMessage]) { lock.withLock { recorded.append(messages) } }
        func cancel() { lock.withLock { cancelled = true } }
        var calls: [[ChatMessage]] { lock.withLock { recorded } }
        var wasCancelled: Bool { lock.withLock { cancelled } }
    }

    private func post(_ fields: String, streaming: Bool, messages: String = #"[{"role":"user","content":"Hi"}]"#,
                      chunks: [String], keepOpen: Bool = false, recorder: Recorder) async throws -> TestResponse {
        let router = ServerManager.makeRouter(
            configuration: ServerStartupConfiguration(),
            modelState: { (.ready(modelId: "test"), nil) },
            loadConfig: { .default },
            generate: { messages, _ in
                recorder.record(messages)
                return AsyncStream { continuation in
                    let producer = Task {
                        for chunk in chunks {
                            guard !Task.isCancelled else { return }
                            continuation.yield(GenerationToken(text: chunk))
                        }
                        if keepOpen { try? await Task.sleep(nanoseconds: 2_000_000_000) }
                        if !Task.isCancelled { continuation.finish() }
                    }
                    continuation.onTermination = { reason in
                        if case .cancelled = reason { recorder.cancel() }
                        producer.cancel()
                    }
                }
            }
        )
        let body = #"{"messages":\#(messages),"stream":\#(streaming)\#(fields)}"#
        return try await Application(router: router).test(.router) { client in
            try await client.executeRequest(uri: "/v1/chat/completions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: body))
        }
    }

    private func content(_ response: TestResponse, streaming: Bool) throws -> String {
        let data = Data(response.body.readableBytesView)
        XCTAssertEqual(response.status, .ok)
        if !streaming {
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            let choice = try XCTUnwrap((obj["choices"] as? [[String: Any]])?.first)
            return try XCTUnwrap((choice["message"] as? [String: Any])?["content"] as? String)
        }
        let raw = String(decoding: data, as: UTF8.self)
        XCTAssertTrue(raw.hasSuffix("data: [DONE]\n\n"))
        var result = ""
        for event in raw.components(separatedBy: "\n\n") where event.hasPrefix("data: ") && event != "data: [DONE]" {
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(event.dropFirst(6).utf8)) as? [String: Any])
            let choice = try XCTUnwrap((obj["choices"] as? [[String: Any]])?.first)
            result += (choice["delta"] as? [String: Any])?["content"] as? String ?? ""
        }
        return result
    }

    func testPromptAndModeSelection() async throws {
        let cases: [(String, Bool)] = [
            ("", false), (#", "response_format":null"#, false),
            (#", "response_format":{"type":"text"}"#, false),
            (#", "response_format":{"type":"json_schema","json_schema":{}}"#, false),
            (#", "response_format":{"type":"other"}"#, false),
            (#", "response_format":{"type":"json_object"}"#, true)
        ]
        for stream in [false, true] {
            for (fields, enabled) in cases {
                for hasSystem in [false, true] {
                    let messages = hasSystem
                        ? #"[{"role":"system","content":"Rules"},{"role":"user","content":"Hi"}]"#
                        : #"[{"role":"user","content":"Hi"}]"#
                    let recorder = Recorder()
                    let response = try await post(fields, streaming: stream, messages: messages,
                        chunks: ["  hello ", "world  "], recorder: recorder)
                    let calls = recorder.calls
                    XCTAssertEqual(calls.count, 1)
                    let call = try XCTUnwrap(calls.first)
                    let expected = enabled
                        ? (hasSystem ? "Rules\n\n" + JSONModeSupport.instruction : JSONModeSupport.instruction)
                        : (hasSystem ? "Rules" : "Hi")
                    XCTAssertEqual(call.first?.content, expected)
                    XCTAssertEqual(call.count, enabled ? 2 : (hasSystem ? 2 : 1))
                    let expectedContent = enabled ? "hello world" : "  hello world  "
                    XCTAssertEqual(try content(response, streaming: stream), expectedContent)
                }
            }
        }
    }

    func testMalformedFormatsRejectedBeforeGeneration() async throws {
        let cases = [
            ("7", "response_format"), ("true", "response_format"), ("[]", "response_format"),
            (#"{}"#, "response_format.type"), (#"{"type":7}"#, "response_format.type"),
            (#"{"type":null}"#, "response_format.type")
        ]
        for stream in [false, true] {
            for (value, field) in cases {
                let recorder = Recorder()
                let response = try await post(#", "response_format":\#(value)"#, streaming: stream,
                    chunks: ["unused"], recorder: recorder)
                XCTAssertEqual(response.status, .badRequest, value)
                XCTAssertTrue(recorder.calls.isEmpty, value)
                let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(response.body.readableBytesView)) as? [String: Any])
                let error = try XCTUnwrap(obj["error"] as? [String: String])
                XCTAssertEqual(error["type"], "invalid_request_error")
                XCTAssertEqual(error["param"], field)
            }
        }
    }

    func testJSONCleanupAndStreamingBoundaries() async throws {
        let cases: [([String], String, String)] = [
            ([" {\"thought\":1}", "\n", "{\"answer\":", "2}"], "{\"answer\":2}", "{\"answer\":2}"),
            (["{\"value\":\"", "a", " b", " c", "\"}"], "{\"value\":\"a b c\"}", "{\"value\":\"a b c\"}"),
            (["```json\n", "{\"ok\":true}", "\n```"], "{\"ok\":true}", "```json\n{\"ok\":true}\n```"),
            (["{\"nested\":", "{\"x\":1}}"], "{\"nested\":{\"x\":1}}", "{\"nested\":{\"x\":1}}")
        ]
        for (chunks, complete, streamed) in cases {
            for stream in [false, true] {
                let recorder = Recorder()
                let response = try await post(#", "response_format":{"type":"json_object"}"#,
                    streaming: stream, chunks: chunks, recorder: recorder)
                XCTAssertEqual(try content(response, streaming: stream), stream ? streamed : complete)
            }
        }
        // Force the 32-token flush inside a string, preserving whitespace at the boundary.
        let chunks = ["{\"s\":\""] + Array(repeating: "a", count: 30) + [" ", "b\"}"]
        let response = try await post(#", "response_format":{"type":"json_object"}"#,
            streaming: true, chunks: chunks, recorder: Recorder())
        XCTAssertEqual(try content(response, streaming: true), "{\"s\":\"" + String(repeating: "a", count: 30) + " b\"}")
        // A short stream must flush on EOF.
        let short = try await post(#", "response_format":{"type":"json_object"}"#,
            streaming: true, chunks: ["  {\"ok\":true}  "], recorder: Recorder())
        XCTAssertEqual(try content(short, streaming: true), "{\"ok\":true}")
    }

    func testStopBeforeAndAfterOpeningFlushCancelsProducer() async throws {
        for stream in [false, true] {
            for chunks in [
                ["  {\"ok\":true}E", "NDignored"],
                ["{}", " ", "{\"ok\":true}E", "NDignored"]
            ] {
                let recorder = Recorder()
                let response = try await post(#", "response_format":{"type":"json_object"},"stop":"END""#,
                    streaming: stream, chunks: chunks, keepOpen: true, recorder: recorder)
                XCTAssertEqual(try content(response, streaming: stream), "{\"ok\":true}")
                XCTAssertTrue(recorder.wasCancelled)
            }
        }
    }

    func testRawOpeningDeterminesFlushBeforeStopPrefix() async throws {
        // The third raw chunk triggers a flush. The leading object is dropped,
        // and the remaining opening brace is withheld as a possible stop.
        for stream in [false, true] {
            let recorder = Recorder()
            let response = try await post(#", "response_format":{"type":"json_object"},"stop":"{STOP""#,
                streaming: stream, chunks: ["{}", " ", "{", "STOP"], keepOpen: true, recorder: recorder)
            XCTAssertEqual(try content(response, streaming: stream), stream ? "" : "{}")
            XCTAssertTrue(recorder.wasCancelled)
        }
    }

    func testWhitespaceOnlyOpeningRetainsStopPrefixAtThreshold() async throws {
        let recorder = Recorder()
        let chunks = Array(repeating: " ", count: 31) + ["\n", "ENDignored"]
        let response = try await post(#", "response_format":{"type":"json_object"},"stop":"\nEND""#,
            streaming: true, chunks: chunks, keepOpen: true, recorder: recorder)
        XCTAssertEqual(try content(response, streaming: true), "")
        XCTAssertTrue(recorder.wasCancelled)
    }
}
