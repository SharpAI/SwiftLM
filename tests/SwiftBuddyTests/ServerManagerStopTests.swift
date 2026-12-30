import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerStopTests: XCTestCase {
    private final class Probe: @unchecked Sendable {
        private let lock = NSLock()
        private var calls = 0
        private var cancelled = false
        func called() { lock.withLock { calls += 1 } }
        func markCancelled() { lock.withLock { cancelled = true } }
        var count: Int { lock.withLock { calls } }
        var wasCancelled: Bool { lock.withLock { cancelled } }
    }

    private func post(_ fields: String, streaming: Bool, chunks: [String], keepOpen: Bool = false, probe: Probe) async throws -> TestResponse {
        let router = ServerManager.makeRouter(
            configuration: ServerStartupConfiguration(),
            modelState: { (.ready(modelId: "test"), nil) },
            loadConfig: { .default },
            generate: { _, _ in
                probe.called()
                return AsyncStream { continuation in
                    let producer = Task {
                        for chunk in chunks {
                            guard !Task.isCancelled else { break }
                            continuation.yield(GenerationToken(text: chunk))
                        }
                        if keepOpen {
                            // Keep the stream alive until cancellation, with a bounded fallback.
                            try? await Task.sleep(nanoseconds: 2_000_000_000)
                            if !Task.isCancelled { continuation.yield(GenerationToken(text: "never")) }
                        }
                        if !Task.isCancelled { continuation.finish() }
                    }
                    continuation.onTermination = { termination in
                        if case .cancelled = termination { probe.markCancelled() }
                        producer.cancel()
                    }
                }
            }
        )
        let app = Application(router: router)
        let body = #"{"messages":[],"stream":\#(streaming)\#(fields)}"#
        return try await app.test(.router) { client in
            try await client.executeRequest(
                uri: "/v1/chat/completions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: body)
            )
        }
    }

    private func content(_ response: TestResponse, streaming: Bool, stopped: Bool) throws -> String {
        let data = Data(response.body.readableBytesView)
        if !streaming {
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            let choices = try XCTUnwrap(obj["choices"] as? [[String: Any]])
            let choice = try XCTUnwrap(choices.first)
            XCTAssertEqual(choice["finish_reason"] as? String, "stop")
            return try XCTUnwrap((choice["message"] as? [String: Any])?["content"] as? String)
        }
        let raw = String(decoding: data, as: UTF8.self)
        XCTAssertTrue(raw.hasSuffix("data: [DONE]\n\n"))
        var result = ""
        var stopCount = 0
        for event in raw.components(separatedBy: "\n\n") where event.hasPrefix("data: ") && event != "data: [DONE]" {
            let payload = Data(event.dropFirst(6).utf8)
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: payload) as? [String: Any])
            let choices = try XCTUnwrap(obj["choices"] as? [[String: Any]])
            let choice = try XCTUnwrap(choices.first)
            if choice["finish_reason"] as? String == "stop" { stopCount += 1 }
            result += (choice["delta"] as? [String: Any])?["content"] as? String ?? ""
        }
        XCTAssertEqual(stopCount, stopped ? 1 : 0)
        return result
    }

    func testStopShapesAndChunkBoundaries() async throws {
        let cases: [(String, [String], String, Bool)] = [
            (#", "stop":"END""#, ["abE", "NDtail"], "ab", true),
            (#", "stop":["later","X"]"#, ["abXlater"], "ab", true),
            (#", "stop":["", "終é"]"#, ["東京終e", "\u{301}tail"], "東京", true),
            (#", "stop":"\r\nUser:""#, ["answer\r", "\nUs", "er:tail"], "answer", true),
            (#", "stop":"END""#, ["answerE", "N"], "answerEN", false),
            ("", ["hello", " world"], "hello world", false),
            ("", ["hello<turn", "|>tail"], "hello", true),
            (#", "stop":"X""#, ["a<|tool_response|>tail"], "a", true),
            (#", "stop":null"#, ["hello", " world"], "hello world", false),
            (#", "stop":[]"#, ["hello"], "hello", false),
            (#", "stop":[""]"#, ["hello"], "hello", false),
            (#", "stop":"""#, ["hello"], "hello", false),
            (#", "stop":"X""#, ["Xafter"], "", true)
        ]
        for streaming in [false, true] {
            for (fields, chunks, expected, stopped) in cases {
                let probe = Probe()
                let response = try await post(fields, streaming: streaming, chunks: chunks, keepOpen: stopped, probe: probe)
                XCTAssertEqual(response.status, .ok, fields)
                XCTAssertEqual(probe.count, 1, fields)
                XCTAssertEqual(try content(response, streaming: streaming, stopped: stopped), expected, fields)
                if stopped { XCTAssertTrue(probe.wasCancelled, fields) }
            }
        }
    }

    func testInvalidStopRejectedBeforeGeneration() async throws {
        for streaming in [false, true] {
            for value in ["true", "42", "{}", #"["ok",null]"#, #"["ok",2]"#, #"[["x"]]"#] {
                let probe = Probe()
                let response = try await post(#", "stop":\#(value)"#, streaming: streaming, chunks: ["unused"], probe: probe)
                XCTAssertEqual(response.status, .badRequest, value)
                XCTAssertEqual(probe.count, 0, value)
                let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(response.body.readableBytesView)) as? [String: Any])
                let error = try XCTUnwrap(obj["error"] as? [String: String])
                XCTAssertEqual(error["message"], "Invalid value for 'stop'")
                XCTAssertEqual(error["type"], "invalid_request_error")
            }
        }
    }
}
