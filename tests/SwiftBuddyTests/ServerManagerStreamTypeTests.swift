import Foundation
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerStreamTypeTests: XCTestCase {
    private final class Calls: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func record() { lock.withLock { count += 1 } }
        var total: Int { lock.withLock { count } }
    }

    // The CLI's ChatCompletionRequest declares stream as Bool?.
    private struct CLIStream: Decodable {
        let stream: Bool?
    }

    private func post(streamLiteral: String?, calls: Calls) async throws -> TestResponse {
        let field = streamLiteral.map { #","stream":\#($0)"# } ?? ""
        let body = Data(#"{"messages":[{"role":"user","content":"hello"}]\#(field)}"#.utf8)
        let router = ServerManager.makeRouter(
            configuration: .init(),
            modelState: { (.ready(modelId: "test"), nil) },
            loadConfig: { .default },
            generate: { _, _ in
                calls.record()
                return AsyncStream { stream in
                    stream.yield(GenerationToken(text: "hello"))
                    stream.finish()
                }
            }
        )
        return try await Application(router: router).test(.router) { client in
            try await client.executeRequest(uri: "/v1/chat/completions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body))
        }
    }

    func testOmittedNullAndBooleanStreamOptions() async throws {
        let cases: [(String?, Bool)] = [(nil, false), ("null", false), ("false", false), ("true", true)]
        for (literal, streaming) in cases {
            let calls = Calls()
            let response = try await post(streamLiteral: literal, calls: calls)
            XCTAssertEqual(response.status, .ok, literal ?? "omitted")
            XCTAssertEqual(calls.total, 1)
            XCTAssertEqual(response.headers[.contentType],
                streaming ? "text/event-stream; charset=utf-8" : "application/json")
            let body = Data(response.body.readableBytesView)
            if streaming {
                let events = String(decoding: body, as: UTF8.self)
                XCTAssertTrue(events.contains("data: [DONE]"))
                XCTAssertTrue(events.contains("hello"))
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                XCTAssertEqual((choice["message"] as? [String: Any])?["content"] as? String, "hello")
            }
        }
    }

    func testInvalidStreamTypesMatchCLIDecodingErrorBeforeGeneration() async throws {
        // Raw literals preserve JSON numbers independently of NSNumber bridging.
        for literal in ["0", "1", "2", "0.0", "1.5", "-1", #""true""#, "[]", "{}"] {
            let input = Data(#"{"stream":\#(literal)}"#.utf8)
            let expected: String
            do {
                _ = try JSONDecoder().decode(CLIStream.self, from: input)
                XCTFail("CLI stream decoder unexpectedly accepted \(literal)")
                continue
            } catch DecodingError.typeMismatch(_, let context) {
                XCTAssertEqual(context.codingPath.map(\.stringValue), ["stream"])
                expected = "Invalid type for 'stream': \(context.debugDescription)"
            }
            let calls = Calls()
            let response = try await post(streamLiteral: literal, calls: calls)
            XCTAssertEqual(response.status, .badRequest, literal)
            XCTAssertEqual(response.headers[.contentType], "application/json")
            XCTAssertEqual(calls.total, 0, literal)
            let json = try XCTUnwrap(JSONSerialization.jsonObject(
                with: Data(response.body.readableBytesView)) as? [String: Any])
            let error = try XCTUnwrap(json["error"] as? [String: Any])
            XCTAssertEqual(error["type"] as? String, "invalid_request_error")
            XCTAssertEqual(error["param"] as? String, "stream")
            XCTAssertEqual(error["message"] as? String, expected, literal)
        }
    }
}
