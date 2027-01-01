import Foundation
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerFinishReasonTests: XCTestCase {
    private func post(stream: Bool, length: Bool, stop: Bool = false) async throws -> TestResponse {
        let router = ServerManager.makeRouter(
            configuration: .init(),
            modelState: { (.ready(modelId: "test"), nil) },
            loadConfig: { .default },
            generate: { _, _ in
                AsyncStream { continuation in
                    continuation.yield(GenerationToken(text: "hello"))
                    if stop {
                        continuation.yield(GenerationToken(text: "EN"))
                        if length { continuation.yield(GenerationToken(text: "", finishReason: .length)) }
                        continuation.yield(GenerationToken(text: "Dignored"))
                    } else if length {
                        continuation.yield(GenerationToken(text: "", finishReason: .length))
                    }
                    continuation.finish()
                }
            }
        )
        let stopField = stop ? #","stop":"END""# : ""
        let body = #"{"messages":[{"role":"user","content":"hi"}],"stream":\#(stream)\#(stopField)}"#
        return try await Application(router: router).test(.router) { client in
            try await client.executeRequest(uri: "/v1/chat/completions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: body))
        }
    }

    func testOrdinaryFinishReasonsOnHTTPRoute() async throws {
        for stream in [false, true] {
            for (length, stop, expected) in [(false, false, "stop"), (true, false, "length"), (true, true, "stop")] {
                let response = try await post(stream: stream, length: length, stop: stop)
                XCTAssertEqual(response.status, .ok)
                let data = Data(response.body.readableBytesView)
                if stream {
                    let events = String(decoding: data, as: UTF8.self)
                        .components(separatedBy: "\n\n").filter { !$0.isEmpty }
                    XCTAssertEqual(events.last, "data: [DONE]")
                    var reasons: [String] = []
                    var text = ""
                    for event in events.dropLast() {
                        XCTAssertTrue(event.hasPrefix("data: "))
                        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(event.dropFirst(6).utf8)) as? [String: Any])
                        let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                        if let reason = choice["finish_reason"] as? String { reasons.append(reason) }
                        text += (choice["delta"] as? [String: Any])?["content"] as? String ?? ""
                    }
                    XCTAssertEqual(reasons, [expected])
                    let terminal = try XCTUnwrap(events.dropLast().last)
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(terminal.dropFirst(6).utf8)) as? [String: Any])
                    XCTAssertEqual((json["choices"] as? [[String: Any]])?.first?["finish_reason"] as? String, expected)
                    XCTAssertEqual(text, "hello")
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                    XCTAssertEqual(choice["finish_reason"] as? String, expected)
                    XCTAssertEqual((choice["message"] as? [String: Any])?["content"] as? String, "hello")
                }
            }
        }
    }
}
