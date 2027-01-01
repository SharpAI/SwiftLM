import Foundation
import Hummingbird
import HummingbirdTesting
import MLXInferenceCore
import MLXLMCommon
import NIOCore
import XCTest
@testable import SwiftBuddy

final class ServerManagerToolCallsTests: XCTestCase {
    private final class Recorder: @unchecked Sendable {
        private let lock = NSLock()
        private var recorded: [[ChatMessage]] = []
        private var schemas: [[[String: any Sendable]]?] = []
        func record(_ messages: [ChatMessage], tools: [[String: any Sendable]]?) {
            lock.withLock {
                recorded.append(messages)
                schemas.append(tools)
            }
        }
        var calls: [[ChatMessage]] { lock.withLock { recorded } }
        var toolSchemas: [[[String: any Sendable]]?] { lock.withLock { schemas } }
    }

    private func post(_ body: Data, recorder: Recorder, fixture: [GenerationToken]? = nil) async throws -> TestResponse {
        let router = ServerManager.makeRouter(
            configuration: .init(),
            modelState: { (.ready(modelId: "test"), nil) },
            loadConfig: { .default },
            generate: { _, _ in AsyncStream { $0.finish() } },
            generateWithTools: { messages, _, tools, _ in
                recorder.record(messages, tools: tools)
                return AsyncStream { stream in
                    if let fixture {
                        for token in fixture { stream.yield(token) }
                        stream.finish()
                        return
                    }
                    if messages.last?.role == .tool {
                        stream.yield(GenerationToken(text: "done"))
                    } else {
                        stream.yield(GenerationToken(text: "before "))
                        stream.yield(GenerationToken(text: "", toolCall: .init(id: "call_1", function: .init(name: "weather", arguments: #"{"city":"Paris"}"#))))
                        stream.yield(GenerationToken(text: "", toolCall: .init(id: "call_2", function: .init(name: "clock", arguments: "{}"))))
                    }
                    stream.finish()
                }
            }
        )
        return try await Application(router: router).test(.router) { client in
            try await client.executeRequest(uri: "/v1/chat/completions", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(bytes: body))
        }
    }

    private let tools: [[String: Any]] = [
        ["type": "function", "function": ["name": "weather", "parameters": ["type": "object"]]],
        ["type": "function", "function": ["name": "clock"]]
    ]

    func testCompleteAndStreamReplayReturnedIDsIntoTemplate() async throws {
        for streaming in [false, true] {
            let recorder = Recorder()
            let user: [String: Any] = ["role": "user", "content": "weather"]
            let request: [String: Any] = ["messages": [user], "tools": tools, "stream": streaming]
            let response = try await post(JSONSerialization.data(withJSONObject: request), recorder: recorder)
            XCTAssertEqual(response.status, .ok)
            let offered = try XCTUnwrap(recorder.toolSchemas.first ?? nil)
            let functions = try offered.map { try XCTUnwrap($0["function"] as? [String: any Sendable]) }
            XCTAssertEqual(functions.compactMap { $0["name"] as? String }, ["weather", "clock"])
            XCTAssertEqual((functions[0]["parameters"] as? [String: any Sendable])?["type"] as? String, "object")
            XCTAssertNil(functions[1]["parameters"])
            let bytes = Data(response.body.readableBytesView)
            let calls: [[String: Any]]
            if streaming {
                let events = String(decoding: bytes, as: UTF8.self).components(separatedBy: "\n\n")
                XCTAssertTrue(events.contains("data: [DONE]"))
                let chunks = try events.filter { $0.hasPrefix("data: {") }.map {
                    try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.dropFirst(6).utf8)) as? [String: Any])
                }
                let choices = try chunks.map { try XCTUnwrap(($0["choices"] as? [[String: Any]])?.first) }
                XCTAssertEqual(choices.last?["finish_reason"] as? String, "tool_calls")
                XCTAssertEqual(choices.compactMap { ($0["delta"] as? [String: Any])?["role"] as? String }, ["assistant"])
                calls = choices.flatMap { choice -> [[String: Any]] in
                    (choice["delta"] as? [String: Any])?["tool_calls"] as? [[String: Any]] ?? []
                }
                XCTAssertEqual(calls.compactMap { $0["index"] as? Int }, [0, 1])
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
                calls = try XCTUnwrap((choice["message"] as? [String: Any])?["tool_calls"] as? [[String: Any]])
            }
            XCTAssertEqual(calls.compactMap { $0["id"] as? String }, ["call_1", "call_2"])
            // Replay a tool-only assistant turn and named results using IDs from the response.
            let history: [[String: Any]] = [
                user, ["role": "assistant", "content": NSNull(), "tool_calls": calls],
                ["role": "tool", "content": "sunny", "tool_call_id": try XCTUnwrap(calls[0]["id"]), "name": "weather"],
                ["role": "tool", "content": "noon", "tool_call_id": try XCTUnwrap(calls[1]["id"]), "name": "clock"]
            ]
            let follow = try await post(JSONSerialization.data(withJSONObject: ["messages": history, "stream": streaming]), recorder: recorder)
            XCTAssertEqual(follow.status, .ok)
            XCTAssertEqual(recorder.toolSchemas.count, 2)
            XCTAssertNil(recorder.toolSchemas[1])
            let followBytes = Data(follow.body.readableBytesView)
            if streaming {
                let events = String(decoding: followBytes, as: UTF8.self).components(separatedBy: "\n\n")
                XCTAssertTrue(events.contains("data: [DONE]"))
                let choices = try events.filter { $0.hasPrefix("data: {") }.map { event in
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(event.dropFirst(6).utf8)) as? [String: Any])
                    return try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                }
                let deltas = choices.compactMap { $0["delta"] as? [String: Any] }
                XCTAssertEqual(deltas.compactMap { $0["content"] as? String }.joined(), "done")
                XCTAssertEqual(deltas.compactMap { $0["role"] as? String }, ["assistant"])
                XCTAssertEqual(choices.last?["finish_reason"] as? String, "stop")
            } else {
                let json = try XCTUnwrap(JSONSerialization.jsonObject(with: followBytes) as? [String: Any])
                let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                let message = try XCTUnwrap(choice["message"] as? [String: Any])
                XCTAssertEqual(message["role"] as? String, "assistant")
                XCTAssertEqual(message["content"] as? String, "done")
                XCTAssertEqual(choice["finish_reason"] as? String, "stop")
            }
            let messages = try XCTUnwrap(recorder.calls.last)
            let generator = DefaultMessageGenerator()
            let assistant = generator.generate(message: try messages[1].buddyChatMessage())
            let mappedCalls = try XCTUnwrap(assistant["tool_calls"] as? [[String: any Sendable]])
            XCTAssertEqual(mappedCalls.compactMap { $0["id"] as? String }, ["call_1", "call_2"])
            let result = generator.generate(message: try messages[2].buddyChatMessage())
            XCTAssertEqual(result["tool_call_id"] as? String, "call_1")
            XCTAssertEqual(result["name"] as? String, "weather")
            XCTAssertEqual(result["content"] as? String, "sunny")
            let second = generator.generate(message: try messages[3].buddyChatMessage())
            XCTAssertEqual(second["tool_call_id"] as? String, "call_2")
            XCTAssertEqual(second["name"] as? String, "clock")
            let firstFunction = try XCTUnwrap(mappedCalls[0]["function"] as? [String: any Sendable])
            XCTAssertEqual(firstFunction["name"] as? String, "weather")
            XCTAssertEqual((firstFunction["arguments"] as? [String: any Sendable])?["city"] as? String, "Paris")
            let secondFunction = try XCTUnwrap(mappedCalls[1]["function"] as? [String: any Sendable])
            XCTAssertEqual(secondFunction["name"] as? String, "clock")
            XCTAssertTrue((try XCTUnwrap(secondFunction["arguments"] as? [String: any Sendable])).isEmpty)
            XCTAssertEqual(second["content"] as? String, "noon")
        }
    }

    func testChoiceAndInvalidRequests() async throws {
        for streaming in [false, true] {
            for choice: Any in ["none", ["type": "function", "function": ["name": "clock"]]] {
                let recorder = Recorder()
                let body: [String: Any] = ["messages": [["role": "other", "content": "Hi"]],
                    "tools": tools, "tool_choice": choice, "stream": streaming]
                let response = try await post(JSONSerialization.data(withJSONObject: body), recorder: recorder)
                XCTAssertEqual(response.status, .ok)
                let text = String(decoding: response.body.readableBytesView, as: UTF8.self)
                XCTAssertFalse(text.contains("call_1"))
                if choice as? String == "none" { XCTAssertFalse(text.contains("call_2")) }
                else { XCTAssertTrue(text.contains("call_2")) }
                XCTAssertEqual(recorder.calls.first?.first?.role, .user)
                let offered = recorder.toolSchemas.first ?? nil
                let names = offered?.compactMap { ($0["function"] as? [String: any Sendable])?["name"] as? String }
                if choice as? String == "none" { XCTAssertNil(names) }
                else { XCTAssertEqual(names, ["clock"]) }
            }
            for invalid: [String: Any] in [
                ["messages": [["content": "missing role"]]],
                ["messages": [["role": 4]]],
                ["messages": [["role": "assistant", "tool_calls": [42]]]],
                ["messages": [], "tools": tools, "tool_choice": ["type": "function", "function": ["name": "missing"]]],
                ["messages": [], "tool_choice": "invalid"]
            ] {
                let recorder = Recorder()
                var body = invalid
                body["stream"] = streaming
                let response = try await post(JSONSerialization.data(withJSONObject: body), recorder: recorder)
                XCTAssertEqual(response.status, .badRequest)
                XCTAssertTrue(recorder.calls.isEmpty)
            }
        }
    }
    func testLengthWinsOverToolCallsAndStopBoundaries() async throws {
        let call = BuddyToolCall(id: "call_boundary", function: .init(name: "weather", arguments: "{}"))
        let fixture = [
            GenerationToken(text: "ab"),
            GenerationToken(text: "", toolCall: call),
            GenerationToken(text: "cZ"),
            GenerationToken(text: "", finishReason: .length)
        ]
        for streaming in [false, true] {
            for allowed in [false, true] {
                let choice: Any = allowed ? "auto" : "none"
                let body: [String: Any] = [
                    "messages": [["role": "user", "content": "Hi"]],
                    "tools": tools, "tool_choice": choice, "stop": "abc", "stream": streaming
                ]
                let response = try await post(JSONSerialization.data(withJSONObject: body), recorder: Recorder(), fixture: fixture)
                XCTAssertEqual(response.status, .ok)
                let bytes = Data(response.body.readableBytesView)
                if streaming {
                    let events = String(decoding: bytes, as: UTF8.self).components(separatedBy: "\n\n")
                    let choices = try events.filter { $0.hasPrefix("data: {") }.map { event in
                        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(event.dropFirst(6).utf8)) as? [String: Any])
                        return try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                    }
                    let deltas = choices.compactMap { $0["delta"] as? [String: Any] }
                    XCTAssertEqual(deltas.compactMap { $0["content"] as? String }.joined(), allowed ? "abcZ" : "")
                    XCTAssertEqual(deltas.filter { $0["tool_calls"] != nil }.count, allowed ? 1 : 0)
                    XCTAssertEqual(choices.last?["finish_reason"] as? String, allowed ? "length" : "stop")
                } else {
                    let json = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
                    let choice = try XCTUnwrap((json["choices"] as? [[String: Any]])?.first)
                    let message = try XCTUnwrap(choice["message"] as? [String: Any])
                    XCTAssertEqual(message["content"] as? String, allowed ? "abcZ" : "")
                    XCTAssertEqual(message["tool_calls"] != nil, allowed)
                    XCTAssertEqual(choice["finish_reason"] as? String, allowed ? "length" : "stop")
                }
            }
        }
    }

    func testGemmaThinkingPrecedence() {
        XCTAssertTrue(BuddyThinkingRequest(topLevel: nil, kwarg: nil).resolve(serverFlag: false, gemma4: true, hasTools: true))
        XCTAssertFalse(BuddyThinkingRequest(topLevel: false, kwarg: true).resolve(serverFlag: true, gemma4: true, hasTools: true))
        XCTAssertFalse(BuddyThinkingRequest(topLevel: nil, kwarg: false).resolve(serverFlag: true, gemma4: true, hasTools: true))
        XCTAssertFalse(BuddyThinkingRequest(topLevel: nil, kwarg: nil).resolve(serverFlag: false, gemma4: true, hasTools: false))
        XCTAssertTrue(BuddyThinkingRequest(topLevel: nil, kwarg: nil).resolve(serverFlag: true, gemma4: false, hasTools: true))
    }

}
