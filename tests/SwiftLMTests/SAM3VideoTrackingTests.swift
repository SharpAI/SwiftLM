import Foundation
import Darwin
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import ImageIO
import NIOCore
import XCTest
@testable import SwiftLM

final class SAM3VideoTrackingTests: XCTestCase {
    private static let jpeg =
        "/9j//gAQTGF2YzYyLjI4LjEwMAD/2wBDAAgEBAQEBAUFBQUFBQYGBgYGBgYGBgYGBgYHBwcICAgHBwcGBgcHCAgICAkJCQgICAgJ"
        + "CQoKCgwMCwsODg4RERT/xABMAAEBAAAAAAAAAAAAAAAAAAAABAEBAQAAAAAAAAAAAAAAAAAAAAYQAQAAAAAAAAAAAAAAAAAAAAAR"
        + "AQAAAAAAAAAAAAAAAAAAAAD/wAARCAAEAAgDARIAAhIAAxIA/9oADAMBAAIRAxEAPwCMVQmR/9k="

    private func input() throws -> SAM3VideoInput {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        return SAM3VideoInput(trackID: "review-1", startFrame: 7, endFrame: 9,
                              keyframeBox: [1, 0, 4, 3], frames: (7...9).map {
            // A JPEG COM segment after SOI makes each valid frame distinguishable.
            let distinctJPEG = Data(jpeg.prefix(2)) + Data([0xff, 0xfe, 0x00, 0x03, UInt8($0)]) + Data(jpeg.dropFirst(2))
            return SAM3VideoFrameInput(frameIndex: $0, width: 8, height: 4, jpeg: distinctJPEG)
        })
    }

    private func body() throws -> [String: Any] {
        let image: [String: Any] = ["mime_type": "image/jpeg", "width": 8, "height": 4, "base64": Self.jpeg]
        return [
            "model": "sam3", "track_id": "review-1", "start_frame": 7, "end_frame": 9,
            "keyframe": ["frame_index": 7, "bbox_xyxy": [1, 0, 4, 3]] as [String: Any],
            "frames": (7...9).map { ["frame_index": $0, "image": image] as [String: Any] },
        ]
    }

    private func request(_ path: String, method: HTTPRequest.Method, body: [String: Any]? = nil,
                         service: SAM3TextService? = nil) async throws -> TestResponse {
        let router = Router(context: BasicRequestContext.self)
        VisionSegmentation.register(on: router, service: VisionSegmentationService(inference: nil), sam3Service: service)
        let data = try body.map { try JSONSerialization.data(withJSONObject: $0) }
        return try await Application(router: router).test(.router) { client in
            try await client.executeRequest(uri: path, method: method,
                                            headers: [.contentType: "application/json"],
                                            body: data.map { ByteBuffer(bytes: $0) })
        }
    }

    private func json(_ response: TestResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(response.body.readableBytesView)) as? [String: Any])
    }

    func testProductionTransportThroughRouterAndLoopback() async throws {
        let native = VideoNativeFixture()
        let router = Router(context: BasicRequestContext.self)
        router.get("/health") { _, _ in VideoNativeFixture.health }
        router.post("/track/new") { _, _ in #"{"id":"session-1"}"# }
        router.post("/track/instances") { _, _ in #"{"instance_id":7}"# }
        router.post("/track/frame") { _, _ in
            await native.nextFrameJSON()
        }
        router.post("/track/reset") { _, _ in "{}" }
        let ports = AsyncStream<Int>.makeStream()
        let app = Application(router: router, configuration: .init(address: .hostname("127.0.0.1", port: 0)),
                              onServerRunning: { channel in
            if let port = channel.localAddress?.port { ports.continuation.yield(port) }
            ports.continuation.finish()
        })
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                defer { ports.continuation.finish() }
                try await app.run()
            }
            defer { group.cancelAll() }
            var iterator = ports.stream.makeAsyncIterator()
            let startedPort = await iterator.next()
            let port = try XCTUnwrap(startedPort)
            let service = try XCTUnwrap(SAM3TextService(serverURL: "http://127.0.0.1:\(port)"))
            let capabilities = try await request("/v1/vision/capabilities", method: .get, service: service)
            XCTAssertEqual(capabilities.status, .ok)
            let models = try XCTUnwrap(try json(capabilities)["segmentation"] as? [[String: Any]])
            let sam3 = try XCTUnwrap(models.first { $0["model"] as? String == "sam3" })
            let video = try XCTUnwrap(sam3["video_tracking"] as? [String: Any])
            XCTAssertEqual(video["endpoint"] as? String, "/v1/vision/track")
            XCTAssertEqual(video["direction"] as? String, "forward")
            XCTAssertEqual(video["max_frames"] as? Int, 16)
            XCTAssertEqual(video["max_image_bytes"] as? Int, 8 * 1024 * 1024)
            XCTAssertEqual(video["max_pixels"] as? Int, 4_194_304)
            XCTAssertEqual(video["max_total_pixels"] as? Int, 16_777_216)
            XCTAssertEqual(video["max_json_bytes"] as? Int, 32 * 1024 * 1024)
            let response = try await request("/v1/vision/track", method: .post, body: body(), service: service)
            XCTAssertEqual(response.status, .ok)
            let payload = try json(response)
            XCTAssertEqual(payload["model"] as? String, "sam3")
            XCTAssertEqual(payload["model_version"] as? String, "sam3-q4_0")
            XCTAssertEqual(payload["backend"] as? String, "sam3.cpp")
            XCTAssertEqual(payload["track_id"] as? String, "review-1")
            XCTAssertEqual(payload["start_frame"] as? Int, 7)
            XCTAssertEqual(payload["end_frame"] as? Int, 9)
            let frames = try XCTUnwrap(payload["frames"] as? [[String: Any]])
            XCTAssertEqual(frames.map { $0["frame_index"] as? Int }, [7, 8, 9])
            XCTAssertEqual(frames.map { $0["status"] as? String }, ["confirmed_keyframe", "needs_review", "not_detected"])
            XCTAssertTrue(frames.allSatisfy { $0["width"] as? Int == 8 && $0["height"] as? Int == 4 })
            XCTAssertNil(frames[0]["mask"])
            XCTAssertEqual(frames[1]["bbox_xyxy"] as? [Int], [2, 1, 5, 3])
            let mask = try XCTUnwrap(frames[1]["mask"] as? [String: String])
            XCTAssertEqual(mask["mime_type"], "image/png")
            let png = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(mask["base64"])))
            let source = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
            let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
            XCTAssertEqual(image.width, 8)
            XCTAssertEqual(image.height, 4)
            XCTAssertNil(frames[2]["mask"])
            XCTAssertNil(frames[2]["bbox_xyxy"])
        }
    }

    func testNativeSessionUsesSeedIDAndFreshSessionOnRerun() async throws {
        let native = VideoNativeFixture()
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                     transport: { try await native.respond($0, limit: $1) }))
        let input = try input()
        let first = try await backend.track(input)
        let rerun = SAM3VideoInput(trackID: input.trackID, startFrame: 8, endFrame: 9,
                                   keyframeBox: [2, 1, 5, 3], frames: Array(input.frames.dropFirst()))
        let second = try await backend.track(rerun)
        XCTAssertEqual(first.map(\.frameIndex), [7, 8, 9])
        XCTAssertEqual(second.map(\.frameIndex), [8, 9])
        XCTAssertEqual(second.first?.boundingBox, [2, 1, 5, 3])
        let requests = await native.requests
        XCTAssertEqual(requests.map { $0.url?.path },
                       ["/health", "/track/new", "/track/instances", "/track/frame", "/track/frame", "/track/reset",
                        "/health", "/track/new", "/track/instances", "/track/frame", "/track/reset"])
        let posts = try requests.filter { $0.httpMethod == "POST" }.map { request in
            try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(request.httpBody)) as? [String: Any])
        }
        let seed = posts[1]
        XCTAssertEqual(seed["image_base64"] as? String, input.frames[0].jpeg.base64EncodedString())
        XCTAssertEqual(seed["multimask"] as? Bool, false)
        XCTAssertEqual(seed["box"] as? [String: Int], ["x0": 1, "y0": 0, "x1": 4, "y1": 3])
        let firstID = try XCTUnwrap(posts[1]["id"] as? String)
        let secondID = try XCTUnwrap(posts[6]["id"] as? String)
        XCTAssertFalse(firstID.isEmpty)
        XCTAssertFalse(secondID.isEmpty)
        XCTAssertNotEqual(firstID, secondID)
        for index in [2, 3, 4] { XCTAssertEqual(posts[index]["id"] as? String, firstID) }
        for index in [7, 8] { XCTAssertEqual(posts[index]["id"] as? String, secondID) }
        XCTAssertEqual(posts[6]["box"] as? [String: Int], ["x0": 2, "y0": 1, "x1": 5, "y1": 3])
        XCTAssertEqual(posts[2]["image_base64"] as? String, input.frames[1].jpeg.base64EncodedString())
        XCTAssertEqual(posts[3]["image_base64"] as? String, input.frames[2].jpeg.base64EncodedString())
        XCTAssertEqual(posts[6]["image_base64"] as? String, input.frames[1].jpeg.base64EncodedString())
        XCTAssertEqual(posts[7]["image_base64"] as? String, input.frames[2].jpeg.base64EncodedString())
        XCTAssertEqual(Set(input.frames.map(\.jpeg)).count, 3)
    }

    func testKeyframeOnlyReturnsExactBoxWithoutNativeSession() async throws {
        let native = VideoNativeFixture()
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                     transport: { try await native.respond($0, limit: $1) }))
        let input = try input()
        let box = [1.25, 0.5, 4.75, 3.5]
        let single = SAM3VideoInput(trackID: input.trackID, startFrame: 7, endFrame: 7,
                                    keyframeBox: box, frames: [input.frames[0]])
        let results = try await backend.track(single)
        XCTAssertEqual(results.count, 1)
        XCTAssertEqual(results.first?.frameIndex, 7)
        XCTAssertEqual(results.first?.status, "confirmed_keyframe")
        XCTAssertEqual(results.first?.boundingBox, box)
        XCTAssertNil(results.first?.png)
        let requests = await native.requests
        XCTAssertTrue(requests.isEmpty)
    }

    func testMalformedUpstreamResetsSession() async throws {
        let native = VideoNativeFixture(malformed: true)
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                     transport: { try await native.respond($0, limit: $1) }))
        do {
            _ = try await backend.track(input())
            XCTFail("Invalid upstream frame accepted")
        } catch SAM3TextError.invalidResponse {}
        let paths = await native.requests.map { $0.url?.path }
        XCTAssertEqual(paths, ["/health", "/track/new", "/track/instances", "/track/frame", "/track/reset"])
    }

    func testSeededDetectionWithoutMaskIsRejectedAndReset() async throws {
        let native = VideoNativeFixture(missingMask: true)
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                     transport: { try await native.respond($0, limit: $1) }))
        do {
            _ = try await backend.track(input())
            XCTFail("A seeded detection without a mask was accepted")
        } catch SAM3TextError.invalidResponse {}
        let paths = await native.requests.map { $0.url?.path }
        XCTAssertEqual(paths, ["/health", "/track/new", "/track/instances", "/track/frame", "/track/reset"])
    }

    func testBusyNativeRejectsBeforeCreatingSession() async throws {
        let native = VideoNativeFixture(busy: true)
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                     transport: { try await native.respond($0, limit: $1) }))
        do {
            _ = try await backend.track(input())
            XCTFail("Busy upstream accepted")
        } catch SAM3TextError.busy {}
        let paths = await native.requests.map { $0.url?.path }
        XCTAssertEqual(paths, ["/health"])
    }

    func testCancellationResetsNativeSession() async throws {
        let native = VideoNativeFixture()
        let entered = AsyncStream<Void>.makeStream()
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234", transport: { request, limit in
            let response = try await native.respond(request, limit: limit)
            if request.url?.path == "/track/frame" {
                entered.continuation.yield(())
                entered.continuation.finish()
                // nanoseconds: Task.sleep(for:) aborts Release builds on Swift 6.2.4 (see #256).
                try await Task.sleep(nanoseconds: 30_000_000_000)
            }
            return response
        }))
        let video = try input()
        let task = Task { try await backend.track(video) }
        var iterator = entered.stream.makeAsyncIterator()
        _ = await iterator.next()
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Cancelled tracking succeeded")
        } catch is CancellationError {}
        let paths = await native.requests.map { $0.url?.path }
        XCTAssertEqual(paths, ["/health", "/track/new", "/track/instances", "/track/frame", "/track/reset"])
    }

    func testInvalidInputsNeverReachTracking() async throws {
        let service = SAM3TextService(availability: { true }, inference: { _ in [] }, tracking: { _ in
            XCTFail("Invalid video reached tracking")
            return []
        })
        let original = try body()
        var cases: [[String: Any]] = []
        var invalid = original
        invalid["end_frame"] = 6
        cases.append(invalid)
        invalid = original
        invalid["keyframe"] = ["frame_index": 8, "bbox_xyxy": [1, 0, 4, 3]] as [String: Any]
        cases.append(invalid)
        invalid = original
        invalid["frames"] = (original["frames"] as? [[String: Any]])?.reversed().map { $0 }
        cases.append(invalid)
        invalid = original
        invalid["frames"] = [["frame_index": 7, "image": ["mime_type": "image/jpeg", "width": 8,
                                                            "height": 4, "base64": "not!base64"]]]
        invalid["end_frame"] = 7
        cases.append(invalid)
        for value in cases {
            let response = try await request("/v1/vision/track", method: .post, body: value, service: service)
            XCTAssertEqual(response.status, .badRequest)
        }
        // Valid Base64 can still contain invalid JPEG bytes. The production
        // backend decodes images before contacting the native tracker.
        let native = VideoNativeFixture()
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                     transport: { try await native.respond($0, limit: $1) }))
        let valid = try input()
        let invalidFrame = SAM3VideoFrameInput(frameIndex: 7, width: 8, height: 4, jpeg: Data("not-jpeg".utf8))
        let invalidVideo = SAM3VideoInput(trackID: valid.trackID, startFrame: 7, endFrame: 9,
                                         keyframeBox: valid.keyframeBox, frames: [invalidFrame] + Array(valid.frames.dropFirst()))
        do {
            _ = try await backend.track(invalidVideo)
            XCTFail("Invalid JPEG was accepted")
        } catch SAM3TextError.invalidImage {}
        let nativeRequests = await native.requests
        XCTAssertTrue(nativeRequests.isEmpty)
    }

    func testVideoBoundsAndUnconfiguredService() async throws {
        let service = SAM3TextService(availability: { true }, inference: { _ in [] }, tracking: { _ in
            XCTFail("Oversized video reached tracking")
            return []
        })
        var oversized = try body()
        oversized["track_id"] = String(repeating: "é", count: 65)
        let invalidID = try await request("/v1/vision/track", method: .post, body: oversized, service: service)
        XCTAssertTrue([HTTPResponse.Status.badRequest, .contentTooLarge].contains(invalidID.status))
        oversized = try body()
        oversized["end_frame"] = 23
        let frame = try XCTUnwrap((oversized["frames"] as? [[String: Any]])?.first)
        oversized["frames"] = (7...23).map { index -> [String: Any] in
            var copy = frame
            copy["frame_index"] = index
            return copy
        }
        let tooMany = try await request("/v1/vision/track", method: .post, body: oversized, service: service)
        XCTAssertEqual(tooMany.status, .contentTooLarge)
        let missing = try await request("/v1/vision/track", method: .post, body: body())
        XCTAssertEqual(missing.status, .serviceUnavailable)
    }

    func testVisionRoutesUseServerAuthenticationMiddleware() async throws {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: ApiKeyMiddleware(apiKey: "fixture-key"))
        VisionSegmentation.register(on: router, service: VisionSegmentationService(inference: nil))
        try await Application(router: router).test(.router) { client in
            let denied = try await client.executeRequest(uri: "/v1/vision/track", method: .post, headers: [:], body: nil)
            XCTAssertEqual(denied.status, .unauthorized)
            let allowed = try await client.executeRequest(
                uri: "/v1/vision/capabilities", method: .get,
                headers: [.authorization: "Bearer fixture-key"], body: nil)
            XCTAssertEqual(allowed.status, .ok)
            let deniedCapabilities = try await client.executeRequest(
                uri: "/v1/vision/capabilities", method: .get, headers: [:], body: nil)
            XCTAssertEqual(deniedCapabilities.status, .unauthorized)
        }
    }

    func testProductionTrackRouteCancelsWhenSocketCloses() async throws {
        let entered = expectation(description: "tracking entered")
        let cancelled = expectation(description: "tracking cancelled")
        let service = SAM3TextService(availability: { true }, inference: { _ in [] }, tracking: { _ in
            entered.fulfill()
            do {
                // nanoseconds: Task.sleep(for:) aborts Release builds on Swift 6.2.4 (see #256).
                try await Task.sleep(nanoseconds: 30_000_000_000)
                XCTFail("Tracking was not cancelled")
            } catch is CancellationError {
                cancelled.fulfill()
            }
            return []
        })
        let router = Router(context: ConnectionRequestContext.self)
        VisionSegmentation.register(on: router, service: VisionSegmentationService(inference: nil), sam3Service: service)
        let ports = AsyncStream<Int>.makeStream()
        let app = Application(router: router, configuration: .init(address: .hostname("127.0.0.1", port: 0)),
                              onServerRunning: { channel in
            if let port = channel.localAddress?.port { ports.continuation.yield(port) }
            ports.continuation.finish()
        })
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                defer { ports.continuation.finish() }
                try await app.run()
            }
            defer { group.cancelAll() }
            var iterator = ports.stream.makeAsyncIterator()
            let startedPort = await iterator.next()
            let port = try XCTUnwrap(startedPort)
            let fd = socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { throw POSIXError(.EIO) }
            var socketOpen = true
            defer { if socketOpen { Darwin.close(fd) } }
            var address = sockaddr_in()
            address.sin_family = sa_family_t(AF_INET)
            address.sin_port = UInt16(port).bigEndian
            address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
            let connected = withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard connected == 0 else { throw POSIXError(.ECONNREFUSED) }
            let data = try JSONSerialization.data(withJSONObject: body())
            let head = "POST /v1/vision/track HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: \(data.count)\r\n\r\n"
            let bytes = Array(head.utf8) + Array(data)
            let sent = bytes.withUnsafeBytes { Darwin.send(fd, $0.baseAddress, $0.count, 0) }
            guard sent == bytes.count else { throw POSIXError(.EIO) }
            let started = await XCTWaiter.fulfillment(of: [entered], timeout: 5)
            XCTAssertEqual(started, .completed)
            guard started == .completed else { return }
            _ = Darwin.shutdown(fd, SHUT_RDWR)
            Darwin.close(fd)
            socketOpen = false
            let stopped = await XCTWaiter.fulfillment(of: [cancelled], timeout: 5)
            XCTAssertEqual(stopped, .completed)
        }
    }
}

private actor VideoNativeFixture {
    static let health = #"{"status":"ok","model":"/models/sam3-q4_0.ggml","visual_only":false,"slots":2,"slots_busy":0}"#
    private(set) var requests: [URLRequest] = []
    private var frame = 0
    private var sessions = 0
    private let malformed: Bool
    private let busy: Bool
    private let missingMask: Bool

    init(malformed: Bool = false, busy: Bool = false, missingMask: Bool = false) {
        self.malformed = malformed
        self.busy = busy
        self.missingMask = missingMask
    }

    func nextFrameJSON() -> String {
        frame += 1
        if malformed { return #"{"frame_index":99,"detections":[]}"# }
        if missingMask { return #"{"frame_index":1,"detections":[{"instance_id":7,"score":0.9}]}"# }
        if frame % 2 == 0 {
            return #"{"frame_index":2,"detections":[{"instance_id":42,"score":0.99}]}"#
        }
        var pixels = Data(repeating: 0, count: 32)
        pixels[1 * 8 + 2] = 255
        pixels[2 * 8 + 4] = 255
        let mask = pixels.base64EncodedString()
        var otherPixels = Data(repeating: 0, count: 32)
        otherPixels[0] = 255
        let otherMask = otherPixels.base64EncodedString()
        return """
        {"frame_index":1,"detections":[{"instance_id":42,"score":0.99,"mask":{"width":8,"height":4,"mask_base64":"\(otherMask)"}},{"instance_id":7,"score":0.5,"mask":{"width":8,"height":4,"mask_base64":"\(mask)"}}]}
        """
    }

    func respond(_ request: URLRequest, limit: Int) throws -> Data {
        requests.append(request)
        XCTAssertGreaterThan(limit, 0)
        let result: String
        switch request.url?.path {
        case "/health":
            result = busy ? #"{"status":"ok","model":"/models/sam3-q4_0.ggml","visual_only":false,"slots":2,"slots_busy":2}"# : Self.health
        case "/track/new":
            frame = 0
            sessions += 1
            result = #"{"id":"session-\#(sessions)"}"#
        case "/track/instances": result = #"{"instance_id":7}"#
        case "/track/frame": result = nextFrameJSON()
        case "/track/reset": result = "{}"
        default: throw SAM3TextError.invalidResponse
        }
        return Data(result.utf8)
    }
}
