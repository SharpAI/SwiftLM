import Foundation
import CoreGraphics
import HTTPTypes
import ImageIO
import Hummingbird
import HummingbirdTesting
import NIOCore
import XCTest
@testable import SwiftLM

final class SAM3TextSegmentationTests: XCTestCase {
    private static let jpeg =
        "/9j//gAQTGF2YzYyLjI4LjEwMAD/2wBDAAgEBAQEBAUFBQUFBQYGBgYGBgYGBgYGBgYHBwcICAgHBwcGBgcHCAgICAkJCQgICAgJ"
        + "CQoKCgwMCwsODg4RERT/xABMAAEBAAAAAAAAAAAAAAAAAAAABAEBAQAAAAAAAAAAAAAAAAAAAAYQAQAAAAAAAAAAAAAAAAAAAAAR"
        + "AQAAAAAAAAAAAAAAAAAAAAD/wAARCAAEAAgDARIAAhIAAxIA/9oADAMBAAIRAxEAPwCMVQmR/9k="
    private static let png =
        "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAECAAAAACWpiEsAAAACXBIWXMAAAAAAAAAAQCEeRdzAAAAFUlEQVR4nGNk+M/AyAAELAxQgMkAACMeAQ5C/Kz+AAAAAElFTkSuQmCC"

    func testConfiguredAvailabilityIsCheckedOnEachCapabilitiesRequest() async throws {
        let state = Availability()
        let service = SAM3TextService(availability: { await state.available }, inference: { _ in [] })
        let first = try await request("/v1/vision/capabilities", method: .get, sam3: service)
        XCTAssertEqual(first.status, .ok)
        let firstModels = try XCTUnwrap(try json(first)["segmentation"] as? [[String: Any]])
        XCTAssertEqual(firstModels.first?["model"] as? String, "sam2.1-hiera-tiny")
        XCTAssertEqual(firstModels.first(where: { $0["model"] as? String == "sam3" })?["available"] as? Bool, false)
        await state.enable()
        let second = try await request("/v1/vision/capabilities", method: .get, sam3: service)
        let models = try XCTUnwrap(try json(second)["segmentation"] as? [[String: Any]])
        let sam3 = try XCTUnwrap(models.first { $0["model"] as? String == "sam3" })
        XCTAssertEqual(sam3["available"] as? Bool, true)
        XCTAssertEqual(sam3["prompt_types"] as? [String], ["text"])
        XCTAssertEqual(sam3["modes"] as? [String], ["image"])
    }

    func testMultipleCandidatesKeepOrderScoresAndOriginalDimensions() async throws {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        let png = try XCTUnwrap(Data(base64Encoded: Self.png))
        let service = SAM3TextService(availability: { true }, inference: { input in
            XCTAssertEqual(input.jpeg, jpeg)
            XCTAssertEqual(input.width, 8)
            XCTAssertEqual(input.height, 4)
            XCTAssertEqual(input.text, "mug")
            return [
                SAM3TextCandidate(png: png, boundingBox: [1, 0, 3, 4], score: 0.9),
                SAM3TextCandidate(png: png, boundingBox: [4, 1, 8, 3], score: 0.7),
            ]
        })
        let response = try await request("/v1/vision/segment", method: .post, body: body(), sam3: service)
        XCTAssertEqual(response.status, .ok)
        let payload = try json(response)
        XCTAssertEqual(payload["frame_id"] as? String, "fixture-é")
        XCTAssertEqual(payload["model"] as? String, "sam3")
        XCTAssertEqual(payload["model_version"] as? String, "sam3-q4_0")
        XCTAssertEqual(payload["backend"] as? String, "sam3.cpp")
        XCTAssertEqual(payload["width"] as? Int, 8)
        XCTAssertEqual(payload["height"] as? Int, 4)
        let masks = try XCTUnwrap(payload["masks"] as? [[String: Any]])
        XCTAssertEqual(masks.count, 2)
        guard masks.count == 2 else { return }
        XCTAssertEqual(masks[0]["candidate_id"] as? Int, 1)
        XCTAssertEqual(masks[1]["candidate_id"] as? Int, 2)
        XCTAssertEqual(masks[0]["score"] as? Double, 0.9)
        XCTAssertEqual(masks[1]["score"] as? Double, 0.7)
        XCTAssertEqual(masks[0]["bbox_xyxy"] as? [Int], [1, 0, 3, 4])
        XCTAssertEqual(masks[1]["bbox_xyxy"] as? [Int], [4, 1, 8, 3])
        for mask in masks {
            XCTAssertNil(mask["predicted_iou"])
            let image = try XCTUnwrap(mask["mask"] as? [String: String])
            XCTAssertEqual(image["mime_type"], "image/png")
            XCTAssertEqual(image["base64"], Self.png)
        }
    }

    func testNoCandidatesAndUnconfiguredService() async throws {
        let service = SAM3TextService(availability: { true }, inference: { _ in [] })
        let response = try await request("/v1/vision/segment", method: .post, body: body(), sam3: service)
        XCTAssertEqual(response.status, .ok)
        XCTAssertEqual((try json(response)["masks"] as? [[String: Any]])?.count, 0)

        let missing = try await request("/v1/vision/segment", method: .post, body: body())
        XCTAssertEqual(missing.status, .serviceUnavailable)
    }

    func testInvalidTextRequestsNeverReachBackend() async throws {
        let service = SAM3TextService(availability: { true }, inference: { _ in
            XCTFail("Invalid request reached SAM3")
            return []
        })
        let inputs = [
            try body(text: ""),
            try body(text: "   "),
            try body(promptType: "box"),
            try body(jpeg: "bad!"),
            try body(width: 0),
            try body(mime: "image/png"),
            try body(frame: ""),
            "{",
        ]
        for input in inputs {
            let response = try await request("/v1/vision/segment", method: .post, body: input, sam3: service)
            XCTAssertTrue([HTTPResponse.Status.badRequest, .unsupportedMediaType].contains(response.status), "\(response.status)")
        }
    }

    func testLegacySAM2IgnoresUnknownModeAndTextFields() async throws {
        let value: [String: Any] = [
            "frame_id": "legacy", "model": "sam2.1-hiera-tiny", "mode": 42,
            "image": ["mime_type": "image/jpeg", "width": 8, "height": 4, "base64": Self.jpeg],
            "prompt": ["type": "box", "xyxy": [0, 0, 8, 4], "text": ["ignored"]] as [String: Any],
        ]
        let data = try JSONSerialization.data(withJSONObject: value)
        let response = try await request("/v1/vision/segment", method: .post,
                                         body: String(decoding: data, as: UTF8.self))
        XCTAssertEqual(response.status, .serviceUnavailable)
        let error = try XCTUnwrap(try json(response)["error"] as? [String: String])
        XCTAssertEqual(error["code"], "segmentation_unavailable")
    }

    func testSAM3RejectsVideoMode() async throws {
        let value: [String: Any] = [
            "frame_id": "video", "model": "sam3", "mode": "video",
            "image": ["mime_type": "image/jpeg", "width": 8, "height": 4, "base64": Self.jpeg],
            "prompt": ["type": "text", "text": "mug"],
        ]
        let data = try JSONSerialization.data(withJSONObject: value)
        let service = SAM3TextService(availability: { true }, inference: { _ in
            XCTFail("Video request reached image backend")
            return []
        })
        let response = try await request("/v1/vision/segment", method: .post,
                                         body: String(decoding: data, as: UTF8.self), sam3: service)
        XCTAssertEqual(response.status, .badRequest)
        let error = try XCTUnwrap(try json(response)["error"] as? [String: String])
        XCTAssertEqual(error["code"], "unsupported_prompt")
    }

    func testBackendFailuresAreMappedAndRequestSlotRecovers() async throws {
        let failures = FailureSequence()
        let service = SAM3TextService(availability: { true }, inference: { _ in
            switch await failures.next() {
            case 1: throw SAM3TextError.unavailable
            case 2: throw SAM3TextError.invalidResponse
            case 3: throw SAM3TextError.invalidImage
            case 4: throw SAM3TextError.busy
            default: return []
            }
        })
        let statuses: [HTTPResponse.Status] = [.serviceUnavailable, .badGateway, .badRequest, .tooManyRequests, .ok]
        for status in statuses {
            let response = try await request("/v1/vision/segment", method: .post, body: body(), sam3: service)
            XCTAssertEqual(response.status, status)
        }
    }

    private actor FailureSequence {
        private var count = 0
        func next() -> Int {
            count += 1
            return count
        }
    }

    private func request(
        _ path: String, method: HTTPRequest.Method, body: String? = nil, sam3: SAM3TextService? = nil
    ) async throws -> TestResponse {
        let router = Router(context: BasicRequestContext.self)
        VisionSegmentation.register(on: router, service: VisionSegmentationService(inference: nil), sam3Service: sam3)
        let app = Application(router: router)
        return try await app.test(.router) { client in
            try await client.executeRequest(
                uri: path, method: method, headers: [.contentType: "application/json"],
                body: body.map { ByteBuffer(string: $0) }
            )
        }
    }

    private func body(
        text: String = "mug", promptType: String = "text", jpeg: String = SAM3TextSegmentationTests.jpeg,
        width: Int = 8, mime: String = "image/jpeg", frame: String = "fixture-é"
    ) throws -> String {
        let value: [String: Any] = [
            "frame_id": frame, "model": "sam3",
            "image": ["mime_type": mime, "width": width, "height": 4, "base64": jpeg],
            "prompt": ["type": promptType, "text": text],
        ]
        return String(decoding: try JSONSerialization.data(withJSONObject: value), as: UTF8.self)
    }

    private func json(_ response: TestResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(response.body.readableBytesView)) as? [String: Any])
    }

    private func makeJPEG(width: Int, height: Int) throws -> Data {
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let context = try XCTUnwrap(CGContext(data: nil, width: width, height: height,
                                              bitsPerComponent: 8, bytesPerRow: width,
                                              space: colorSpace, bitmapInfo: CGImageAlphaInfo.none.rawValue))
        context.setFillColor(gray: 0.5, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try XCTUnwrap(context.makeImage())
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }

    private actor Availability {
        private(set) var available = false
        func enable() { available = true }
    }
}

extension SAM3TextSegmentationTests {
    func testBackendRestrictsOriginToExplicitLoopbackPort() {
        for url in [
            "http://localhost:1234", "http://127.0.0.1", "https://127.0.0.1:1234",
            "http://127.0.0.1:0", "http://127.0.0.1:65536", "http://127.0.0.1:01234",
            "http://127.0.0.1:1234/path", "http://127.0.0.1:1234@other.example",
        ] {
            XCTAssertNil(SAM3TextBackend(serverURL: url), url)
        }
        XCTAssertNotNil(SAM3TextBackend(serverURL: "http://127.0.0.1:1234"))
        XCTAssertNotNil(SAM3TextBackend(serverURL: "http://127.0.0.1:1234/"))
    }

    func testBackendNormalizesRawMasksAndSendsExpectedPrompt() async throws {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        var first = Data(repeating: 0, count: 32)
        first[1] = 255
        first[2 * 8 + 3] = 255
        var second = Data(repeating: 0, count: 32)
        second[1 * 8 + 4] = 255
        let transport = try makeFakeSAM3Transport(detections: [
            ["score": 0.6, "mask": ["width": 8, "height": 4, "mask_base64": second.base64EncodedString()]],
            ["score": 0.9, "mask": ["width": 8, "height": 4, "mask_base64": first.base64EncodedString()]],
        ])
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                    transport: { try await transport.respond($0, limit: $1) }))
        let available = await backend.isAvailable()
        XCTAssertTrue(available)
        let masks = try await backend.segment(SAM3TextInput(jpeg: jpeg, width: 8, height: 4, text: "mug"))
        XCTAssertEqual(masks.count, 2)
        guard masks.count == 2 else { return }
        XCTAssertEqual(masks.map(\.score), [0.9, 0.6])
        XCTAssertEqual(masks.map(\.boundingBox), [[1, 0, 4, 3], [4, 1, 5, 2]])
        for mask in masks {
            let source = try XCTUnwrap(CGImageSourceCreateWithData(mask.png as CFData, nil))
            let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
            XCTAssertEqual(image.width, 8)
            XCTAssertEqual(image.height, 4)
        }
        let requests = await transport.requests
        XCTAssertEqual(requests.map { $0.url?.path }, ["/health", "/health", "/detect"])
        let detect = try XCTUnwrap(requests.last)
        XCTAssertEqual(detect.httpMethod, "POST")
        XCTAssertEqual(detect.value(forHTTPHeaderField: "Content-Type"), "application/json")
        let data = try XCTUnwrap(detect.httpBody)
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(body["image_base64"] as? String, Self.jpeg)
        XCTAssertEqual(body["text_prompt"] as? String, "mug")
        XCTAssertEqual(body["score_threshold"] as? Double, 0.3)
        XCTAssertEqual(body["nms_threshold"] as? Double, 0.5)
    }

    func testDetectResponseLimitCoversBase64MasksAndStaysWithinBounds() {
        let mib = 1024 * 1024
        let floor = 64 * mib
        let ceiling = 258 * mib
        XCTAssertEqual(SAM3TextBackend.detectResponseLimit(pixelCount: 8 * 4), floor)

        let pixelCount = 1920 * 1080
        let limit = SAM3TextBackend.detectResponseLimit(pixelCount: pixelCount)
        let maskBytes = ((pixelCount + 2) / 3) * 4
        XCTAssertGreaterThan(limit, floor)
        XCTAssertEqual(limit, 48 * maskBytes + mib)
        XCTAssertLessThan(limit, ceiling)
        let largestMaskBytes = ((SAM3TextBackend.maxPixels + 2) / 3) * 4
        let largest = SAM3TextBackend.detectResponseLimit(pixelCount: SAM3TextBackend.maxPixels)
        XCTAssertEqual(largest, 48 * largestMaskBytes + mib)
        XCTAssertLessThanOrEqual(largest, ceiling)
        XCTAssertEqual(SAM3TextBackend.detectResponseLimit(pixelCount: Int.max), largest)
    }

    func testSegmentPassesPixelScaledResponseLimitToDetectTransport() async throws {
        let width = 1024
        let height = 1010
        let jpeg = try makeJPEG(width: width, height: height)
        let transport = try makeFakeSAM3Transport(detections: [])
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                    transport: { try await transport.respond($0, limit: $1) }))

        let candidates = try await backend.segment(
            SAM3TextInput(jpeg: jpeg, width: width, height: height, text: "mug"))

        XCTAssertTrue(candidates.isEmpty)
        let detectLimit = await transport.detectLimit
        XCTAssertEqual(detectLimit, SAM3TextBackend.detectResponseLimit(pixelCount: width * height))
        XCTAssertGreaterThan(detectLimit ?? 0, 64 * 1024 * 1024)
    }

    func testBackendRejectsWrongHealthAndMalformedMasks() async throws {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        let input = SAM3TextInput(jpeg: jpeg, width: 8, height: 4, text: "mug")
        let wrong = try makeFakeSAM3Transport(detections: [], model: "/models/other.ggml")
        let wrongBackend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                         transport: { try await wrong.respond($0, limit: $1) }))
        let available = await wrongBackend.isAvailable()
        XCTAssertFalse(available)
        do {
            _ = try await wrongBackend.segment(input)
            XCTFail("Wrong model accepted")
        } catch SAM3TextError.unavailable {}

        let malformed: [[String: Any]] = [
            ["score": 0.9, "mask": ["width": 4, "height": 8, "mask_base64": Data(repeating: 255, count: 32).base64EncodedString()]],
            ["score": 0.9, "mask": ["width": 8, "height": 4, "mask_base64": Data([255]).base64EncodedString()]],
            ["score": 0.9, "mask": ["width": 8, "height": 4, "mask_base64": Data(repeating: 7, count: 32).base64EncodedString()]],
        ]
        for detection in malformed {
            let transport = try makeFakeSAM3Transport(detections: [detection])
            let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                        transport: { try await transport.respond($0, limit: $1) }))
            do {
                _ = try await backend.segment(input)
                XCTFail("Malformed mask accepted")
            } catch SAM3TextError.invalidResponse {}
        }
    }

    func testRouterThroughProductionTransportToLoopbackHTTPServer() async throws {
        var first = Data(repeating: 0, count: 32)
        first[1 * 8 + 2] = 255
        first[2 * 8 + 4] = 255
        var second = Data(repeating: 0, count: 32)
        second[3 * 8 + 6] = 255
        let health = #"{"status":"ok","model":"/models/sam3-q4_0.ggml","visual_only":false}"#
        let detections: [[String: Any]] = [
            ["score": 0.8, "mask": ["width": 8, "height": 4, "mask_base64": first.base64EncodedString()]],
            ["score": 0.6, "mask": ["width": 8, "height": 4, "mask_base64": second.base64EncodedString()]],
        ]
        let detection = try JSONSerialization.data(withJSONObject: ["detections": detections])
        let detectionJSON = String(decoding: detection, as: UTF8.self)
        let router = Router(context: BasicRequestContext.self)
        router.get("/health") { _, _ in health }
        router.post("/detect") { _, _ in detectionJSON }
        let ports = AsyncStream<Int>.makeStream()
        let app = Application(
            router: router, configuration: .init(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in
                if let port = channel.localAddress?.port { ports.continuation.yield(port) }
                ports.continuation.finish()
            }
        )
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
            let capabilities = try await request("/v1/vision/capabilities", method: .get, sam3: service)
            let models = try XCTUnwrap(try json(capabilities)["segmentation"] as? [[String: Any]])
            XCTAssertEqual(models.first(where: { $0["model"] as? String == "sam3" })?["available"] as? Bool, true)
            let response = try await request("/v1/vision/segment", method: .post, body: body(), sam3: service)
            XCTAssertEqual(response.status, .ok)
            let masks = try XCTUnwrap(try json(response)["masks"] as? [[String: Any]])
            XCTAssertEqual(masks.count, 2)
            guard masks.count == 2 else { return }
            XCTAssertEqual(masks.map { $0["candidate_id"] as? Int }, [1, 2])
            XCTAssertEqual(masks.map { $0["score"] as? Double }, [0.8, 0.6])
            XCTAssertEqual(masks[0]["bbox_xyxy"] as? [Int], [2, 1, 5, 3])
            XCTAssertEqual(masks[1]["bbox_xyxy"] as? [Int], [6, 3, 7, 4])
        }
    }

    func testBusyUpstreamDoesNotReceiveDetectRequest() async throws {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        let transport = try makeFakeSAM3Transport(detections: [], slots: 2, slotsBusy: 2)
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                    transport: { try await transport.respond($0, limit: $1) }))
        do {
            _ = try await backend.segment(SAM3TextInput(jpeg: jpeg, width: 8, height: 4, text: "mug"))
            XCTFail("Busy upstream accepted a request")
        } catch SAM3TextError.busy {}
        let requests = await transport.requests
        XCTAssertEqual(requests.map { $0.url?.path }, ["/health"])
    }

    func testBackendRejectsInvalidJPEGBeforeContactingServer() async throws {
        let transport = try makeFakeSAM3Transport(detections: [])
        let backend = try XCTUnwrap(SAM3TextBackend(serverURL: "http://127.0.0.1:1234",
                                                    transport: { try await transport.respond($0, limit: $1) }))
        do {
            _ = try await backend.segment(SAM3TextInput(jpeg: Data([1, 2]), width: 8, height: 4, text: "mug"))
            XCTFail("Invalid JPEG accepted")
        } catch SAM3TextError.invalidImage {}
        let requests = await transport.requests
        XCTAssertTrue(requests.isEmpty)
    }
}

private actor FakeSAM3Transport {
    private let health: Data
    private let detections: Data
    private(set) var requests: [URLRequest] = []
    private(set) var detectLimit: Int?

    init(health: Data, detections: Data) {
        self.health = health
        self.detections = detections
    }

    func respond(_ request: URLRequest, limit: Int) throws -> Data {
        requests.append(request)
        XCTAssertGreaterThan(limit, 0)
        switch request.url?.path {
        case "/health": return health
        case "/detect":
            detectLimit = limit
            return detections
        default: throw SAM3TextError.invalidResponse
        }
    }
}

private func makeFakeSAM3Transport(
    detections: [[String: Any]], model: String = "/models/sam3-q4_0.ggml",
    slots: Int? = nil, slotsBusy: Int? = nil
) throws -> FakeSAM3Transport {
    var fields: [String: Any] = ["status": "ok", "model": model, "visual_only": false]
    if let slots { fields["slots"] = slots }
    if let slotsBusy { fields["slots_busy"] = slotsBusy }
    let health = try JSONSerialization.data(withJSONObject: fields)
    let result = try JSONSerialization.data(withJSONObject: ["detections": detections])
    return FakeSAM3Transport(health: health, detections: result)
}
