import CoreML
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import ImageIO
import NIOCore
import XCTest
@testable import SwiftLM

final class VisionSegmentationTests: XCTestCase {
    private typealias Inference = @Sendable (VisionSegmentationInput) async throws -> SAM21CoreMLMask?

    private static let jpeg =
        "/9j//gAQTGF2YzYyLjI4LjEwMAD/2wBDAAgEBAQEBAUFBQUFBQYGBgYGBgYGBgYGBgYHBwcICAgHBwcGBgcHCAgICAkJCQgICAgJ"
        + "CQoKCgwMCwsODg4RERT/xABMAAEBAAAAAAAAAAAAAAAAAAAABAEBAQAAAAAAAAAAAAAAAAAAAAYQAQAAAAAAAAAAAAAAAAAAAAAR"
        + "AQAAAAAAAAAAAAAAAAAAAAD/wAARCAAEAAgDARIAAhIAAxIA/9oADAMBAAIRAxEAPwCMVQmR/9k="
    private static let png =
        "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAECAAAAACWpiEsAAAACXBIWXMAAAAAAAAAAQCEeRdzAAAAFUlEQVR4nGNk+M/AyAAELAxQgMkAACMeAQ5C/Kz+AAAAAElFTkSuQmCC"

    func testCapabilitiesReportUnavailableWithoutConfiguredModel() async throws {
        let capabilities = try await request("/v1/vision/capabilities", method: .get)
        XCTAssertEqual(capabilities.status, .ok)
        let payload = try json(capabilities)
        XCTAssertEqual(payload["version"] as? Int, 1)
        let models = try XCTUnwrap(payload["segmentation"] as? [[String: Any]])
        XCTAssertEqual(models.count, 1)
        let model = try XCTUnwrap(models.first)
        XCTAssertEqual(model["model"] as? String, "sam2.1-hiera-tiny")
        XCTAssertEqual(model["available"] as? Bool, false)
        XCTAssertEqual(model["modes"] as? [String], ["image"])
        XCTAssertEqual(model["prompt_types"] as? [String], ["box"])
        XCTAssertEqual(model["image_mime_types"] as? [String], ["image/jpeg"])
        XCTAssertEqual(model["mask_mime_type"] as? String, "image/png")
        XCTAssertEqual(model["limits"] as? [String: Int], [
            "max_image_bytes": 8 * 1_048_576,
            "max_pixels": 16_777_216,
            "max_json_bytes": 12 * 1_048_576,
        ])

        let unavailable = try await segment(body())
        XCTAssertEqual(unavailable.status, .serviceUnavailable)
        XCTAssertEqual(try errorCode(unavailable), "segmentation_unavailable")
    }

    func testMissingAndMalformedModelPackagesRemainUnavailable() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        XCTAssertFalse(SAM21CoreML.hasModelPackages(at: directory))
        let package = directory.appendingPathComponent("SAM2_1TinyImageEncoderFLOAT16.mlpackage", isDirectory: true)
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: package.appendingPathComponent("Manifest.json"))
        XCTAssertFalse(SAM21CoreML.hasModelPackages(at: directory))

        let service = VisionSegmentationService(modelDirectory: directory)
        let capabilities = try await request("/v1/vision/capabilities", method: .get, service: service)
        let models = try XCTUnwrap(try json(capabilities)["segmentation"] as? [[String: Any]])
        XCTAssertEqual(models.first?["available"] as? Bool, false)
        let response = try await request("/v1/vision/segment", method: .post, body: body(), service: service)
        XCTAssertEqual(response.status, .serviceUnavailable)
        XCTAssertEqual(try errorCode(response), "segmentation_unavailable")
    }

    func testModelFileVerificationRejectsCorruptionEvenWithTheExpectedLength() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = SAM21CoreML.ModelFile(
            length: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
        try Data("abc".utf8).write(to: url)
        try file.verify(url)

        try Data("abd".utf8).write(to: url)
        XCTAssertTrue(file.hasExpectedLength(url))
        XCTAssertThrowsError(try file.verify(url)) { error in
            guard case SAM21CoreMLError.modelUnavailable = error else {
                XCTFail("Expected modelUnavailable, got \(error)")
                return
            }
        }
        try Data("ab".utf8).write(to: url)
        XCTAssertFalse(file.hasExpectedLength(url))
        XCTAssertThrowsError(try file.verify(url))
    }

    func testInvalidJPEGFailureReleasesTheRequestSlot() async throws {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        XCTAssertEqual(jpeg.suffix(2), Data([0xff, 0xd9]))
        let truncated = Data(jpeg.dropLast(2))
        let service = VisionSegmentationService(inference: { input in
            _ = try SAM21CoreML.readJPEG(input.jpeg, width: input.width, height: input.height)
            return nil
        })
        for invalidBody in [try body(jpeg: truncated.base64EncodedString()), try body(width: 9)] {
            let invalid = try await request("/v1/vision/segment", method: .post, body: invalidBody, service: service)
            XCTAssertEqual(invalid.status, .badRequest)
            XCTAssertEqual(try errorCode(invalid), "invalid_image")
        }
        let retry = try await request("/v1/vision/segment", method: .post, body: body(), service: service)
        XCTAssertEqual(retry.status, .ok)
    }

    func testSyntheticLogitsProduceTheHighestScoringMaskAtOriginalSize() throws {
        let logits = try MLMultiArray(shape: [1, 2, 2, 2], dataType: .float32)
        let values: [Float] = [-8, -8, -8, -8, -1, 8, -1, 8]
        for (index, value) in values.enumerated() {
            logits[index] = NSNumber(value: value)
        }
        let scores = try MLMultiArray(shape: [2], dataType: .float32)
        scores[0] = 0.25
        scores[1] = 0.75
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "low_res_masks": MLFeatureValue(multiArray: logits),
            "scores": MLFeatureValue(multiArray: scores),
        ])

        let mask = try XCTUnwrap(SAM21CoreML.makeMask(from: features, width: 4, height: 2))
        XCTAssertEqual(mask.predictedIoU, 0.75)
        XCTAssertEqual(mask.boundingBox, [1, 0, 4, 2])
        let source = try XCTUnwrap(CGImageSourceCreateWithData(mask.png as CFData, nil))
        let png = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(png.width, 4)
        XCTAssertEqual(png.height, 2)
        XCTAssertEqual(png.bitsPerPixel, 8)
        let pixels = try XCTUnwrap(png.dataProvider?.data) as Data
        XCTAssertEqual(Array(pixels.prefix(4)), [0, 255, 255, 255])
        XCTAssertEqual(Array(pixels.dropFirst(png.bytesPerRow).prefix(4)), [0, 255, 255, 255])

        scores[0] = 1
        XCTAssertNil(try SAM21CoreML.makeMask(from: features, width: 4, height: 2))
    }

    func testSegmentationReturnsOriginalFrameDimensionsAndMask() async throws {
        let jpeg = try XCTUnwrap(Data(base64Encoded: Self.jpeg))
        let png = try XCTUnwrap(Data(base64Encoded: Self.png))
        let inference: Inference = { input in
            XCTAssertEqual(input.jpeg, jpeg)
            XCTAssertEqual(input.width, 8)
            XCTAssertEqual(input.height, 4)
            XCTAssertEqual(input.boxXYXY, [0.25, 0.5, 7.5, 3.75])
            return SAM21CoreMLMask(png: png, boundingBox: [1, 0, 3, 4], predictedIoU: 0.75)
        }

        let capabilities = try await request("/v1/vision/capabilities", method: .get, inference: inference)
        let models = try XCTUnwrap(try json(capabilities)["segmentation"] as? [[String: Any]])
        XCTAssertEqual(models.first?["available"] as? Bool, true)

        let response = try await segment(body(box: [0.25, 0.5, 7.5, 3.75]), inference: inference)
        XCTAssertEqual(response.status, .ok)
        let payload = try json(response)
        XCTAssertEqual(payload["frame_id"] as? String, "fixture-é")
        XCTAssertEqual(payload["model"] as? String, "sam2.1-hiera-tiny")
        XCTAssertEqual(payload["model_version"] as? String, "39ae0a8a83e5e6cd196e804bf7cccc5f8171f306")
        XCTAssertEqual(payload["backend"] as? String, "coreml")
        XCTAssertEqual(payload["width"] as? Int, 8)
        XCTAssertEqual(payload["height"] as? Int, 4)
        let masks = try XCTUnwrap(payload["masks"] as? [[String: Any]])
        XCTAssertEqual(masks.count, 1)
        let candidate = try XCTUnwrap(masks.first)
        XCTAssertEqual(candidate["bbox_xyxy"] as? [Int], [1, 0, 3, 4])
        XCTAssertEqual(candidate["predicted_iou"] as? Double, 0.75)
        let mask = try XCTUnwrap(candidate["mask"] as? [String: String])
        XCTAssertEqual(mask["mime_type"], "image/png")
        XCTAssertEqual(mask["base64"], Self.png)
    }

    func testNoForegroundProducesAnEmptyCandidateList() async throws {
        let response = try await segment(body(), inference: { _ in nil })
        XCTAssertEqual(response.status, .ok)
        let payload = try json(response)
        XCTAssertEqual(payload["frame_id"] as? String, "fixture-é")
        XCTAssertEqual((payload["masks"] as? [[String: Any]])?.count, 0)
    }

    func testBusyRequestIsRejectedAndSlotReopensAfterInference() async throws {
        let waiting = AsyncStream<Void>.makeStream()
        let started = expectation(description: "first inference started")
        let calls = InferenceCalls()
        let service = VisionSegmentationService(inference: { _ in
            if await calls.next() == 1 {
                started.fulfill()
                for await _ in waiting.stream {}
            }
            return nil
        })
        let input = try body()
        let uri = "/v1/vision/segment"
        let first = Task { try await request(uri, method: .post, body: input, service: service) }
        defer {
            waiting.continuation.finish()
            first.cancel()
        }
        await fulfillment(of: [started], timeout: 5)

        let busy = try await request(uri, method: .post, body: input, service: service)
        XCTAssertEqual(busy.status, .tooManyRequests)
        XCTAssertEqual(try errorCode(busy), "segmentation_busy")
        let countWhileBusy = await calls.count
        XCTAssertEqual(countWhileBusy, 1)

        waiting.continuation.finish()
        let initial = try await first.value
        XCTAssertEqual(initial.status, .ok)
        let retry = try await request(uri, method: .post, body: input, service: service)
        XCTAssertEqual(retry.status, .ok)
        let finalCount = await calls.count
        XCTAssertEqual(finalCount, 2)
    }

    func testInvalidRequestsDoNotReachInference() async throws {
        let cases: [(String, String, HTTPResponse.Status, String)] = [
            ("out-of-bounds box", try body(box: [0, 0, 9, 4]), .badRequest, "invalid_box"),
            ("negative box", try body(box: [-0.1, 0, 8, 4]), .badRequest, "invalid_box"),
            ("box exceeds height", try body(box: [0, 0, 8, 4.1]), .badRequest, "invalid_box"),
            ("reversed box", try body(box: [5, 0, 2, 4]), .badRequest, "invalid_box"),
            ("short box", try body(box: [0, 0, 8]), .badRequest, "invalid_box"),
            ("empty box", try body(box: [0, 3, 8, 3]), .badRequest, "invalid_box"),
            ("zero image width", try body(width: 0), .badRequest, "invalid_image"),
            ("pixel limit", try body(width: 4097, height: 4096), .contentTooLarge, "image_too_large"),
            ("unsupported prompt", try body(promptType: "point"), .badRequest, "unsupported_prompt"),
            ("unknown model", try body(model: "unknown"), .notFound, "model_not_found"),
            ("bad base64", try body(jpeg: "bad!"), .badRequest, "invalid_image"),
            ("unsupported image type", try body(mimeType: "image/png"), .unsupportedMediaType, "unsupported_media_type"),
            ("malformed JSON", "{", .badRequest, "invalid_request"),
        ]
        for (name, input, status, code) in cases {
            let response = try await segment(input) { _ in
                XCTFail("Invalid request reached the Core ML backend: \(name)")
                return nil
            }
            XCTAssertEqual(response.status, status, name)
            XCTAssertEqual(try errorCode(response), code, name)
        }
    }

    private func segment(_ body: String, inference: Inference? = nil) async throws -> TestResponse {
        try await request("/v1/vision/segment", method: .post, body: body, inference: inference)
    }

    private func request(
        _ path: String,
        method: HTTPRequest.Method,
        body: String? = nil,
        inference: Inference? = nil
    ) async throws -> TestResponse {
        try await request(path, method: method, body: body, service: VisionSegmentationService(inference: inference))
    }

    private func request(
        _ path: String,
        method: HTTPRequest.Method,
        body: String? = nil,
        service: VisionSegmentationService
    ) async throws -> TestResponse {
        let router = Router(context: BasicRequestContext.self)
        VisionSegmentation.register(on: router, service: service)
        let app = Application(router: router)
        return try await app.test(.router) { client in
            try await client.executeRequest(
                uri: path,
                method: method,
                headers: [.contentType: "application/json"],
                body: body.map { ByteBuffer(string: $0) }
            )
        }
    }

    private func body(
        model: String = "sam2.1-hiera-tiny",
        mimeType: String = "image/jpeg",
        jpeg: String = VisionSegmentationTests.jpeg,
        width: Int = 8,
        height: Int = 4,
        promptType: String = "box",
        box: [Double] = [0.25, 0, 7.5, 4]
    ) throws -> String {
        let payload: [String: Any] = [
            "frame_id": "fixture-é",
            "model": model,
            "image": ["mime_type": mimeType, "width": width, "height": height, "base64": jpeg],
            "prompt": ["type": promptType, "xyxy": box],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        return String(decoding: data, as: UTF8.self)
    }

    private func json(_ response: TestResponse) throws -> [String: Any] {
        let data = Data(response.body.readableBytesView)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private func errorCode(_ response: TestResponse) throws -> String? {
        let error = try json(response)["error"] as? [String: String]
        return error?["code"]
    }

    private actor InferenceCalls {
        private(set) var count = 0

        func next() -> Int {
            count += 1
            return count
        }
    }
}
