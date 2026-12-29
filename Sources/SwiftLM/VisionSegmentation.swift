import Dispatch
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore

struct VisionSegmentationInput: Sendable {
    let jpeg: Data
    let width: Int
    let height: Int
    let boxXYXY: [Double]
}

actor VisionSegmentationService {
    typealias Inference = @Sendable (VisionSegmentationInput) async throws -> SAM21CoreMLMask?

    private var inference: Inference?
    private var busy = false

    init(inference: Inference?) {
        self.inference = inference
    }

    init(modelDirectory: URL?) {
        if let modelDirectory, SAM21CoreML.hasModelPackages(at: modelDirectory) {
            let worker = VisionSegmentationWorker(modelDirectory: modelDirectory)
            inference = { try await worker.segment($0) }
        } else {
            inference = nil
        }
    }

    var isAvailable: Bool { inference != nil }

    func segment(_ input: VisionSegmentationInput) async throws -> SAM21CoreMLMask? {
        guard let inference else { throw SAM21CoreMLError.modelUnavailable }
        guard !busy else {
            throw VisionSegmentationFailure(.tooManyRequests, "segmentation_busy", "A segmentation request is already running.")
        }
        busy = true
        defer { busy = false }

        try Task.checkCancellation()
        do {
            let mask = try await inference(input)
            try Task.checkCancellation()
            return mask
        } catch SAM21CoreMLError.modelUnavailable {
            self.inference = nil
            throw SAM21CoreMLError.modelUnavailable
        }
    }
}

/// Serializes calls to the external SAM 3 process independently of Core ML.
actor SAM3TextService {
    typealias Availability = @Sendable () async -> Bool
    typealias Inference = @Sendable (SAM3TextInput) async throws -> [SAM3TextCandidate]
    typealias Tracking = @Sendable (SAM3VideoInput) async throws -> [SAM3VideoFrameResult]

    private let availability: Availability
    private let inference: Inference
    private let tracking: Tracking?
    private var busy = false

    init(availability: @escaping Availability, inference: @escaping Inference, tracking: Tracking? = nil) {
        self.availability = availability
        self.inference = inference
        self.tracking = tracking
    }

    init?(serverURL: String) {
        guard let backend = SAM3TextBackend(serverURL: serverURL) else { return nil }
        availability = { await backend.isAvailable() }
        inference = { try await backend.segment($0) }
        tracking = { try await backend.track($0) }
    }

    var isAvailable: Bool { get async { await availability() } }

    func segment(_ input: SAM3TextInput) async throws -> [SAM3TextCandidate] {
        guard !busy else {
            throw VisionSegmentationFailure(.tooManyRequests, "segmentation_busy", "A SAM 3 request is already running.")
        }
        busy = true
        defer { busy = false }
        try Task.checkCancellation()
        let candidates = try await inference(input)
        try Task.checkCancellation()
        return candidates
    }

    func track(_ input: SAM3VideoInput) async throws -> [SAM3VideoFrameResult] {
        guard let tracking else { throw SAM3TextError.unavailable }
        guard !busy else { throw SAM3TextError.busy }
        busy = true
        defer { busy = false }
        try Task.checkCancellation()
        let frames = try await tracking(input)
        try Task.checkCancellation()
        return frames
    }
}

/// Core ML compilation, model state and prediction all stay on this serial queue.
private final class VisionSegmentationWorker: @unchecked Sendable {
    private let modelDirectory: URL
    private let queue = DispatchQueue(label: "SwiftLM.SAM21CoreML", qos: .userInitiated)
    private var model: SAM21CoreML?

    init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
    }

    func segment(_ input: VisionSegmentationInput) async throws -> SAM21CoreMLMask? {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result {
                    try autoreleasepool {
                        let model: SAM21CoreML
                        if let loaded = self.model {
                            model = loaded
                        } else {
                            model = try SAM21CoreML(modelDirectory: self.modelDirectory)
                            self.model = model
                        }
                        return try model.segment(
                            jpeg: input.jpeg, width: input.width, height: input.height, boxXYXY: input.boxXYXY
                        )
                    }
                })
            }
        }
    }
}

private struct VisionSegmentationFailure: Error {
    let status: HTTPResponse.Status
    let code: String
    let message: String

    init(_ status: HTTPResponse.Status, _ code: String, _ message: String) {
        self.status = status
        self.code = code
        self.message = message
    }

    var response: Response {
        let error = ["message": message, "type": status.code < 500 ? "invalid_request_error" : "server_error", "code": code]
        let bytes = (try? JSONEncoder().encode(["error": error])) ?? Data()
        return Response(status: status, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(bytes: bytes)))
    }
}

enum VisionSegmentation {
    private static let model = "sam2.1-hiera-tiny"
    private static let modelVersion = SAM21CoreML.modelVersion
    private static let backend = "coreml"
    private static let imageMime = "image/jpeg"
    private static let maskMime = "image/png"
    private static let maxPromptBytes = 256
    private static let videoLimits = VideoLimits()
    private static let limits = Limits(
        max_image_bytes: SAM21CoreML.maxImageBytes,
        max_pixels: SAM21CoreML.maxImagePixels,
        max_json_bytes: 12 * 1024 * 1024
    )
    private static let requestTooLarge = VisionSegmentationFailure(.contentTooLarge, "request_too_large", "The JSON body exceeds the request limit.")
    private static let imageTooLarge = VisionSegmentationFailure(.contentTooLarge, "image_too_large", "The image exceeds the byte or pixel limit.")
    private static let invalidImage = VisionSegmentationFailure(.badRequest, "invalid_image", "Provide an upright JPEG and its actual image dimensions.")

    private struct Limits: Encodable, Sendable {
        let max_image_bytes: Int
        let max_pixels: Int
        let max_json_bytes: Int
        var max_candidates: Int? = nil
        var max_prompt_bytes: Int? = nil
    }

    private struct VideoLimits: Encodable, Sendable {
        let endpoint = "/v1/vision/track"
        let direction = "forward"
        let max_frames = SAM3TextBackend.maxVideoFrames
        let max_image_bytes = SAM21CoreML.maxImageBytes
        let max_pixels = SAM3TextBackend.maxPixels
        let max_total_pixels = SAM3TextBackend.maxVideoPixels
        let max_json_bytes = SAM3TextBackend.maxVideoRequestBytes
    }

    private struct Capabilities: Encodable {
        struct Model: Encodable {
            let available: Bool
            let model: String
            let model_version: String
            let backend: String
            let modes = ["image"]
            let prompt_types: [String]
            let image_mime_types = [imageMime]
            let mask_mime_type = maskMime
            let limits: Limits
            let video_tracking: VideoLimits?

            init(available: Bool, sam3: Bool = false) {
                self.available = available
                model = sam3 ? "sam3" : VisionSegmentation.model
                model_version = sam3 ? SAM3TextBackend.modelVersion : VisionSegmentation.modelVersion
                backend = sam3 ? "sam3.cpp" : VisionSegmentation.backend
                prompt_types = sam3 ? ["text"] : ["box"]
                var modelLimits = VisionSegmentation.limits
                if sam3 {
                    modelLimits = Limits(max_image_bytes: modelLimits.max_image_bytes,
                                         max_pixels: SAM3TextBackend.maxPixels,
                                         max_json_bytes: modelLimits.max_json_bytes,
                                         max_candidates: SAM3TextBackend.maxCandidates,
                                         max_prompt_bytes: maxPromptBytes)
                }
                limits = modelLimits
                video_tracking = sam3 ? VisionSegmentation.videoLimits : nil
            }
        }
        let version = 1
        let segmentation: [Model]
    }

    private struct Input: Decodable {
        struct Image: Decodable {
            let mime_type: String
            let width: Int
            let height: Int
            let base64: String
        }
        struct Prompt {
            let type: String
            let xyxy: [Double]?
            let text: String?

            enum CodingKeys: String, CodingKey { case type, xyxy, text }
        }
        let frame_id: String
        let model: String
        let image: Image
        let prompt: Prompt
        let mode: String?

        private enum CodingKeys: String, CodingKey { case frame_id, model, image, prompt, mode }

        init(from decoder: Decoder) throws {
            let fields = try decoder.container(keyedBy: CodingKeys.self)
            model = try fields.decode(String.self, forKey: .model)
            frame_id = try fields.decode(String.self, forKey: .frame_id)
            image = try fields.decode(Image.self, forKey: .image)
            let promptFields = try fields.nestedContainer(keyedBy: Prompt.CodingKeys.self, forKey: .prompt)
            prompt = Prompt(type: try promptFields.decode(String.self, forKey: .type),
                            xyxy: try promptFields.decodeIfPresent([Double].self, forKey: .xyxy),
                            text: model == "sam3" ? try promptFields.decodeIfPresent(String.self, forKey: .text) : nil)
            mode = model == "sam3" ? try fields.decodeIfPresent(String.self, forKey: .mode) : nil
        }
    }

    private struct Output: Encodable {
        struct Candidate: Encodable {
            struct Mask: Encodable {
                let mime_type = maskMime
                let base64: String
            }
            let bbox_xyxy: [Int]
            let predicted_iou: Double
            let mask: Mask
        }
        let frame_id: String
        let model = VisionSegmentation.model
        let model_version = modelVersion
        let backend = VisionSegmentation.backend
        let width: Int
        let height: Int
        let masks: [Candidate]
    }

    private struct SAM3Output: Encodable {
        struct Candidate: Encodable {
            let candidate_id: Int
            let bbox_xyxy: [Int]
            let score: Double
            let mask: Output.Candidate.Mask
        }
        let frame_id: String
        let model = "sam3"
        let model_version = SAM3TextBackend.modelVersion
        let backend = "sam3.cpp"
        let width: Int
        let height: Int
        let masks: [Candidate]
    }

    private struct VideoRequest: Decodable {
        struct Keyframe: Decodable {
            let frame_index: Int
            let bbox_xyxy: [Double]
        }
        struct Frame: Decodable {
            let frame_index: Int
            let image: Input.Image
        }
        let model: String
        let track_id: String
        let start_frame: Int
        let end_frame: Int
        let keyframe: Keyframe
        let frames: [Frame]
    }

    private struct VideoOutput: Encodable {
        struct Frame: Encodable {
            struct Mask: Encodable {
                let mime_type = maskMime
                let base64: String
            }
            let frame_index: Int
            let width: Int
            let height: Int
            let status: String
            let bbox_xyxy: [Double]?
            let mask: Mask?
        }
        let model = "sam3"
        let model_version = SAM3TextBackend.modelVersion
        let backend = "sam3.cpp"
        let track_id: String
        let start_frame: Int
        let end_frame: Int
        let frames: [Frame]
    }

    static func register<Context: RequestContext>(
        on router: Router<Context>, service: VisionSegmentationService, sam3Service: SAM3TextService? = nil
    ) {
        router.get("/v1/vision/capabilities") { _, _ -> Response in
            var models = [Capabilities.Model(available: await service.isAvailable)]
            if let sam3Service {
                models.append(.init(available: await sam3Service.isAvailable, sam3: true))
            }
            return try json(Capabilities(segmentation: models))
        }
        router.post("/v1/vision/segment") { request, _ -> Response in
            try await respond(to: request, service: service, sam3Service: sam3Service)
        }
        router.post("/v1/vision/track") { request, context -> Response in
            let channel = (context as? ConnectionRequestContext)?.channel
            return try await cancellingOnClientDisconnect(channel) {
                try await respondToTrack(request, service: sam3Service)
            }
        }
    }

    private static func respond(
        to request: Request, service: VisionSegmentationService, sam3Service: SAM3TextService?
    ) async throws -> Response {
        do {
            let input = try await decode(request)
            if input.model == "sam3" {
                let prompt = try validateSAM3(input)
                guard let sam3Service else { throw sam3Unavailable }
                let candidates = try await sam3Service.segment(prompt)
                let masks = candidates.prefix(SAM3TextBackend.maxCandidates).enumerated().map { index, candidate -> SAM3Output.Candidate in
                    return .init(candidate_id: index + 1, bbox_xyxy: candidate.boundingBox, score: candidate.score,
                                 mask: .init(base64: candidate.png.base64EncodedString()))
                }
                return try json(SAM3Output(frame_id: input.frame_id, width: input.image.width,
                                           height: input.image.height, masks: masks))
            }
            let result = try await service.segment(try validate(input))
            let masks = result.map {
                [Output.Candidate(bbox_xyxy: $0.boundingBox, predicted_iou: $0.predictedIoU,
                                  mask: .init(base64: $0.png.base64EncodedString()))]
            } ?? []
            return try json(Output(frame_id: input.frame_id, width: input.image.width, height: input.image.height, masks: masks))
        } catch let failure as VisionSegmentationFailure {
            return failure.response
        } catch let error as SAM3TextError {
            switch error {
            case .unavailable: return sam3Unavailable.response
            case .busy:
                return VisionSegmentationFailure(.tooManyRequests, "segmentation_busy", "A SAM 3 request is already running.").response
            case .invalidImage: return invalidImage.response
            case .invalidResponse: return sam3BadResponse.response
            }
        } catch let error as SAM21CoreMLError {
            switch error {
            case .invalidImage: return invalidImage.response
            case .imageTooLarge: return imageTooLarge.response
            case .invalidBox: return invalidBox.response
            case .modelUnavailable:
                return VisionSegmentationFailure(.serviceUnavailable, "segmentation_unavailable", "The SAM 2.1 model is unavailable.").response
            case .inferenceFailed:
                return VisionSegmentationFailure(.internalServerError, "segmentation_failed", "Core ML could not segment the image.").response
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return VisionSegmentationFailure(.internalServerError, "segmentation_failed", "Could not process the segmentation request.").response
        }
    }

    private static func respondToTrack(_ request: Request, service: SAM3TextService?) async throws -> Response {
        do {
            let data = try await readJSON(request, maxBytes: videoLimits.max_json_bytes)
            guard let input = try? JSONDecoder().decode(VideoRequest.self, from: data) else {
                throw invalidVideo
            }
            let validated = try validateVideo(input)
            guard let service else { throw sam3Unavailable }
            let results = try await service.track(validated)
            let frames = results.map { result in
                VideoOutput.Frame(frame_index: result.frameIndex, width: result.width, height: result.height,
                                  status: result.status, bbox_xyxy: result.boundingBox,
                                  mask: result.png.map { .init(base64: $0.base64EncodedString()) })
            }
            return try json(VideoOutput(track_id: validated.trackID, start_frame: validated.startFrame,
                                        end_frame: validated.endFrame, frames: frames))
        } catch let failure as VisionSegmentationFailure {
            return failure.response
        } catch let error as SAM3TextError {
            switch error {
            case .unavailable: return sam3Unavailable.response
            case .busy:
                return VisionSegmentationFailure(.tooManyRequests, "segmentation_busy", "A SAM 3 request is already running.").response
            case .invalidImage: return invalidImage.response
            case .invalidResponse: return sam3BadResponse.response
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return VisionSegmentationFailure(.internalServerError, "tracking_failed", "Could not process the tracking request.").response
        }
    }

    private static let invalidVideo = VisionSegmentationFailure(
        .badRequest, "invalid_tracking_request", "Provide a valid forward SAM 3 tracking request."
    )
    private static let videoTooLarge = VisionSegmentationFailure(
        .contentTooLarge, "tracking_too_large", "The tracking request exceeds the frame or pixel limit."
    )

    private static func validateVideo(_ input: VideoRequest) throws -> SAM3VideoInput {
        guard input.model == "sam3", input.start_frame >= 0, input.end_frame >= input.start_frame,
              input.keyframe.frame_index == input.start_frame else { throw invalidVideo }
        let trackID = input.track_id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trackID.isEmpty, input.track_id.utf8.count <= SAM3TextBackend.maxVideoTrackIDBytes else { throw invalidVideo }
        guard input.frames.count <= videoLimits.max_frames,
              input.end_frame - input.start_frame < videoLimits.max_frames else { throw videoTooLarge }
        guard !input.frames.isEmpty, input.end_frame - input.start_frame == input.frames.count - 1 else {
            throw invalidVideo
        }
        let firstImage = input.frames[0].image
        guard firstImage.width > 0, firstImage.height > 0 else { throw invalidImage }
        guard firstImage.width <= videoLimits.max_pixels / firstImage.height else { throw imageTooLarge }
        let pixels = firstImage.width * firstImage.height
        guard input.frames.count <= videoLimits.max_total_pixels / pixels else { throw videoTooLarge }
        let box = input.keyframe.bbox_xyxy
        guard box.count == 4, box.allSatisfy(\.isFinite),
              0 <= box[0], box[0] < box[2], box[2] <= Double(firstImage.width),
              0 <= box[1], box[1] < box[3], box[3] <= Double(firstImage.height) else { throw invalidBox }

        var frames: [SAM3VideoFrameInput] = []
        frames.reserveCapacity(input.frames.count)
        for (offset, frame) in input.frames.enumerated() {
            guard frame.frame_index >= input.start_frame,
                  frame.frame_index - input.start_frame == offset else { throw invalidVideo }
            let image = frame.image
            guard image.mime_type == imageMime, image.width == firstImage.width,
                  image.height == firstImage.height else { throw invalidImage }
            let jpeg = try decodeJPEG(image)
            frames.append(.init(frameIndex: frame.frame_index, width: image.width, height: image.height, jpeg: jpeg))
        }
        return .init(trackID: input.track_id, startFrame: input.start_frame, endFrame: input.end_frame,
                     keyframeBox: box, frames: frames)
    }

    private static let sam3Unavailable = VisionSegmentationFailure(
        .serviceUnavailable, "segmentation_unavailable", "The SAM 3 backend is unavailable."
    )
    private static let sam3BadResponse = VisionSegmentationFailure(
        .badGateway, "invalid_backend_response", "The SAM 3 backend returned an invalid response."
    )

    private static func validateSAM3(_ input: Input) throws -> SAM3TextInput {
        try validateFrameID(input.frame_id)
        guard input.mode == nil || input.mode == "image", input.prompt.type == "text",
              input.prompt.xyxy == nil else {
            throw VisionSegmentationFailure(.badRequest, "unsupported_prompt", "SAM 3 accepts image text prompts.")
        }
        guard let text = input.prompt.text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              text.utf8.count <= maxPromptBytes else {
            throw VisionSegmentationFailure(.badRequest, "invalid_prompt", "Provide a text prompt of 1 to 256 UTF-8 bytes.")
        }
        let image = input.image
        try validateImageMetadata(image, maxPixels: SAM3TextBackend.maxPixels)
        let jpeg = try decodeJPEG(image)
        return SAM3TextInput(jpeg: jpeg, width: image.width, height: image.height, text: text)
    }

    private static func decode(_ request: Request) async throws -> Input {
        let data = try await readJSON(request, maxBytes: limits.max_json_bytes)
        do {
            return try JSONDecoder().decode(Input.self, from: data)
        } catch is DecodingError {
            throw VisionSegmentationFailure(.badRequest, "invalid_request", "Provide a valid segmentation request.")
        }
    }

    private static func readJSON(_ request: Request, maxBytes: Int) async throws -> Data {
        let contentType = request.headers[.contentType]?.split(separator: ";", maxSplits: 1).first?
            .trimmingCharacters(in: .whitespaces).lowercased()
        guard contentType == "application/json" else {
            throw VisionSegmentationFailure(.unsupportedMediaType, "unsupported_media_type", "Use Content-Type application/json.")
        }
        let body: ByteBuffer
        do {
            body = try await request.body.collect(upTo: maxBytes)
        } catch is NIOTooManyBytesError {
            throw requestTooLarge
        }
        return Data(body.readableBytesView)
    }

    private static let invalidBox = VisionSegmentationFailure(.badRequest, "invalid_box", "Provide a nonempty xyxy box within the image dimensions.")

    private static func validateFrameID(_ frameID: String) throws {
        guard (1...128).contains(frameID.utf8.count) else {
            throw VisionSegmentationFailure(.badRequest, "invalid_request", "frame_id must contain 1 to 128 UTF-8 bytes.")
        }
    }

    private static func validateImageMetadata(_ image: Input.Image, maxPixels: Int) throws {
        guard image.mime_type == imageMime else {
            throw VisionSegmentationFailure(.unsupportedMediaType, "unsupported_media_type", "Provide an image/jpeg input.")
        }
        guard image.width > 0, image.height > 0 else { throw invalidImage }
        guard image.width <= maxPixels / image.height else { throw imageTooLarge }
    }

    private static func decodeJPEG(_ image: Input.Image) throws -> Data {
        guard image.base64.utf8.count <= 4 * ((limits.max_image_bytes + 2) / 3) else { throw imageTooLarge }
        guard image.base64.utf8.count.isMultiple(of: 4),
              let jpeg = Data(base64Encoded: image.base64), !jpeg.isEmpty else { throw invalidImage }
        guard jpeg.count <= limits.max_image_bytes else { throw imageTooLarge }
        return jpeg
    }

    private static func validate(_ input: Input) throws -> VisionSegmentationInput {
        try validateFrameID(input.frame_id)
        guard input.model == model else {
            throw VisionSegmentationFailure(.notFound, "model_not_found", "The requested segmentation model is unknown.")
        }
        guard input.prompt.type == "box" else {
            throw VisionSegmentationFailure(.badRequest, "unsupported_prompt", "SAM 2.1 currently accepts a box prompt.")
        }
        let image = input.image
        try validateImageMetadata(image, maxPixels: limits.max_pixels)
        guard let box = input.prompt.xyxy, box.count == 4, box.allSatisfy(\.isFinite),
              0 <= box[0], box[0] < box[2], box[2] <= Double(image.width),
              0 <= box[1], box[1] < box[3], box[3] <= Double(image.height) else { throw invalidBox }
        let jpeg = try decodeJPEG(image)
        return VisionSegmentationInput(jpeg: jpeg, width: image.width, height: image.height, boxXYXY: box)
    }

    private static func json(_ value: some Encodable) throws -> Response {
        let bytes = try JSONEncoder().encode(value)
        return Response(status: .ok, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(bytes: bytes)))
    }
}
