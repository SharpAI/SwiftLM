import Foundation

struct SAM3VideoFrameInput: Sendable {
    let frameIndex: Int
    let width: Int
    let height: Int
    let jpeg: Data
}

struct SAM3VideoInput: Sendable {
    let trackID: String
    let startFrame: Int
    let endFrame: Int
    let keyframeBox: [Double]
    let frames: [SAM3VideoFrameInput]
}

struct SAM3VideoFrameResult: Sendable {
    let frameIndex: Int
    let width: Int
    let height: Int
    let status: String
    let boundingBox: [Double]?
    let png: Data?
}

extension SAM3TextBackend {
    static let maxVideoFrames = 16
    static let maxVideoPixels = 16_777_216
    static let maxVideoTrackIDBytes = 128
    static let maxVideoRequestBytes = 32 * 1024 * 1024

    private struct Session: Decodable {
        let id: String
    }

    private struct SessionRequest: Encodable {
        let id: String
    }

    private struct Box: Encodable {
        let x0: Double
        let y0: Double
        let x1: Double
        let y1: Double
    }

    private struct SeedRequest: Encodable {
        let id: String
        let image_base64: String
        let box: Box
        let multimask = false
    }

    private struct FrameRequest: Encodable {
        let id: String
        let image_base64: String
    }

    private struct SeedResponse: Decodable {
        let instance_id: Int
    }

    private struct VideoMask: Decodable {
        let width: Int
        let height: Int
        let mask_base64: String
        let instance_id: Int?
    }

    private struct VideoDetection: Decodable {
        let instance_id: Int
        let mask: VideoMask?

        private enum CodingKeys: String, CodingKey {
            case instance_id, mask
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            instance_id = try container.decode(Int.self, forKey: .instance_id)
            // Only the seeded instance's mask is consumed and validated.
            mask = try? container.decode(VideoMask.self, forKey: .mask)
        }
    }

    private struct FrameResponse: Decodable {
        let frame_index: Int
        let detections: [VideoDetection]
    }

    private func validateVideo(_ input: SAM3VideoInput) throws {
        guard !input.trackID.isEmpty, input.trackID.utf8.count <= Self.maxVideoTrackIDBytes,
              input.startFrame >= 0, input.endFrame >= input.startFrame,
              input.endFrame - input.startFrame < Self.maxVideoFrames,
              input.frames.count == input.endFrame - input.startFrame + 1,
              input.keyframeBox.count == 4, input.keyframeBox.allSatisfy(\.isFinite) else {
            throw SAM3TextError.invalidImage
        }
        var totalPixels = 0
        var base64Bytes = 0
        for (offset, frame) in input.frames.enumerated() {
            try Task.checkCancellation()
            guard frame.frameIndex == input.startFrame + offset,
                  frame.width > 0, frame.height > 0,
                  frame.width <= Self.maxPixels / frame.height,
                  frame.jpeg.count <= SAM21CoreML.maxImageBytes else {
                throw SAM3TextError.invalidImage
            }
            let pixels = frame.width * frame.height
            let encodedBytes = ((frame.jpeg.count + 2) / 3) * 4
            guard pixels <= Self.maxVideoPixels - totalPixels,
                  encodedBytes <= Self.maxVideoRequestBytes - base64Bytes else {
                throw SAM3TextError.invalidImage
            }
            totalPixels += pixels
            base64Bytes += encodedBytes
            do {
                _ = try SAM21CoreML.readJPEG(frame.jpeg, width: frame.width, height: frame.height)
            } catch {
                throw SAM3TextError.invalidImage
            }
        }
        let seed = input.frames[0]
        let box = input.keyframeBox
        guard box[0] >= 0, box[1] >= 0, box[0] < box[2], box[1] < box[3],
              box[2] <= Double(seed.width), box[3] <= Double(seed.height) else {
            throw SAM3TextError.invalidImage
        }
    }

    private func videoResult(_ data: Data, frame: SAM3VideoFrameInput,
                             instanceID: Int, expectedIndex: Int) throws -> SAM3VideoFrameResult {
        guard let response = try? JSONDecoder().decode(FrameResponse.self, from: data),
              response.frame_index == expectedIndex else { throw SAM3TextError.invalidResponse }
        let matching = response.detections.filter { $0.instance_id == instanceID }
        guard matching.count <= 1 else { throw SAM3TextError.invalidResponse }
        func missing() -> SAM3VideoFrameResult {
            .init(frameIndex: frame.frameIndex, width: frame.width, height: frame.height,
                  status: "not_detected", boundingBox: nil, png: nil)
        }
        guard let detection = matching.first else { return missing() }
        guard let mask = detection.mask, mask.width == frame.width, mask.height == frame.height,
              mask.instance_id == nil || mask.instance_id == instanceID,
              let pixels = Data(base64Encoded: mask.mask_base64),
              pixels.count == frame.width * frame.height else { throw SAM3TextError.invalidResponse }
        var x0 = frame.width, y0 = frame.height, x1 = 0, y1 = 0
        for (index, pixel) in pixels.enumerated() {
            if index % 65_536 == 0 { try Task.checkCancellation() }
            guard pixel == 0 || pixel == 255 else { throw SAM3TextError.invalidResponse }
            if pixel == 255 {
                let x = index % frame.width, y = index / frame.width
                x0 = min(x0, x); y0 = min(y0, y)
                x1 = max(x1, x + 1); y1 = max(y1, y + 1)
            }
        }
        guard x0 < x1, y0 < y1 else { return missing() }
        guard let png = try? SAM21CoreML.encodePNG(pixels, width: frame.width, height: frame.height) else {
            throw SAM3TextError.invalidResponse
        }
        return .init(frameIndex: frame.frameIndex, width: frame.width, height: frame.height,
                     status: "needs_review", boundingBox: [Double(x0), Double(y0), Double(x1), Double(y1)],
                     png: png)
    }

    // Acquisition and reset run independently of the caller's cancellation.
    // If the server cannot be reached for reset, its idle-session TTL reclaims the session.
    private func resetVideoSession(_ id: String) async {
        await Task.detached {
            guard let body = try? JSONEncoder().encode(SessionRequest(id: id)) else { return }
            _ = try? await self.request("track/reset", body: body, limit: 16_384, timeout: 10)
        }.value
    }

    func track(_ input: SAM3VideoInput) async throws -> [SAM3VideoFrameResult] {
        try validateVideo(input)
        let first = input.frames[0]
        let confirmed = SAM3VideoFrameResult(
            frameIndex: first.frameIndex, width: first.width, height: first.height,
            status: "confirmed_keyframe", boundingBox: input.keyframeBox, png: nil)
        guard input.frames.count > 1 else { return [confirmed] }
        try await checkTrackingAvailability()

        // Waiting for a bounded independent acquisition preserves the ID even if
        // cancellation races with the server creating the session.
        let sessionData = try await Task.detached {
            try await self.request("track/new", body: Data("{}".utf8), limit: 16_384, timeout: 30)
        }.value
        guard let session = try? JSONDecoder().decode(Session.self, from: sessionData),
              !session.id.isEmpty, session.id.utf8.count <= 128 else {
            throw SAM3TextError.invalidResponse
        }
        let results: [SAM3VideoFrameResult]
        do {
            try Task.checkCancellation()
            let box = input.keyframeBox
            let seed = SeedRequest(id: session.id, image_base64: first.jpeg.base64EncodedString(),
                                   box: Box(x0: box[0], y0: box[1], x1: box[2], y1: box[3]))
            let seedData = try await request("track/instances", body: JSONEncoder().encode(seed),
                                             limit: 16_384, timeout: 120)
            guard let response = try? JSONDecoder().decode(SeedResponse.self, from: seedData),
                  response.instance_id >= 0 else { throw SAM3TextError.invalidResponse }
            var propagated = [confirmed]
            for (offset, frame) in input.frames.dropFirst().enumerated() {
                try Task.checkCancellation()
                let body = try JSONEncoder().encode(FrameRequest(id: session.id,
                                                                 image_base64: frame.jpeg.base64EncodedString()))
                let data = try await request("track/frame", body: body, limit: 64 * 1024 * 1024, timeout: 120)
                // The upstream seed does not advance its index. Its first
                // propagated frame reports 1, regardless of the source frame index.
                propagated.append(try videoResult(data, frame: frame, instanceID: response.instance_id,
                                                  expectedIndex: offset + 1))
            }
            results = propagated
        } catch {
            await resetVideoSession(session.id)
            throw error
        }
        await resetVideoSession(session.id)
        try Task.checkCancellation()
        return results
    }
}
