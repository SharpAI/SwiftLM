import Foundation

struct SAM3TextInput: Sendable {
    let jpeg: Data
    let width: Int
    let height: Int
    let text: String
}

struct SAM3TextCandidate: Sendable {
    let png: Data
    let boundingBox: [Int]
    let score: Double
}

enum SAM3TextError: Error {
    case unavailable, busy, invalidImage, invalidResponse
}

private final class SAM3NoRedirect: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

struct SAM3TextBackend: Sendable {
    static let modelVersion = "sam3-q4_0"
    static let maxPixels = 4_194_304
    static let maxCandidates = 8
    private static let detectResponseMaskCount = 48
    private static let base64GroupBytes = 4
    private static let base64InputBytesPerGroup = 3
    private static let detectResponseJSONOverhead = 1 * 1024 * 1024
    private static let minimumDetectResponseBytes = 64 * 1024 * 1024
    private static let maximumDetectResponseBytes = 258 * 1024 * 1024
    private let origin: URL
    private let transport: (@Sendable (URLRequest, Int) async throws -> Data)?

    static func detectResponseLimit(pixelCount: Int) -> Int {
        guard pixelCount > 0 else { return minimumDetectResponseBytes }
        // Each detection can carry a full base64 mask, so size the read before top-8 trimming.
        // 48 masks at maxPixels need just over 257 MiB, under the response ceiling.
        let boundedPixelCount = min(pixelCount, maxPixels)
        let groups = (boundedPixelCount + base64InputBytesPerGroup - 1) / base64InputBytesPerGroup
        let responseBytes = groups * base64GroupBytes * detectResponseMaskCount + detectResponseJSONOverhead
        return min(maximumDetectResponseBytes, max(minimumDetectResponseBytes, responseBytes))
    }

    // Accept a literal loopback origin with at most one trailing slash.
    init?(serverURL: String, transport: (@Sendable (URLRequest, Int) async throws -> Data)? = nil) {
        let prefix = "http://127.0.0.1:"
        guard serverURL.hasPrefix(prefix) else { return nil }
        var portText = String(serverURL.dropFirst(prefix.count))
        if portText.hasSuffix("/") { portText.removeLast() }
        guard !portText.isEmpty, portText.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }),
              let port = Int(portText), (1...65535).contains(port),
              portText == String(port), let url = URL(string: prefix + portText) else { return nil }
        origin = url
        self.transport = transport
    }

    private struct Health: Decodable {
        let status: String
        let model: String
        let visual_only: Bool
        let slots: Int?
        let slots_busy: Int?
    }

    private struct DetectionResponse: Decodable {
        let detections: [Detection]
    }

    private struct Detection: Decodable {
        let score: Double
        let mask: Mask
    }

    private struct Mask: Decodable {
        let width: Int
        let height: Int
        let mask_base64: String
    }

    private struct DetectRequest: Encodable {
        let image_base64: String
        let text_prompt: String
        let score_threshold = 0.3
        let nms_threshold = 0.5
    }

    func request(_ path: String, body: Data? = nil, limit: Int,
                         timeout: TimeInterval) async throws -> Data {
        try Task.checkCancellation()
        var req = URLRequest(url: origin.appendingPathComponent(path))
        req.timeoutInterval = timeout
        req.httpMethod = body == nil ? "GET" : "POST"
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        do {
            if let transport {
                let data = try await transport(req, limit)
                try Task.checkCancellation()
                guard data.count <= limit else { throw SAM3TextError.invalidResponse }
                return data
            }
            let config = URLSessionConfiguration.ephemeral
            config.timeoutIntervalForRequest = timeout
            config.timeoutIntervalForResource = timeout
            config.urlCache = nil
            config.httpCookieStorage = nil
            config.connectionProxyDictionary = [:]
            let session = URLSession(configuration: config, delegate: SAM3NoRedirect(), delegateQueue: nil)
            defer { session.invalidateAndCancel() }
            let (stream, response) = try await session.bytes(for: req)
            guard let http = response as? HTTPURLResponse else {
                throw SAM3TextError.invalidResponse
            }
            guard http.statusCode == 200 else {
                // Retryable server and capacity failures indicate unavailability.
                if [408, 429, 502, 503, 504].contains(http.statusCode) {
                    throw SAM3TextError.unavailable
                }
                throw SAM3TextError.invalidResponse
            }
            // Bound both declared and streamed response sizes, including chunked bodies.
            guard response.expectedContentLength <= Int64(limit) else {
                throw SAM3TextError.invalidResponse
            }
            var data = Data()
            if response.expectedContentLength > 0 {
                data.reserveCapacity(Int(response.expectedContentLength))
            }
            for try await byte in stream {
                guard data.count < limit else { throw SAM3TextError.invalidResponse }
                data.append(byte)
            }
            try Task.checkCancellation()
            return data
        } catch {
            try Task.checkCancellation()
            if let error = error as? SAM3TextError { throw error }
            throw SAM3TextError.unavailable
        }
    }

    private func healthyStatus() async throws -> Health {
        do {
            let data = try await request("health", limit: 16_384, timeout: 5)
            let health = try JSONDecoder().decode(Health.self, from: data)
            let name = (health.model as NSString).lastPathComponent
            guard health.status == "ok", !health.visual_only,
                  name == Self.modelVersion || name == Self.modelVersion + ".ggml" else {
                throw SAM3TextError.unavailable
            }
            return health
        } catch {
            try Task.checkCancellation()
            throw SAM3TextError.unavailable
        }
    }

    func isAvailable() async -> Bool {
        (try? await healthyStatus()) != nil
    }

    func checkTrackingAvailability() async throws {
        let health = try await healthyStatus()
        if let slots = health.slots, let busy = health.slots_busy, slots > 0, busy >= slots {
            throw SAM3TextError.busy
        }
    }

    func segment(_ input: SAM3TextInput) async throws -> [SAM3TextCandidate] {
        try Task.checkCancellation()
        guard input.jpeg.count <= SAM21CoreML.maxImageBytes,
              input.width > 0, input.height > 0,
              input.width <= Self.maxPixels / input.height else {
            throw SAM3TextError.invalidImage
        }
        do {
            _ = try SAM21CoreML.readJPEG(input.jpeg, width: input.width, height: input.height)
        } catch {
            throw SAM3TextError.invalidImage
        }
        let health = try await healthyStatus()
        if let slots = health.slots, let busy = health.slots_busy, slots > 0, busy >= slots {
            throw SAM3TextError.busy
        }
        let count = input.width * input.height
        let body = try JSONEncoder().encode(DetectRequest(
            image_base64: input.jpeg.base64EncodedString(), text_prompt: input.text))
        let data = try await request("detect", body: body,
                                     limit: Self.detectResponseLimit(pixelCount: count), timeout: 120)
        guard let response = try? JSONDecoder().decode(DetectionResponse.self, from: data) else {
            throw SAM3TextError.invalidResponse
        }
        guard response.detections.allSatisfy({ $0.score.isFinite && (0...1).contains($0.score) }) else {
            throw SAM3TextError.invalidResponse
        }
        var candidates: [SAM3TextCandidate] = []
        // Swift sorting is stable, preserving upstream order for equal scores.
        for detection in response.detections.sorted(by: { $0.score > $1.score }) {
            if candidates.count == Self.maxCandidates { break }
            try Task.checkCancellation()
            let mask = detection.mask
            guard mask.width == input.width, mask.height == input.height,
                  let pixels = Data(base64Encoded: mask.mask_base64), pixels.count == count else {
                throw SAM3TextError.invalidResponse
            }
            var x0 = input.width, y0 = input.height, x1 = 0, y1 = 0
            for (index, pixel) in pixels.enumerated() {
                guard pixel == 0 || pixel == 255 else { throw SAM3TextError.invalidResponse }
                if pixel == 255 {
                    let x = index % input.width, y = index / input.width
                    x0 = min(x0, x); y0 = min(y0, y)
                    x1 = max(x1, x + 1); y1 = max(y1, y + 1)
                }
            }
            if x0 < x1, y0 < y1 {
                guard let png = try? SAM21CoreML.encodePNG(pixels, width: input.width,
                                                          height: input.height) else {
                    throw SAM3TextError.invalidResponse
                }
                candidates.append(SAM3TextCandidate(png: png, boundingBox: [x0, y0, x1, y1],
                                                    score: detection.score))
            }
        }
        return candidates
    }
}
