import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct SAM21CoreMLMask: Sendable {
    let png: Data
    let boundingBox: [Int]
    let predictedIoU: Double
}

enum SAM21CoreMLError: Error {
    case invalidImage
    case imageTooLarge
    case invalidBox
    case modelUnavailable
    case inferenceFailed
}

/// Loads and runs the three Apple SAM 2.1 Tiny models on the caller's serial worker.
final class SAM21CoreML {
    static let modelVersion = "39ae0a8a83e5e6cd196e804bf7cccc5f8171f306"
    static let maxImageBytes = 8 * 1024 * 1024
    static let maxImagePixels = 4096 * 4096

    private struct ModelPackage {
        let name: String
        let manifest: ModelFile
        let model: ModelFile
        let weights: ModelFile

        func url(at directory: URL) -> URL {
            directory.appendingPathComponent("SAM2_1Tiny\(name)FLOAT16.mlpackage", isDirectory: true)
        }

        func files(at directory: URL) -> [(URL, ModelFile)] {
            let package = url(at: directory)
            let data = package.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)
            return [
                (package.appendingPathComponent("Manifest.json"), manifest),
                (data.appendingPathComponent("model.mlmodel"), model),
                (data.appendingPathComponent("weights/weight.bin"), weights),
            ]
        }
    }

    private struct ModelFile {
        let length: Int
        let sha256: String

        func hasExpectedLength(_ url: URL) -> Bool {
            guard let values = try? url.resolvingSymlinksInPath().resourceValues(
                forKeys: [.isRegularFileKey, .fileSizeKey]
            ) else { return false }
            return values.isRegularFile == true && values.fileSize == length
        }

        func verify(_ url: URL) throws {
            guard hasExpectedLength(url) else { throw SAM21CoreMLError.modelUnavailable }
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var digest = SHA256()
            var bytesRead = 0
            while let chunk = try handle.read(upToCount: 1024 * 1024), !chunk.isEmpty {
                bytesRead += chunk.count
                guard bytesRead <= length else { throw SAM21CoreMLError.modelUnavailable }
                digest.update(data: chunk)
            }
            let actualHash = digest.finalize().map { String(format: "%02x", $0) }.joined()
            guard bytesRead == length, actualHash == sha256 else {
                throw SAM21CoreMLError.modelUnavailable
            }
        }
    }

    // File lengths and hashes from the pinned apple/coreml-sam2.1-tiny revision.
    private static let imagePackage = ModelPackage(
        name: "ImageEncoder",
        manifest: .init(length: 617, sha256: "dd72aa75e3f2f92d0653696bf4d8350d87690d92b116b34912fe640f2b116e08"),
        model: .init(length: 154372, sha256: "6cbc50301ee3ff4a9366083f9647e1f06762759542d8dd0fac394ebc3682cce7"),
        weights: .init(length: 67069504, sha256: "eab96eb8ff35720c79eedc0cac2a4ef32d685f9c994c39736027078528c48a97")
    )
    private static let promptPackage = ModelPackage(
        name: "PromptEncoder",
        manifest: .init(length: 617, sha256: "0c0f9b80f0445017dac52f81e93aeb50b9c2c9918708c882df4a65671fda2bd4"),
        model: .init(length: 20618, sha256: "3a83c167d8bd63e80f86349a78c2ab0527ce97eca1f848a4ce57fe5351241fa3"),
        weights: .init(length: 2101056, sha256: "af466cf28ef8838f409c2bfd8cc0049b9efbf9db335d60a57dbfc5160af883f2")
    )
    private static let decoderPackage = ModelPackage(
        name: "MaskDecoder",
        manifest: .init(length: 617, sha256: "dc6121b61ac560498080d55f9d5fb293cdb305f942a85adb5b71dc8e9d14a8aa"),
        model: .init(length: 75167, sha256: "4601f302d4c6936e15de3a22089c2afe1fa009ef703f82147ff829b4be677577"),
        weights: .init(length: 10222400, sha256: "f5a8635981199fa1199007ed6798c61a326288548b74553b3c2ddb932fcdc8de")
    )
    private static let packages = [imagePackage, promptPackage, decoderPackage]

    private final class CompiledPackageRegistry: @unchecked Sendable {
        private let lock = NSLock()
        private var urls: Set<URL> = []
        private var stopping = false

        func register(_ url: URL) -> Bool {
            lock.withLock {
                guard !stopping else { return false }
                urls.insert(url)
                return true
            }
        }

        func remove(_ packages: [URL]) {
            for url in packages { try? FileManager.default.removeItem(at: url) }
            lock.withLock { urls.subtract(packages) }
        }

        func stop() {
            let packages = lock.withLock {
                stopping = true
                return Array(urls)
            }
            remove(packages)
        }
    }

    private static let compiledPackageRegistry = CompiledPackageRegistry()

    private struct ImageEmbedding {
        let jpeg: Data
        let width: Int
        let height: Int
        let features: [String: MLFeatureValue]
    }

    private let imageEncoder: MLModel
    private let promptEncoder: MLModel
    private let maskDecoder: MLModel
    private let imageConstraint: MLImageConstraint
    private let compiledPackages: [URL]
    private let imageContext = CIContext(options: [.outputColorSpace: NSNull()])
    private var cachedImage: ImageEmbedding?

    static func hasModelPackages(at directory: URL) -> Bool {
        packages.flatMap { $0.files(at: directory) }.allSatisfy { url, file in
            file.hasExpectedLength(url)
        }
    }

    init(modelDirectory: URL) throws {
        var compiled: [URL] = []
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndGPU

        func load(_ package: ModelPackage) throws -> MLModel {
            let url = try MLModel.compileModel(at: package.url(at: modelDirectory))
            compiled.append(url)
            guard Self.compiledPackageRegistry.register(url) else { throw SAM21CoreMLError.modelUnavailable }
            return try MLModel(contentsOf: url, configuration: configuration)
        }

        do {
            for (url, file) in Self.packages.flatMap({ $0.files(at: modelDirectory) }) {
                try file.verify(url)
            }
            let imageEncoder = try load(Self.imagePackage)
            let promptEncoder = try load(Self.promptPackage)
            let maskDecoder = try load(Self.decoderPackage)
            guard let constraint = imageEncoder.modelDescription.inputDescriptionsByName["image"]?.imageConstraint,
                  constraint.pixelsWide == 1024, constraint.pixelsHigh == 1024 else {
                throw SAM21CoreMLError.modelUnavailable
            }
            self.imageEncoder = imageEncoder
            self.promptEncoder = promptEncoder
            self.maskDecoder = maskDecoder
            self.imageConstraint = constraint
            self.compiledPackages = compiled
        } catch {
            Self.compiledPackageRegistry.remove(compiled)
            throw SAM21CoreMLError.modelUnavailable
        }
    }

    deinit {
        Self.compiledPackageRegistry.remove(compiledPackages)
    }

    static func cleanupForShutdown() {
        compiledPackageRegistry.stop()
    }

    func segment(jpeg: Data, width: Int, height: Int, boxXYXY: [Double]) throws -> SAM21CoreMLMask? {
        guard width > 0, height > 0, !jpeg.isEmpty else { throw SAM21CoreMLError.invalidImage }
        guard jpeg.count <= Self.maxImageBytes, width <= Self.maxImagePixels / height else {
            throw SAM21CoreMLError.imageTooLarge
        }
        guard boxXYXY.count == 4, boxXYXY.allSatisfy(\.isFinite),
              boxXYXY[0] >= 0, boxXYXY[1] >= 0, boxXYXY[2] <= Double(width), boxXYXY[3] <= Double(height),
              boxXYXY[0] < boxXYXY[2], boxXYXY[1] < boxXYXY[3] else {
            throw SAM21CoreMLError.invalidBox
        }

        do {
            var inputs = try imageFeatures(jpeg: jpeg, width: width, height: height)
            let points = try MLMultiArray(shape: [1, 2, 2], dataType: .float32)
            let labels = try MLMultiArray(shape: [1, 2], dataType: .int32)
            for corner in 0..<2 {
                points[corner * 2] = NSNumber(value: boxXYXY[corner * 2] * Double(imageConstraint.pixelsWide) / Double(width))
                points[corner * 2 + 1] = NSNumber(value: boxXYXY[corner * 2 + 1] * Double(imageConstraint.pixelsHigh) / Double(height))
                labels[corner] = NSNumber(value: corner + 2)
            }
            let prompt = try predict(promptEncoder, ["points": .init(multiArray: points), "labels": .init(multiArray: labels)])
            inputs["sparse_embedding"] = try feature("sparse_embeddings", from: prompt)
            inputs["dense_embedding"] = try feature("dense_embeddings", from: prompt)
            let decoded = try predict(maskDecoder, inputs)
            return try Self.makeMask(from: decoded, width: width, height: height)
        } catch let error as SAM21CoreMLError {
            throw error
        } catch {
            throw SAM21CoreMLError.inferenceFailed
        }
    }

    private func imageFeatures(jpeg: Data, width: Int, height: Int) throws -> [String: MLFeatureValue] {
        if let cachedImage, cachedImage.jpeg == jpeg {
            guard cachedImage.width == width, cachedImage.height == height else {
                throw SAM21CoreMLError.invalidImage
            }
            return cachedImage.features
        }

        let image = try Self.readJPEG(jpeg, width: width, height: height)
        cachedImage = nil
        // The Apple package stretches the source to its square input on each axis.
        let resized = CIImage(cgImage: image, options: [.colorSpace: NSNull()]).transformed(
            by: CGAffineTransform(scaleX: Double(imageConstraint.pixelsWide) / Double(width),
                                  y: Double(imageConstraint.pixelsHigh) / Double(height))
        )
        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
        let status = CVPixelBufferCreate(kCFAllocatorDefault, imageConstraint.pixelsWide, imageConstraint.pixelsHigh,
                                         imageConstraint.pixelFormatType, attributes, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw SAM21CoreMLError.inferenceFailed }
        imageContext.render(resized, to: buffer)
        let embedding = try predict(imageEncoder, ["image": .init(pixelBuffer: buffer)])
        var features: [String: MLFeatureValue] = [:]
        for name in ["image_embedding", "feats_s0", "feats_s1"] {
            features[name] = try feature(name, from: embedding)
        }
        cachedImage = ImageEmbedding(jpeg: jpeg, width: width, height: height, features: features)
        return features
    }

    private static func readJPEG(_ jpeg: Data, width: Int, height: Int) throws -> CGImage {
        // ImageIO can decode partial JPEGs and report a complete source. Aegis
        // sends a single JPEG file, including its end-of-image marker.
        guard jpeg.starts(with: [0xff, 0xd8]), jpeg.suffix(2).elementsEqual([0xff, 0xd9]) else {
            throw SAM21CoreMLError.invalidImage
        }
        let source = CGImageSourceCreateIncremental(nil)
        CGImageSourceUpdateData(source, jpeg as CFData, true)
        guard CGImageSourceGetType(source) as String? == UTType.jpeg.identifier,
              CGImageSourceGetCount(source) == 1,
              CGImageSourceGetStatus(source) == .statusComplete,
              let metadata = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as NSDictionary?,
              let sourceWidth = (metadata[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let sourceHeight = (metadata[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              sourceWidth > 0, sourceHeight > 0,
              (metadata[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1 == 1 else {
            throw SAM21CoreMLError.invalidImage
        }
        guard sourceWidth <= maxImagePixels / sourceHeight else { throw SAM21CoreMLError.imageTooLarge }
        let decodeOptions = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        guard sourceWidth == width, sourceHeight == height,
              let image = CGImageSourceCreateImageAtIndex(source, 0, decodeOptions),
              CGImageSourceGetStatusAtIndex(source, 0) == .statusComplete,
              image.width == width, image.height == height else {
            throw SAM21CoreMLError.invalidImage
        }
        return image
    }

    private func predict(_ model: MLModel, _ inputs: [String: MLFeatureValue]) throws -> MLFeatureProvider {
        try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
    }

    private func feature(_ name: String, from provider: MLFeatureProvider) throws -> MLFeatureValue {
        guard let value = provider.featureValue(for: name) else { throw SAM21CoreMLError.inferenceFailed }
        return value
    }

    private static func makeMask(from decoded: MLFeatureProvider, width: Int, height: Int) throws -> SAM21CoreMLMask? {
        guard let masks = decoded.featureValue(for: "low_res_masks")?.multiArrayValue,
              let scores = decoded.featureValue(for: "scores")?.multiArrayValue else {
            throw SAM21CoreMLError.inferenceFailed
        }
        let shape = masks.shape.map(\.intValue)
        let strides = masks.strides.map(\.intValue)
        guard shape.count == 4, strides.count == 4, shape[0] == 1,
              (1...16).contains(shape[1]), (1...1024).contains(shape[2]), (1...1024).contains(shape[3]),
              strides.allSatisfy({ (1...16_777_216).contains($0) }), scores.count == shape[1] else {
            throw SAM21CoreMLError.inferenceFailed
        }
        let confidences = (0..<scores.count).map { scores[$0].doubleValue }
        guard confidences.allSatisfy(\.isFinite),
              let best = confidences.indices.max(by: { confidences[$0] < confidences[$1] }) else {
            throw SAM21CoreMLError.inferenceFailed
        }

        let inputHeight = shape[2], inputWidth = shape[3]
        let offset = best * strides[1]
        let last = offset + (inputHeight - 1) * strides[2] + (inputWidth - 1) * strides[3]
        var logits = [Float](repeating: 0, count: inputWidth * inputHeight)
        func collect<Scalar: BinaryFloatingPoint>(_ values: UnsafeBufferPointer<Scalar>) throws {
            guard last < values.count else { throw SAM21CoreMLError.inferenceFailed }
            for row in 0..<inputHeight {
                for col in 0..<inputWidth {
                    logits[row * inputWidth + col] = Float(values[offset + row * strides[2] + col * strides[3]])
                }
            }
        }
        switch masks.dataType {
        case .float16:
            try masks.withUnsafeBytes { try collect($0.bindMemory(to: Float16.self)) }
        case .float32:
            try masks.withUnsafeBytes { try collect($0.bindMemory(to: Float.self)) }
        default:
            throw SAM21CoreMLError.inferenceFailed
        }

        let horizontal = sampleWeights(output: width, input: inputWidth)
        let vertical = sampleWeights(output: height, input: inputHeight)
        var left = width, top = height, right = 0, bottom = 0
        var pixels = Data(count: width * height)
        pixels.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) in
            for (row, (above, below, v)) in vertical.enumerated() {
                for (col, (before, after, u)) in horizontal.enumerated() {
                    let a = logits[above * inputWidth + before] * (1 - u) + logits[above * inputWidth + after] * u
                    let b = logits[below * inputWidth + before] * (1 - u) + logits[below * inputWidth + after] * u
                    if a * (1 - v) + b * v > 0 {
                        buffer[row * width + col] = 255
                        left = min(left, col)
                        top = min(top, row)
                        right = max(right, col + 1)
                        bottom = max(bottom, row + 1)
                    }
                }
            }
        }
        guard left < right, top < bottom else { return nil }
        return SAM21CoreMLMask(png: try encodePNG(pixels, width: width, height: height),
                              boundingBox: [left, top, right, bottom], predictedIoU: confidences[best])
    }

    // Match SAM's bilinear upsampling with align_corners=false before thresholding logits.
    private static func sampleWeights(output: Int, input: Int) -> [(Int, Int, Float)] {
        (0..<output).map { index in
            let position = (Float(index) + 0.5) * Float(input) / Float(output) - 0.5
            let clamped = max(0, min(Float(input - 1), position))
            let low = Int(clamped)
            return (low, min(low + 1, input - 1), clamped - Float(low))
        }
    }

    private static func encodePNG(_ pixels: Data, width: Int, height: Int) throws -> Data {
        let result = NSMutableData()
        guard let provider = CGDataProvider(data: pixels as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                                  bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithData(result, UTType.png.identifier as CFString, 1, nil) else {
            throw SAM21CoreMLError.inferenceFailed
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw SAM21CoreMLError.inferenceFailed }
        return result as Data
    }
}
