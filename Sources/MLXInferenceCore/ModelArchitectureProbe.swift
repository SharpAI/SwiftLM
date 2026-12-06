import Foundation
import MLXLMCommon

public struct ModelArchitectureInfo: Sendable, Equatable {
    public let modelType: String?
    public let processorClass: String?
    public let supportsVision: Bool

    public init(modelType: String?, processorClass: String?, supportsVision: Bool) {
        self.modelType = modelType
        self.processorClass = processorClass
        self.supportsVision = supportsVision
    }
}

public enum ModelArchitectureProbe {
    private static let knownVisionModelTypes: Set<String> = [
        "paligemma",
        "qwen2_vl",
        "qwen2-vl",
        "qwen2_5_vl",
        "qwen2.5-vl",
        "qwen3_vl",
        "qwen3-vl",
        // "gemma4" and "qwen3_5"/"qwen3_5_moe" deliberately absent: this codebase
        // registers each of these exact model_type strings in BOTH LLMModelFactory
        // (text_config only, no vision field at all) and VLMModelFactory
        // (vision_config required) — see LLMModelFactory.swift/VLMModelFactory.swift.
        // The string alone cannot tell the two apart — matching on it treated every
        // real text-only checkpoint sharing that model_type as a VLM and routed it to
        // a factory whose config decoder requires a field the checkpoint never has,
        // which is a hard failure, not a degraded one (reported for gemma4 in #152,
        // and again for qwen3_5_moe in #156, against a genuinely text-only
        // Qwen3.6-35B-A3B checkpoint with no vision_config). The vision_config-presence
        // check below already distinguishes the two correctly, since only the VLM
        // struct requires that field — these entries were strictly redundant on the
        // VLM side and wrong on the LLM side. ("qwen3.5" is likewise omitted: it would
        // only ever normalize to "qwen3_5" anyway, so it was already a dead duplicate.)
        "idefics3",
        "gemma3",
        "smolvlm",
        "fastvlm",
        "llava_qwen2",
        "pixtral",
        "mistral3",
        "lfm2_vl",
        "lfm2-vl",
        "glm_ocr",
    ]

    /// Model types mlx-swift-lm implements only as language models, although their checkpoints carry a
    /// `vision_config`. Sending one to `VLMModelFactory` fails with an unsupported model type.
    public static let textOnlyModelTypes: Set<String> = ["qwen4_exp"]

    private static let knownVisionProcessors: Set<String> = [
        "PaliGemmaProcessor",
        "Qwen2VLProcessor",
        "Qwen2_5_VLProcessor",
        "Qwen3VLProcessor",
        "Idefics3Processor",
        "Gemma3Processor",
        "Gemma4Processor",
        "SmolVLMProcessor",
        "FastVLMProcessor",
        "PixtralProcessor",
        "Mistral3Processor",
        "Lfm2VlProcessor",
        "Glm46VProcessor",
    ]

    public static func inspect(
        configuration: ModelConfiguration,
        downloader: (any Downloader)? = nil
    ) async throws -> ModelArchitectureInfo {
        let modelDirectory = try await resolveModelDirectory(
            configuration: configuration,
            downloader: downloader
        )

        let config = try readRequiredJSON(
            at: modelDirectory.appendingPathComponent("config.json"),
        )
        let preprocessor = try readJSON(
            at: modelDirectory.appendingPathComponent("preprocessor_config.json"),
        )

        let modelType = config["model_type"] as? String
        let processorClass = preprocessor?["processor_class"] as? String
        let normalizedModelType = modelType?.lowercased().replacingOccurrences(of: ".", with: "_")
        let hasVisionConfig = config["vision_config"] is [String: Any]
        let hasImageProcessorType =
            (preprocessor?["image_processor_type"] as? String).map { !$0.isEmpty } ?? false

        let isTextOnly = modelType.map { textOnlyModelTypes.contains($0) } ?? false
        let supportsVision =
            !isTextOnly
            && ((normalizedModelType.map { knownVisionModelTypes.contains($0) } ?? false)
                || (processorClass.map { knownVisionProcessors.contains($0) } ?? false)
                || hasVisionConfig
                || hasImageProcessorType)

        return ModelArchitectureInfo(
            modelType: modelType,
            processorClass: processorClass,
            supportsVision: supportsVision
        )
    }

    private static func resolveModelDirectory(
        configuration: ModelConfiguration,
        downloader: (any Downloader)?
    ) async throws -> URL {
        switch configuration.id {
        case .directory(let directory):
            return directory
        case .id(let id, let revision):
            guard let downloader else {
                throw ModelConfiguration.DirectoryError.unresolvedModelDirectory(id)
            }
            return try await downloader.download(
                id: id,
                revision: revision,
                matching: ["config.json", "preprocessor_config.json"],
                useLatest: false
            ) { _ in }
        }
    }

    private static func readRequiredJSON(at url: URL) throws -> [String: Any] {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CocoaError(.fileNoSuchFile)
        }

        let data = try Data(contentsOf: url)
        let object = try JSONSerialization.jsonObject(with: data)
        guard let json = object as? [String: Any] else {
            throw CocoaError(.coderInvalidValue)
        }
        return json
    }

    private static func readJSON(at url: URL) throws -> [String: Any]? {
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }

        let data = try Data(contentsOf: url)
        let object = try JSONSerialization.jsonObject(with: data)
        return object as? [String: Any]
    }
}
