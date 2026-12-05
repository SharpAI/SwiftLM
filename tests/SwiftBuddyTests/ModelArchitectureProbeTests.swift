import Foundation
import XCTest
@testable import MLXInferenceCore
import MLXLMCommon

final class ModelArchitectureProbeTests: XCTestCase {
    func testDetectsVisionModelFromLocalConfig() async throws {
        let directory = try makeTempModelDirectory(
            config: """
            {
              "model_type": "lfm2-vl",
              "vision_config": { "model_type": "siglip2_vision_model" }
            }
            """,
            preprocessor: """
            {
              "processor_class": "Lfm2VlProcessor"
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        let info = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: directory)
        )

        XCTAssertEqual(info.modelType, "lfm2-vl")
        XCTAssertEqual(info.processorClass, "Lfm2VlProcessor")
        XCTAssertTrue(info.supportsVision)
    }

    /// qwen4_exp checkpoints ship a `vision_config`, but only a language-model implementation exists.
    func testTextOnlyModelTypeWithVisionConfigIsNotVision() async throws {
        let directory = try makeTempModelDirectory(
            config: """
            {
              "model_type": "qwen4_exp",
              "vision_config": { "model_type": "qwen4_exp" }
            }
            """,
            preprocessor: """
            {
              "image_processor_type": "Qwen2VLImageProcessorFast"
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        let info = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: directory)
        )

        XCTAssertEqual(info.modelType, "qwen4_exp")
        XCTAssertFalse(info.supportsVision)
    }

    func testLeavesTextModelAsNonVision() async throws {
        let directory = try makeTempModelDirectory(
            config: """
            {
              "model_type": "lfm2"
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        let info = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: directory)
        )

        XCTAssertEqual(info.modelType, "lfm2")
        XCTAssertNil(info.processorClass)
        XCTAssertFalse(info.supportsVision)
    }

    func testExplicitNullVisionConfigAndImageProcessorAreNotVision() async throws {
        let directory = try makeTempModelDirectory(
            config: """
            {
              "model_type": "qwen3_5_moe",
              "vision_config": null
            }
            """,
            preprocessor: """
            {
              "image_processor_type": null
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        let info = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: directory)
        )

        XCTAssertEqual(info.modelType, "qwen3_5_moe")
        XCTAssertFalse(info.supportsVision)
    }

    func testEmptyImageProcessorTypeIsNotVision() async throws {
        let directory = try makeTempModelDirectory(
            config: """
            {
              "model_type": "gemma4"
            }
            """,
            preprocessor: """
            {
              "image_processor_type": ""
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        let info = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: directory)
        )

        XCTAssertEqual(info.modelType, "gemma4")
        XCTAssertFalse(info.supportsVision)
    }

    func testVisionConfigObjectOrImageProcessorTypeDetectsVision() async throws {
        let dirWithConfig = try makeTempModelDirectory(
            config: """
            {
              "model_type": "qwen3_5_moe",
              "vision_config": {}
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: dirWithConfig) }

        let configInfo = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: dirWithConfig)
        )
        XCTAssertTrue(configInfo.supportsVision)

        let dirWithProcessor = try makeTempModelDirectory(
            config: """
            {
              "model_type": "gemma4"
            }
            """,
            preprocessor: """
            {
              "image_processor_type": "Gemma4ImageProcessor"
            }
            """
        )
        defer { try? FileManager.default.removeItem(at: dirWithProcessor) }

        let processorInfo = try await ModelArchitectureProbe.inspect(
            configuration: ModelConfiguration(directory: dirWithProcessor)
        )
        XCTAssertTrue(processorInfo.supportsVision)
    }

    private func makeTempModelDirectory(
        config: String,
        preprocessor: String? = nil
    ) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        try XCTUnwrap(config.data(using: .utf8)).write(
            to: directory.appendingPathComponent("config.json")
        )
        if let preprocessor {
            try XCTUnwrap(preprocessor.data(using: .utf8)).write(
                to: directory.appendingPathComponent("preprocessor_config.json")
            )
        }

        return directory
    }
}
