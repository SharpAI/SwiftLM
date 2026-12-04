import XCTest
import Foundation
@testable import SwiftLM

final class ModelProfilerQuantBitsTests: XCTestCase {

    private var tempRoot: URL!

    override func setUpWithError() throws {
        tempRoot = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("swiftlm-quant-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempRoot)
    }

    private func profile(config: String, modelId: String) throws -> ModelProfile {
        let dir = tempRoot.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try config.write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        return try XCTUnwrap(ModelProfiler.profile(modelDirectory: dir, modelId: modelId))
    }

    func testReadsMLXQuantizationObjectBits() throws {
        let p = try profile(
            config: """
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "quantization": { "group_size": 64, "bits": 4 }
            }
            """,
            modelId: "local/custom-checkpoint"
        )
        XCTAssertEqual(p.quantBits, 4)
    }

    func testMLXQuantizationOverridesStaleQuantizationConfig() throws {
        let p = try profile(
            config: """
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "quantization": { "group_size": 64, "bits": 4 },
                "quantization_config": { "bits": 8 }
            }
            """,
            modelId: "local/re-quantized-checkpoint"
        )
        XCTAssertEqual(p.quantBits, 4)
    }

    func testReadsNestedLanguageConfigAndIgnoresVisionEncoderQuantization() throws {
        let vlm = try profile(
            config: """
            {
                "model_type": "qwen2_vl",
                "vision_config": {
                    "quantization": { "bits": 8 }
                },
                "text_config": {
                    "num_hidden_layers": 28,
                    "hidden_size": 1536,
                    "num_attention_heads": 12,
                    "quantization": { "group_size": 64, "bits": 4 }
                }
            }
            """,
            modelId: "local/custom-vlm"
        )
        XCTAssertEqual(vlm.quantBits, 4)

        let omni = try profile(
            config: """
            {
                "model_type": "qwen3_omni_moe",
                "thinker_config": {
                    "text_config": {
                        "num_hidden_layers": 48,
                        "hidden_size": 2048,
                        "quantization_config": { "bits": 6 }
                    }
                }
            }
            """,
            modelId: "local/custom-omni"
        )
        XCTAssertEqual(omni.quantBits, 6)
    }

    func testNonObjectAndInvalidQuantizationValuesFallBackCleanly() throws {
        let stringQuant = try profile(
            config: """
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "quantization": "none",
                "quantization_config": "none"
            }
            """,
            modelId: "mlx-community/Qwen3-4B-4bit"
        )
        XCTAssertEqual(stringQuant.quantBits, 4)

        let invalidBits = try profile(
            config: """
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "quantization": { "bits": true },
                "quantization_config": { "bits": 4.5 },
                "text_config": { "quantization": { "bits": 0 } }
            }
            """,
            modelId: "mlx-community/Qwen3-4B-8bit"
        )
        XCTAssertEqual(invalidBits.quantBits, 8)
    }

    func testTwoBillionParameterTagIsNotMisreadAsTwoBit() throws {
        let minimalConfig = """
        {
            "model_type": "qwen2_vl",
            "num_hidden_layers": 28,
            "hidden_size": 1536,
            "num_attention_heads": 12
        }
        """

        XCTAssertEqual(try profile(config: minimalConfig, modelId: "mlx-community/Qwen3.5-2B-4bit").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "mlx-community/Qwen2-VL-2B-Instruct-4bit").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "mlx-community/gemma-2-2b-it-8bit").quantBits, 8)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "google/gemma-2-2b-it").quantBits, 16)
    }

    func testTokenBoundariesPreventWiderBitAndNumericFalseMatches() throws {
        let minimalConfig = """
        {
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32
        }
        """

        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-16bit").quantBits, 16)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-16-bit").quantBits, 16)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-32bit").quantBits, 32)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-32-bit").quantBits, 32)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-q20-Instruct").quantBits, 16)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-16bit-6bit").quantBits, 6)
    }

    func testHyphenatedSixBitGGUFAndMXFPPatternsAreRecognized() throws {
        let minimalConfig = """
        {
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32
        }
        """

        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-2-bit").quantBits, 2)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-3-bit").quantBits, 3)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-4-bit").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-6bit").quantBits, 6)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-6-bit").quantBits, 6)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-8-bit").quantBits, 8)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-Q4_K_M").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-Q6_K").quantBits, 6)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-mxfp4").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "/Users/user/models/Qwen3.5-397B-A17B-mxfp8-grp32").quantBits, 8)
    }

    func testBareFP8TagIsPlannedAsSixteenBit() throws {
        let config = """
        {
            "model_type": "qwen3_5",
            "text_config": { "num_hidden_layers": 64, "hidden_size": 5120, "num_attention_heads": 40 },
            "quantization_config": { "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128] }
        }
        """

        XCTAssertEqual(try profile(config: config, modelId: "Qwen/Qwen3.6-27B-FP8").quantBits, 16)
        XCTAssertEqual(try profile(config: config, modelId: "mlx-community/Qwen3.6-27B-FP8-4bit").quantBits, 4)
    }

    func testTagsWithShortTailsAreRecognized() throws {
        let minimalConfig = """
        {
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32
        }
        """

        XCTAssertEqual(try profile(config: minimalConfig, modelId: "mlx-community/Qwen3-4B-4bits").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-8bits").quantBits, 8)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-4bitDWQ").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "/Users/user/models/qwen4bit").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-int8sym").quantBits, 8)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/model-q4km").quantBits, 4)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/Model-14bit").quantBits, 16)
        XCTAssertEqual(try profile(config: minimalConfig, modelId: "org/BitNet-2bitnet").quantBits, 16)
    }
}
