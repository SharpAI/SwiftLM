import Foundation
import XCTest
@testable import MLXInferenceCore

final class HFModelSearchParsingTests: XCTestCase {

    private func model(_ id: String) -> HFModelResult {
        HFModelResult(id: id, likes: 0, downloads: 0, pipeline_tag: nil, tags: nil)
    }

    func testParamSizeHintIgnoresQuantizationBitSuffixes() {
        XCTAssertNil(model("mlx-community/Phi-4-mini-4bit").paramSizeHint)
        XCTAssertNil(model("mlx-community/DeepSeek-V3-0324-4bit").paramSizeHint)
        XCTAssertNil(model("mlx-community/Mistral-Small-Instruct-8bit").paramSizeHint)
        XCTAssertNil(model("mlx-community/Mistral-Small-Instruct-8bits").paramSizeHint)

        // Real parameter sizes followed by quantization suffixes or version letters still parse.
        XCTAssertEqual(model("mlx-community/Mistral-7Bv0.3").paramSizeHint, "7B")
        XCTAssertTrue(HFSizeFilter.under7B.matches(model("mlx-community/Mistral-7Bv0.3").paramSizeHint))
        XCTAssertEqual(model("mlx-community/Qwen2.5-7B-Instruct-4bit").paramSizeHint, "7B")
        XCTAssertEqual(model("mlx-community/gemma-4-e2b-it-4bit").paramSizeHint, "2b")
        XCTAssertEqual(model("mlx-community/SmolLM-135M").paramSizeHint, "135M")
        XCTAssertEqual(model("mlx-community/SmolLM2-135M-Instruct-4bit").paramSizeHint, "135M")
        XCTAssertEqual(model("mlx-community/Mixtral-8x7B-Instruct-v0.1").paramSizeHint, "8x7B")
        XCTAssertEqual(model("mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit").paramSizeHint, "8x7B")
        XCTAssertEqual(model("mlx-community/Qwen3-30B-A3B-2x3.5B").paramSizeHint, "2x3.5B")
        XCTAssertEqual(model("mlx-community/MoE-2x3.5B-4bit").paramSizeHint, "2x3.5B")
    }

    func testSizeFilterMatchesMoEMultipliedSizes() {
        // 2x3B = 6B
        XCTAssertFalse(HFSizeFilter.under3B.matches("2x3B"))
        XCTAssertTrue(HFSizeFilter.under7B.matches("2x3B"))
        XCTAssertTrue(HFSizeFilter.under13B.matches("2x3B"))
        XCTAssertTrue(HFSizeFilter.under32B.matches("2x3B"))

        // 4x7B = 28B
        XCTAssertFalse(HFSizeFilter.under13B.matches("4x7B"))
        XCTAssertTrue(HFSizeFilter.under32B.matches("4x7B"))

        // 8x7B = 56B
        XCTAssertFalse(HFSizeFilter.under32B.matches("8x7B"))
        XCTAssertTrue(HFSizeFilter.all.matches("8x7B"))

        // 2x1.5B = 3B
        XCTAssertFalse(HFSizeFilter.under1B.matches("2x1.5B"))
        XCTAssertTrue(HFSizeFilter.under3B.matches("2x1.5B"))
    }

    func testSizeFilterHandlesStandardAndInvalidValues() {
        XCTAssertTrue(HFSizeFilter.under0_5B.matches("350M"))
        XCTAssertTrue(HFSizeFilter.under7B.matches("7B"))
        XCTAssertFalse(HFSizeFilter.under3B.matches("7B"))
        XCTAssertFalse(HFSizeFilter.under32B.matches("4"))
        XCTAssertFalse(HFSizeFilter.under32B.matches(nil))
        XCTAssertTrue(HFSizeFilter.all.matches(nil))
    }
}
