import XCTest
import MLX
import MLXLMCommon
import MLXVLM
@testable import SwiftLM

/// Text-only requests on a Qwen3.5/3.6 vision-language load skipped the prompt cache (#251),
/// because a warm continuation needs the position state of the cached prefix. These drive the
/// server's hybrid prefill on a tiny random-weight model (no downloads) and compare it with
/// the control: one uncached prefill of the whole prompt.
final class QwenVLMPromptCacheTests: XCTestCase {

    private let imStart = 7

    private func makeTinyModel() throws -> Qwen35 {
        let json = """
            {"model_type": "qwen3_5_vl", "image_token_id": 500, "video_token_id": 501,
             "vision_start_token_id": 502, "vision_end_token_id": 503, "vocab_size": 512,
             "text_config": {"model_type": "qwen3_5", "hidden_size": 64, "num_hidden_layers": 4,
               "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
               "head_dim": 32, "vocab_size": 512, "full_attention_interval": 2,
               "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 32,
               "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
               "max_position_embeddings": 8192,
               "rope_parameters": {"type": "default", "mrope_section": [8, 4, 4],
                 "rope_theta": 100000.0, "partial_rotary_factor": 1.0}},
             "vision_config": {"model_type": "qwen3_vl", "depth": 2, "hidden_size": 32,
               "intermediate_size": 64, "out_hidden_size": 64, "num_heads": 2, "patch_size": 16,
               "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 64}}
            """
        let config = try JSONDecoder().decode(Qwen35Configuration.self, from: Data(json.utf8))
        return Qwen35(config)
    }

    /// One chat turn: the turn marker followed by `length` ordinary tokens.
    private func turn(_ length: Int, seed: Int) -> [Int] {
        [imStart] + (0 ..< length).map { 10 + ($0 * 31 + seed * 97) % 400 }
    }

    private func text(_ tokens: [Int]) -> LMInput.Text {
        LMInput.Text(tokens: MLXArray(tokens.map { Int32($0) }).reshaped(1, tokens.count))
    }

    private func lastLogits(
        _ model: Qwen35, _ input: LMInput.Text, cache: [any KVCache], state: LMOutput.State?
    ) throws -> MLXArray {
        let result = try model.prepare(
            LMInput(text: input), cache: cache, state: state, prefill: .init())
        guard case .logits(let output) = result else {
            XCTFail("Qwen35 prepare is expected to return logits")
            return MLXArray(0)
        }
        let logits = output.logits[0..., -1, 0...].asType(.float32)
        eval(logits)
        return logits
    }

    private func uncachedLogits(_ model: Qwen35, _ prompt: [Int]) throws -> MLXArray {
        try lastLogits(model, text(prompt), cache: model.newCache(parameters: nil), state: nil)
    }

    /// What the server does for a hybrid prompt: reach the turn boundary through the cache,
    /// then evaluate the rest.
    private func servedLogits(
        _ model: Qwen35, _ prompt: [Int], promptCache: PromptCache,
        state: LMOutput.State? = textOnlyContinuationState()
    ) async throws -> MLXArray {
        let cache = try model.newCache(parameters: nil)
        let boundary = try XCTUnwrap(
            hybridCacheBoundary(promptTokens: prompt, imStartId: imStart, cache: cache))
        try await prefillHybridPrompt(
            text: text(prompt), promptTokens: prompt, boundary: boundary, imStartId: imStart,
            model: model, cache: cache, parameters: GenerateParameters(), state: state,
            promptCache: promptCache)
        return try lastLogits(
            model, sliceText(text(prompt), from: boundary), cache: cache, state: state)
    }

    private func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    private let tolerance: Float = 1e-3

    func testOnlyTheVerifiedClassesAreCacheSafe() throws {
        XCTAssertTrue(isQwenHybridVLM(try makeTinyModel()))
        XCTAssertFalse(
            shouldSkipPromptCache(
                isMultimodalRequest: false, kvBitsSet: false, isVLM: true, vlmTextCacheSafe: true))
    }

    func testWarmTurnsMatchAnUncachedPrefill() async throws {
        let model = try makeTinyModel()
        let promptCache = PromptCache()
        let history = turn(40, seed: 1) + turn(1200, seed: 2) + turn(1200, seed: 3)
        let first = history + turn(1200, seed: 4) + turn(3, seed: 5)

        // Cold: segmented prefill with checkpoints.
        let cold = try await servedLogits(model, first, promptCache: promptCache)
        XCTAssertLessThan(maxDiff(cold, try uncachedLogits(model, first)), tolerance, "cold")

        // Same prompt again: the cache already reaches the boundary.
        let repeated = try await servedLogits(model, first, promptCache: promptCache)
        XCTAssertLessThan(maxDiff(repeated, try uncachedLogits(model, first)), tolerance, "exact")

        // The conversation grows.
        let longer = first + turn(60, seed: 6) + turn(3, seed: 7)
        let extended = try await servedLogits(model, longer, promptCache: promptCache)
        let longerControl = try uncachedLogits(model, longer)
        XCTAssertLessThan(maxDiff(extended, longerControl), tolerance, "extension")

        // History is edited, so only a checkpoint before the edit can be reused.
        let edited = history + turn(1200, seed: 8) + turn(3, seed: 5)
        let resumed = try await servedLogits(model, edited, promptCache: promptCache)
        let editedControl = try uncachedLogits(model, edited)
        XCTAssertLessThan(maxDiff(resumed, editedControl), tolerance, "checkpoint resume")

        let stats = await promptCache.stats()
        XCTAssertEqual(stats.hits, 3, "every turn after the first must reuse the cache")
        // The tolerance must be able to tell two different prompts apart.
        XCTAssertGreaterThan(maxDiff(longerControl, editedControl), tolerance * 10)
    }

    /// Why the state is handed over: the model refuses a warm cache without it.
    func testWarmTurnWithoutTheStateIsRefused() async throws {
        let model = try makeTinyModel()
        let promptCache = PromptCache()
        let first = turn(40, seed: 1) + turn(200, seed: 2) + turn(3, seed: 5)
        _ = try await servedLogits(model, first, promptCache: promptCache)

        let longer = first + turn(60, seed: 6) + turn(3, seed: 7)
        do {
            _ = try await servedLogits(model, longer, promptCache: promptCache, state: nil)
            XCTFail("a warm continuation without qwen35.ropeDeltas must throw")
        } catch {
            XCTAssertTrue("\(error)".contains("qwen35.ropeDeltas"), "got \(error)")
        }
    }
}
