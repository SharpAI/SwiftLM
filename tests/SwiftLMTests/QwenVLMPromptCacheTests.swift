import XCTest
import MLX
import MLXLMCommon
import MLXNN
import MLXRandom
import MLXVLM
@testable import SwiftLM

/// Text-only requests on a Qwen3.5/3.6 vision-language load skipped the prompt cache (#251),
/// because a warm continuation needs the position state of the cached prefix. These drive the
/// server's hybrid prefill on a tiny random-weight model (no downloads) and compare it with
/// a control that has no prompt cache: the same segments on one fresh cache, continuing from
/// the state the model itself returns. Splitting a prefill changes the rounding on some GPUs,
/// so only a control split at the same positions can be compared tightly.
final class QwenVLMPromptCacheTests: XCTestCase {

    private let imStart = 7

    private func tinyConfiguration() throws -> Qwen35Configuration {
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
        return try JSONDecoder().decode(Qwen35Configuration.self, from: Data(json.utf8))
    }

    private func makeTinyModel() throws -> Qwen35 {
        let config = try tinyConfiguration()
        let model = withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen35(config) }
        // The default decay forgets the recurrent state within a few tokens, which would
        // hide a wrong restore. Make the linear layers remember.
        let slow = model.parameters().flattened()
            .filter { $0.0.hasSuffix("A_log") }
            .map { ($0.0, MLXArray.zeros($0.1.shape, type: Float.self) - 6) }
        XCTAssertFalse(slow.isEmpty)
        model.update(parameters: ModuleParameters.unflattened(slow))
        return model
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

    /// The control: `prompt` evaluated in segments ending at `cuts`, then the rest.
    private func uncachedLogits(_ model: Qwen35, _ prompt: [Int], cuts: [Int]) throws -> MLXArray {
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        var from = 0
        for stop in cuts {
            let result = try model.prepare(
                LMInput(text: sliceText(text(prompt), from: from, to: stop)),
                cache: cache, state: state, prefill: .init())
            guard case .logits(let output) = result else {
                XCTFail("Qwen35 prepare is expected to return logits")
                return MLXArray(0)
            }
            state = output.state
            eval(cache.flatMap { $0.state })
            from = stop
        }
        return try lastLogits(
            model, sliceText(text(prompt), from: from), cache: cache, state: state)
    }

    /// Where the server splits a cold prefill of `prompt`.
    private func coldCuts(_ prompt: [Int]) throws -> [Int] {
        let boundary = try XCTUnwrap(prompt.lastIndex(of: imStart))
        return hybridCheckpointPositions(
            promptTokens: prompt, imStartId: imStart, start: 0, boundary: boundary) + [boundary]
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

    private let tolerance: Float = 1e-5

    func testOnlyTheVerifiedClassesAreCacheSafe() throws {
        XCTAssertTrue(isQwenHybridVLM(try makeTinyModel()))
        let subclass = SharpAIInternS2PreviewModel(try tinyConfiguration())
        XCTAssertFalse(isQwenHybridVLM(subclass), "an unverified subclass must keep skipping")
    }

    func testWarmTurnsMatchAnUncachedPrefill() async throws {
        let model = try makeTinyModel()
        let promptCache = PromptCache()
        let history = turn(40, seed: 1) + turn(1200, seed: 2) + turn(1200, seed: 3)
        let first = history + turn(1200, seed: 4) + turn(3, seed: 5)

        // Cold: segmented prefill with checkpoints.
        let cuts = try coldCuts(first)
        XCTAssertGreaterThan(cuts.count, 1, "the prompt must be long enough to be segmented")
        let control = try uncachedLogits(model, first, cuts: cuts)
        let cold = try await servedLogits(model, first, promptCache: promptCache)
        XCTAssertLessThan(maxDiff(cold, control), tolerance, "cold")

        // Same prompt again: the cache already reaches the boundary.
        let repeated = try await servedLogits(model, first, promptCache: promptCache)
        XCTAssertLessThan(maxDiff(repeated, control), tolerance, "exact")

        // The conversation grows: one more segment on top of the saved boundary.
        let longer = first + turn(60, seed: 6) + turn(3, seed: 7)
        let extended = try await servedLogits(model, longer, promptCache: promptCache)
        let longerCuts = cuts + [try XCTUnwrap(longer.lastIndex(of: imStart))]
        XCTAssertLessThan(
            maxDiff(extended, try uncachedLogits(model, longer, cuts: longerCuts)), tolerance,
            "extension")

        let stats = await promptCache.stats()
        XCTAssertEqual(stats.hits, 2, "every turn after the first must reuse the cache")
    }

    /// History is edited right after the first checkpoint, so only a few tokens follow the
    /// restored recurrent state and a wrong restore shows in the logits.
    func testCheckpointResumeMatchesAnUncachedPrefill() async throws {
        let model = try makeTinyModel()
        let promptCache = PromptCache()
        let system = turn(40, seed: 1)
        let first = system + turn(8, seed: 2) + turn(3, seed: 5)
        _ = try await servedLogits(model, first, promptCache: promptCache)

        let edited = system + turn(8, seed: 9) + turn(3, seed: 5)
        let resumed = try await servedLogits(model, edited, promptCache: promptCache)
        let control = try uncachedLogits(model, edited, cuts: try coldCuts(edited))
        XCTAssertLessThan(maxDiff(resumed, control), tolerance, "checkpoint resume")

        let stats = await promptCache.stats()
        XCTAssertEqual(stats.hits, 1, "the edited prompt must resume from the checkpoint")
        // Same tail, different history: the tolerance must be able to tell them apart.
        let other = try uncachedLogits(model, first, cuts: try coldCuts(first))
        XCTAssertGreaterThan(maxDiff(control, other), 1e-2)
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
