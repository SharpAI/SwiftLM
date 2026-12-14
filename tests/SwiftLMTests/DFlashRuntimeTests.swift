import XCTest
import Foundation
import MLX
import MLXNN
import MLXLMCommon
@testable import DFlash

// MARK: - DFlashRuntime stop-token handling and Cycle 1→2 prefetch sizing
//
// Exercises `DFlashRuntime.generateSync` end-to-end against a tiny in-memory
// `DFlashDraftModel` and deterministic `DFlashTargetModel` (no checkpoint weights
// required). Covers four runtime defects:
//   1. Cycle 1 prefetch double-counted `firstTokenID` in `nextRemaining`, mismatching
//      Cycle 2's `blockLen` and causing Cycle 2 to re-run `draftGreedy` and append the
//      same `committedHidden` into `draftCache` twice.
//   2. An immediate stop token after prefill still entered the decode loop, running a
//      wasted draft+verify cycle and emitting post-stop tokens.
//   3. A stop token mid-block in `committedIDs` emitted trailing post-stop tokens,
//      over-counted `acceptedFromDraft`, and ran a wasted prefetch pass.
//   4. A stop token produced as `stagedFirstNext` triggered another draft+verify cycle
//      instead of emitting the stop token and halting.
final class DFlashRuntimeTests: XCTestCase {

    private static let vocabSize = 32
    private static let hiddenSize = 8
    private static let stopToken = 31

    private func makeTinyDraftModel(blockSize: Int = 8) throws -> DFlashDraftModel {
        let json = """
        {
          "model_type": "dflash_qwen3",
          "hidden_size": \(Self.hiddenSize),
          "num_hidden_layers": 1,
          "intermediate_size": 16,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "head_dim": 4,
          "vocab_size": \(Self.vocabSize),
          "num_target_layers": 4,
          "block_size": \(blockSize),
          "dflash_config": {
            "target_layer_ids": [1],
            "mask_token_id": 0
          }
        }
        """
        let config = try JSONDecoder().decode(
            DFlashDraftConfiguration.self, from: Data(json.utf8))
        return DFlashDraftModel(config)
    }

    /// Deterministic mock target model that controls both drafted tokens (via
    /// `dflashLmHeadLogits`) and verified posterior tokens (via `dflashForwardWithCapture`),
    /// while recording every draft and forward invocation.
    private final class MockDFlashTargetModel: Module, DFlashTargetModel, @unchecked Sendable {
        struct VerifyPlan {
            let acceptCount: Int
            let nextToken: Int
        }

        let firstTokenID: Int
        var draftPlans: [[Int]]
        var verifyPlans: [VerifyPlan]

        private(set) var draftBlockLengths: [Int] = []
        private(set) var forwardInputLengths: [Int] = []
        private var draftCallIndex = 0
        private var forwardCallIndex = 0

        init(
            firstTokenID: Int,
            draftPlans: [[Int]],
            verifyPlans: [VerifyPlan]
        ) {
            self.firstTokenID = firstTokenID
            self.draftPlans = draftPlans
            self.verifyPlans = verifyPlans
            super.init()
        }

        var dflashIsHybridGDN: Bool { false }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            let seqLen = inputs.dim(-1)
            return Self.oneHotLogits(tokenIDs: Array(repeating: 1, count: seqLen))
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            [KVCacheSimple()]
        }

        func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray {
            let batch = tokens.dim(0)
            let blockLen = tokens.dim(1)
            draftBlockLengths.append(blockLen)
            return MLXArray.zeros([batch, blockLen, DFlashRuntimeTests.hiddenSize], dtype: .float32)
        }

        func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray {
            let count = hiddenStates.dim(1)
            let plan = draftCallIndex < draftPlans.count ? draftPlans[draftCallIndex] : []
            draftCallIndex += 1
            let tokenIDs = (0 ..< count).map { i in
                i < plan.count ? plan[i] : ((i % 20) + 1)
            }
            return Self.oneHotLogits(tokenIDs: tokenIDs)
        }

        func dflashForwardWithCapture(
            inputIDs: MLXArray,
            cache: [KVCache],
            captureLayerIDs: Set<Int>
        ) -> (MLXArray, [Int: MLXArray]) {
            let seqLen = inputIDs.dim(1)
            forwardInputLengths.append(seqLen)

            // Keep KVCacheSimple offset realistic so rollback trim is exercised too.
            if let kv = cache.first as? KVCacheSimple {
                let dummy = MLXArray.zeros([1, 1, seqLen, 2], dtype: .float32)
                _ = kv.update(keys: dummy, values: dummy)
            }

            let logits: MLXArray
            if forwardCallIndex == 0 {
                // Prefill: final position predicts `firstTokenID`.
                var targets = Array(repeating: 1, count: seqLen)
                targets[seqLen - 1] = firstTokenID
                logits = Self.oneHotLogits(tokenIDs: targets)
            } else {
                let verifyIndex = forwardCallIndex - 1
                let plan = verifyIndex < verifyPlans.count
                    ? verifyPlans[verifyIndex]
                    : VerifyPlan(acceptCount: 0, nextToken: 2)
                let verifyIDs = inputIDs[0].asArray(Int.self)
                let maxAccept = max(0, min(plan.acceptCount, seqLen - 1))
                var posterior = Array(repeating: plan.nextToken, count: seqLen)
                for i in 0 ..< maxAccept {
                    posterior[i] = verifyIDs[i + 1]
                }
                if maxAccept < seqLen {
                    var rejectToken = plan.nextToken
                    if maxAccept < seqLen - 1 && rejectToken == verifyIDs[maxAccept + 1] {
                        rejectToken = (rejectToken + 1) % (DFlashRuntimeTests.vocabSize - 2) + 1
                    }
                    posterior[maxAccept] = rejectToken
                }
                logits = Self.oneHotLogits(tokenIDs: posterior)
            }
            forwardCallIndex += 1

            var captured: [Int: MLXArray] = [:]
            let hidden = MLXArray.zeros([1, seqLen, DFlashRuntimeTests.hiddenSize], dtype: .float32)
            for layerID in captureLayerIDs {
                captured[layerID] = hidden
            }
            return (logits, captured)
        }

        private static func oneHotLogits(tokenIDs: [Int]) -> MLXArray {
            let vocab = DFlashRuntimeTests.vocabSize
            var values = [Float](repeating: -10.0, count: tokenIDs.count * vocab)
            for (pos, id) in tokenIDs.enumerated() {
                values[pos * vocab + id] = 10.0
            }
            return MLXArray(values).reshaped(1, tokenIDs.count, vocab)
        }
    }

    private func extractTokensAndSummary(_ events: [DFlashEvent]) -> (tokens: [Int], summary: DFlashSummary?) {
        var tokens: [Int] = []
        var summary: DFlashSummary?
        for event in events {
            switch event {
            case .token(let id, _, _, _):
                tokens.append(id)
            case .summary(let s):
                summary = s
            default:
                break
            }
        }
        return (tokens, summary)
    }

    // MARK: - Cycle 1→2 prefetch sizing & draftCache single-append

    /// Cycle 1's `committedSegment` starts with `firstTokenID`, which was already
    /// appended to `generatedTokenIDs` after prefill. Double-counting it made Cycle 1
    /// prefetch `blockLen - 1`, miss the prefetch check on Cycle 2, and invoke
    /// `draftGreedy` a second time on the same `committedHidden` (double-appending to
    /// `draftCache` and shifting its RoPE offsets).
    func testCycleOnePrefetchMatchesCycleTwoBlockLengthWithoutRedrafting() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: 10,
            draftPlans: [
                [11, 12, 20, 21, 22],  // Cycle 1 draft (blockLen = 6): 11, 12 accepted
                [14, 15, 23, 24],      // Cycle 1 prefetch for Cycle 2 (blockLen = 5): 14, 15 accepted
                [17],                  // Cycle 2 prefetch for Cycle 3 (blockLen = 2): 17 accepted
            ],
            verifyPlans: [
                .init(acceptCount: 2, nextToken: 13),  // commits [10, 11, 12], stages 13
                .init(acceptCount: 2, nextToken: 16),  // commits [13, 14, 15], stages 16
                .init(acceptCount: 1, nextToken: 18),  // commits [16, 17] -> reaches maxNewTokens=8
            ]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 8,
            blockTokens: 6,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [10, 11, 12, 13, 14, 15, 16, 17])
        XCTAssertEqual(summary?.generatedTokenIDs, [10, 11, 12, 13, 14, 15, 16, 17])
        XCTAssertEqual(summary?.cyclesCompleted, 3)
        XCTAssertEqual(summary?.acceptedFromDraft, 5)
        XCTAssertEqual(
            target.draftBlockLengths, [6, 5, 2],
            "each decode cycle should draft once; Cycle 1 prefetch must match Cycle 2 blockLen (5), not 4 + re-draft 5")
    }

    /// Even when Cycle 1 accepts zero draft tokens (`committedIDs == [firstTokenID]`),
    /// `firstTokenYielded` must still be cleared and Cycle 1's prefetch must match
    /// Cycle 2's `blockLen` (3, not 2 + re-draft 3).
    func testCycleOneZeroAcceptancePrefetchMatchesCycleTwoBlockLength() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: 10,
            draftPlans: [
                [20, 21],  // Cycle 1 draft (blockLen = 3): 0 accepted
                [12, 13],  // Cycle 1 prefetch for Cycle 2 (blockLen = 3): 2 accepted
            ],
            verifyPlans: [
                .init(acceptCount: 0, nextToken: 11),  // commits [10], emits 0 new, stages 11
                .init(acceptCount: 2, nextToken: 14),  // commits [11, 12, 13] -> reaches maxNewTokens=4
            ]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 4,
            blockTokens: 4,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [10, 11, 12, 13])
        XCTAssertEqual(summary?.generatedTokenIDs, [10, 11, 12, 13])
        XCTAssertEqual(summary?.cyclesCompleted, 2)
        XCTAssertEqual(summary?.acceptedFromDraft, 2)
        XCTAssertEqual(
            target.draftBlockLengths, [3, 3],
            "Cycle 1 zero-acceptance prefetch must use blockLen=3 so Cycle 2 does not re-draft")
    }

    // MARK: - Stop-token termination

    /// When prefill already produces a stop token, the decode loop must not run at all.
    func testImmediateStopTokenAfterPrefillSkipsDecodeLoop() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: Self.stopToken,
            draftPlans: [[11, 12, 13]],
            verifyPlans: [.init(acceptCount: 3, nextToken: 14)]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 10,
            blockTokens: 4,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [Self.stopToken], "no tokens should be yielded after an immediate stop token")
        XCTAssertEqual(summary?.generatedTokenIDs, [Self.stopToken])
        XCTAssertEqual(summary?.cyclesCompleted, 0)
        XCTAssertEqual(summary?.acceptedFromDraft, 0)
        XCTAssertEqual(target.draftBlockLengths, [], "draft model must not run after an immediate stop token")
        XCTAssertEqual(target.forwardInputLengths, [3], "only the prefill forward pass should run")
    }

    /// A stop token inside a committed block must halt emission immediately (no post-stop
    /// tokens yielded or recorded in summary), skip the next prefetch, and count only
    /// accepted drafts up through the stop token.
    func testMidBlockStopTokenStopsEmissionPrefetchAndDraftAccounting() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: 10,
            draftPlans: [
                [Self.stopToken, 12, 13],  // Cycle 1 draft: stop token at draft index 0
            ],
            verifyPlans: [
                .init(acceptCount: 3, nextToken: 14),  // commits [10, 31, 12, 13]
            ]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 10,
            blockTokens: 4,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [10, Self.stopToken], "trailing committed tokens after EOS must not be yielded")
        XCTAssertEqual(summary?.generatedTokenIDs, [10, Self.stopToken])
        XCTAssertEqual(summary?.cyclesCompleted, 1)
        XCTAssertEqual(summary?.acceptedFromDraft, 1, "post-EOS accepted drafts must not inflate acceptedFromDraft")
        XCTAssertEqual(summary?.acceptanceRatio ?? -1, 0.5, accuracy: 1e-6)
        XCTAssertEqual(target.draftBlockLengths, [4], "no prefetch pass should run after hitting a stop token")
    }

    /// When the target model's next staged token (`posterior[acceptanceLen]`) is itself a
    /// stop token, emit it and finish immediately instead of prefetching and running a
    /// verify pass starting on the stop token.
    func testStopTokenAsStagedFirstNextEmitsWithoutExtraDraftOrVerify() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: 10,
            draftPlans: [
                [11, 20, 21],  // Cycle 1 draft: 11 accepted, 20 rejected -> posterior[1] = stopToken
                [22, 23, 24],  // Would only be used if a wasted prefetch/cycle 2 ran
            ],
            verifyPlans: [
                .init(acceptCount: 1, nextToken: Self.stopToken),
                .init(acceptCount: 2, nextToken: 25),
            ]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 10,
            blockTokens: 4,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [10, 11, Self.stopToken])
        XCTAssertEqual(summary?.generatedTokenIDs, [10, 11, Self.stopToken])
        XCTAssertEqual(summary?.cyclesCompleted, 1)
        XCTAssertEqual(summary?.acceptedFromDraft, 1)
        XCTAssertEqual(target.draftBlockLengths, [4], "must not prefetch drafts starting from a stop token")
        XCTAssertEqual(target.forwardInputLengths, [3, 4], "must not run a second verify pass starting from a stop token")
    }

    /// Mid-block stop token on Cycle 2+ (where index 0 of `committedIDs` is `stagedFirst`
    /// rather than the already-emitted prefill token): emits up through EOS, drops later
    /// committed tokens, skips prefetch, and counts only accepted drafts up through EOS.
    func testCycleTwoMidBlockStopTokenStopsEmissionAndDraftAccounting() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: 10,
            draftPlans: [
                [11, 20, 21],              // Cycle 1 draft (blockLen = 4): 11 accepted, stages 12
                [Self.stopToken, 14, 15],  // Cycle 1 prefetch for Cycle 2 (blockLen = 4): stop at draft 0
            ],
            verifyPlans: [
                .init(acceptCount: 1, nextToken: 12),  // commits [10, 11], stages 12
                .init(acceptCount: 3, nextToken: 16),  // commits [12, 31, 14, 15]
            ]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 10,
            blockTokens: 4,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [10, 11, 12, Self.stopToken])
        XCTAssertEqual(summary?.generatedTokenIDs, [10, 11, 12, Self.stopToken])
        XCTAssertEqual(summary?.cyclesCompleted, 2)
        XCTAssertEqual(summary?.acceptedFromDraft, 2, "11 from cycle 1 + EOS from cycle 2; 14 and 15 discarded")
        XCTAssertEqual(summary?.acceptanceRatio ?? -1, 0.5, accuracy: 1e-6)
        XCTAssertEqual(target.draftBlockLengths, [4, 4], "no prefetch after Cycle 2 hits EOS")
    }

    /// When emitted tokens from `committedIDs` already reach `maxNewTokens`, a stop token
    /// in `stagedFirstNext` must not be emitted past the token limit.
    func testStopTokenAsStagedFirstNextDoesNotExceedMaxNewTokens() throws {
        let draft = try makeTinyDraftModel(blockSize: 8)
        let target = MockDFlashTargetModel(
            firstTokenID: 10,
            draftPlans: [
                [20],  // Cycle 1 draft (blockLen = 2): rejected -> stages 11
                [12],  // Cycle 1 prefetch for Cycle 2 (blockLen = 2): accepted -> hits maxNewTokens=3
            ],
            verifyPlans: [
                .init(acceptCount: 0, nextToken: 11),              // commits [10], emits 0 new, stages 11
                .init(acceptCount: 1, nextToken: Self.stopToken),  // commits [11, 12] -> reaches 3; EOS is token #4
            ]
        )

        let events = try DFlashRuntime.generateSync(
            targetModel: target,
            draftModel: draft,
            promptTokens: [1, 2, 3],
            maxNewTokens: 3,
            blockTokens: 4,
            stopTokenIDs: [Self.stopToken]
        )
        let (tokens, summary) = extractTokensAndSummary(events)

        XCTAssertEqual(tokens, [10, 11, 12], "stagedFirstNext EOS must not be emitted once maxNewTokens is reached")
        XCTAssertEqual(summary?.generatedTokenIDs, [10, 11, 12])
        XCTAssertEqual(summary?.cyclesCompleted, 2)
        XCTAssertEqual(summary?.acceptedFromDraft, 1)
        XCTAssertEqual(target.draftBlockLengths, [2, 2])
    }
}
