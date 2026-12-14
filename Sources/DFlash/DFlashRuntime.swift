// Copyright 2026 SwiftLM Contributors
// MIT License — see LICENSE file
// Based on DFlash (arXiv:2602.06036)

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Model Introspection Protocol

/// Protocol that target models can conform to in order to expose their
/// internal structure for DFlash speculative decoding.
///
/// The DFlash runtime needs to:
/// 1. Access the embedding layer for draft noise embeddings
/// 2. Access the lm_head for draft logits
/// 3. Run a custom forward pass that captures intermediate hidden states
/// 4. Determine if the model has hybrid GDN layers
public protocol DFlashTargetModel: LanguageModel {
    /// Embed token IDs and return the embedding vectors.
    func dflashEmbedTokens(_ tokens: MLXArray) -> MLXArray

    /// Compute logits from hidden states (via lm_head or tied weights).
    func dflashLmHeadLogits(_ hiddenStates: MLXArray) -> MLXArray

    /// Run a forward pass capturing hidden states at the specified layer indices.
    ///
    /// - Parameters:
    ///   - inputIDs: Input token IDs [1, seqLen]
    ///   - cache: The KV cache array
    ///   - captureLayerIDs: Set of 0-based layer indices whose output to capture
    /// - Returns: Tuple of (logits, captured hidden states keyed by layerID+1)
    func dflashForwardWithCapture(
        inputIDs: MLXArray,
        cache: [KVCache],
        captureLayerIDs: Set<Int>
    ) -> (MLXArray, [Int: MLXArray])

    /// Whether the model contains hybrid GatedDeltaNet layers.
    var dflashIsHybridGDN: Bool { get }

    /// Whether the hybrid GDN layers should use full innovation-tape rollback
    /// (RecurrentRollbackCache) vs lightweight snapshot-only rollback
    /// (MambaSnapshotCache). Tape rollback is more accurate but ~30% slower
    /// on large models due to the per-step innovation tensor overhead.
    /// Default: true (tape rollback).
    var dflashUseTapeRollback: Bool { get }
}

// Default: tape rollback for backward compatibility.
public extension DFlashTargetModel {
    var dflashUseTapeRollback: Bool { true }
}

// MARK: - DFlash Generation Event

/// Events emitted during DFlash generation.
public enum DFlashEvent: Sendable {
    /// Prefill completed
    case prefill(promptTokenCount: Int, prefillUs: Double)
    /// Prefill progress (chunked)
    case prefillProgress(tokensProcessed: Int, tokensTotal: Int)
    /// A token was generated
    case token(tokenID: Int, generatedTokens: Int, acceptanceRatio: Double, cyclesCompleted: Int)
    /// Generation summary
    case summary(DFlashSummary)
}

/// Summary statistics for a DFlash generation run.
public struct DFlashSummary: Sendable {
    public let elapsedUs: Double
    public let promptTokenCount: Int
    public let generatedTokenIDs: [Int]
    public let acceptedFromDraft: Int
    public let acceptanceRatio: Double
    public let blockTokens: Int
    public let cyclesCompleted: Int
    public let phaseTimingsUs: PhaseTimings

    public struct PhaseTimings: Sendable {
        public let prefill: Double
        public let draft: Double
        public let verify: Double
        public let replay: Double
    }

    public var generationTokens: Int { generatedTokenIDs.count }
    public var tokensPerSecond: Double {
        let genUs = elapsedUs - phaseTimingsUs.prefill
        return genUs > 0 ? Double(generationTokens) / (genUs / 1_000_000.0) : 0
    }
}

// MARK: - DFlash Runtime

/// The main DFlash speculative decoding runtime.
///
/// Orchestrates the block-diffusion draft → verify → accept/reject → rollback
/// cycle for lossless speculative decoding on Apple Silicon.
public enum DFlashRuntime {

    // MARK: - Token Utilities

    /// Build a suppress token mask from a list of token IDs.
    public static func buildSuppressTokenMask(
        vocabSize: Int,
        suppressTokenIDs: [Int]?
    ) -> MLXArray? {
        let ids = Set((suppressTokenIDs ?? []).filter { $0 >= 0 && $0 < vocabSize })
        guard !ids.isEmpty else { return nil }
        var mask = [Bool](repeating: false, count: vocabSize)
        for id in ids { mask[id] = true }
        return MLXArray(mask)
    }

    /// Greedy token selection with optional suppress mask.
    public static func greedyTokensWithMask(
        logits: MLXArray,
        suppressTokenMask: MLXArray? = nil
    ) -> MLXArray {
        if let mask = suppressTokenMask {
            let floor = MLXArray(-1e9, dtype: logits.dtype)
            let maskedLogits = MLX.where(mask, floor, logits)
            return argMax(maskedLogits, axis: -1).asType(.uint32)
        }
        return argMax(logits, axis: -1).asType(.uint32)
    }

    /// Match the acceptance length between drafted and posterior tokens.
    /// Returns the number of consecutive matches starting from position 0.
    /// E.g. if drafted=[1,2,3] and posterior=[1,2,5], returns 2.
    public static func matchAcceptanceLength(
        draftedTokens: MLXArray,
        posteriorTokens: MLXArray
    ) -> MLXArray {
        let count = draftedTokens.dim(0)
        guard count > 0 else { return MLXArray(0, dtype: .int32) }
        let matches = (draftedTokens .== posteriorTokens).asType(.int32)
        // cumprod: [1,1,0,...] for consecutive matches, then sum counts them
        return cumprod(matches, axis: 0).sum(axis: 0, keepDims: false)
    }

    // MARK: - Target Cache Management

    /// Create the appropriate cache entries for the target model.
    /// For hybrid GDN models, replaces MambaCache with a rollback-capable variant:
    ///   - dflashUseTapeRollback=true  → RecurrentRollbackCache (accurate, ~30% slower on large models)
    ///   - dflashUseTapeRollback=false → MambaSnapshotCache (snapshot-only, O(1) overhead)
    public static func makeTargetCache(
        targetModel: any DFlashTargetModel
    ) throws -> [KVCache] {
        // `LanguageModel.newCache(parameters:)` is `throws` as of mlx-swift-lm
        // commit 348ff97; propagate rather than swallow since a model's cache
        // construction can legitimately fail (e.g. unsupported cache config).
        var cache = try targetModel.newCache(parameters: nil)
        if targetModel.dflashIsHybridGDN {
            for i in 0 ..< cache.count {
                if cache[i] is MambaCache {
                    cache[i] = targetModel.dflashUseTapeRollback
                        ? RecurrentRollbackCache()
                        : MambaSnapshotCache()
                }
            }
        }
        return cache
    }

    /// Arm all rollback-capable caches in the target model.
    /// RecurrentRollbackCache arms for innovation-tape recording.
    /// MambaSnapshotCache takes a lazy state snapshot (O(1), no GPU copy).
    /// A plain MambaCache (the recurrent layers of a model the runtime does not treat as
    /// hybrid, e.g. Qwen3.5's gated delta net layers) checkpoints its state, so a partial
    /// acceptance can restore it and replay the committed tokens; see
    /// `replayCommittedTokens`.
    public static func armTargetRollback(targetCache: [KVCache], prefixLen: Int) {
        for cache in targetCache {
            if let rollbackCache = cache as? DFlashRollbackCache {
                rollbackCache.armRollback(prefixLen: prefixLen)
            } else if let mambaCache = cache as? MambaCache {
                mambaCache.checkpoint()
            }
        }
    }

    /// True when a partial acceptance cannot be rolled back in place: a plain MambaCache
    /// restores its pre-verify checkpoint whole, so the accepted tokens have to be run
    /// through the target again. Rollback-capable caches and attention caches do not need it.
    public static func needsReplayAfterPartialAcceptance(_ cacheEntries: [KVCache]) -> Bool {
        cacheEntries.contains { $0 is MambaCache && !($0 is DFlashRollbackCache) }
    }

    /// Rolls every layer back to the prefix the verify pass started from and runs the
    /// committed tokens (the staged first token and the accepted drafts) through the target
    /// again, so the recurrent state holds exactly the accepted prefix. Attention layers are
    /// trimmed to the prefix first, so the replay appends them once. This is what
    /// mlx-swift-lm's draft-model speculative loop does on a rejection with recurrent layers.
    ///
    /// `forward` runs the target on `[1, n]` token ids against the cache; its output is not
    /// needed, the verify pass already captured the hidden states of the committed tokens.
    ///
    /// - Returns: Time spent on the replay in nanoseconds.
    @discardableResult
    public static func replayCommittedTokens(
        _ cacheEntries: [KVCache],
        prefixLen: Int,
        committed: MLXArray,
        forward: (MLXArray) -> MLXArray
    ) -> Int {
        let startNs = Int(DispatchTime.now().uptimeNanoseconds)
        for cache in cacheEntries {
            if cache is DFlashRollbackCache {
                continue
            } else if let mambaCache = cache as? MambaCache {
                // Any n > 0 restores the checkpoint `armTargetRollback` took.
                mambaCache.trim(1)
            } else if cache.isTrimmable, cache.offset > prefixLen {
                cache.trim(cache.offset - prefixLen)
            }
        }
        eval(forward(committed.reshaped(1, -1)))
        return Int(DispatchTime.now().uptimeNanoseconds) - startNs
    }

    /// Restore the target cache after partial acceptance of draft tokens.
    ///
    /// RecurrentRollbackCache: replays innovation tape for accepted steps (exact).
    /// MambaSnapshotCache: restores pre-verify snapshot (fast, loses accepted steps).
    /// KVCacheSimple: trims KV entries for rejected tokens.
    ///
    /// For KVCacheSimple: trim to remove rejected tokens' KV entries.
    ///
    /// - Returns: Time spent on replay in nanoseconds
    @discardableResult
    public static func restoreTargetCacheAfterAcceptance(
        _ cacheEntries: [KVCache],
        targetLen: Int,
        acceptanceLength: Int,
        draftedTokens: Int
    ) -> Int {
        let fullyAccepted = draftedTokens > 0 && acceptanceLength == draftedTokens
        var replayNs: Int = 0

        for cache in cacheEntries {
            if let rollbackCache = cache as? DFlashRollbackCache {
                if fullyAccepted {
                    rollbackCache.clearTransients()
                    continue
                }
                let startNs = Int(DispatchTime.now().uptimeNanoseconds)
                rollbackCache.rollback(nAccepted: acceptanceLength)
                replayNs += Int(DispatchTime.now().uptimeNanoseconds) - startNs
            } else if let mambaCache = cache as? MambaCache {
                // Plain MambaCache: this path runs when nothing was rejected (every draft
                // accepted, or no draft at all), so the state is right as it is. Drop the
                // checkpoint `armTargetRollback` took; a partial acceptance is handled by
                // `replayCommittedTokens` instead.
                mambaCache.trim(0)
                mambaCache.offset = targetLen
            } else if cache.isTrimmable {
                let offset = cache.offset
                if offset > targetLen {
                    let startNs = Int(DispatchTime.now().uptimeNanoseconds)
                    cache.trim(offset - targetLen)
                    replayNs += Int(DispatchTime.now().uptimeNanoseconds) - startNs
                }
            }
        }

        return replayNs
    }

    // MARK: - Main Generation Loop

    /// Generate tokens using DFlash speculative decoding.
    ///
    /// - Parameters:
    ///   - targetModel: The target (large) language model (must conform to DFlashTargetModel)
    ///   - draftModel: The DFlash block-diffusion draft model
    ///   - promptTokens: Pre-tokenized prompt token IDs
    ///   - maxNewTokens: Maximum number of new tokens to generate
    ///   - blockTokens: Number of tokens per draft block (default: draft model's block_size)
    ///   - stopTokenIDs: Token IDs that signal end of generation
    ///   - suppressTokenIDs: Token IDs to suppress during generation
    ///   - draftSinkSize: Sink tokens to keep in draft cache
    ///   - draftWindowSize: Sliding window size for draft cache
    /// - Returns: AsyncStream of DFlashEvent values
    public static func generate(
        targetModel: any DFlashTargetModel,
        draftModel: DFlashDraftModel,
        promptTokens: [Int],
        maxNewTokens: Int,
        blockTokens: Int? = nil,
        stopTokenIDs: [Int] = [],
        suppressTokenIDs: [Int]? = nil,
        draftSinkSize: Int = 64,
        draftWindowSize: Int = 1024
    ) -> AsyncStream<DFlashEvent> {
        // Streaming: yield events from inside the generation loop
        // via a Continuation, avoiding the buffered-array bottleneck.
        AsyncStream(bufferingPolicy: .unbounded) { continuation in
            let task = Task {
                do {
                    try generateStreaming(
                        targetModel: targetModel,
                        draftModel: draftModel,
                        promptTokens: promptTokens,
                        maxNewTokens: maxNewTokens,
                        blockTokens: blockTokens,
                        stopTokenIDs: stopTokenIDs,
                        suppressTokenIDs: suppressTokenIDs,
                        draftSinkSize: draftSinkSize,
                        draftWindowSize: draftWindowSize,
                        yield: { event in
                            guard !Task.isCancelled else { return }
                            continuation.yield(event)
                        }
                    )
                } catch {
                    // `generate()` returns a plain `AsyncStream<DFlashEvent>`, not
                    // an `AsyncThrowingStream`, so a failure here (e.g. cache
                    // construction failing inside `makeTargetCache`) cannot be
                    // re-thrown to the consumer. Log it and end the stream early;
                    // this mirrors the pre-existing behavior of any other early
                    // return from this loop (the consumer just sees no more
                    // events, exactly as if generation stopped normally).
                    FileHandle.standardError.write(
                        Data("[DFlashRuntime] generate() aborted: \(error)\n".utf8))
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Synchronous generation that returns all events at once.
    /// Kept for backward compatibility — delegates to the streaming implementation.
    public static func generateSync(
        targetModel: any DFlashTargetModel,
        draftModel: DFlashDraftModel,
        promptTokens: [Int],
        maxNewTokens: Int,
        blockTokens: Int? = nil,
        stopTokenIDs: [Int] = [],
        suppressTokenIDs: [Int]? = nil,
        draftSinkSize: Int = 64,
        draftWindowSize: Int = 1024
    ) throws -> [DFlashEvent] {
        var events: [DFlashEvent] = []
        try generateStreaming(
            targetModel: targetModel,
            draftModel: draftModel,
            promptTokens: promptTokens,
            maxNewTokens: maxNewTokens,
            blockTokens: blockTokens,
            stopTokenIDs: stopTokenIDs,
            suppressTokenIDs: suppressTokenIDs,
            draftSinkSize: draftSinkSize,
            draftWindowSize: draftWindowSize,
            yield: { events.append($0) }
        )
        return events
    }

    /// Core streaming generation loop. Takes a yield closure so it can be
    /// used both from the async `generate()` (via Continuation) and the
    /// synchronous `generateSync()` (buffering into an array).
    private static func generateStreaming(
        targetModel: any DFlashTargetModel,
        draftModel: DFlashDraftModel,
        promptTokens: [Int],
        maxNewTokens: Int,
        blockTokens: Int?,
        stopTokenIDs: [Int],
        suppressTokenIDs: [Int]?,
        draftSinkSize: Int,
        draftWindowSize: Int,
        yield: (DFlashEvent) -> Void
    ) throws {
        let promptLen = promptTokens.count
        guard promptLen > 0 && maxNewTokens > 0 else { return }

        let promptArray = MLXArray(promptTokens.map { Int32($0) }).reshaped(1, -1).asType(.uint32)

        // Detect engine and create caches
        let engine: any DFlashEngine = targetModel.dflashIsHybridGDN
            ? HybridGDNEngine()
            : FullAttentionEngine()

        let draftBackend = DFlashDraftBackend()

        let targetCache = try makeTargetCache(targetModel: targetModel)

        let draftCache = draftBackend.makeCache(
            draftModel: draftModel,
            sinkSize: draftSinkSize,
            windowSize: draftWindowSize
        )

        let targetLayerIDList = draftModel.targetLayerIDs
        let captureLayerIDs = Set(targetLayerIDList.map { $0 + 1 })
        let maskTokenID = draftModel.maskTokenID

        let startNanos = DispatchTime.now().uptimeNanoseconds

        // ── Prefill ────────────────────────────────────────────────
        let prefillStepSize = 2048
        var targetHidden: MLXArray?
        var prefillLogits: MLXArray!

        for chunkStart in stride(from: 0, to: promptLen, by: prefillStepSize) {
            let chunkEnd = min(chunkStart + prefillStepSize, promptLen)
            let chunkIDs = promptArray[0..., chunkStart ..< chunkEnd]

            let (chunkLogits, chunkHidden) = targetModel.dflashForwardWithCapture(
                inputIDs: chunkIDs,
                cache: targetCache,
                captureLayerIDs: captureLayerIDs
            )

            // Batched asyncEval: enqueue everything without blocking
            asyncEval(chunkLogits)
            for (_, v) in chunkHidden { asyncEval(v) }

            let feat = extractContextFeatureFromDict(
                capturedDict: chunkHidden,
                targetLayerIDs: targetLayerIDList
            )

            if targetHidden == nil {
                targetHidden = MLXArray.zeros(
                    [feat.dim(0), promptLen, feat.dim(-1)],
                    dtype: feat.dtype
                )
            }
            targetHidden![0..., chunkStart ..< chunkEnd, 0...] = feat
            eval(targetHidden!)

            prefillLogits = chunkLogits

            if DFlashDumper.isEnabled {
                DFlashDumper.save("swift_target_hidden", targetHidden!)
                DFlashDumper.save("swift_prefill_logits", chunkLogits)
            }

            yield(.prefillProgress(
                tokensProcessed: chunkEnd,
                tokensTotal: promptLen
            ))
        }

        MLX.Memory.clearCache()

        let prefillNanos = Int(DispatchTime.now().uptimeNanoseconds) - Int(startNanos)

        let suppressTokenMask = buildSuppressTokenMask(
            vocabSize: Int(prefillLogits.dim(-1)),
            suppressTokenIDs: suppressTokenIDs
        )

        var stagedFirst = greedyTokensWithMask(
            logits: prefillLogits[0..., -1, 0...],
            suppressTokenMask: suppressTokenMask
        ).reshaped(-1)

        yield(.prefill(
            promptTokenCount: promptLen,
            prefillUs: Double(prefillNanos) / 1000.0
        ))

        // Yield the first token
        let firstTokenID = Int(stagedFirst.item(Int.self))
        yield(.token(
            tokenID: firstTokenID,
            generatedTokens: 1,
            acceptanceRatio: 0.0,
            cyclesCompleted: 0
        ))

        // ── Generation Loop ───────────────────────────────────────
        let draftBlockSize = draftModel.blockSize
        let requestedBlockTokens = blockTokens ?? draftBlockSize
        let effectiveBlockTokens = max(1, min(requestedBlockTokens, draftBlockSize))
        let verifyLenCap = effectiveBlockTokens

        var generatedTokenIDs: [Int] = []
        var acceptedFromDraft = 0
        var cyclesCompleted = 0
        var start = promptLen
        var firstTokenYielded = false

        generatedTokenIDs.append(firstTokenID)
        firstTokenYielded = true

        let maskTokenTail = MLXArray.full(
            [max(0, effectiveBlockTokens - 1)],
            values: MLXArray(Int32(maskTokenID), dtype: .uint32)
        )

        var verifyNsTotal: Int = 0
        var draftNsTotal: Int = 0
        var replayNsTotal: Int = 0

        // Precompute stop token set for O(1) lookup
        let stopTokenSet = Set(stopTokenIDs)
        let firstIsStop = stopTokenSet.contains(firstTokenID)

        // Prefetch state: the draft for the NEXT cycle can be overlapped
        // with the current cycle's rollback.
        var prefetchedDraft: MLXArray?
        var prefetchedBlockLen: Int?

        while !firstIsStop && generatedTokenIDs.count < maxNewTokens {
            // The consumer may be gone (stop sequence hit, client disconnected): the
            // wrapper task is cancelled, and this loop must stop computing, not just
            // stop yielding (#224).
            if Task.isCancelled { break }
            let remaining = maxNewTokens - generatedTokenIDs.count
            let blockLen = max(1, min(effectiveBlockTokens, remaining))

            // ── Draft Phase ──────────────────────────────────────
            // Use prefetched draft if available and blockLen matches
            var drafted: MLXArray?
            let currentStagedFirst = stagedFirst
            if blockLen > 1 {
                if let pf = prefetchedDraft, prefetchedBlockLen == blockLen {
                    drafted = pf
                    prefetchedDraft = nil
                    prefetchedBlockLen = nil
                } else {
                    prefetchedDraft = nil
                    prefetchedBlockLen = nil
                    let draftStart = Int(DispatchTime.now().uptimeNanoseconds)
                    drafted = draftBackend.draftGreedy(
                        targetModel: targetModel,
                        draftModel: draftModel,
                        draftCache: draftCache,
                        stagedFirst: stagedFirst,
                        targetHidden: targetHidden!,
                        blockLen: blockLen,
                        maskTokenTail: maskTokenTail,
                        suppressTokenMask: suppressTokenMask
                    )
                    draftNsTotal += Int(DispatchTime.now().uptimeNanoseconds) - draftStart
                }
                if DFlashDumper.isEnabled {
                    DFlashDumper.save("swift_cycle_draft", drafted ?? MLXArray())
                }
            }

            // ── Verify Phase ────────────────────────────────────
            let verifyTokenCount = min(blockLen, verifyLenCap)
            let verifyTokenIDs: MLXArray
            if blockLen <= 1 {
                verifyTokenIDs = currentStagedFirst[..<1]
            } else if let drafted = drafted, verifyTokenCount > 1 {
                verifyTokenIDs = concatenated(
                    [currentStagedFirst[..<1], drafted[..<(verifyTokenCount - 1)]],
                    axis: 0
                )
            } else {
                verifyTokenIDs = currentStagedFirst[..<1]
            }
            let verifyIDs = verifyTokenIDs[.newAxis]

            armTargetRollback(targetCache: targetCache, prefixLen: start)

            let verifyStart = Int(DispatchTime.now().uptimeNanoseconds)
            let (verifyLogits, verifyHiddenStates) = targetModel.dflashForwardWithCapture(
                inputIDs: verifyIDs,
                cache: targetCache,
                captureLayerIDs: captureLayerIDs
            )
            // Batched asyncEval: enqueue logits + all hidden states without blocking
            asyncEval(verifyLogits)
            for v in verifyHiddenStates.values { asyncEval(v) }
            verifyNsTotal += Int(DispatchTime.now().uptimeNanoseconds) - verifyStart

            // ── Accept/Reject ──────────────────────────────────
            let posterior = greedyTokensWithMask(
                logits: verifyLogits[0],
                suppressTokenMask: suppressTokenMask
            )
            // Don't asyncEval(posterior) here — we need .item() immediately below
            if DFlashDumper.isEnabled {
                DFlashDumper.save("swift_cycle_posterior", posterior)
                DFlashDumper.saveInt("swift_cycle_verifyIDs", verifyTokenIDs)
            }

            let acceptanceLen: Int
            if verifyTokenIDs.dim(0) > 1 {
                acceptanceLen = Int(
                    matchAcceptanceLength(
                        draftedTokens: verifyTokenIDs[1...],
                        posteriorTokens: posterior[..<(verifyTokenIDs.dim(0) - 1)]
                    ).item(Int.self)
                )
            } else {
                acceptanceLen = 0
            }
            print("[DFlash] Cycle \(cyclesCompleted + 1): blockLen=\(blockLen), verifyLen=\(verifyTokenIDs.dim(0)), acceptanceLen=\(acceptanceLen), commitCount=\(1 + acceptanceLen)")
            fflush(stdout)

            let committedHidden = extractContextFeatureFromDict(
                capturedDict: verifyHiddenStates,
                targetLayerIDs: targetLayerIDList
            )[0..., ..<(1 + acceptanceLen), 0...]
            // asyncEval: don't block — prefetch + rollback can overlap
            asyncEval(committedHidden)

            let commitCount = 1 + acceptanceLen
            let committedSegment = verifyTokenIDs[..<(commitCount)]
            let committedIDs = committedSegment.asArray(Int.self)

            let stagedFirstNext = posterior[acceptanceLen ..< (acceptanceLen + 1)]

            // Decide which committed tokens will actually be emitted this cycle before
            // sizing the next prefetch. Cycle 1 skips index 0 (`firstTokenID` was already
            // appended after prefill); double-counting it made Cycle 1 prefetch with
            // `blockLen - 1`, miss Cycle 2's cache check, and re-run `draftGreedy` on the
            // same `committedHidden` (double-appending to `draftCache`). Stopping at the
            // first stop token here also keeps post-stop tokens out of emission/summary
            // and skips wasted prefetch passes.
            let wasFirstTokenYielded = firstTokenYielded
            let emitStart = wasFirstTokenYielded ? 1 : 0
            let maxEmittable = max(0, maxNewTokens - generatedTokenIDs.count)
            var tokensToEmit: [Int] = []
            var hitStop = false
            if emitStart < committedIDs.count && maxEmittable > 0 {
                tokensToEmit.reserveCapacity(min(committedIDs.count - emitStart, maxEmittable))
                for tokenID in committedIDs[emitStart...] {
                    tokensToEmit.append(tokenID)
                    if stopTokenSet.contains(tokenID) {
                        hitStop = true
                        break
                    }
                    if tokensToEmit.count >= maxEmittable {
                        break
                    }
                }
            }
            let nextGeneratedCount = generatedTokenIDs.count + tokensToEmit.count
            let nextRemaining = maxNewTokens - nextGeneratedCount
            let nextStagedTokenID: Int?
            let nextStagedIsStop: Bool
            if !hitStop && nextRemaining > 0 && !stopTokenSet.isEmpty {
                let candidate = Int(stagedFirstNext.item(Int.self))
                nextStagedTokenID = candidate
                nextStagedIsStop = stopTokenSet.contains(candidate)
            } else {
                nextStagedTokenID = nil
                nextStagedIsStop = false
            }

            // ── Prefetch next draft (overlaps with rollback on GPU) ──
            let nextBlockLen = max(1, min(effectiveBlockTokens, nextRemaining))
            if !hitStop && !nextStagedIsStop && nextBlockLen > 1 && nextRemaining > 0 {
                prefetchedDraft = draftBackend.draftGreedy(
                    targetModel: targetModel,
                    draftModel: draftModel,
                    draftCache: draftCache,
                    stagedFirst: stagedFirstNext,
                    targetHidden: committedHidden,
                    blockLen: nextBlockLen,
                    maskTokenTail: maskTokenTail,
                    suppressTokenMask: suppressTokenMask
                )
                prefetchedBlockLen = nextBlockLen
                asyncEval(prefetchedDraft!)
            } else {
                prefetchedDraft = nil
                prefetchedBlockLen = nil
            }

            // ── Rollback ───────────────────────────────────────
            let prefixLen = start
            start += commitCount
            targetHidden = committedHidden
            let draftedTokens = blockLen - 1
            let replayNs: Int
            if draftedTokens > 0, acceptanceLen < draftedTokens,
               needsReplayAfterPartialAcceptance(targetCache)
            {
                // Recurrent layers the runtime cannot roll back in place: they are
                // restored to the pre-verify checkpoint and the committed tokens run
                // through the target again. Before this, their state kept the rejected
                // drafts and the generation degenerated after the first block.
                replayNs = replayCommittedTokens(
                    targetCache, prefixLen: prefixLen, committed: committedSegment
                ) { ids in
                    targetModel.dflashForwardWithCapture(
                        inputIDs: ids, cache: targetCache, captureLayerIDs: []
                    ).0
                }
            } else {
                replayNs = engine.rollback(
                    targetCache: targetCache,
                    targetLen: start,
                    acceptanceLength: acceptanceLen,
                    draftedTokens: draftedTokens
                )
            }
            replayNsTotal += replayNs
            cyclesCompleted += 1
            let emittedAcceptedDrafts = wasFirstTokenYielded
                ? tokensToEmit.count
                : max(0, tokensToEmit.count - 1)
            acceptedFromDraft += emittedAcceptedDrafts

            // ── Emit tokens ───────────────────────────────────
            firstTokenYielded = false
            for tokenID in tokensToEmit {
                generatedTokenIDs.append(tokenID)

                let acceptanceRatio = generatedTokenIDs.count > 0
                    ? Double(acceptedFromDraft) / Double(generatedTokenIDs.count)
                    : 0.0
                yield(.token(
                    tokenID: tokenID,
                    generatedTokens: generatedTokenIDs.count,
                    acceptanceRatio: acceptanceRatio,
                    cyclesCompleted: cyclesCompleted
                ))
            }

            if hitStop { break }

            if nextStagedIsStop, let stopID = nextStagedTokenID {
                generatedTokenIDs.append(stopID)
                let acceptanceRatio = generatedTokenIDs.count > 0
                    ? Double(acceptedFromDraft) / Double(generatedTokenIDs.count)
                    : 0.0
                yield(.token(
                    tokenID: stopID,
                    generatedTokens: generatedTokenIDs.count,
                    acceptanceRatio: acceptanceRatio,
                    cyclesCompleted: cyclesCompleted
                ))
                break
            }

            stagedFirst = stagedFirstNext
        }

        // ── Summary ────────────────────────────────────────────
        let elapsedNanos = Int(DispatchTime.now().uptimeNanoseconds) - Int(startNanos)
        let acceptanceRatio = generatedTokenIDs.count > 0
            ? Double(acceptedFromDraft) / Double(generatedTokenIDs.count)
            : 0.0

        yield(.summary(DFlashSummary(
            elapsedUs: Double(elapsedNanos) / 1000.0,
            promptTokenCount: promptLen,
            generatedTokenIDs: generatedTokenIDs,
            acceptedFromDraft: acceptedFromDraft,
            acceptanceRatio: acceptanceRatio,
            blockTokens: effectiveBlockTokens,
            cyclesCompleted: cyclesCompleted,
            phaseTimingsUs: .init(
                prefill: Double(prefillNanos) / 1000.0,
                draft: Double(draftNsTotal) / 1000.0,
                verify: Double(verifyNsTotal) / 1000.0,
                replay: Double(replayNsTotal) / 1000.0
            )
        )))
    }
}
