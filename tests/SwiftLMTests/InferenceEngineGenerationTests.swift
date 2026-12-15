import XCTest
import Foundation
import MLX
import MLXNN
import MLXLMCommon
@testable import MLXInferenceCore

// MARK: - InferenceEngine.generate() lifecycle, cancellation, seeding, maxTokens, and stop markers
//
// Exercises the real `InferenceEngine.generate(...)`, `stopGeneration()`, `unload()`, and
// `load(...)` flows end-to-end against a tiny in-memory `ModelContainer` (no downloads or
// weights required). Covers:
//   1. `config.seed` forwarded to `GenerateParameters.seed` for reproducible sampling.
//   2. `maxTokens` emits all N tokens (including `maxTokens == 1`) instead of dropping the Nth.
//   3. `stopGeneration()`, consumer early break, and `unload()` cancel the active generation
//      task and preserve the right `ModelState` without clobbering subsequent state.
//   4. `stopGeneration()` never overwrites `.error(...)` with `.ready(...)` after a failed load.
//   5. Stop markers trim trailing text in the same chunk, hold split prefixes across chunks,
//      flush non-matching held tails at EOF, and never emit empty `GenerationToken` chunks.
final class InferenceEngineGenerationTests: XCTestCase {

    // MARK: - In-memory test doubles

    private struct TableTokenizer: MLXLMCommon.Tokenizer, Sendable {
        let table: [Int: String]
        let eosTokenID: Int?

        init(table: [Int: String], eosTokenID: Int? = nil) {
            self.table = table
            self.eosTokenID = eosTokenID
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1, 2] }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { table[$0] ?? "" }.joined()
        }

        func convertTokenToId(_ token: String) -> Int? {
            if let eosTokenID, token == "<eos>" { return eosTokenID }
            return table.first(where: { $0.value == token })?.key
        }

        func convertIdToToken(_ id: Int) -> String? {
            if let eosTokenID, id == eosTokenID { return "<eos>" }
            return table[id]
        }

        var bosToken: String? { nil }
        var eosToken: String? { eosTokenID == nil ? nil : "<eos>" }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            [1, 2]
        }
    }

    private struct FixedProcessor: UserInputProcessor {
        func prepare(input: UserInput) async throws -> LMInput {
            LMInput(tokens: MLXArray([Int32(1), Int32(2)]))
        }
    }

    /// Cooperative async gate for deterministic cancellation timing without blocking the pool.
    private final class AsyncGate: @unchecked Sendable {
        private let lock = NSLock()
        private var entered = false
        private var enterWaiter: CheckedContinuation<Void, Never>?
        private var released = false
        private var releaseWaiter: CheckedContinuation<Void, Never>?

        func waitUntilEntered() async {
            await withCheckedContinuation { cont in
                let alreadyEntered: Bool = lock.withLock {
                    if entered { return true }
                    enterWaiter = cont
                    return false
                }
                if alreadyEntered {
                    cont.resume()
                }
            }
        }

        func signalEnteredAndWaitForRelease() async {
            let waiterToResume: CheckedContinuation<Void, Never>? = lock.withLock {
                entered = true
                let w = enterWaiter
                enterWaiter = nil
                return w
            }
            waiterToResume?.resume()

            await withCheckedContinuation { cont in
                let alreadyReleased: Bool = lock.withLock {
                    if released { return true }
                    releaseWaiter = cont
                    return false
                }
                if alreadyReleased {
                    cont.resume()
                }
            }
        }

        func release() {
            let waiterToResume: CheckedContinuation<Void, Never>? = lock.withLock {
                released = true
                let w = releaseWaiter
                releaseWaiter = nil
                return w
            }
            waiterToResume?.resume()
        }
    }

    /// Processor that pauses in `prepare(input:)` until released so tests can cancel the
    /// consumer during prompt preparation and verify `InferenceEngine.state` recovers to `.ready`.
    private struct GatedProcessor: UserInputProcessor {
        let gate: AsyncGate

        func prepare(input: UserInput) async throws -> LMInput {
            await gate.signalEnteredAndWaitForRelease()
            return LMInput(tokens: MLXArray([Int32(1), Int32(2)]))
        }
    }

    /// Tiny in-memory LanguageModel with configurable logit mode:
    /// - `.uniform`: flat zero logits over `vocabSize` (pure RNG draw, exercises `params.seed`)
    /// - `.sequence([Int])`: deterministic one-hot logits emitting each token ID in order
    private final class MockLanguageModel: Module, LanguageModel, @unchecked Sendable {
        enum Mode {
            case uniform
            case sequence([Int], repeatLast: Bool)
        }

        let vocabSize: Int
        let mode: Mode
        let stepDelaySeconds: TimeInterval
        let onNewCache: (@Sendable () -> Void)?
        private let lock = NSLock()
        private var _forwardCount = 0

        var forwardCount: Int {
            lock.withLock { _forwardCount }
        }

        init(
            vocabSize: Int = 64,
            mode: Mode,
            stepDelaySeconds: TimeInterval = 0,
            onNewCache: (@Sendable () -> Void)? = nil
        ) {
            self.vocabSize = vocabSize
            self.mode = mode
            self.stepDelaySeconds = stepDelaySeconds
            self.onNewCache = onNewCache
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            onNewCache?()
            return [KVCacheSimple()]
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            if stepDelaySeconds > 0 {
                Thread.sleep(forTimeInterval: stepDelaySeconds)
            }
            let stepIndex: Int = lock.withLock {
                let current = _forwardCount
                _forwardCount += 1
                return current
            }
            let seqLen = inputs.dim(-1)
            if let kv = cache?.first as? KVCacheSimple {
                let dummy = MLXArray.zeros([1, 1, seqLen, 2], dtype: .float32)
                _ = kv.update(keys: dummy, values: dummy)
            }

            switch mode {
            case .uniform:
                return MLXArray.zeros([1, seqLen, vocabSize], dtype: .float32)
            case .sequence(let ids, let repeatLast):
                let targetID: Int
                if stepIndex < ids.count {
                    targetID = ids[stepIndex]
                } else if repeatLast, let last = ids.last {
                    targetID = last
                } else {
                    targetID = 0
                }
                var values = [Float](repeating: -10.0, count: seqLen * vocabSize)
                for pos in 0 ..< seqLen {
                    values[pos * vocabSize + targetID] = 10.0
                }
                return MLXArray(values).reshaped(1, seqLen, vocabSize)
            }
        }
    }

    @MainActor
    private func makeEngine(
        model: MockLanguageModel,
        table: [Int: String],
        eosTokenID: Int? = nil,
        modelId: String = "mock/model",
        processor: any UserInputProcessor = FixedProcessor()
    ) -> InferenceEngine {
        var config = ModelConfiguration(id: modelId)
        if let eosTokenID {
            config.eosTokenIds = [eosTokenID]
        }
        let context = ModelContext(
            configuration: config,
            model: model,
            processor: processor,
            tokenizer: TableTokenizer(table: table, eosTokenID: eosTokenID)
        )
        let engine = InferenceEngine()
        engine.setLoadedContainerForTesting(ModelContainer(context: context), modelId: modelId)
        return engine
    }

    // MARK: - 1. Reproducible sampling via GenerationConfig.seed

    @MainActor
    func testGenerateRespectsSeedForReproducibleSampling() async {
        let vocab = 64
        var table: [Int: String] = [:]
        for i in 0 ..< vocab {
            table[i] = "[\(i)]"
        }

        func run(seed: UInt64) async -> String {
            let model = MockLanguageModel(vocabSize: vocab, mode: .uniform)
            let engine = makeEngine(model: model, table: table)
            let config = GenerationConfig(
                maxTokens: 16,
                temperature: 1.0,
                topP: 1.0,
                topK: 0,
                minP: 0.0,
                repetitionPenalty: 1.0,
                seed: seed
            )
            var out = ""
            for await tok in engine.generate(messages: [.user("hi")], config: config) {
                out += tok.text
            }
            return out
        }

        let first42 = await run(seed: 42)
        let second42 = await run(seed: 42)
        let run43 = await run(seed: 43)

        XCTAssertFalse(first42.isEmpty)
        XCTAssertEqual(first42, second42, "identical config.seed must reach GenerateParameters.seed and reproduce output")
        XCTAssertNotEqual(first42, run43, "distinct seeds should draw distinct sequences")
    }

    // MARK: - 2. maxTokens emits all N tokens (including N = 1)

    @MainActor
    func testGenerateEmitsAllMaxTokensIncludingSingleToken() async {
        let table: [Int: String] = [1: "a", 2: "b", 3: "c", 4: "d", 5: "e"]

        func collect(maxTokens: Int) async -> String {
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1, 2, 3, 4, 5], repeatLast: true)
            )
            let engine = makeEngine(model: model, table: table)
            let config = GenerationConfig(maxTokens: maxTokens, temperature: 0.0)
            var out = ""
            for await tok in engine.generate(messages: [.user("hi")], config: config) {
                out += tok.text
            }
            return out
        }

        let single = await collect(maxTokens: 1)
        XCTAssertEqual(single, "a", "maxTokens=1 must emit 1 token rather than breaking before yield")

        let triple = await collect(maxTokens: 3)
        XCTAssertEqual(triple, "abc", "maxTokens=3 must emit all 3 tokens rather than dropping the 3rd")
    }

    // MARK: - 3. stopGeneration / consumer break / unload cancel active task

    @MainActor
    func testStopGenerationCancelsActiveGenerationTaskAndRestoresReadyState() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])
        let config = GenerationConfig(maxTokens: 200, temperature: 0.0)

        var received: [String] = []
        for await tok in engine.generate(messages: [.user("hi")], config: config) {
            received.append(tok.text)
            if received.count == 2 {
                engine.stopGeneration()
            }
        }

        // Wait briefly so any uncancelled background loop would keep advancing `forwardCount`.
        // Use nanoseconds: Task.sleep(for:) aborts Release builds on Swift 6.2.4 (see #256).
        try? await Task.sleep(nanoseconds: 80_000_000)

        XCTAssertLessThan(received.count, 20, "stopGeneration() must terminate the active stream promptly")
        XCTAssertFalse(received.joined().contains("[Error:"), "cancellation must not emit an error chunk")
        XCTAssertLessThan(model.forwardCount, 30, "stopGeneration() must cancel the underlying MLX generation task")
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))
    }

    @MainActor
    func testConsumerEarlyBreakCancelsGenerationAndRestoresReadyState() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])
        let config = GenerationConfig(maxTokens: 200, temperature: 0.0)

        var count = 0
        for await _ in engine.generate(messages: [.user("hi")], config: config) {
            count += 1
            if count == 2 { break }
        }

        // Give the cancelled producer task time to wind down and restore `.ready`.
        for _ in 0 ..< 40 {
            if engine.state == .ready(modelId: "mock/model") { break }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        let callsAfterStop = model.forwardCount
        try? await Task.sleep(nanoseconds: 60_000_000)

        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"), "early consumer termination must restore .ready")
        XCTAssertLessThan(callsAfterStop, 30, "early consumer termination must cancel generation")
        XCTAssertLessThanOrEqual(model.forwardCount - callsAfterStop, 2, "producer must stay stopped")
    }

    @MainActor
    func testUnloadDuringGenerationCancelsTaskAndKeepsIdleState() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])
        let config = GenerationConfig(maxTokens: 200, temperature: 0.0)

        var received = 0
        for await _ in engine.generate(messages: [.user("hi")], config: config) {
            received += 1
            if received == 2 {
                engine.unload()
            }
        }
        try? await Task.sleep(nanoseconds: 80_000_000)

        XCTAssertEqual(engine.state, .idle, "cancelled task exiting after unload() must not overwrite .idle")
        XCTAssertNil(engine.loadedModelId)
        XCTAssertLessThan(model.forwardCount, 30, "unload() must cancel the active generation task")
    }

    // MARK: - 4. stopGeneration() must not corrupt non-generating states

    @MainActor
    func testStopGenerationDoesNotOverwriteErrorStateAfterFailedLoad() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlm-engine-err-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let engine = InferenceEngine()
        // Directory exists without config.json -> loadVerifiedModel enters error path.
        await engine.load(modelId: tempDir.path)

        guard case .error = engine.state else {
            return XCTFail("expected .error after loading empty directory, got \(engine.state)")
        }

        engine.stopGeneration()

        guard case .error = engine.state else {
            return XCTFail("stopGeneration() must preserve .error instead of flipping to \(engine.state)")
        }
        XCTAssertNil(engine.loadedModelId, "failed load must not leave loadedModelId populated")
    }

    // MARK: - 5. Stop-marker trimming, split-chunk holdback, and EOF flush

    @MainActor
    func testStopMarkerTrimsTrailingTextHandlesSplitChunksAndFlushesFalseAlarms() async {
        // Case A: stop marker with trailing text in the same chunk
        do {
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1, 2], repeatLast: false)
            )
            let engine = makeEngine(
                model: model,
                table: [1: "Hello<|im_end|>trailing", 2: "more"],
                eosTokenID: 15
            )
            var chunks: [String] = []
            for await tok in engine.generate(
                messages: [.user("hi")],
                config: GenerationConfig(maxTokens: 10, temperature: 0.0)
            ) {
                chunks.append(tok.text)
            }
            XCTAssertEqual(chunks.joined(), "Hello", "text after <|im_end|> in the same chunk must be dropped")
            XCTAssertFalse(chunks.contains(""), "must not emit empty token chunks")
        }

        // Case B: stop marker split across two chunks
        do {
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1, 2, 3, 4], repeatLast: false)
            )
            let engine = makeEngine(
                model: model,
                table: [1: "Hi ", 2: "<|im_", 3: "end|>ignored", 4: "after"],
                eosTokenID: 15
            )
            var chunks: [String] = []
            for await tok in engine.generate(
                messages: [.user("hi")],
                config: GenerationConfig(maxTokens: 10, temperature: 0.0)
            ) {
                chunks.append(tok.text)
            }
            XCTAssertEqual(chunks.joined(), "Hi ", "split <|im_end|> marker must not leak partial prefix or suffix")
            XCTAssertFalse(chunks.contains(""), "must not emit empty token chunks on bare marker")
        }

        // Case C: false-alarm `<` prefix followed by normal text and trailing `<` at EOF
        do {
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1, 2, 3, 15], repeatLast: false)
            )
            let engine = makeEngine(
                model: model,
                table: [1: "a <", 2: " b", 3: " <"],
                eosTokenID: 15
            )
            var chunks: [String] = []
            for await tok in engine.generate(
                messages: [.user("hi")],
                config: GenerationConfig(maxTokens: 10, temperature: 0.0)
            ) {
                chunks.append(tok.text)
            }
            XCTAssertEqual(chunks.joined(), "a < b <", "non-matching held prefix must be flushed at EOF")
        }

        // Case D: bare stop marker alone yields zero chunks (no empty GenerationToken)
        do {
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1, 2], repeatLast: false)
            )
            let engine = makeEngine(
                model: model,
                table: [1: "<end_of_turn>", 2: "ignored"],
                eosTokenID: 15
            )
            var chunks: [String] = []
            for await tok in engine.generate(
                messages: [.user("hi")],
                config: GenerationConfig(maxTokens: 10, temperature: 0.0)
            ) {
                chunks.append(tok.text)
            }
            XCTAssertEqual(chunks, [], "a bare stop marker must emit zero chunks")
        }
    }

    // MARK: - 6. Superseding generate() cancels previous run cleanly

    @MainActor
    func testSupersedingGenerateCancelsPreviousRunWithoutClobberingState() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let firstStream = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 200, temperature: 0.0)
        )
        var firstCount = 0
        var secondOutput = ""

        for await _ in firstStream {
            firstCount += 1
            if firstCount == 2 {
                let secondStream = engine.generate(
                    messages: [.user("second")],
                    config: GenerationConfig(maxTokens: 3, temperature: 0.0)
                )
                for await tok in secondStream {
                    secondOutput += tok.text
                }
            }
        }

        XCTAssertLessThan(firstCount, 20, "starting a second generate() must cancel the first")
        XCTAssertEqual(secondOutput, "xxx")
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))
    }

    // MARK: - 7. Prepare-phase cancellation, early-exiting superseding runs, and load() cancellation

    @MainActor
    func testCancelDuringPromptPreparationRestoresReadyState() async {
        let gate = AsyncGate()
        let model = MockLanguageModel(vocabSize: 16, mode: .sequence([1], repeatLast: true))
        let engine = makeEngine(model: model, table: [1: "x"], processor: GatedProcessor(gate: gate))

        // Mirror ChatViewModel.stopGeneration(), which cancels only the consumer task.
        let consumer = Task { @MainActor in
            for await _ in engine.generate(
                messages: [.user("hello")],
                config: GenerationConfig(maxTokens: 16, temperature: 0.0)
            ) {}
        }

        await gate.waitUntilEntered()
        XCTAssertEqual(engine.state, .generating)

        consumer.cancel()
        gate.release()
        await consumer.value

        // Allow the engine's MainActor task to run its cleanup path.
        for _ in 0 ..< 20 where engine.state == .generating {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }

        XCTAssertEqual(
            engine.state, .ready(modelId: "mock/model"),
            "cancelling during container.prepare() must restore .ready rather than leaving .generating"
        )
        XCTAssertEqual(model.forwardCount, 0, "cancelled prepare must not start decode")
    }

    @MainActor
    func testCancelDuringCacheCreationRestoresReadyState() async {
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            onNewCache: {
                entered.signal()
                _ = release.wait(timeout: .now() + 2.0)
            }
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let consumer = Task { @MainActor in
            for await _ in engine.generate(
                messages: [.user("hello")],
                config: GenerationConfig(maxTokens: 16, temperature: 0.0)
            ) {}
        }

        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async {
                _ = entered.wait(timeout: .now() + 2.0)
                cont.resume()
            }
        }
        XCTAssertEqual(engine.state, .generating)

        consumer.cancel()
        await consumer.value
        release.signal()

        for _ in 0 ..< 20 where engine.state == .generating {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }

        XCTAssertEqual(
            engine.state, .ready(modelId: "mock/model"),
            "cancelling during newCache() must restore .ready rather than leaving .generating"
        )
        XCTAssertEqual(model.forwardCount, 0, "cancelled cache creation must not start decode")
    }

    @MainActor
    func testSupersedingGenerateWithZeroMaxTokensRestoresReadyState() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let firstStream = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 200, temperature: 0.0)
        )
        var firstCount = 0
        var secondCount = 0

        for await _ in firstStream {
            firstCount += 1
            if firstCount == 2 {
                XCTAssertEqual(engine.state, .generating)
                // Run B supersedes Run A and exits early via `maxTokens <= 0` (e.g. ServerManager max_tokens=0).
                let secondStream = engine.generate(
                    messages: [.user("zero")],
                    config: GenerationConfig(maxTokens: 0, temperature: 0.0)
                )
                for await _ in secondStream {
                    secondCount += 1
                }
            }
        }

        for _ in 0 ..< 20 where engine.state == .generating {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }

        XCTAssertEqual(secondCount, 0)
        XCTAssertLessThan(firstCount, 20, "superseding run must cancel Run A")
        XCTAssertEqual(
            engine.state, .ready(modelId: "mock/model"),
            "an early-exiting superseding run (maxTokens <= 0) must restore .ready"
        )
    }

    @MainActor
    func testSupersedingGenerateCancelledBeforeStartRestoresReadyState() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let firstStream = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 200, temperature: 0.0)
        )
        var firstCount = 0

        for await _ in firstStream {
            firstCount += 1
            if firstCount == 2 {
                XCTAssertEqual(engine.state, .generating)
                // Start Run B while MainActor is currently executing this frame, and cancel its
                // stream from an already-cancelled detached consumer before Run B's MainActor task starts.
                let secondStream = engine.generate(
                    messages: [.user("cancelled-before-start")],
                    config: GenerationConfig(maxTokens: 16, temperature: 0.0)
                )
                let cancelledConsumer = Task.detached {
                    withUnsafeCurrentTask { $0?.cancel() }
                    for await _ in secondStream {}
                }
                await cancelledConsumer.value
            }
        }

        for _ in 0 ..< 20 where engine.state == .generating {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }

        XCTAssertLessThan(firstCount, 20, "superseding run must cancel Run A")
        XCTAssertEqual(
            engine.state, .ready(modelId: "mock/model"),
            "a superseding run cancelled before starting must restore .ready"
        )
    }

    @MainActor
    func testLoadCancelsActiveGenerationWithoutOverwritingLoadState() async throws {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlm-load-cancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try "{}".write(to: tempDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let consumer = Task { @MainActor in
            var count = 0
            for await _ in engine.generate(
                messages: [.user("long")],
                config: GenerationConfig(maxTokens: 200, temperature: 0.0)
            ) {
                count += 1
            }
            return count
        }

        // Wait until generation is actively producing tokens.
        for _ in 0 ..< 100 where model.forwardCount == 0 {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(engine.state, .generating)

        // Load a local directory (takes the already-downloaded / loadVerifiedModel path).
        await engine.load(modelId: tempDir.path)
        _ = await consumer.value

        let countAfterLoad = model.forwardCount
        try? await Task.sleep(nanoseconds: 80_000_000)

        XCTAssertLessThan(
            model.forwardCount, 30,
            "load() on a local/already-downloaded model must cancel active generation instead of running all 200 steps"
        )
        XCTAssertLessThanOrEqual(
            model.forwardCount - countAfterLoad, 2,
            "cancelled generation must not keep executing forward passes after load()"
        )
        guard case .error = engine.state else {
            return XCTFail("expected failed load() to preserve .error state, got \(engine.state)")
        }

        // Also verify load() with a missing absolute path cancels an active generation.
        let model2 = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine2 = makeEngine(model: model2, table: [1: "x"])
        let consumer2 = Task { @MainActor in
            for await _ in engine2.generate(
                messages: [.user("long")],
                config: GenerationConfig(maxTokens: 200, temperature: 0.0)
            ) {}
        }
        for _ in 0 ..< 100 where model2.forwardCount == 0 {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(engine2.state, .generating)

        let missingPath = "/private/tmp/swiftlm-missing-\(UUID().uuidString)/model"
        await engine2.load(modelId: missingPath)
        await consumer2.value

        let countAfterMissingLoad = model2.forwardCount
        try? await Task.sleep(nanoseconds: 80_000_000)
        XCTAssertLessThan(model2.forwardCount, 30, "load() on missing local path must cancel active generation")
        XCTAssertLessThanOrEqual(model2.forwardCount - countAfterMissingLoad, 2)
        guard case .error = engine2.state else {
            return XCTFail("expected missing-path load() to preserve .error state, got \(engine2.state)")
        }
    }

    @MainActor
    func testLoadVerifiedModelPreservesMetalCacheLimit() async throws {
        let previousLimit = MLX.Memory.cacheLimit
        let customLimit = 64 * 1024 * 1024
        MLX.Memory.cacheLimit = customLimit
        defer { MLX.Memory.cacheLimit = previousLimit }

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlm-cache-limit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try "{}".write(to: tempDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let model = MockLanguageModel(vocabSize: 16, mode: .sequence([1], repeatLast: true))
        let engine = makeEngine(model: model, table: [1: "x"])

        await engine.load(modelId: tempDir.path)
        XCTAssertEqual(
            MLX.Memory.cacheLimit, customLimit,
            "loadVerifiedModel must not zero MLX.Memory.cacheLimit"
        )

        let missingPath = "/private/tmp/swiftlm-missing-cache-\(UUID().uuidString)/model"
        await engine.load(modelId: missingPath)
        XCTAssertEqual(
            MLX.Memory.cacheLimit, customLimit,
            "missing local path load() must not zero MLX.Memory.cacheLimit"
        )
    }

    @MainActor
    func testLoadRefusedBySeriousThermalStateDoesNotCancelActiveGeneration() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let consumer = Task { @MainActor in
            var output = ""
            for await tok in engine.generate(
                messages: [.user("keep going")],
                config: GenerationConfig(maxTokens: 12, temperature: 0.0)
            ) {
                output += tok.text
            }
            return output
        }

        for _ in 0 ..< 100 where model.forwardCount == 0 {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(engine.state, .generating)

        engine.setThermalLevelForTesting(.serious)
        await engine.load(modelId: "/private/tmp/swiftlm-other-\(UUID().uuidString)")

        guard case .error(let msg) = engine.state else {
            return XCTFail("expected .error when load() is refused at .serious, got \(engine.state)")
        }
        XCTAssertTrue(msg.contains("too hot"), "unexpected error message: \(msg)")

        let output = await consumer.value
        XCTAssertEqual(
            output, String(repeating: "x", count: 12),
            "refused thermal load() must not cancel or truncate the running generation"
        )
        guard case .error = engine.state else {
            return XCTFail("finishing generation must not overwrite thermal refusal .error, got \(engine.state)")
        }
        XCTAssertEqual(engine.loadedModelId, "mock/model", "old model must stay resident after refused load()")
    }

    @MainActor
    func testLoadOfAlreadyLoadedModelWhileGeneratingIsNoOp() async {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let consumer = Task { @MainActor in
            var output = ""
            for await tok in engine.generate(
                messages: [.user("same model")],
                config: GenerationConfig(maxTokens: 12, temperature: 0.0)
            ) {
                output += tok.text
            }
            return output
        }

        for _ in 0 ..< 100 where model.forwardCount == 0 {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(engine.state, .generating)

        // Selecting the already-loaded model mid-generation must be a no-op.
        await engine.load(modelId: "mock/model")
        XCTAssertEqual(engine.state, .generating)

        let output = await consumer.value
        XCTAssertEqual(
            output, String(repeating: "x", count: 12),
            "load() of the already-loaded model during generation must not truncate the reply"
        )
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))
        XCTAssertEqual(engine.loadedModelId, "mock/model")
    }
}
