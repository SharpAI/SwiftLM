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
        private let lock = NSLock()
        private var _forwardCount = 0

        var forwardCount: Int {
            lock.withLock { _forwardCount }
        }

        init(vocabSize: Int = 64, mode: Mode, stepDelaySeconds: TimeInterval = 0) {
            self.vocabSize = vocabSize
            self.mode = mode
            self.stepDelaySeconds = stepDelaySeconds
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            [KVCacheSimple()]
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
        modelId: String = "mock/model"
    ) -> InferenceEngine {
        var config = ModelConfiguration(id: modelId)
        if let eosTokenID {
            config.eosTokenIds = [eosTokenID]
        }
        let context = ModelContext(
            configuration: config,
            model: model,
            processor: FixedProcessor(),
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
}
