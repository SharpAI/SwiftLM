import XCTest
import Combine
import Foundation
import MLX
import MLXNN
import MLXLMCommon
@testable import MLXInferenceCore

// MARK: - InferenceEngine.generate() lifecycle, FIFO queueing, cancellation, seeding, maxTokens, and stop markers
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
//   6. Concurrent `generate()` calls serialize in strict FIFO call order without overlapping
//      model execution, support single-stream and global cancellation, and keep `.generating`
//      without flicker until the queue drains.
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

    private struct TestTimeoutError: Error, CustomStringConvertible {
        let label: String
        var description: String { "Timed out waiting for \(label)" }
    }

    /// Thread-safe one-shot continuation race so `awaitWithTimeout` exits immediately on
    /// timeout without waiting for a hung child `Task<T, Never>.value`.
    private final class OnceContinuation<T: Sendable>: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<Result<T, TestTimeoutError>, Never>?
        private var pendingResult: Result<T, TestTimeoutError>?

        func setContinuation(_ cont: CheckedContinuation<Result<T, TestTimeoutError>, Never>) {
            let immediate: Result<T, TestTimeoutError>? = lock.withLock {
                if let pending = pendingResult {
                    pendingResult = nil
                    return pending
                }
                continuation = cont
                return nil
            }
            if let immediate {
                cont.resume(returning: immediate)
            }
        }

        func resolve(_ result: Result<T, TestTimeoutError>) {
            let cont: CheckedContinuation<Result<T, TestTimeoutError>, Never>? = lock.withLock {
                if let existing = continuation {
                    continuation = nil
                    return existing
                }
                if pendingResult == nil {
                    pendingResult = result
                }
                return nil
            }
            cont?.resume(returning: result)
        }
    }

    /// Awaits `task.value` with a hard bounded timeout (using `Task.sleep(nanoseconds:)` to
    /// avoid the Swift 6.2.4 Release `Task.sleep(for:)` abort). On timeout, cancels `task`,
    /// invokes optional cleanup, records `XCTFail`, and throws immediately without blocking
    /// on a stalled `Task<T, Never>`.
    private func awaitWithTimeout<T: Sendable>(
        _ task: Task<T, Never>,
        nanoseconds: UInt64 = 5_000_000_000,
        label: String,
        onTimeout: (@Sendable () -> Void)? = nil,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws -> T {
        let once = OnceContinuation<T>()
        let timer = Task.detached {
            try? await Task.sleep(nanoseconds: nanoseconds)
            guard !Task.isCancelled else { return }
            task.cancel()
            onTimeout?()
            once.resolve(.failure(TestTimeoutError(label: label)))
        }
        let waiter = Task.detached {
            let value = await task.value
            timer.cancel()
            once.resolve(.success(value))
        }
        let outcome = await withCheckedContinuation { cont in
            once.setContinuation(cont)
        }
        timer.cancel()
        waiter.cancel()
        switch outcome {
        case .success(let value):
            return value
        case .failure(let error):
            XCTFail("Timed out waiting for \(label)", file: file, line: line)
            throw error
        }
    }

    /// Cooperative async gate for deterministic cancellation timing without blocking the pool.
    private final class AsyncGate: @unchecked Sendable {
        private let lock = NSLock()
        private var entered = false
        private var released = false
        private var releaseWaiter: CheckedContinuation<Void, Never>?

        func waitUntilEntered(
            timeoutNanoseconds: UInt64 = 5_000_000_000,
            file: StaticString = #filePath,
            line: UInt = #line
        ) async -> Bool {
            let step: UInt64 = 5_000_000
            var elapsed: UInt64 = 0
            while elapsed < timeoutNanoseconds {
                if lock.withLock({ entered }) {
                    return true
                }
                try? await Task.sleep(nanoseconds: step)
                elapsed += step
            }
            if lock.withLock({ entered }) {
                return true
            }
            XCTFail("Timed out waiting for AsyncGate entry", file: file, line: line)
            return false
        }

        func signalEnteredAndWaitForRelease() async {
            lock.withLock {
                entered = true
            }

            await withTaskCancellationHandler {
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
            } onCancel: {
                self.release()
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

    /// Thread-safe event log for asserting strict FIFO execution order across runs.
    private final class EventLog: @unchecked Sendable {
        private let lock = NSLock()
        private var _events: [String] = []

        func append(_ event: String) {
            lock.withLock { _events.append(event) }
        }

        var events: [String] {
            lock.withLock { _events }
        }
    }

    /// Processor that records the incoming user message content on every `prepare(input:)`
    /// call and optionally gates the first matching prompt so tests can observe queued waiters.
    private struct PromptRecordingProcessor: UserInputProcessor {
        let log: EventLog
        let gatedPrompt: String?
        let gate: AsyncGate?

        init(log: EventLog, gatedPrompt: String? = nil, gate: AsyncGate? = nil) {
            self.log = log
            self.gatedPrompt = gatedPrompt
            self.gate = gate
        }

        func prepare(input: UserInput) async throws -> LMInput {
            let label: String
            switch input.prompt {
            case .messages(let messages):
                label = (messages.last?["content"] as? String) ?? ""
            case .chat(let messages):
                label = messages.last?.content ?? ""
            case .text(let text):
                label = text
            }
            log.append("prepare:\(label)")
            if let gatedPrompt, label == gatedPrompt, let gate {
                await gate.signalEnteredAndWaitForRelease()
            }
            return LMInput(tokens: MLXArray([Int32(1), Int32(2)]))
        }
    }

    /// Tiny in-memory LanguageModel with configurable logit mode:
    /// - `.uniform`: flat zero logits over `vocabSize` (pure RNG draw, exercises `params.seed`)
    /// - `.sequence([Int])`: deterministic one-hot logits emitting each token ID in order
    /// - `.perRun([[Int]])`: distinct token sequence selected per `newCache` call, resilient to
    ///   pipelined lookahead steps across queued runs.
    private final class MockLanguageModel: Module, LanguageModel, @unchecked Sendable {
        enum Mode {
            case uniform
            case sequence([Int], repeatLast: Bool)
            case perRun([[Int]])
        }

        let vocabSize: Int
        let mode: Mode
        let stepDelaySeconds: TimeInterval
        let onNewCache: (@Sendable () -> Void)?
        let onForward: (@Sendable (Int) -> Void)?
        private let lock = NSLock()
        private var _forwardCount = 0
        private var _activeForwards = 0
        private var _maxConcurrentForwards = 0
        private var _newCacheCount = 0
        private var _stepInRun = 0

        var forwardCount: Int {
            lock.withLock { _forwardCount }
        }

        var maxConcurrentForwardCalls: Int {
            lock.withLock { _maxConcurrentForwards }
        }

        var newCacheCount: Int {
            lock.withLock { _newCacheCount }
        }

        init(
            vocabSize: Int = 64,
            mode: Mode,
            stepDelaySeconds: TimeInterval = 0,
            onNewCache: (@Sendable () -> Void)? = nil,
            onForward: (@Sendable (Int) -> Void)? = nil
        ) {
            self.vocabSize = vocabSize
            self.mode = mode
            self.stepDelaySeconds = stepDelaySeconds
            self.onNewCache = onNewCache
            self.onForward = onForward
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            lock.withLock {
                _newCacheCount += 1
                _stepInRun = 0
            }
            onNewCache?()
            return [KVCacheSimple()]
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            let (stepIndex, runIndex, stepInRun): (Int, Int, Int) = lock.withLock {
                _activeForwards += 1
                if _activeForwards > _maxConcurrentForwards {
                    _maxConcurrentForwards = _activeForwards
                }
                let current = _forwardCount
                _forwardCount += 1
                let currentRun = max(0, _newCacheCount - 1)
                let currentRunStep = _stepInRun
                _stepInRun += 1
                return (current, currentRun, currentRunStep)
            }
            defer {
                lock.withLock {
                    _activeForwards -= 1
                }
            }
            onForward?(stepIndex)
            if stepDelaySeconds > 0 {
                Thread.sleep(forTimeInterval: stepDelaySeconds)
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
            case .perRun(let sequences):
                let ids = runIndex < sequences.count ? sequences[runIndex] : (sequences.last ?? [0])
                let targetID: Int
                if stepInRun < ids.count {
                    targetID = ids[stepInRun]
                } else {
                    targetID = ids.last ?? 0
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
    func testHTTPFinishMetadataFromRealGeneration() async {
        func collect(_ ids: [Int], table: [Int: String], cap: Int, report: Bool) async -> [GenerationToken] {
            let model = MockLanguageModel(vocabSize: 16, mode: .sequence(ids, repeatLast: true))
            let engine = makeEngine(model: model, table: table, eosTokenID: 15)
            var tokens: [GenerationToken] = []
            for await token in engine.generate(messages: [.user("hi")],
                config: GenerationConfig(maxTokens: cap, temperature: 0.0), reportFinishReason: report) {
                tokens.append(token)
            }
            return tokens
        }

        let capped = await collect([1, 2, 3, 4], table: [1: "a", 2: "b", 3: "c", 4: "d"], cap: 3, report: true)
        XCTAssertEqual(capped.map(\.text).joined(), "abc")
        XCTAssertEqual(capped.compactMap(\.finishReason), [.length])
        let ui = await collect([1, 2, 3, 4], table: [1: "a", 2: "b", 3: "c", 4: "d"], cap: 3, report: false)
        XCTAssertEqual(ui.map(\.text).joined(), "abc")
        XCTAssertTrue(ui.compactMap(\.finishReason).isEmpty)

        let natural = await collect([1, 15], table: [1: "hello"], cap: 5, report: true)
        XCTAssertEqual(natural.map(\.text).joined(), "hello")
        XCTAssertTrue(natural.compactMap(\.finishReason).isEmpty)

        let eosAtCap = await collect([1, 15], table: [1: "hello"], cap: 2, report: true)
        XCTAssertEqual(eosAtCap.map(\.text).joined(), "hello")
        XCTAssertTrue(eosAtCap.compactMap(\.finishReason).isEmpty)

        for cap in [0, -1] {
            let empty = await collect([1], table: [1: "unused"], cap: cap, report: true)
            XCTAssertEqual(empty.map(\.text).joined(), "")
            XCTAssertEqual(empty.compactMap(\.finishReason), [.length])
            let emptyUI = await collect([1], table: [1: "unused"], cap: cap, report: false)
            XCTAssertTrue(emptyUI.isEmpty)
        }

        let marker = await collect([1, 2, 3], table: [1: "hi ", 2: "<|im_", 3: "end|>tail"], cap: 3, report: true)
        XCTAssertEqual(marker.map(\.text).joined(), "hi ")
        XCTAssertTrue(marker.compactMap(\.finishReason).isEmpty)
        let partial = await collect([1, 2], table: [1: "hi ", 2: "<"], cap: 2, report: true)
        XCTAssertEqual(partial.map(\.text).joined(), "hi <")
        XCTAssertEqual(partial.compactMap(\.finishReason), [.length])
    }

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

    // MARK: - 6. FIFO serialization of concurrent generate() calls

    @MainActor
    func testConcurrentGenerateCallsQueueInFIFOOrderWithoutOverlap() async throws {
        let log = EventLog()
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2], [3]]),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(
            model: model,
            table: [1: "a", 2: "b", 3: "c"],
            processor: PromptRecordingProcessor(log: log)
        )

        // Acquire all three streams synchronously in call order 1 -> 2 -> 3.
        let stream1 = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 3, temperature: 0.0)
        )
        let stream2 = engine.generate(
            messages: [.user("second")],
            config: GenerationConfig(maxTokens: 3, temperature: 0.0)
        )
        let stream3 = engine.generate(
            messages: [.user("third")],
            config: GenerationConfig(maxTokens: 3, temperature: 0.0)
        )

        // Start consumers in reverse order (3 -> 2 -> 1) to prove FIFO follows
        // `generate()` call order rather than consumer iteration order.
        let consumer3 = Task {
            var out = ""
            for await tok in stream3 {
                out += tok.text
            }
            log.append("done:third")
            return out
        }
        let consumer2 = Task {
            var out = ""
            for await tok in stream2 {
                out += tok.text
            }
            log.append("done:second")
            return out
        }
        let consumer1 = Task {
            var out = ""
            for await tok in stream1 {
                out += tok.text
            }
            log.append("done:first")
            return out
        }

        let out1 = try await awaitWithTimeout(consumer1, label: "FIFO consumer1")
        let out2 = try await awaitWithTimeout(consumer2, label: "FIFO consumer2")
        let out3 = try await awaitWithTimeout(consumer3, label: "FIFO consumer3")

        XCTAssertEqual(out1, "aaa", "first concurrent caller must receive its full output")
        XCTAssertEqual(out2, "bbb", "second queued caller must receive its full output")
        XCTAssertEqual(out3, "ccc", "third queued caller must receive its full output")
        XCTAssertEqual(
            log.events.filter { $0.hasPrefix("prepare:") },
            ["prepare:first", "prepare:second", "prepare:third"],
            "concurrent generate() calls must execute in strict FIFO call order"
        )
        XCTAssertEqual(
            model.maxConcurrentForwardCalls, 1,
            "model forward passes must never overlap across queued runs"
        )
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))
    }

    // MARK: - 7. Prepare-phase cancellation, early-exiting queued runs, and load() cancellation

    @MainActor
    func testCancelDuringPromptPreparationRestoresReadyState() async throws {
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

        guard await gate.waitUntilEntered() else {
            gate.release()
            consumer.cancel()
            engine.stopGeneration()
            return
        }
        XCTAssertEqual(engine.state, .generating)

        consumer.cancel()
        gate.release()
        try await awaitWithTimeout(consumer, label: "prepare-cancel consumer", onTimeout: { gate.release() })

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
    func testCancelDuringCacheCreationRestoresReadyState() async throws {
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

        let didEnter = await withCheckedContinuation { (cont: CheckedContinuation<Bool, Never>) in
            DispatchQueue.global().async {
                cont.resume(returning: entered.wait(timeout: .now() + 2.0) == .success)
            }
        }
        guard didEnter else {
            release.signal()
            consumer.cancel()
            engine.stopGeneration()
            return XCTFail("Timed out waiting for newCache() entry")
        }
        XCTAssertEqual(engine.state, .generating)

        consumer.cancel()
        release.signal()
        try await awaitWithTimeout(
            consumer, label: "cache-creation-cancel consumer", onTimeout: { release.signal() }
        )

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
    func testQueuedGenerateWithZeroMaxTokensRestoresReadyState() async throws {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "x"])

        let firstStream = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )
        // Run B queues behind Run A and exits early via `maxTokens <= 0` (e.g. ServerManager max_tokens=0).
        let secondStream = engine.generate(
            messages: [.user("zero")],
            config: GenerationConfig(maxTokens: 0, temperature: 0.0)
        )

        let firstTask = Task {
            var out = ""
            for await tok in firstStream {
                out += tok.text
            }
            return out
        }
        let secondTask = Task {
            var count = 0
            for await _ in secondStream {
                count += 1
            }
            return count
        }

        let firstOutput = try await awaitWithTimeout(firstTask, label: "zero-maxTokens firstTask")
        let secondCount = try await awaitWithTimeout(secondTask, label: "zero-maxTokens secondTask")

        for _ in 0 ..< 20 where engine.state == .generating {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }

        XCTAssertEqual(firstOutput, "xxxx", "active run must finish intact before queued zero-token run exits")
        XCTAssertEqual(secondCount, 0)
        XCTAssertEqual(model.newCacheCount, 1, "zero-maxTokens queued run must not allocate cache or run model")
        XCTAssertEqual(
            engine.state, .ready(modelId: "mock/model"),
            "an early-exiting queued run (maxTokens <= 0) must restore .ready"
        )
    }

    @MainActor
    func testCancellingQueuedStreamLeavesRunningGenerationIntactAndNeverRunsModel() async throws {
        // Part A: cancel a waiter mid-wait while Run 1 is gated in prepare(); verify the cancelled
        // waiter finishes immediately without waiting for Run 1, never runs prepare/model, and
        // Run 1 + Run 3 both complete in FIFO order.
        let gate = AsyncGate()
        let log = EventLog()
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.003
        )
        let engine = makeEngine(
            model: model,
            table: [1: "a", 2: "b"],
            processor: PromptRecordingProcessor(log: log, gatedPrompt: "first", gate: gate)
        )

        let stream1 = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )
        let stream2 = engine.generate(
            messages: [.user("cancelled-waiter")],
            config: GenerationConfig(maxTokens: 8, temperature: 0.0)
        )
        let stream3 = engine.generate(
            messages: [.user("third")],
            config: GenerationConfig(maxTokens: 3, temperature: 0.0)
        )

        let consumer1 = Task {
            var out = ""
            for await tok in stream1 { out += tok.text }
            return out
        }
        let consumer2 = Task {
            var count = 0
            for await _ in stream2 { count += 1 }
            return count
        }
        let consumer3 = Task {
            var out = ""
            for await tok in stream3 { out += tok.text }
            return out
        }

        guard await gate.waitUntilEntered() else {
            gate.release()
            consumer1.cancel()
            consumer2.cancel()
            consumer3.cancel()
            engine.stopGeneration()
            return
        }
        XCTAssertEqual(engine.state, .generating)

        // Cancel Run 2 while Run 1 is still blocked on the gate.
        consumer2.cancel()
        let cancelledCount = try await awaitWithTimeout(
            consumer2, label: "cancelled queued waiter", onTimeout: { gate.release() }
        )
        XCTAssertEqual(cancelledCount, 0, "cancelling a queued waiter must finish immediately with 0 tokens")
        XCTAssertEqual(engine.state, .generating, "cancelling a queued waiter must leave active Run 1 in .generating")

        // Release Run 1; Run 1 and Run 3 must both finish completely, and Run 2 must never run.
        gate.release()
        let out1 = try await awaitWithTimeout(consumer1, label: "active consumer1")
        let out3 = try await awaitWithTimeout(consumer3, label: "queued consumer3")

        XCTAssertEqual(out1, "aaaa", "cancelling a queued waiter must not disturb active Run 1")
        XCTAssertEqual(out3, "bbb", "later queued Run 3 must run after Run 1 completes")
        XCTAssertEqual(
            log.events, ["prepare:first", "prepare:third"],
            "cancelled queued waiter must never enter prepare() or run the model"
        )
        XCTAssertEqual(model.newCacheCount, 2)
        XCTAssertEqual(model.maxConcurrentForwardCalls, 1)
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))

        // Part B: queued stream whose consumer is already cancelled before iteration starts.
        let model2 = MockLanguageModel(
            vocabSize: 16,
            mode: .sequence([1], repeatLast: true),
            stepDelaySeconds: 0.005
        )
        let engine2 = makeEngine(model: model2, table: [1: "x"])
        let activeStream = engine2.generate(
            messages: [.user("active")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )
        let preCancelledStream = engine2.generate(
            messages: [.user("pre-cancelled")],
            config: GenerationConfig(maxTokens: 16, temperature: 0.0)
        )
        let preCancelledConsumer = Task.detached {
            withUnsafeCurrentTask { $0?.cancel() }
            var count = 0
            for await _ in preCancelledStream { count += 1 }
            return count
        }
        let activeConsumer = Task {
            var out = ""
            for await tok in activeStream { out += tok.text }
            return out
        }

        let preCancelledCount = try await awaitWithTimeout(preCancelledConsumer, label: "pre-cancelled consumer")
        let activeOutput = try await awaitWithTimeout(activeConsumer, label: "active consumer")
        for _ in 0 ..< 20 where engine2.state == .generating {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }

        XCTAssertEqual(preCancelledCount, 0)
        XCTAssertEqual(activeOutput, "xxxx", "a pre-cancelled queued waiter must not cancel the active run")
        XCTAssertEqual(model2.newCacheCount, 1, "pre-cancelled queued waiter must never touch the model")
        XCTAssertEqual(engine2.state, .ready(modelId: "mock/model"))
    }

    @MainActor
    func testCancellingQueuedConsumerTaskAndSSEWrapperLeavesOtherRequestsIntact() async throws {
        // Mirrors ServerManager's SSE stream wrapper: cancelling the outer response stream
        // cancels the consuming Task, which cancels the queued `engine.generate(...)` ticket
        // immediately so disconnected HTTP clients never block later requests.
        func makeSSEStyleStream(
            engine: InferenceEngine,
            prompt: String,
            maxTokens: Int
        ) -> AsyncStream<String> {
            let tokenStream = engine.generate(
                messages: [.user(prompt)],
                config: GenerationConfig(maxTokens: maxTokens, temperature: 0.0)
            )
            return AsyncStream<String> { cont in
                let task = Task {
                    for await tok in tokenStream {
                        guard !Task.isCancelled else { break }
                        if case .terminated = cont.yield(tok.text) {
                            break
                        }
                    }
                    cont.finish()
                }
                cont.onTermination = { _ in
                    task.cancel()
                }
            }
        }

        // Part A: queued SSE client disconnects while Run 1 is gated in prepare().
        let gate = AsyncGate()
        let log = EventLog()
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.003
        )
        let engine = makeEngine(
            model: model,
            table: [1: "a", 2: "b"],
            processor: PromptRecordingProcessor(log: log, gatedPrompt: "first", gate: gate)
        )

        let sse1 = makeSSEStyleStream(engine: engine, prompt: "first", maxTokens: 4)
        let sse2 = makeSSEStyleStream(engine: engine, prompt: "disconnected-queued", maxTokens: 200)
        let sse3 = makeSSEStyleStream(engine: engine, prompt: "third", maxTokens: 3)

        let client1 = Task { var out = ""; for await chunk in sse1 { out += chunk }; return out }
        let client2 = Task { var n = 0; for await _ in sse2 { n += 1 }; return n }
        let client3 = Task { var out = ""; for await chunk in sse3 { out += chunk }; return out }

        guard await gate.waitUntilEntered() else {
            gate.release()
            client1.cancel()
            client2.cancel()
            client3.cancel()
            engine.stopGeneration()
            return
        }

        // Simulate queued HTTP SSE client disconnect by cancelling its consuming task.
        client2.cancel()
        let droppedChunks = try await awaitWithTimeout(
            client2, label: "disconnected queued SSE client", onTimeout: { gate.release() }
        )
        XCTAssertEqual(droppedChunks, 0, "disconnected queued SSE client must exit immediately with 0 chunks")

        gate.release()
        let out1 = try await awaitWithTimeout(client1, label: "SSE client1")
        let out3 = try await awaitWithTimeout(client3, label: "SSE client3")

        XCTAssertEqual(out1, "aaaa", "disconnecting queued SSE client must not disturb active request")
        XCTAssertEqual(out3, "bbb", "subsequent queued request must complete without waiting on disconnected client")
        XCTAssertEqual(
            log.events, ["prepare:first", "prepare:third"],
            "disconnected queued SSE request must never enter prepare()"
        )
        XCTAssertEqual(model.newCacheCount, 2)
        XCTAssertEqual(model.maxConcurrentForwardCalls, 1)
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))

        // Part B: active SSE client disconnects after 1 chunk while Run 2 is queued behind it.
        // Transfer sole ownership of `activeSSE` into `activeClient` (mirroring Hummingbird's
        // ResponseBody), so breaking out of the loop drops the stream and fires `onTermination`.
        let model2 = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.015
        )
        let engine2 = makeEngine(model: model2, table: [1: "a", 2: "b"])

        var activeSSE: AsyncStream<String>? = makeSSEStyleStream(engine: engine2, prompt: "active-sse", maxTokens: 200)
        var queuedSSE: AsyncStream<String>? = makeSSEStyleStream(engine: engine2, prompt: "queued-sse", maxTokens: 4)

        let activeClient = Task { [stream = activeSSE!] in
            var count = 0
            for await _ in stream {
                count += 1
                if count == 1 { break }
            }
            return count
        }
        activeSSE = nil

        let queuedClient = Task { [stream = queuedSSE!] in
            var out = ""
            for await chunk in stream { out += chunk }
            return out
        }
        queuedSSE = nil

        let activeCount = try await awaitWithTimeout(activeClient, label: "active SSE client")
        let queuedOutput = try await awaitWithTimeout(queuedClient, label: "queued SSE client")

        XCTAssertEqual(activeCount, 1)
        XCTAssertEqual(queuedOutput, "bbbb", "queued request must run promptly after active SSE client disconnects")
        XCTAssertLessThan(model2.forwardCount, 30, "disconnected active SSE request must not run to maxTokens 200")
        XCTAssertEqual(model2.maxConcurrentForwardCalls, 1)
        XCTAssertEqual(engine2.state, .ready(modelId: "mock/model"))
    }

    @MainActor
    func testCancellingActiveStreamAdvancesQueueWithoutModelOverlap() async throws {
        // Part A: consumer cancels active Run 1 mid-step while Run 2 is queued.
        // The 20 ms step delay makes any concurrent entry into MockLanguageModel.callAsFunction
        // fail `maxConcurrentForwardCalls == 1` deterministically.
        // Transfer sole ownership of `stream1` into `consumer1` so breaking on token 1 drops
        // the stream and cancels Run 1 immediately instead of keeping it alive until scope exit.
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.02
        )
        let engine = makeEngine(model: model, table: [1: "a", 2: "b"])

        var stream1: AsyncStream<GenerationToken>? = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 50, temperature: 0.0)
        )
        var stream2: AsyncStream<GenerationToken>? = engine.generate(
            messages: [.user("second")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )

        let consumer1 = Task { [stream = stream1!] in
            var count = 0
            for await _ in stream {
                count += 1
                if count == 1 { break }
            }
            return count
        }
        stream1 = nil

        let consumer2 = Task { [stream = stream2!] in
            var out = ""
            for await tok in stream {
                out += tok.text
            }
            return out
        }
        stream2 = nil

        let firstCount = try await awaitWithTimeout(consumer1, label: "active-cancel consumer1")
        let secondOutput = try await awaitWithTimeout(consumer2, label: "active-cancel consumer2")

        XCTAssertEqual(firstCount, 1)
        XCTAssertEqual(secondOutput, "bbbb", "queued Run 2 must run to completion after Run 1 is cancelled")
        XCTAssertLessThan(model.forwardCount, 20, "breaking consumer1 must cancel Run 1 promptly")
        XCTAssertEqual(
            model.maxConcurrentForwardCalls, 1,
            "Run 2 must wait for Run 1's MLX producer task to unwind before touching the model"
        )
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))

        // Part B: stopGeneration() mid-step followed immediately by a brand-new Run 3.
        let model2 = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.02
        )
        let engine2 = makeEngine(model: model2, table: [1: "a", 2: "b"])

        let runningStream = engine2.generate(
            messages: [.user("stopped")],
            config: GenerationConfig(maxTokens: 50, temperature: 0.0)
        )
        let stoppedGate = AsyncGate()
        let runningConsumer = Task {
            var count = 0
            for await _ in runningStream {
                count += 1
                if count == 1 {
                    await stoppedGate.signalEnteredAndWaitForRelease()
                }
            }
            return count
        }

        guard await stoppedGate.waitUntilEntered() else {
            stoppedGate.release()
            runningConsumer.cancel()
            engine2.stopGeneration()
            return
        }
        // Immediately stop Run 1 while its pipelined MLX step is in flight, then enqueue Run 3.
        engine2.stopGeneration()
        stoppedGate.release()
        let freshStream = engine2.generate(
            messages: [.user("fresh")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )
        let freshConsumer = Task {
            var out = ""
            for await tok in freshStream { out += tok.text }
            return out
        }

        let stoppedCount = try await awaitWithTimeout(
            runningConsumer, label: "stopped runningConsumer", onTimeout: { stoppedGate.release() }
        )
        let freshOutput = try await awaitWithTimeout(freshConsumer, label: "post-stop freshConsumer")

        XCTAssertLessThan(stoppedCount, 15, "stopGeneration() must terminate Run 1 early")
        XCTAssertEqual(freshOutput, "bbbb", "post-stop generate() must complete all tokens")
        XCTAssertEqual(
            model2.maxConcurrentForwardCalls, 1,
            "generate() immediately after stopGeneration() must not overlap unwinding Run 1"
        )
        XCTAssertEqual(engine2.state, .ready(modelId: "mock/model"))
    }

    @MainActor
    func testStopGenerationFollowedImmediatelyByGenerateStaysGeneratingUntilQueueDrains() async throws {
        // Verifies Stop -> Send never reports a misleading `.ready` while the cancelled run
        // is still unwinding and the new run is queued behind it.
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.02
        )
        let engine = makeEngine(model: model, table: [1: "a", 2: "b"])

        var observedStates: [ModelState] = []
        let cancellable = engine.$state.sink { state in
            observedStates.append(state)
        }
        defer { cancellable.cancel() }

        let gate = AsyncGate()
        let firstStream = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 50, temperature: 0.0)
        )
        let firstConsumer = Task {
            var count = 0
            for await _ in firstStream {
                count += 1
                if count == 1 {
                    await gate.signalEnteredAndWaitForRelease()
                }
            }
            return count
        }

        guard await gate.waitUntilEntered() else {
            gate.release()
            firstConsumer.cancel()
            engine.stopGeneration()
            return
        }
        XCTAssertEqual(engine.state, .generating)

        engine.stopGeneration()
        XCTAssertEqual(
            engine.state, .generating,
            "stopGeneration() must keep .generating while the cancelled run is still unwinding"
        )
        let secondStream = engine.generate(
            messages: [.user("second")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )
        XCTAssertEqual(
            engine.state, .generating,
            "Stop -> Send must keep .generating while Run 2 waits behind unwinding Run 1"
        )
        gate.release()

        let secondConsumer = Task {
            var out = ""
            for await tok in secondStream { out += tok.text }
            return out
        }

        _ = try await awaitWithTimeout(firstConsumer, label: "stop->send firstConsumer", onTimeout: { gate.release() })
        let secondOutput = try await awaitWithTimeout(secondConsumer, label: "stop->send secondConsumer")

        XCTAssertEqual(secondOutput, "bbbb")
        XCTAssertEqual(model.maxConcurrentForwardCalls, 1)
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))

        var transitions: [ModelState] = []
        for state in observedStates where transitions.last != state {
            transitions.append(state)
        }
        XCTAssertEqual(
            transitions,
            [.ready(modelId: "mock/model"), .generating, .ready(modelId: "mock/model")],
            "Stop -> Send must not report .ready while Run 1 unwinds and Run 2 is queued"
        )
    }

    @MainActor
    func testGenuineSSDErrorDuringCancelledRunStillMarksModelCorruptedAndCancelsQueuedRuns() async throws {
        // Ensure clean latch before and after this test.
        _ = MLXInferenceCore.SSDStreamingErrorLatch.shared.consume()
        defer { _ = MLXInferenceCore.SSDStreamingErrorLatch.shared.consume() }

        // Part A: consumer early break / disconnect coincides with a real SSD streaming error
        // while the same corrupted model is still loaded and Run 2 is queued behind it.
        do {
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .perRun([[1], [2]]),
                stepDelaySeconds: 0.015,
                onForward: { stepIndex in
                    if stepIndex == 0 {
                        MLXInferenceCore.SSDStreamingErrorLatch.shared.set(
                            MLXInferenceCore.SSDStreamingError(
                                underlyingError: NSError(
                                    domain: "InferenceEngineGenerationTests",
                                    code: 5,
                                    userInfo: [NSLocalizedDescriptionKey: "simulated truncated pread"]
                                )
                            )
                        )
                    }
                }
            )
            let engine = makeEngine(model: model, table: [1: "a", 2: "b"])

            var stream1: AsyncStream<GenerationToken>? = engine.generate(
                messages: [.user("first-corrupted-and-cancelled")],
                config: GenerationConfig(maxTokens: 50, temperature: 0.0)
            )
            var stream2: AsyncStream<GenerationToken>? = engine.generate(
                messages: [.user("second-queued-same-model")],
                config: GenerationConfig(maxTokens: 4, temperature: 0.0)
            )

            let consumer1 = Task { [stream = stream1!] in
                var count = 0
                for await _ in stream {
                    count += 1
                    if count == 1 { break }
                }
                return count
            }
            stream1 = nil

            let consumer2 = Task { [stream = stream2!] in
                var out = ""
                for await tok in stream { out += tok.text }
                return out
            }
            stream2 = nil

            _ = try await awaitWithTimeout(consumer1, label: "corrupted-cancel consumer1")
            let out2 = try await awaitWithTimeout(consumer2, label: "corrupted-cancel consumer2")

            XCTAssertEqual(
                out2, "",
                "queued Run 2 must be cancelled instead of running on genuinely corrupted weights"
            )
            XCTAssertEqual(model.newCacheCount, 1, "queued Run 2 must not start on corrupted weights")
            XCTAssertEqual(
                engine.corruptedModelId, "mock/model",
                "a genuine SSD error coinciding with consumer cancel must still flag corruptedModelId"
            )
            guard case .error(let errMsg) = engine.state else {
                return XCTFail("expected .error after genuine SSD error on cancel, got \(engine.state)")
            }
            XCTAssertTrue(errMsg.lowercased().contains("corrupted"), "unexpected error message: \(errMsg)")
            XCTAssertNil(engine.loadedModelId, "corrupted model must be unloaded")
            XCTAssertNil(MLXInferenceCore.SSDStreamingErrorLatch.shared.consume(), "latch must be drained cleanly")
        }

        // Part B: stopGeneration() coincides with a real SSD error, even followed immediately by Stop -> Send.
        do {
            let gate = AsyncGate()
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .perRun([[1], [2]]),
                stepDelaySeconds: 0.015,
                onForward: { stepIndex in
                    if stepIndex == 0 {
                        MLXInferenceCore.SSDStreamingErrorLatch.shared.set(
                            MLXInferenceCore.SSDStreamingError(
                                underlyingError: NSError(
                                    domain: "InferenceEngineGenerationTests",
                                    code: 5,
                                    userInfo: [NSLocalizedDescriptionKey: "simulated truncated pread on stop"]
                                )
                            )
                        )
                    }
                }
            )
            let engine = makeEngine(model: model, table: [1: "a", 2: "b"])

            let stream1 = engine.generate(
                messages: [.user("corrupted-then-stop")],
                config: GenerationConfig(maxTokens: 50, temperature: 0.0)
            )
            let consumer1 = Task {
                var count = 0
                for await _ in stream1 {
                    count += 1
                    if count == 1 {
                        await gate.signalEnteredAndWaitForRelease()
                    }
                }
                return count
            }

            guard await gate.waitUntilEntered() else {
                gate.release()
                consumer1.cancel()
                engine.stopGeneration()
                return
            }

            engine.stopGeneration()
            let stream2 = engine.generate(
                messages: [.user("stop-then-send")],
                config: GenerationConfig(maxTokens: 4, temperature: 0.0)
            )
            gate.release()

            let consumer2 = Task {
                var out = ""
                for await tok in stream2 { out += tok.text }
                return out
            }

            _ = try await awaitWithTimeout(consumer1, label: "corrupted-stop consumer1", onTimeout: { gate.release() })
            let out2 = try await awaitWithTimeout(consumer2, label: "corrupted-stop consumer2")

            XCTAssertEqual(out2, "", "Stop -> Send must not run on a model whose unwinding run hit an SSD error")
            XCTAssertEqual(model.newCacheCount, 1)
            XCTAssertEqual(engine.corruptedModelId, "mock/model")
            guard case .error = engine.state else {
                return XCTFail("expected .error after genuine SSD error on stopGeneration(), got \(engine.state)")
            }
            XCTAssertNil(MLXInferenceCore.SSDStreamingErrorLatch.shared.consume())
        }
    }

    @MainActor
    func testUnloadedOrReplacedModelDrainsStaleSSDErrorLatchWithoutPoisoningNewModel() async throws {
        _ = MLXInferenceCore.SSDStreamingErrorLatch.shared.consume()
        defer { _ = MLXInferenceCore.SSDStreamingErrorLatch.shared.consume() }

        // Part A: unload() invalidates Run 1 while it unwinds with a latched SSD error;
        // state must stay .idle, latch must be drained, and a newly loaded healthy model must succeed.
        do {
            let gate = AsyncGate()
            let corruptedModel = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1], repeatLast: true),
                stepDelaySeconds: 0.015,
                onForward: { stepIndex in
                    if stepIndex == 0 {
                        MLXInferenceCore.SSDStreamingErrorLatch.shared.set(
                            MLXInferenceCore.SSDStreamingError(
                                underlyingError: NSError(
                                    domain: "InferenceEngineGenerationTests",
                                    code: 5,
                                    userInfo: [NSLocalizedDescriptionKey: "stale pread from unloaded model"]
                                )
                            )
                        )
                    }
                }
            )
            let engine = makeEngine(model: corruptedModel, table: [1: "a"], modelId: "mock/corrupted")

            let stream1 = engine.generate(
                messages: [.user("unload-during-corrupted-run")],
                config: GenerationConfig(maxTokens: 50, temperature: 0.0)
            )
            let consumer1 = Task {
                var count = 0
                for await _ in stream1 {
                    count += 1
                    if count == 1 {
                        await gate.signalEnteredAndWaitForRelease()
                    }
                }
                return count
            }

            guard await gate.waitUntilEntered() else {
                gate.release()
                consumer1.cancel()
                engine.unload()
                return
            }

            engine.unload()
            gate.release()
            _ = try await awaitWithTimeout(consumer1, label: "unload-stale-latch consumer1", onTimeout: { gate.release() })

            XCTAssertEqual(engine.state, .idle, "unwinding SSD error after unload() must preserve .idle")
            XCTAssertNil(engine.corruptedModelId, "unwinding SSD error after unload() must not set corruptedModelId")
            XCTAssertNil(MLXInferenceCore.SSDStreamingErrorLatch.shared.consume(), "unload() unwind must drain latch")

            // Now load a fresh healthy model and verify it runs cleanly without false corruption.
            let healthyModel = MockLanguageModel(vocabSize: 16, mode: .sequence([2], repeatLast: true))
            let healthyContext = ModelContext(
                configuration: ModelConfiguration(id: "mock/healthy"),
                model: healthyModel,
                processor: FixedProcessor(),
                tokenizer: TableTokenizer(table: [2: "b"])
            )
            engine.setLoadedContainerForTesting(ModelContainer(context: healthyContext), modelId: "mock/healthy")

            let healthyTask = Task {
                var out = ""
                for await tok in engine.generate(
                    messages: [.user("healthy")],
                    config: GenerationConfig(maxTokens: 4, temperature: 0.0)
                ) {
                    out += tok.text
                }
                return out
            }
            let out2 = try await awaitWithTimeout(healthyTask, label: "post-unload healthy run")
            XCTAssertEqual(out2, "bbbb")
            XCTAssertNil(engine.corruptedModelId)
            XCTAssertEqual(engine.state, .ready(modelId: "mock/healthy"))
        }

        // Part B: load(otherDir) invalidates Run 1 with a latched SSD error without poisoning the new load.
        do {
            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("swiftlm-stale-latch-load-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tempDir) }
            try "{}".write(to: tempDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

            let gate = AsyncGate()
            let oldModel = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1], repeatLast: true),
                stepDelaySeconds: 0.015,
                onForward: { stepIndex in
                    if stepIndex == 0 {
                        MLXInferenceCore.SSDStreamingErrorLatch.shared.set(
                            MLXInferenceCore.SSDStreamingError(
                                underlyingError: NSError(
                                    domain: "InferenceEngineGenerationTests",
                                    code: 5,
                                    userInfo: [NSLocalizedDescriptionKey: "stale pread before load"]
                                )
                            )
                        )
                    }
                }
            )
            let engine = makeEngine(model: oldModel, table: [1: "a"], modelId: "mock/old")
            let stream1 = engine.generate(
                messages: [.user("load-during-corrupted-run")],
                config: GenerationConfig(maxTokens: 50, temperature: 0.0)
            )
            let consumer1 = Task {
                var count = 0
                for await _ in stream1 {
                    count += 1
                    if count == 1 {
                        await gate.signalEnteredAndWaitForRelease()
                    }
                }
                return count
            }

            guard await gate.waitUntilEntered() else {
                gate.release()
                consumer1.cancel()
                engine.stopGeneration()
                return
            }

            gate.release()
            await engine.load(modelId: tempDir.path)
            _ = try await awaitWithTimeout(consumer1, label: "load-stale-latch consumer1", onTimeout: { gate.release() })

            XCTAssertNil(
                engine.corruptedModelId,
                "stale SSD latch from an invalidated run must not flag corruption after load()"
            )
            XCTAssertNil(MLXInferenceCore.SSDStreamingErrorLatch.shared.consume())
        }
    }

    @MainActor
    func testStopGenerationUnloadAndLoadCancelRunningAndQueuedGenerations() async throws {
        // Case A: stopGeneration() cancels both active Run 1 and queued Runs 2 & 3.
        do {
            let log = EventLog()
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1], repeatLast: true),
                stepDelaySeconds: 0.005
            )
            let engine = makeEngine(
                model: model,
                table: [1: "x"],
                processor: PromptRecordingProcessor(log: log)
            )

            let s1 = engine.generate(messages: [.user("1")], config: GenerationConfig(maxTokens: 200, temperature: 0.0))
            let s2 = engine.generate(messages: [.user("2")], config: GenerationConfig(maxTokens: 20, temperature: 0.0))
            let s3 = engine.generate(messages: [.user("3")], config: GenerationConfig(maxTokens: 20, temperature: 0.0))

            let c1 = Task { var n = 0; for await _ in s1 { n += 1 }; return n }
            let c2 = Task { var n = 0; for await _ in s2 { n += 1 }; return n }
            let c3 = Task { var n = 0; for await _ in s3 { n += 1 }; return n }

            for _ in 0 ..< 100 where model.forwardCount == 0 {
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            XCTAssertEqual(engine.state, .generating)

            engine.stopGeneration()
            let n1 = try await awaitWithTimeout(c1, label: "stopGeneration c1")
            let n2 = try await awaitWithTimeout(c2, label: "stopGeneration c2")
            let n3 = try await awaitWithTimeout(c3, label: "stopGeneration c3")

            XCTAssertLessThan(n1, 200, "stopGeneration() must stop active Run 1 before maxTokens")
            XCTAssertEqual(n2, 0, "stopGeneration() must cancel queued Run 2 without running it")
            XCTAssertEqual(n3, 0, "stopGeneration() must cancel queued Run 3 without running it")
            XCTAssertEqual(
                log.events, ["prepare:1"],
                "stopGeneration() must prevent queued Runs 2 and 3 from ever reaching prepare()"
            )
            XCTAssertEqual(model.newCacheCount, 1)
            XCTAssertEqual(model.maxConcurrentForwardCalls, 1)
            XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))
        }

        // Case B: unload() cancels active Run 1 and queued Run 2, leaving .idle.
        do {
            let log = EventLog()
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1], repeatLast: true),
                stepDelaySeconds: 0.005
            )
            let engine = makeEngine(
                model: model,
                table: [1: "x"],
                processor: PromptRecordingProcessor(log: log)
            )

            let s1 = engine.generate(messages: [.user("1")], config: GenerationConfig(maxTokens: 200, temperature: 0.0))
            let s2 = engine.generate(messages: [.user("2")], config: GenerationConfig(maxTokens: 20, temperature: 0.0))

            let c1 = Task { var n = 0; for await _ in s1 { n += 1 }; return n }
            let c2 = Task { var n = 0; for await _ in s2 { n += 1 }; return n }

            for _ in 0 ..< 100 where model.forwardCount == 0 {
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            XCTAssertEqual(engine.state, .generating)

            engine.unload()
            let n1 = try await awaitWithTimeout(c1, label: "unload c1")
            let n2 = try await awaitWithTimeout(c2, label: "unload c2")

            XCTAssertLessThan(n1, 200)
            XCTAssertEqual(n2, 0, "unload() must cancel queued waiters without running them")
            XCTAssertEqual(log.events, ["prepare:1"], "unload() must prevent queued Run 2 from reaching prepare()")
            XCTAssertEqual(model.newCacheCount, 1)
            XCTAssertEqual(engine.state, .idle)
            XCTAssertNil(engine.loadedModelId)
        }

        // Case C: load(otherDir) cancels active Run 1 and queued Run 2, preserving load .error.
        do {
            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("swiftlm-queue-load-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tempDir) }
            try "{}".write(to: tempDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

            let log = EventLog()
            let model = MockLanguageModel(
                vocabSize: 16,
                mode: .sequence([1], repeatLast: true),
                stepDelaySeconds: 0.005
            )
            let engine = makeEngine(
                model: model,
                table: [1: "x"],
                processor: PromptRecordingProcessor(log: log)
            )

            let s1 = engine.generate(messages: [.user("1")], config: GenerationConfig(maxTokens: 200, temperature: 0.0))
            let s2 = engine.generate(messages: [.user("2")], config: GenerationConfig(maxTokens: 20, temperature: 0.0))

            let c1 = Task { var n = 0; for await _ in s1 { n += 1 }; return n }
            let c2 = Task { var n = 0; for await _ in s2 { n += 1 }; return n }

            for _ in 0 ..< 100 where model.forwardCount == 0 {
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            XCTAssertEqual(engine.state, .generating)

            await engine.load(modelId: tempDir.path)
            let n1 = try await awaitWithTimeout(c1, label: "load c1")
            let n2 = try await awaitWithTimeout(c2, label: "load c2")

            XCTAssertLessThan(n1, 200)
            XCTAssertEqual(n2, 0, "load() must cancel queued waiters without running them")
            XCTAssertEqual(log.events, ["prepare:1"], "load() must prevent queued Run 2 from reaching prepare()")
            XCTAssertEqual(model.newCacheCount, 1)
            guard case .error = engine.state else {
                return XCTFail("expected failed load() to preserve .error, got \(engine.state)")
            }
        }
    }

    @MainActor
    func testStateStaysGeneratingAcrossQueuedRunsWithoutFlicker() async throws {
        let model = MockLanguageModel(
            vocabSize: 16,
            mode: .perRun([[1], [2]]),
            stepDelaySeconds: 0.005
        )
        let engine = makeEngine(model: model, table: [1: "a", 2: "b"])

        var observedStates: [ModelState] = []
        let cancellable = engine.$state.sink { state in
            observedStates.append(state)
        }
        defer { cancellable.cancel() }

        let s1 = engine.generate(
            messages: [.user("first")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )
        let s2 = engine.generate(
            messages: [.user("second")],
            config: GenerationConfig(maxTokens: 4, temperature: 0.0)
        )

        let c1 = Task { var out = ""; for await tok in s1 { out += tok.text }; return out }
        let c2 = Task { var out = ""; for await tok in s2 { out += tok.text }; return out }

        let out1 = try await awaitWithTimeout(c1, label: "flicker-check c1")
        let out2 = try await awaitWithTimeout(c2, label: "flicker-check c2")

        XCTAssertEqual(out1, "aaaa")
        XCTAssertEqual(out2, "bbbb")
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))

        // Deduplicate consecutive identical states to inspect actual state transitions.
        var transitions: [ModelState] = []
        for state in observedStates where transitions.last != state {
            transitions.append(state)
        }
        XCTAssertEqual(
            transitions,
            [.ready(modelId: "mock/model"), .generating, .ready(modelId: "mock/model")],
            "engine.state must remain .generating across queued runs without flickering to .ready in between"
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
        _ = try await awaitWithTimeout(consumer, label: "load-cancel consumer")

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
        try await awaitWithTimeout(consumer2, label: "missing-path load-cancel consumer2")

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
    func testLoadRefusedBySeriousThermalStateDoesNotCancelActiveGeneration() async throws {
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

        let output = try await awaitWithTimeout(consumer, label: "thermal-refused-load consumer")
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
    func testLoadOfAlreadyLoadedModelWhileGeneratingIsNoOp() async throws {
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

        let output = try await awaitWithTimeout(consumer, label: "same-model-load consumer")
        XCTAssertEqual(
            output, String(repeating: "x", count: 12),
            "load() of the already-loaded model during generation must not truncate the reply"
        )
        XCTAssertEqual(engine.state, .ready(modelId: "mock/model"))
        XCTAssertEqual(engine.loadedModelId, "mock/model")
    }
}
