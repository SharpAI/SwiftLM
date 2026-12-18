import XCTest
import SwiftData
@testable import SwiftBuddy
@testable import MLXInferenceCore

/// Deterministic offline lifecycle and tag-parsing regression tests for `ChatViewModel`
/// and `ExtractionService.extractToolCall(from:)`.
@MainActor
final class ChatViewModelLifecycleTests: XCTestCase {

    // MARK: - Helpers

    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false

        var isSet: Bool {
            lock.withLock { value }
        }

        func set() {
            lock.withLock { value = true }
        }
    }

    /// Yields control until `condition()` becomes true or `timeoutSeconds` elapses.
    @discardableResult
    private func waitUntil(
        timeoutSeconds: TimeInterval = 2.0,
        description: String,
        file: StaticString = #filePath,
        line: UInt = #line,
        _ condition: () -> Bool
    ) async -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while !condition() {
            if Date() >= deadline {
                XCTFail("Timed out waiting for: \(description)", file: file, line: line)
                return false
            }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return true
    }

    private func makeInMemoryContainer() throws -> ModelContainer {
        let config = ModelConfiguration(isStoredInMemoryOnly: true)
        return try ModelContainer(for: ChatSession.self, ChatTurn.self, configurations: config)
    }

    /// Manual token stream controller for deterministic mid-stream cancellation and race tests.
    private final class ControlledStream {
        private let lock = NSLock()
        private var continuation: AsyncStream<GenerationToken>.Continuation?
        // `yield`/`finish` may run before the view model calls `makeStream()` (the factory
        // runs asynchronously). Such calls are buffered here and replayed in order once the
        // continuation exists, so an early token is never silently dropped.
        private var pendingTokens: [GenerationToken] = []
        private var pendingFinish = false
        let terminated = Flag()

        func makeStream() -> AsyncStream<GenerationToken> {
            AsyncStream { continuation in
                continuation.onTermination = { [terminated] _ in
                    terminated.set()
                }
                lock.withLock {
                    self.continuation = continuation
                    for token in pendingTokens {
                        continuation.yield(token)
                    }
                    pendingTokens.removeAll()
                    if pendingFinish {
                        continuation.finish()
                    }
                }
            }
        }

        func yield(_ text: String, isThinking: Bool = false) {
            let token = GenerationToken(text: text, isThinking: isThinking)
            lock.withLock {
                if let continuation {
                    continuation.yield(token)
                } else {
                    pendingTokens.append(token)
                }
            }
        }

        func finish() {
            lock.withLock {
                if let continuation {
                    continuation.finish()
                } else {
                    pendingFinish = true
                }
            }
        }
    }

    /// Regression: a token yielded before `makeStream()` must still be delivered first.
    func testControlledStreamReplaysYieldBeforeMakeStream() async {
        final class Box: @unchecked Sendable {
            private let lock = NSLock()
            private var value: String?
            func set(_ newValue: String) { lock.withLock { value = newValue } }
            var get: String? { lock.withLock { value } }
        }

        let stream = ControlledStream()
        stream.yield("early")
        let source = stream.makeStream()

        let received = Box()
        let reader = Task {
            for await token in source {
                received.set(token.text)
                return
            }
        }

        // Bounded: waitUntil fails the test after its timeout instead of hanging.
        await waitUntil(description: "early token delivered before makeStream") { received.get != nil }
        reader.cancel()
        XCTAssertEqual(received.get, "early")
    }

    // MARK: - 1. stopGeneration() must not duplicate assistant reply or run tool calls

    func testStopGenerationDoesNotDuplicateCommittedMessageOrRunToolCall() async throws {
        let container = try makeInMemoryContainer()
        let stream = ControlledStream()
        var toolCalls = 0

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in stream.makeStream() },
            toolCallHandler: { _, _ in
                toolCalls += 1
                return "unexpected"
            },
            identityPayloadBuilder: { _ in "" }
        )
        vm.modelContext = container.mainContext
        vm.newConversation()

        let sendDone = Flag()
        let sendTask = Task {
            await vm.send("hello")
            sendDone.set()
        }

        guard await waitUntil(description: "streaming started", { vm.isGenerating }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        stream.yield("Partial answer")
        guard await waitUntil(description: "partial token visible", { vm.streamingText == "Partial answer" }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        vm.stopGeneration()
        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.streamingText, "")
        XCTAssertNil(vm.thinkingText)

        // Even if the underlying producer yields one late token before finishing, it must be ignored.
        stream.yield("<tool_call>{\"name\":\"late\",\"parameters\":{}}</tool_call>")
        stream.finish()

        guard await waitUntil(description: "sendTask completed after stop", { sendDone.isSet }) else {
            sendTask.cancel()
            return
        }

        XCTAssertEqual(toolCalls, 0, "stopGeneration() must not execute tool calls after cancellation")
        XCTAssertEqual(vm.messages.map(\.role), [.user, .assistant])
        XCTAssertEqual(vm.messages.map(\.content), ["hello", "Partial answer"])

        let persistedTurns = try container.mainContext.fetch(FetchDescriptor<ChatTurn>())
        XCTAssertEqual(persistedTurns.count, 2, "stopGeneration() must not persist a duplicate ChatTurn")
        XCTAssertFalse(vm.isGenerating)
    }

    // MARK: - 2. stopGeneration() during async tool execution must not duplicate text or append .tool

    func testStopGenerationDuringToolCallDoesNotAppendToolMessageOrDuplicateAssistant() async {
        var streamCalls = 0
        let toolEntered = Flag()
        var toolContinuation: CheckedContinuation<String, Never>?

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                streamCalls += 1
                return AsyncStream { continuation in
                    continuation.yield(GenerationToken(text: "Checking.<tool_call>{\"name\":\"slow\",\"parameters\":{}}</tool_call>"))
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in
                toolEntered.set()
                return await withCheckedContinuation { continuation in
                    toolContinuation = continuation
                }
            },
            identityPayloadBuilder: { _ in "" }
        )

        let sendDone = Flag()
        let sendTask = Task {
            await vm.send("check status")
            sendDone.set()
        }

        guard await waitUntil(description: "toolCallHandler entered", { toolEntered.isSet }) else {
            toolContinuation?.resume(returning: "cancelled")
            sendTask.cancel()
            return
        }

        vm.stopGeneration()
        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.streamingText, "")

        // Release the in-flight tool handler after stopGeneration().
        toolContinuation?.resume(returning: "tool result")

        guard await waitUntil(description: "sendTask completed after tool stop", { sendDone.isSet }) else {
            sendTask.cancel()
            return
        }

        XCTAssertEqual(streamCalls, 1, "Must not launch a follow-up generation pass after stop during tool execution")
        XCTAssertEqual(vm.messages.map(\.role), [.user, .assistant])
        XCTAssertEqual(vm.messages.map(\.content), ["check status", "Checking."])
        XCTAssertFalse(vm.isGenerating)
    }

    // MARK: - 3. stopGeneration() during buildIdentityPayload must not launch stream

    func testStopGenerationDuringIdentityPayloadDoesNotStartStream() async {
        let builderEntered = Flag()
        var builderContinuation: CheckedContinuation<String, Never>?
        var streamCalls = 0

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                streamCalls += 1
                return AsyncStream { $0.finish() }
            },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in
                builderEntered.set()
                return await withCheckedContinuation { continuation in
                    builderContinuation = continuation
                }
            }
        )

        let sendDone = Flag()
        let sendTask = Task {
            await vm.send("early cancel")
            sendDone.set()
        }

        guard await waitUntil(description: "identityPayloadBuilder entered", { builderEntered.isSet }) else {
            builderContinuation?.resume(returning: "")
            sendTask.cancel()
            return
        }

        vm.stopGeneration()
        XCTAssertFalse(vm.isGenerating)

        builderContinuation?.resume(returning: "persona prompt")

        guard await waitUntil(description: "sendTask exited after identity cancel", { sendDone.isSet }) else {
            sendTask.cancel()
            return
        }

        XCTAssertEqual(streamCalls, 0, "stopGeneration() during buildIdentityPayload must prevent starting generation")
        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.messages.map(\.content), ["early cancel"])
    }

    // MARK: - 4. Stop -> Send immediately must not be clobbered when task 1 unwinds AFTER send 2 starts

    func testStopFollowedImmediatelyByNewSendIsNotClobberedByUnwindingTask() async {
        let builder1Entered = Flag()
        var builder1Continuation: CheckedContinuation<String, Never>?
        let stream2 = ControlledStream()
        var builderCall = 0
        var streamCalls = 0

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                streamCalls += 1
                return stream2.makeStream()
            },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in
                builderCall += 1
                if builderCall == 1 {
                    builder1Entered.set()
                    return await withCheckedContinuation { continuation in
                        builder1Continuation = continuation
                    }
                }
                return ""
            }
        )

        let send1Done = Flag()
        let send1Task = Task {
            await vm.send("first")
            send1Done.set()
        }

        guard await waitUntil(description: "send 1 entered identityPayloadBuilder", { builder1Entered.isSet }) else {
            builder1Continuation?.resume(returning: "")
            send1Task.cancel()
            return
        }

        vm.stopGeneration()
        XCTAssertFalse(vm.isGenerating)

        // Start a second generation while send 1 is still suspended before unwinding.
        let send2Done = Flag()
        let send2Task = Task {
            await vm.send("second")
            send2Done.set()
        }

        guard await waitUntil(description: "stream 2 started", { streamCalls == 1 && vm.isGenerating }) else {
            builder1Continuation?.resume(returning: "")
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        stream2.yield("second part 1")
        guard await waitUntil(description: "stream 2 token visible", { vm.streamingText == "second part 1" }) else {
            builder1Continuation?.resume(returning: "")
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        // Prove send 1 genuinely unwinds AFTER send 2 has started and is actively streaming.
        XCTAssertFalse(send1Done.isSet, "send 1 must still be suspended when send 2 is actively streaming")
        builder1Continuation?.resume(returning: "stale persona")
        guard await waitUntil(description: "send 1 unwound", { send1Done.isSet }) else {
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        XCTAssertTrue(vm.isGenerating, "Unwinding cancelled task must not flip isGenerating off for newer send")
        XCTAssertEqual(vm.streamingText, "second part 1", "Unwinding cancelled task must not clear newer streamingText")
        XCTAssertEqual(streamCalls, 1, "Unwinding send 1 must not start a competing token stream")

        stream2.yield(" + part 2")
        stream2.finish()
        guard await waitUntil(description: "send 2 completed", { send2Done.isSet }) else {
            send2Task.cancel()
            return
        }

        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.messages.map(\.role), [.user, .user, .assistant])
        XCTAssertEqual(vm.messages.map(\.content), ["first", "second", "second part 1 + part 2"])
    }

    // MARK: - 5. clearHistory() during active generation leaves memory & SwiftData clean

    func testClearHistoryDuringGenerationPreventsStaleCommitInMemoryAndSwiftData() async throws {
        let container = try makeInMemoryContainer()
        let stream = ControlledStream()

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in stream.makeStream() },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )
        vm.modelContext = container.mainContext
        vm.newConversation()

        let sendDone = Flag()
        let sendTask = Task {
            await vm.send("hello")
            sendDone.set()
        }

        guard await waitUntil(description: "streaming started", { vm.isGenerating }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        stream.yield("aborted reply")
        guard await waitUntil(description: "aborted token visible", { vm.streamingText == "aborted reply" }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        vm.clearHistory()
        stream.finish()

        guard await waitUntil(description: "sendTask unwound after clearHistory", { sendDone.isSet }) else {
            sendTask.cancel()
            return
        }

        XCTAssertTrue(vm.messages.isEmpty, "clearHistory() during generation must leave messages empty")
        XCTAssertEqual(vm.streamingText, "")
        XCTAssertNil(vm.thinkingText)
        XCTAssertFalse(vm.isGenerating)

        let turns = try container.mainContext.fetch(FetchDescriptor<ChatTurn>())
        XCTAssertTrue(turns.isEmpty, "clearHistory() during generation must leave SwiftData ChatTurns empty")
    }

    // MARK: - 6. newConversation() wing switch during generation must not leak into new session

    func testNewConversationWingSwitchDuringGenerationDoesNotLeakIntoNewSession() async throws {
        let container = try makeInMemoryContainer()
        let stream = ControlledStream()

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in stream.makeStream() },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )
        vm.modelContext = container.mainContext
        vm.currentWing = "Alpha"
        vm.newConversation()

        let sendDone = Flag()
        let sendTask = Task {
            await vm.send("hi alpha")
            sendDone.set()
        }

        guard await waitUntil(description: "Alpha streaming started", { vm.isGenerating }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        stream.yield("alpha partial")
        guard await waitUntil(description: "Alpha partial visible", { vm.streamingText == "alpha partial" }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        // Switch wing while Alpha is still streaming.
        vm.currentWing = "Beta"
        vm.newConversation()
        stream.finish()

        guard await waitUntil(description: "Alpha sendTask unwound", { sendDone.isSet }) else {
            sendTask.cancel()
            return
        }

        XCTAssertTrue(vm.messages.isEmpty, "Beta conversation must remain empty after Alpha task unwinds")
        XCTAssertFalse(vm.isGenerating)

        let sessions = try container.mainContext.fetch(FetchDescriptor<ChatSession>())
        let alphaSession = try XCTUnwrap(sessions.first { $0.wingName == "Alpha" })
        let betaSession = try XCTUnwrap(sessions.first { $0.wingName == "Beta" })

        XCTAssertEqual(betaSession.turns.count, 0, "Alpha aborted reply must not persist into Beta session")
        let alphaContents = alphaSession.turns.sorted { $0.timestamp < $1.timestamp }.map(\.content)
        XCTAssertEqual(alphaContents, ["hi alpha", "alpha partial"], "Alpha session must keep user + single partial reply")
    }

    // MARK: - 7. Max tool-call depth (3) resets isGenerating and allows subsequent sends

    func testMaxToolCallDepthResetsIsGeneratingAndAllowsSubsequentSend() async {
        var streamCalls = 0
        var toolCalls = 0

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                streamCalls += 1
                let currentCall = streamCalls
                return AsyncStream { continuation in
                    if currentCall <= 3 {
                        continuation.yield(GenerationToken(text: "<tool_call>{\"name\":\"ping\",\"parameters\":{}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "Recovered reply"))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in
                toolCalls += 1
                return "pong \(toolCalls)"
            },
            identityPayloadBuilder: { _ in "" }
        )

        await vm.send("loop tools")
        XCTAssertEqual(streamCalls, 3)
        XCTAssertEqual(toolCalls, 3)
        XCTAssertFalse(vm.isGenerating, "isGenerating must reset to false after reaching max tool-call depth")
        XCTAssertEqual(vm.streamingText, "")
        XCTAssertNil(vm.thinkingText)

        // Verify a follow-up user turn is not permanently blocked.
        await vm.send("next turn")
        XCTAssertEqual(streamCalls, 4)
        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.messages.last?.role, .assistant)
        XCTAssertEqual(vm.messages.last?.content, "Recovered reply")
    }

    // MARK: - 8. Raw <think> handling before tool calls and ignoring <tool_call> inside <think>

    func testThinkBlockBeforeToolCallIsNotLeakedAndToolCallInsideThinkIsIgnored() async {
        // Part A: <tool_call> mentioned inside <think> must NOT be executed.
        var partAToolCalls = 0
        let vmA = ChatViewModel(
            tokenStreamFactory: { _, _ in
                AsyncStream { continuation in
                    continuation.yield(GenerationToken(text: "<think>Maybe call <tool_call>{\"name\":\"secret\",\"parameters\":{}}</tool_call></think>Direct answer"))
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in
                partAToolCalls += 1
                return "should not run"
            },
            identityPayloadBuilder: { _ in "" }
        )

        await vmA.send("question A")
        XCTAssertEqual(partAToolCalls, 0, "Tool calls mentioned inside <think> blocks must not be executed")
        XCTAssertEqual(vmA.messages.map(\.content), ["question A", "Direct answer"])
        XCTAssertEqual(vmA.messages.last?.thinkingContent, "Maybe call <tool_call>{\"name\":\"secret\",\"parameters\":{}}</tool_call>")

        // Part B: <think> before visible text + real <tool_call> must strip <think> from saved pre-tool message
        // and reset thinkingText before the next pass.
        var partBPass = 0
        let vmB = ChatViewModel(
            tokenStreamFactory: { _, _ in
                partBPass += 1
                let pass = partBPass
                return AsyncStream { continuation in
                    if pass == 1 {
                        continuation.yield(GenerationToken(text: "<think>need lookup</think>Checking now.<tool_call>{\"name\":\"lookup\",\"parameters\":{}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "Final answer."))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in "lookup result" },
            identityPayloadBuilder: { _ in "" }
        )

        await vmB.send("question B")
        XCTAssertEqual(partBPass, 2)
        XCTAssertEqual(vmB.messages.map(\.role), [.user, .assistant, .tool, .assistant])
        XCTAssertEqual(vmB.messages[1].content, "Checking now.", "Raw <think> tags must not leak into pre-tool assistant text")
        XCTAssertEqual(vmB.messages[1].thinkingContent, "need lookup")
        XCTAssertEqual(vmB.messages[3].content, "Final answer.")
        XCTAssertNil(vmB.messages[3].thinkingContent, "thinkingText from pass 1 must not bleed into pass 2")
    }

    // MARK: - 9. Outer Task cancellation of send(_:) cleanly terminates stream and resets state

    func testOuterTaskCancellationDuringSendResetsIsGenerating() async {
        let stream = ControlledStream()
        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in stream.makeStream() },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )

        let sendDone = Flag()
        let sendTask = Task {
            await vm.send("cancel caller")
            sendDone.set()
        }

        guard await waitUntil(description: "streaming started", { vm.isGenerating }) else {
            stream.finish()
            sendTask.cancel()
            return
        }

        sendTask.cancel()

        guard await waitUntil(description: "stream terminated on outer cancel", { stream.terminated.isSet }) else {
            stream.finish()
            return
        }
        guard await waitUntil(description: "sendTask completed on outer cancel", { sendDone.isSet }) else {
            stream.finish()
            return
        }

        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.streamingText, "")
        XCTAssertNil(vm.thinkingText)
    }

    // MARK: - 10. Stop during tool call -> immediate new send is not clobbered when old tool resolves

    func testStopDuringToolCallFollowedByNewSendIsNotClobberedWhenOldToolCompletes() async {
        let toolEntered = Flag()
        var toolContinuation: CheckedContinuation<String, Never>?
        let stream2 = ControlledStream()
        var callIndex = 0

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                callIndex += 1
                if callIndex == 1 {
                    return AsyncStream { continuation in
                        continuation.yield(GenerationToken(text: "Checking.<tool_call>{\"name\":\"slow\",\"parameters\":{}}</tool_call>"))
                        continuation.finish()
                    }
                }
                return stream2.makeStream()
            },
            toolCallHandler: { _, _ in
                toolEntered.set()
                return await withCheckedContinuation { continuation in
                    toolContinuation = continuation
                }
            },
            identityPayloadBuilder: { _ in "" }
        )

        let send1Done = Flag()
        let send1Task = Task {
            await vm.send("first")
            send1Done.set()
        }

        guard await waitUntil(description: "tool handler entered for send 1", { toolEntered.isSet }) else {
            toolContinuation?.resume(returning: "")
            send1Task.cancel()
            return
        }

        vm.stopGeneration()
        XCTAssertFalse(vm.isGenerating)

        let send2Done = Flag()
        let send2Task = Task {
            await vm.send("second")
            send2Done.set()
        }

        guard await waitUntil(description: "stream 2 started", { callIndex == 2 && vm.isGenerating }) else {
            toolContinuation?.resume(returning: "")
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        stream2.yield("live reply")
        guard await waitUntil(description: "stream 2 token visible", { vm.streamingText == "live reply" }) else {
            toolContinuation?.resume(returning: "")
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        // Now deterministically unwind send 1 AFTER send 2 is actively streaming.
        XCTAssertFalse(send1Done.isSet, "send 1 must still be unwinding after send 2 starts streaming")
        toolContinuation?.resume(returning: "stale tool output")
        guard await waitUntil(description: "send 1 unwound", { send1Done.isSet }) else {
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        XCTAssertTrue(vm.isGenerating, "Unwinding send 1 must not reset send 2's isGenerating")
        XCTAssertEqual(vm.streamingText, "live reply", "Unwinding send 1 must not clear send 2's streamingText")
        XCTAssertEqual(callIndex, 2, "Unwinding send 1 must not trigger a follow-up tool turn")

        stream2.finish()
        guard await waitUntil(description: "send 2 completed", { send2Done.isSet }) else {
            send2Task.cancel()
            return
        }

        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.messages.map(\.role), [.user, .assistant, .user, .assistant])
        XCTAssertEqual(vm.messages.map(\.content), ["first", "Checking.", "second", "live reply"])
    }

    // MARK: - 11. Inverted </think> before <think> does not crash, and multiple blocks strip cleanly

    func testInvertedThinkTagsDoNotCrashAndMultipleThinkBlocksAreStripped() async {
        let invertedClosed = ChatViewModel.splitRawThinking(from: "pre</think> mid <think>plan</think> tail")
        XCTAssertEqual(invertedClosed.visible, "pre</think> mid  tail")
        XCTAssertEqual(invertedClosed.thinking, "plan")

        let invertedOpen = ChatViewModel.splitRawThinking(from: "pre</think><think>still thinking")
        XCTAssertEqual(invertedOpen.visible, "pre</think><think>still thinking")
        XCTAssertNil(invertedOpen.thinking)

        let leadingOpen = ChatViewModel.splitRawThinking(from: "<think>still thinking")
        XCTAssertEqual(leadingOpen.visible, "")
        XCTAssertEqual(leadingOpen.thinking, "still thinking")

        let multiBlock = ChatViewModel.splitRawThinking(from: "<think>first</think>A<think>second</think>B")
        XCTAssertEqual(multiBlock.visible, "AB")
        XCTAssertEqual(multiBlock.thinking, "first\nsecond")

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                AsyncStream { continuation in
                    continuation.yield(GenerationToken(text: "pre</think>"))
                    continuation.yield(GenerationToken(text: " mid "))
                    continuation.yield(GenerationToken(text: "<think>plan"))
                    continuation.yield(GenerationToken(text: "</think> end"))
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )

        await vm.send("inverted think")
        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.messages.map(\.content), ["inverted think", "pre</think> mid  end"])
        XCTAssertEqual(vm.messages.last?.thinkingContent, "plan")
    }

    // MARK: - 12. ExtractionService.extractToolCall handles inverted </tool_call> before <tool_call>

    func testExtractToolCallHandlesInvertedClosingTagWithoutCrashing() {
        XCTAssertNil(
            ExtractionService.extractToolCall(from: "</tool_call><tool_call>{\"name\":\"broken\"}"),
            "Inverted </tool_call> before an unclosed <tool_call> must return nil instead of crashing"
        )

        let extracted = ExtractionService.extractToolCall(
            from: "</tool_call> prefix <tool_call>{\"name\":\"ok\",\"parameters\":{\"k\":\"v\"}}</tool_call>"
        )
        XCTAssertEqual(extracted?.name, "ok")
        XCTAssertEqual(extracted?.parameters?["k"] as? String, "v")
    }

    // MARK: - 13. Tool call arguments containing literal <think> tags still execute cleanly

    func testToolCallWithLiteralThinkTagInArgumentsExecutesWithoutTruncation() async {
        // Case A: Literal unclosed <think> inside tool arguments.
        var receivedFactA: String?
        var passA = 0
        let vmA = ChatViewModel(
            tokenStreamFactory: { _, _ in
                passA += 1
                let current = passA
                return AsyncStream { continuation in
                    if current == 1 {
                        continuation.yield(GenerationToken(text: "Saving.<tool_call>{\"name\":\"mempalace_save_fact\",\"parameters\":{\"fact\":\"Wrap thoughts in <think> tags\"}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "Saved."))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { name, args in
                XCTAssertEqual(name, "mempalace_save_fact")
                receivedFactA = args["fact"] as? String
                return "ok"
            },
            identityPayloadBuilder: { _ in "" }
        )

        await vmA.send("save note")
        XCTAssertEqual(passA, 2)
        XCTAssertEqual(receivedFactA, "Wrap thoughts in <think> tags")
        XCTAssertEqual(vmA.messages.map(\.role), [.user, .assistant, .tool, .assistant])
        XCTAssertEqual(vmA.messages.map(\.content), ["save note", "Saving.", "ok", "Saved."])

        // Case B: Closed <think> block followed by tool call whose arguments contain paired <think>...</think>.
        var receivedFactB: String?
        var passB = 0
        let vmB = ChatViewModel(
            tokenStreamFactory: { _, _ in
                passB += 1
                let current = passB
                return AsyncStream { continuation in
                    if current == 1 {
                        continuation.yield(GenerationToken(text: "<think>plan</think>Saving.<tool_call>{\"name\":\"mempalace_save_fact\",\"parameters\":{\"fact\":\"Use <think>foo</think> tags\"}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "Done."))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { _, args in
                receivedFactB = args["fact"] as? String
                return "stored"
            },
            identityPayloadBuilder: { _ in "" }
        )

        await vmB.send("save paired note")
        XCTAssertEqual(passB, 2)
        XCTAssertEqual(receivedFactB, "Use <think>foo</think> tags")
        XCTAssertEqual(vmB.messages[1].content, "Saving.")
        XCTAssertEqual(vmB.messages[1].thinkingContent, "plan")
        XCTAssertEqual(vmB.messages.last?.content, "Done.")
    }

    // MARK: - 14. Normal prose mentioning literal <think> tags is not truncated

    func testProseMentioningThinkTagIsNotTruncated() async {
        // Case A: Closed <think> followed by prose mentioning literal <think>.
        let vmA = ChatViewModel(
            tokenStreamFactory: { _, _ in
                AsyncStream { continuation in
                    continuation.yield(GenerationToken(text: "<think>plan</think>Wrap reasoning in <think> tags."))
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )

        await vmA.send("how do think tags work")
        XCTAssertEqual(vmA.messages.map(\.content), ["how do think tags work", "Wrap reasoning in <think> tags."])
        XCTAssertEqual(vmA.messages.last?.thinkingContent, "plan")

        // Case B: Plain prose mentioning literal <think> with no prior thinking block.
        let vmB = ChatViewModel(
            tokenStreamFactory: { _, _ in
                AsyncStream { continuation in
                    continuation.yield(GenerationToken(text: "Wrap reasoning in <think> tags."))
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )

        await vmB.send("plain prose")
        XCTAssertEqual(vmB.messages.map(\.content), ["plain prose", "Wrap reasoning in <think> tags."])
        XCTAssertNil(vmB.messages.last?.thinkingContent)
    }

    // MARK: - 15. Complete <tool_call> after an unclosed <think> still runs and preserves reasoning

    func testCompleteToolCallAfterUnclosedThinkStillExecutesAndPreservesReasoning() async {
        var toolCalls = 0
        var pass = 0
        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                pass += 1
                let current = pass
                return AsyncStream { continuation in
                    if current == 1 {
                        continuation.yield(GenerationToken(text: "<think>need to list wings first\n<tool_call>{\"name\":\"mempalace_list_wings\",\"parameters\":{}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "Wings: Alpha."))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { name, _ in
                toolCalls += 1
                XCTAssertEqual(name, "mempalace_list_wings")
                return "Alpha"
            },
            identityPayloadBuilder: { _ in "" }
        )

        await vm.send("list wings")
        XCTAssertEqual(toolCalls, 1)
        XCTAssertEqual(pass, 2)
        XCTAssertEqual(vm.messages.map(\.role), [.user, .tool, .assistant])
        XCTAssertEqual(vm.messages.map(\.content), ["list wings", "Alpha", "Wings: Alpha."])
        XCTAssertEqual(vm.messages.last?.thinkingContent, "need to list wings first\n")
    }

    // MARK: - 16. Pure tool-call pass (no visible pre-tool text) preserves reasoning for follow-up answer

    func testPureToolCallPassPreservesReasoningForFollowUpAnswer() async {
        // Case A: Raw <think>...</think> followed immediately by <tool_call>, pass 2 has no extra thinking.
        var passA = 0
        let vmA = ChatViewModel(
            tokenStreamFactory: { _, _ in
                passA += 1
                let current = passA
                return AsyncStream { continuation in
                    if current == 1 {
                        continuation.yield(GenerationToken(text: "<think>check coffee preference</think><tool_call>{\"name\":\"lookup\",\"parameters\":{}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "You prefer espresso."))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in "espresso" },
            identityPayloadBuilder: { _ in "" }
        )

        await vmA.send("coffee?")
        XCTAssertEqual(passA, 2)
        XCTAssertEqual(vmA.messages.map(\.role), [.user, .tool, .assistant])
        XCTAssertEqual(vmA.messages.last?.content, "You prefer espresso.")
        XCTAssertEqual(vmA.messages.last?.thinkingContent, "check coffee preference")

        // Case B: Native isThinking tokens across both a pure tool-call pass and the final answer pass.
        var passB = 0
        let vmB = ChatViewModel(
            tokenStreamFactory: { _, _ in
                passB += 1
                let current = passB
                return AsyncStream { continuation in
                    if current == 1 {
                        continuation.yield(GenerationToken(text: "step 1", isThinking: true))
                        continuation.yield(GenerationToken(text: "<tool_call>{\"name\":\"lookup\",\"parameters\":{}}</tool_call>"))
                    } else {
                        continuation.yield(GenerationToken(text: "step 2", isThinking: true))
                        continuation.yield(GenerationToken(text: "Done."))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in "result" },
            identityPayloadBuilder: { _ in "" }
        )

        await vmB.send("both passes")
        XCTAssertEqual(passB, 2)
        XCTAssertEqual(vmB.messages.last?.content, "Done.")
        XCTAssertEqual(vmB.messages.last?.thinkingContent, "step 1\nstep 2")
    }
}
