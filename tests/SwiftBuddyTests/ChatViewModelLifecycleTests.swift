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
        private var continuation: AsyncStream<GenerationToken>.Continuation?
        let terminated = Flag()

        func makeStream() -> AsyncStream<GenerationToken> {
            AsyncStream { continuation in
                self.continuation = continuation
                continuation.onTermination = { [terminated] _ in
                    terminated.set()
                }
            }
        }

        func yield(_ text: String, isThinking: Bool = false) {
            continuation?.yield(GenerationToken(text: text, isThinking: isThinking))
        }

        func finish() {
            continuation?.finish()
        }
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

    // MARK: - 4. Stop -> Send immediately must not be clobbered by unwinding task 1

    func testStopFollowedImmediatelyByNewSendIsNotClobberedByUnwindingTask() async {
        let stream1 = ControlledStream()
        let stream2 = ControlledStream()
        var callIndex = 0

        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                callIndex += 1
                return callIndex == 1 ? stream1.makeStream() : stream2.makeStream()
            },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )

        let send1Done = Flag()
        let send1Task = Task {
            await vm.send("first")
            send1Done.set()
        }

        guard await waitUntil(description: "stream 1 started", { callIndex == 1 }) else {
            stream1.finish()
            send1Task.cancel()
            return
        }

        stream1.yield("first partial")
        guard await waitUntil(description: "stream 1 token visible", { vm.streamingText == "first partial" }) else {
            stream1.finish()
            send1Task.cancel()
            return
        }

        vm.stopGeneration()
        XCTAssertFalse(vm.isGenerating)

        // Immediately start a second generation before stream 1 finishes unwinding.
        let send2Done = Flag()
        let send2Task = Task {
            await vm.send("second")
            send2Done.set()
        }

        guard await waitUntil(description: "stream 2 started", { callIndex == 2 && vm.isGenerating }) else {
            stream1.finish()
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        stream2.yield("second part 1")
        guard await waitUntil(description: "stream 2 token visible", { vm.streamingText == "second part 1" }) else {
            stream1.finish()
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        // Now finish stream 1; its unwinding task must NOT clobber stream 2's active UI state or duplicate messages.
        stream1.yield(" stale")
        stream1.finish()
        guard await waitUntil(description: "send 1 unwound", { send1Done.isSet }) else {
            stream2.finish()
            send1Task.cancel()
            send2Task.cancel()
            return
        }

        XCTAssertTrue(vm.isGenerating, "Unwinding cancelled task must not flip isGenerating off for newer send")
        XCTAssertEqual(vm.streamingText, "second part 1", "Unwinding cancelled task must not clear newer streamingText")

        stream2.yield(" + part 2")
        stream2.finish()
        guard await waitUntil(description: "send 2 completed", { send2Done.isSet }) else {
            send2Task.cancel()
            return
        }

        XCTAssertFalse(vm.isGenerating)
        XCTAssertEqual(vm.messages.map(\.role), [.user, .assistant, .user, .assistant])
        XCTAssertEqual(vm.messages.map(\.content), ["first", "first partial", "second", "second part 1 + part 2"])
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

        // Now deterministically unwind send 1 while send 2 is actively streaming.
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
        XCTAssertEqual(invertedOpen.visible, "pre</think>")
        XCTAssertEqual(invertedOpen.thinking, "still thinking")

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
}
