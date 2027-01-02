import XCTest
@testable import SwiftBuddy
import MLXInferenceCore

@MainActor
final class ThinkingDisplayTests: XCTestCase {
    private func runChat(_ chunks: [String], startsInThinking: Bool = false) async -> ChatMessage? {
        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in
                AsyncStream { continuation in
                    for (index, chunk) in chunks.enumerated() {
                        continuation.yield(GenerationToken(text: chunk, startsInThinking: index == 0 && startsInThinking))
                    }
                    continuation.finish()
                }
            },
            toolCallHandler: { _, _ in XCTFail("Unexpected tool call"); return "" },
            identityPayloadBuilder: { _ in "" }
        )
        await vm.send("fixture")
        XCTAssertFalse(vm.isGenerating)
        return vm.messages.last(where: { $0.role == .assistant })
    }

    func testMultipleBlocksAndMixedChunksFollowCLIFraming() async {
        let chunks = ["<thi", "nk>one</th", "ink>A<thinking>two</thinking>B", "<think>three</think>C"]
        let message = await runChat(chunks)
        XCTAssertEqual(message?.content, "ABC")
        XCTAssertEqual(message?.thinkingContent, "onetwothree")
    }

    func testGemmaChannelAndPreopenedTemplateAcrossChunks() async {
        let gemma = await runChat(["<|chan", "nel>thought", "\nplan<chan", "nel|>answer"])
        XCTAssertEqual(gemma?.content, "answer")
        XCTAssertEqual(gemma?.thinkingContent, "plan")
        let primed = await runChat(["plan</thi", "nk>answer"], startsInThinking: true)
        XCTAssertEqual(primed?.content, "answer")
        XCTAssertEqual(primed?.thinkingContent, "plan")
    }

    func testEOFFlushAndLiteralProse() async {
        let partial = await runChat(["answer", "<"])
        XCTAssertEqual(partial?.content, "answer<")
        XCTAssertNil(partial?.thinkingContent)
        let thinking = await runChat(["<think>plan", "</thi"])
        XCTAssertNil(thinking, "A thinking-only turn is not committed as an answer")
        let literal = await runChat(["Wrap reasoning in ", "<think> tags."])
        XCTAssertEqual(literal?.content, "Wrap reasoning in <think> tags.")
        XCTAssertNil(literal?.thinkingContent)
    }

    func testToolArgumentsAndExamplesInReasoningRemainOpaque() async {
        let display = ChatViewModel.displayThinking(
            "<think>example <tool_call>{\"x\":\"</think>\"}</tool_call> end</think>answer",
            finished: true
        )
        XCTAssertEqual(display.visible, "answer")
        XCTAssertEqual(display.thinking, "example <tool_call>{\"x\":\"</think>\"}</tool_call> end")
        let tool = ChatViewModel.displayThinking(
            "<think>plan</think><tool_call>{\"x\":\"<think>literal</think>\"}</tool_call>",
            finished: true
        )
        XCTAssertEqual(tool.visible, "<tool_call>{\"x\":\"<think>literal</think>\"}</tool_call>")
        XCTAssertEqual(tool.thinking, "plan")
    }

    func testHiddenToolExamplesNeverExecute() async {
        let tool = #"<tool_call>{"name":"secret","parameters":{}}</tool_call>"#
        let gemma = await runChat(["<|channel>thought\nexample " + tool, "<channel|>answer"])
        XCTAssertEqual(gemma?.content, "answer")
        XCTAssertEqual(gemma?.thinkingContent, "example " + tool)
        let primed = await runChat(["example " + tool, "</think>answer"], startsInThinking: true)
        XCTAssertEqual(primed?.content, "answer")
        XCTAssertEqual(primed?.thinkingContent, "example " + tool)
    }

    func testRemovingThinkingCannotCreateToolCall() async {
        let message = await runChat([
            #"<tool_<think>private</think>call>{"name":"secret","parameters":{}}</tool_call>"#
        ])
        XCTAssertEqual(message?.content, #"<tool_call>{"name":"secret","parameters":{}}</tool_call>"#)
        XCTAssertEqual(message?.thinkingContent, "private")
    }

    func testLiteralThinkAfterOtherCompletedReasoning() async {
        let fixtures = [
            "<|channel>thought\nplan<channel|>Answer mentions <think> literally.",
            "<thinking>plan</thinking>Answer mentions <think> literally.",
            "thought\nplan</think>Answer mentions <think> literally."
        ]
        for fixture in fixtures {
            let message = await runChat(Array(fixture).map(String.init))
            XCTAssertEqual(message?.content, "Answer mentions <think> literally.")
            XCTAssertEqual(message?.thinkingContent, "plan")
        }
        let unfinished = await runChat(["<think>plan <think>still reasoning"])
        XCTAssertNil(unfinished)
    }

    func testUnclosedToolLabelDoesNotSwallowThinkingClose() async {
        let message = await runChat(["<think>I cite <tool_", "call> as a label.</think>Answer"])
        XCTAssertEqual(message?.content, "Answer")
        XCTAssertEqual(message?.thinkingContent, "I cite <tool_call> as a label.")
        let json = await runChat(["<think>plan <tool_call>{\"unfinished\":", "x</think>Answer"])
        XCTAssertEqual(json?.content, "Answer")
        XCTAssertEqual(json?.thinkingContent, "plan <tool_call>{\"unfinished\":x")
    }

    func testRepeatedLiteralOpenersAndUnfinishedToolPayload() async {
        let literal = await runChat(["Explain <think> and ", "<think> tags."])
        XCTAssertEqual(literal?.content, "Explain <think> and <think> tags.")
        XCTAssertNil(literal?.thinkingContent)

        let mixed = await runChat([
            "<|channel>thought\nplan<channel|>Answer <think> and <think> tags."
        ])
        XCTAssertEqual(mixed?.content, "Answer <think> and <think> tags.")
        XCTAssertEqual(mixed?.thinkingContent, "plan")

        let payload = #"<tool_call>{"name":"example","argument":"<think>literal</think>""#
        let incomplete = await runChat(["Visible ", payload])
        XCTAssertEqual(incomplete?.content, "Visible " + payload)
        XCTAssertNil(incomplete?.thinkingContent)
    }

    func testOtherUnfinishedBlockDoesNotRestoreEarlierThink() async {
        let message = await runChat([
            "Answer <think>first</think> then <thinking>unfinished"
        ])
        XCTAssertEqual(message?.content, "Answer  then")
        XCTAssertEqual(message?.thinkingContent, "firstunfinished")
    }

    func testLiteralThinkAfterReplayedUnfinishedTool() async {
        let message = await runChat([
            #"<think>plan <tool_call>{"unfinished":x</think>Answer <think> literally."#
        ])
        XCTAssertEqual(message?.content, "Answer <think> literally.")
        XCTAssertEqual(message?.thinkingContent, #"plan <tool_call>{"unfinished":x"#)
    }

    private func waitUntil(_ condition: @MainActor () -> Bool) async {
        for _ in 0..<200 {
            if condition() { return }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTFail("Timed out waiting for streaming state")
    }

    func testStopCommitsOnlyVisibleTextAndReasoningSoFar() async {
        let (stream, continuation) = AsyncStream<GenerationToken>.makeStream()
        let vm = ChatViewModel(
            tokenStreamFactory: { _, _ in stream },
            toolCallHandler: { _, _ in "" },
            identityPayloadBuilder: { _ in "" }
        )
        let task = Task { await vm.send("fixture") }
        continuation.yield(GenerationToken(text: "prefix "))
        await waitUntil { vm.streamingText == "prefix " }
        continuation.yield(GenerationToken(text: "<thi"))
        continuation.yield(GenerationToken(text: "nk>plan</th"))
        continuation.yield(GenerationToken(text: "ink>answer"))
        await waitUntil { vm.streamingText == "prefix answer" }
        XCTAssertEqual(vm.streamingText, "prefix answer")
        XCTAssertEqual(vm.thinkingText, "plan")
        vm.stopGeneration()
        continuation.finish()
        await task.value
        XCTAssertEqual(vm.messages.last?.content, "prefix answer")
        XCTAssertEqual(vm.messages.last?.thinkingContent, "plan")
    }
}
