import XCTest
import Foundation
import Hummingbird
import MLXLMCommon
import NIOCore
import NIOEmbedded
@testable import SwiftLM

// MARK: - Non-streaming requests stop when the client disconnects
//
// The SSE handlers cancel generation when the client goes away, because their next write
// fails and tears down the body stream. A non-streaming handler writes nothing until the
// end, so the server never noticed the client had left: the answer ran to max_tokens for
// nobody and held the generation slot the whole time. These drive the pieces with an
// EmbeddedChannel and a synthetic generation stream, no model needed.
final class ClientDisconnectTests: XCTestCase {

    // MARK: The watch

    /// Counts calls from any thread; the watch fires on the event loop.
    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func increment() { lock.lock(); count += 1; lock.unlock() }
        var value: Int { lock.lock(); defer { lock.unlock() }; return count }
    }

    /// Records the user events that reach the tail of the pipeline.
    private final class EventRecorder: ChannelInboundHandler {
        typealias InboundIn = ByteBuffer
        var events: [Any] = []
        func userInboundEventTriggered(context: ChannelHandlerContext, event: Any) {
            events.append(event)
            context.fireUserInboundEventTriggered(event)
        }
    }

    private func installedWatch(on channel: EmbeddedChannel, fired: Counter) throws -> EventRecorder {
        let watch = ClientDisconnectWatch { fired.increment() }
        let recorder = EventRecorder()
        try channel.pipeline.syncOperations.addHandler(watch, position: .first)
        try channel.pipeline.syncOperations.addHandler(recorder, position: .last)
        return recorder
    }

    func testWatchFiresOnceOnInputClosedAndForwardsTheEvent() throws {
        let channel = EmbeddedChannel()
        let fired = Counter()
        let recorder = try installedWatch(on: channel, fired: fired)

        channel.pipeline.fireUserInboundEventTriggered(ChannelEvent.inputClosed)
        XCTAssertEqual(fired.value, 1)
        XCTAssertEqual(recorder.events.count, 1, "the event must keep flowing to the handlers behind the watch")

        // Neither a repeat nor the eventual close fires it again.
        channel.pipeline.fireUserInboundEventTriggered(ChannelEvent.inputClosed)
        _ = try channel.finish()
        XCTAssertEqual(fired.value, 1)
    }

    func testWatchFiresOnChannelInactive() throws {
        let channel = EmbeddedChannel()
        let fired = Counter()
        _ = try installedWatch(on: channel, fired: fired)

        try channel.close().wait()
        XCTAssertEqual(fired.value, 1)
    }

    func testWatchIgnoresOtherEvents() throws {
        let channel = EmbeddedChannel()
        let fired = Counter()
        let recorder = try installedWatch(on: channel, fired: fired)

        channel.pipeline.fireUserInboundEventTriggered(ChannelEvent.outputClosed)
        XCTAssertEqual(fired.value, 0)
        XCTAssertEqual(recorder.events.count, 1)
    }

    // MARK: The wrapper around a non-streaming generation

    /// An open-ended generation: a chunk every few milliseconds until the consumer goes.
    /// `terminated` is fulfilled when the stream is torn down, which is what cancels
    /// the real producer.
    private func endlessGeneration(terminated: XCTestExpectation) -> (AsyncStream<Generation>, Task<Void, Never>) {
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        continuation.onTermination = { _ in terminated.fulfill() }
        let producer = Task {
            var token = 0
            while !Task.isCancelled {
                if case .terminated = continuation.yield(.chunk("x", tokenId: token)) { return }
                token += 1
                try? await Task.sleep(nanoseconds: 2_000_000)
            }
        }
        return (stream, producer)
    }

    private func acquiredSlot(_ semaphore: AsyncSemaphore) async -> GenerationSlot {
        await semaphore.wait()
        return GenerationSlot(semaphore: semaphore)
    }

    func testNonStreamingGenerationStopsWhenTheClientDisconnects() async throws {
        let channel = EmbeddedChannel()
        let terminated = expectation(description: "generation stream torn down")
        let (stream, producer) = endlessGeneration(terminated: terminated)
        defer { producer.cancel() }
        let semaphore = AsyncSemaphore(limit: 1)
        let slot = await acquiredSlot(semaphore)
        let stats = ServerStats()
        await stats.requestStarted()

        let response = Task {
            try await cancellingOnClientDisconnect(channel) {
                try await handleChatNonStreaming(
                    stream: stream, modelId: "test-model", stopSequences: [], promptTokenCount: 3,
                    tokenEcho: false, slot: slot, stats: stats, genStart: Date(), prefillStart: Date())
            }
        }
        // Let it consume a few chunks, then the client goes away.
        try await Task.sleep(nanoseconds: 40_000_000)
        channel.pipeline.fireUserInboundEventTriggered(ChannelEvent.inputClosed)

        _ = try await response.value
        await fulfillment(of: [terminated], timeout: 2)

        // The slot is free again and the request is no longer counted as active.
        let released = Task { await semaphore.wait(); return true }
        let reacquired = await withTaskGroup(of: Bool.self) { group -> Bool in
            group.addTask { await released.value }
            group.addTask { try? await Task.sleep(nanoseconds: 2_000_000_000); return false }
            let first = await group.next() ?? false
            group.cancelAll()
            return first
        }
        XCTAssertTrue(reacquired, "the generation slot was not released after the client disconnected")
        let snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsActive, 0)
    }

    func testNonStreamingGenerationCompletesNormallyAndRemovesTheWatch() async throws {
        let channel = EmbeddedChannel()
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        for token in 1...3 { continuation.yield(.chunk("word ", tokenId: token)) }
        continuation.yield(.info(GenerateCompletionInfo(
            promptTokenCount: 3, generationTokenCount: 3, promptTime: 0, generationTime: 0,
            stopReason: .stop)))
        continuation.finish()
        let semaphore = AsyncSemaphore(limit: 1)
        let slot = await acquiredSlot(semaphore)
        let stats = ServerStats()
        await stats.requestStarted()

        let response = try await cancellingOnClientDisconnect(channel) {
            try await handleChatNonStreaming(
                stream: stream, modelId: "test-model", stopSequences: [], promptTokenCount: 3,
                tokenEcho: false, slot: slot, stats: stats, genStart: Date(), prefillStart: Date())
        }
        XCTAssertEqual(response.status, .ok)

        // The watch only covers the request: once the answer is built it is gone, so
        // the keep-alive connection closing later touches nothing.
        XCTAssertThrowsError(try channel.pipeline.syncOperations.handler(type: ClientDisconnectWatch.self))
        channel.pipeline.fireUserInboundEventTriggered(ChannelEvent.inputClosed)
        _ = try channel.finish()
    }

    func testWithoutAChannelTheBodyJustRuns() async throws {
        let value = try await cancellingOnClientDisconnect(nil) { 42 }
        XCTAssertEqual(value, 42)
    }

    func testDeferredCancellationCancelsATaskAttachedAfterTheRequest() async {
        let cancellation = DeferredCancellation()
        cancellation.cancel()
        let task = Task { try await Task.sleep(nanoseconds: 10_000_000_000) }
        cancellation.attach(task)
        if case .success = await task.result { XCTFail("the task should have been cancelled") }
    }

    func testCancellingParentTaskCancelsWrappedWork() async throws {
        let channel = NIOAsyncTestingChannel()
        let terminated = expectation(description: "wrapped work cancelled with parent task")
        let (stream, producer) = endlessGeneration(terminated: terminated)
        defer { producer.cancel() }
        let semaphore = AsyncSemaphore(limit: 1)
        let slot = await acquiredSlot(semaphore)
        let stats = ServerStats()
        await stats.requestStarted()

        let parent = Task {
            try await cancellingOnClientDisconnect(channel) {
                try await handleChatNonStreaming(
                    stream: stream, modelId: "test-model", stopSequences: [], promptTokenCount: 3,
                    tokenEcho: false, slot: slot, stats: stats, genStart: Date(), prefillStart: Date())
            }
        }
        try await Task.sleep(nanoseconds: 40_000_000)
        parent.cancel()

        await fulfillment(of: [terminated], timeout: 2)
        _ = try? await parent.value
        let snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsActive, 0)
        _ = try await channel.finish()
    }

    func testClosedChannelSkipsBodyInCancellingOnClientDisconnect() async throws {
        let channel = NIOAsyncTestingChannel()
        _ = try await channel.finish()
        let bodyRan = Counter()

        do {
            let _: Int = try await cancellingOnClientDisconnect(channel) {
                bodyRan.increment()
                return 42
            }
            XCTFail("expected CancellationError when the channel is already closed")
        } catch is CancellationError {
            // expected
        }
        XCTAssertEqual(bodyRan.value, 0, "body must not start when the client channel is already closed")
    }

    func testQueuedRequestAbortsSlotAcquisitionWhenClientDisconnects() async throws {
        let semaphore = AsyncSemaphore(limit: 1)
        let stats = ServerStats()
        let holder = try await acquireGenerationSlot(semaphore: semaphore, stats: stats)
        var snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsActive, 1)

        let channelB = NIOAsyncTestingChannel()
        let channelC = NIOAsyncTestingChannel()
        let queuedB = Task {
            try await acquireGenerationSlot(semaphore: semaphore, stats: stats, channel: channelB)
        }
        try await Task.sleep(nanoseconds: 40_000_000)

        let cAcquired = expectation(description: "queued client C acquired slot after holder finished")
        let queuedC = Task { () -> GenerationSlot in
            let slot = try await acquireGenerationSlot(semaphore: semaphore, stats: stats, channel: channelC)
            cAcquired.fulfill()
            return slot
        }
        try await Task.sleep(nanoseconds: 40_000_000)

        // Client B disconnects while waiting in the queue.
        try await channelB.testingEventLoop.executeInContext {
            channelB.pipeline.fireUserInboundEventTriggered(ChannelEvent.inputClosed)
        }
        do {
            let slotB = try await queuedB.value
            slotB.release()
            XCTFail("expected disconnected queued client B to abort with CancellationError")
        } catch is CancellationError {
            // expected
        }
        let hasWatchB = try await channelB.testingEventLoop.executeInContext {
            (try? channelB.pipeline.syncOperations.handler(type: ClientDisconnectWatch.self)) != nil
        }
        XCTAssertFalse(hasWatchB)
        snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsActive, 1, "aborted queued request must not count as active")

        // Holder finishes; client C must get the slot directly.
        await holder.finishStats(fallback: stats)
        holder.release()
        await fulfillment(of: [cAcquired], timeout: 2)
        let slotC = try await queuedC.value
        let hasWatchC = try await channelC.testingEventLoop.executeInContext {
            (try? channelC.pipeline.syncOperations.handler(type: ClientDisconnectWatch.self)) != nil
        }
        XCTAssertFalse(hasWatchC)

        await slotC.finishStats(fallback: stats)
        slotC.release()
        snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsActive, 0)
        _ = try await channelB.finish()
        _ = try await channelC.finish()
    }

    func testAcquireGenerationSlotRejectsAlreadyClosedChannelWithoutTakingFreeSlot() async throws {
        let semaphore = AsyncSemaphore(limit: 1)
        let stats = ServerStats()
        let closed = NIOAsyncTestingChannel()
        _ = try await closed.finish()

        do {
            let slot = try await acquireGenerationSlot(semaphore: semaphore, stats: stats, channel: closed)
            slot.release()
            XCTFail("expected CancellationError on already-closed channel")
        } catch is CancellationError {
            // expected
        }

        let snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsActive, 0)
        // Free slot must still be immediately available to a live client.
        let liveSlot = try await acquireGenerationSlot(semaphore: semaphore, stats: stats)
        await liveSlot.finishStats(fallback: stats)
        liveSlot.release()
    }
}
