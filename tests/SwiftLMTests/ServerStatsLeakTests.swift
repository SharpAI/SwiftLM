import XCTest
import Foundation
import Hummingbird
import HTTPTypes
import MLXLMCommon
import NIOCore
@testable import SwiftLM

/// `ServerStats.requestsActive` (exposed on `/metrics` as `swiftlm_requests_active`) must
/// return to zero even when generation fails to start or a handler throws after
/// `stats.requestStarted()`.
final class ServerStatsLeakTests: XCTestCase {

    private struct SyntheticFailure: Error, LocalizedError {
        var errorDescription: String? { "synthetic start failure" }
    }

    private final class BodySink: @unchecked Sendable {
        var data = Data()
    }

    private struct CollectingWriter: ResponseBodyWriter {
        let sink: BodySink
        mutating func write(_ buffer: ByteBuffer) async throws {
            sink.data.append(contentsOf: buffer.readableBytesView)
        }
        consuming func finish(_ trailingHeaders: HTTPFields?) async throws {}
    }

    private final class ResumeOnce: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<Bool, Never>?

        init(_ continuation: CheckedContinuation<Bool, Never>) {
            self.continuation = continuation
        }

        func resume(_ value: Bool) {
            lock.lock()
            let continuation = self.continuation
            self.continuation = nil
            lock.unlock()
            continuation?.resume(returning: value)
        }
    }

    private func waitCompletes(_ sem: AsyncSemaphore, timeoutNs: UInt64 = 1_000_000_000) async -> Bool {
        await withCheckedContinuation { (outer: CheckedContinuation<Bool, Never>) in
            let once = ResumeOnce(outer)
            let timeoutTask = Task {
                try? await Task.sleep(nanoseconds: timeoutNs)
                once.resume(false)
            }
            Task {
                await sem.wait()
                await sem.signal()
                timeoutTask.cancel()
                once.resume(true)
            }
        }
    }

    /// Guard on the test helper itself: if a semaphore is never released, `waitCompletes`
    /// must return `false` within the deadline rather than hanging the test runner.
    func testWaitCompletesReturnsFalseOnTimeoutWithoutHanging() async {
        let sem = AsyncSemaphore(limit: 1)
        await sem.wait()
        let acquired = await waitCompletes(sem, timeoutNs: 50_000_000)
        XCTAssertFalse(acquired, "waitCompletes should time out and return false when semaphore stays held")
        await sem.signal()
    }

    /// Regression: when `startGeneration` throws in `handleChatStreaming`, the handler
    /// returned early after yielding the SSE error without decrementing `requestsActive`.
    func testChatStreamingStartFailureDecrementsActiveRequests() async throws {
        let sem = AsyncSemaphore(limit: 1)
        await sem.wait()
        let stats = ServerStats()
        await stats.requestStarted()
        let slot = GenerationSlot(semaphore: sem)

        let response = handleChatStreaming(
            startGeneration: { throw SyntheticFailure() },
            modelId: "test-model",
            stopSequences: [],
            includeUsage: false,
            promptTokenCount: 4,
            tokenEcho: false,
            slot: slot,
            stats: stats,
            genStart: Date(),
            prefillStart: Date(),
            emitPrefillProgress: false
        )

        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        let body = String(decoding: sink.data, as: UTF8.self)
        XCTAssertTrue(body.contains("\"server_error\""), "expected SSE error payload, got: \(body)")
        XCTAssertTrue(body.contains("[DONE]"), "expected [DONE] sentinel, got: \(body)")

        let reacquired = await waitCompletes(sem)
        XCTAssertTrue(reacquired, "generation slot should be released on startGeneration error")

        let snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsTotal, 1)
        XCTAssertEqual(snapshot.requestsActive, 0, "requestsActive leaked after chat streaming start failure")
    }

    /// Regression: same early-return leak in `handleTextStreaming` when `startGeneration` throws.
    func testTextStreamingStartFailureDecrementsActiveRequests() async throws {
        let sem = AsyncSemaphore(limit: 1)
        await sem.wait()
        let stats = ServerStats()
        await stats.requestStarted()
        let slot = GenerationSlot(semaphore: sem)

        let response = handleTextStreaming(
            startGeneration: { throw SyntheticFailure() },
            modelId: "test-model",
            stopSequences: [],
            promptTokenCount: 4,
            slot: slot,
            stats: stats,
            genStart: Date(),
            emitPrefillProgress: false
        )

        let sink = BodySink()
        try await response.body.write(CollectingWriter(sink: sink))
        let body = String(decoding: sink.data, as: UTF8.self)
        XCTAssertTrue(body.contains("\"server_error\""), "expected SSE error payload, got: \(body)")
        XCTAssertTrue(body.contains("[DONE]"), "expected [DONE] sentinel, got: \(body)")

        let reacquired = await waitCompletes(sem)
        XCTAssertTrue(reacquired, "generation slot should be released on startGeneration error")

        let snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsTotal, 1)
        XCTAssertEqual(snapshot.requestsActive, 0, "requestsActive leaked after text streaming start failure")
    }

    /// Simulates a throw after `stats.requestStarted()` (e.g. `container.prepare` or
    /// non-streaming `startGeneration` failing): dropping the `GenerationSlot` must
    /// decrement `requestsActive` as well as returning the semaphore slot.
    func testGenerationSlotDeinitDecrementsActiveRequestsOnEarlyThrow() async {
        let sem = AsyncSemaphore(limit: 1)
        await sem.wait()
        let stats = ServerStats()
        await stats.requestStarted()

        do {
            let slot = GenerationSlot(semaphore: sem, stats: stats)
            _ = slot
            throw SyntheticFailure()
        } catch {
            // Expected unwind path.
        }

        let reacquired = await waitCompletes(sem)
        XCTAssertTrue(reacquired, "generation slot should be reclaimed by deinit")

        // Give deinit's unstructured Task a brief window to land on the ServerStats actor.
        var active = 1
        for _ in 0..<50 {
            active = await stats.snapshot().requestsActive
            if active == 0 { break }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertEqual(active, 0, "requestsActive should be decremented by GenerationSlot.deinit")
    }

    /// Explicit `finishStats` followed by another call and `deinit` must decrement
    /// `requestsActive` exactly once and preserve recorded token counts.
    func testGenerationSlotFinishStatsIsIdempotentAcrossCallsAndDeinit() async {
        let sem = AsyncSemaphore(limit: 1)
        await sem.wait()
        let stats = ServerStats()
        await stats.requestStarted()

        do {
            let slot = GenerationSlot(semaphore: sem, stats: stats)
            await slot.finishStats(tokens: 12, duration: 0.5)
            await slot.finishStats(tokens: 99, duration: 9.0)
            slot.release()
        }

        try? await Task.sleep(nanoseconds: 50_000_000)
        let snapshot = await stats.snapshot()
        XCTAssertEqual(snapshot.requestsTotal, 1)
        XCTAssertEqual(snapshot.requestsActive, 0)
        XCTAssertEqual(snapshot.tokensGenerated, 12)
    }
}
