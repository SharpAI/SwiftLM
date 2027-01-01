import XCTest
import NIOCore
@testable import SwiftBuddy
@testable import MLXInferenceCore

/// Verifies that `ServerManager.makeSSEStream(...)` cancels its internal token-consuming
/// `Task` when the HTTP SSE response stream terminates (client disconnect), releasing the
/// underlying `InferenceEngine.generate(...)` FIFO queue ticket immediately.
final class ServerManagerSSECancellationTests: XCTestCase {

    private struct TestTimeoutError: Error, CustomStringConvertible {
        let label: String
        var description: String { "Timed out waiting for \(label)" }
    }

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

    /// Hard-bounded `Task.value` wait (using `Task.sleep(nanoseconds:)` for Swift 6.2.4
    /// Release compatibility) so a stalled SSE stream fails promptly instead of hanging CI.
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

    private final class CancellationProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var _cancelled = false

        func markCancelled() {
            lock.withLock { _cancelled = true }
        }

        var isCancelled: Bool {
            lock.withLock { _cancelled }
        }

        func waitUntilCancelled(timeoutNanoseconds: UInt64 = 5_000_000_000) async -> Bool {
            let step: UInt64 = 5_000_000
            var elapsed: UInt64 = 0
            while elapsed < timeoutNanoseconds {
                if isCancelled { return true }
                try? await Task.sleep(nanoseconds: step)
                elapsed += step
            }
            return isCancelled
        }
    }

    func testSSEDisconnectWhileQueuedCancelsUnderlyingTokenStreamImmediately() async throws {
        let probe = CancellationProbe()
        // Never yields tokens (simulates a queued request waiting behind an active generation).
        let (tokenStream, tokenCont) = AsyncStream<GenerationToken>.makeStream()
        defer { tokenCont.finish() }
        tokenCont.onTermination = { termination in
            if case .cancelled = termination {
                probe.markCancelled()
            }
        }

        var sseStream: AsyncStream<ByteBuffer>? = ServerManager.makeSSEStream(
            tokenStream: tokenStream,
            reqId: "chatcmpl-queued",
            created: 1_700_000_000,
            escapedModelId: "\"mock/model\""
        )
        let clientTask = Task { [stream = sseStream!] in
            var chunks = 0
            for await _ in stream {
                chunks += 1
            }
            return chunks
        }
        sseStream = nil

        // Give the SSE task a moment to enter `for await token in tokenStream`.
        try? await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertFalse(probe.isCancelled)

        // Simulate client disconnect while still waiting in the queue.
        clientTask.cancel()
        let received = try await awaitWithTimeout(
            clientTask, label: "queued SSE disconnect clientTask", onTimeout: { tokenCont.finish() }
        )
        let cancelled = await probe.waitUntilCancelled()

        XCTAssertEqual(received, 0)
        XCTAssertTrue(
            cancelled,
            "disconnecting a queued SSE client must cancel its underlying tokenStream promptly"
        )
    }

    func testSSEDisconnectMidStreamCancelsUnderlyingTokenStreamImmediately() async throws {
        let probe = CancellationProbe()
        let (tokenStream, tokenCont) = AsyncStream<GenerationToken>.makeStream()
        defer { tokenCont.finish() }
        tokenCont.onTermination = { termination in
            if case .cancelled = termination {
                probe.markCancelled()
            }
        }

        var sseStream: AsyncStream<ByteBuffer>? = ServerManager.makeSSEStream(
            tokenStream: tokenStream,
            reqId: "chatcmpl-active",
            created: 1_700_000_000,
            escapedModelId: "\"mock/model\""
        )
        let clientTask = Task { [stream = sseStream!] in
            var chunks: [String] = []
            for await buf in stream {
                chunks.append(String(buffer: buf))
                if chunks.count == 1 { break }
            }
            return chunks
        }
        sseStream = nil

        tokenCont.yield(GenerationToken(text: "hello"))
        let chunks = try await awaitWithTimeout(
            clientTask, label: "mid-stream SSE disconnect clientTask", onTimeout: { tokenCont.finish() }
        )
        let cancelled = await probe.waitUntilCancelled()

        XCTAssertEqual(chunks.count, 1)
        XCTAssertTrue(chunks[0].contains("\"content\":\"hello\""))
        XCTAssertTrue(
            cancelled,
            "breaking out of an active SSE response stream must cancel its underlying tokenStream"
        )
    }

    func testSSENormalCompletionEmitsEscapedChunksAndDoneSentinel() async throws {
        let (tokenStream, tokenCont) = AsyncStream<GenerationToken>.makeStream()
        let sseStream = ServerManager.makeSSEStream(
            tokenStream: tokenStream,
            reqId: "chatcmpl-ok",
            created: 1_700_000_000,
            escapedModelId: "\"mock/model\""
        )

        tokenCont.yield(GenerationToken(text: "hi \"there\"\n"))
        tokenCont.yield(GenerationToken(text: "done"))
        tokenCont.finish()

        let readerTask = Task {
            var payloads: [String] = []
            for await buf in sseStream {
                payloads.append(String(buffer: buf))
            }
            return payloads
        }
        let payloads = try await awaitWithTimeout(readerTask, label: "normal SSE completion readerTask")

        XCTAssertEqual(payloads.count, 4)
        XCTAssertTrue(payloads[0].contains(#""content":"hi \"there\"\n""#))
        XCTAssertTrue(payloads[1].contains(#""content":"done""#))
        XCTAssertTrue(payloads[2].contains(#""finish_reason":"stop""#))
        XCTAssertEqual(payloads[3], "data: [DONE]\n\n")
    }
}
