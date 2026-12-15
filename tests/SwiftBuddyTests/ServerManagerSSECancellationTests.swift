import XCTest
import NIOCore
@testable import SwiftBuddy
@testable import MLXInferenceCore

/// Verifies that `ServerManager.makeSSEStream(...)` cancels its internal token-consuming
/// `Task` when the HTTP SSE response stream terminates (client disconnect), releasing the
/// underlying `InferenceEngine.generate(...)` FIFO queue ticket immediately.
final class ServerManagerSSECancellationTests: XCTestCase {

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

    func testSSEDisconnectWhileQueuedCancelsUnderlyingTokenStreamImmediately() async {
        let probe = CancellationProbe()
        // Never yields tokens (simulates a queued request waiting behind an active generation).
        let (tokenStream, tokenCont) = AsyncStream<GenerationToken>.makeStream()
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
        let received = await clientTask.value
        let cancelled = await probe.waitUntilCancelled()

        XCTAssertEqual(received, 0)
        XCTAssertTrue(
            cancelled,
            "disconnecting a queued SSE client must cancel its underlying tokenStream promptly"
        )
        tokenCont.finish()
    }

    func testSSEDisconnectMidStreamCancelsUnderlyingTokenStreamImmediately() async {
        let probe = CancellationProbe()
        let (tokenStream, tokenCont) = AsyncStream<GenerationToken>.makeStream()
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
        let chunks = await clientTask.value
        let cancelled = await probe.waitUntilCancelled()

        XCTAssertEqual(chunks.count, 1)
        XCTAssertTrue(chunks[0].contains("\"content\":\"hello\""))
        XCTAssertTrue(
            cancelled,
            "breaking out of an active SSE response stream must cancel its underlying tokenStream"
        )
        tokenCont.finish()
    }

    func testSSENormalCompletionEmitsEscapedChunksAndDoneSentinel() async {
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

        var payloads: [String] = []
        for await buf in sseStream {
            payloads.append(String(buffer: buf))
        }

        XCTAssertEqual(payloads.count, 3)
        XCTAssertTrue(payloads[0].contains(#""content":"hi \"there\"\n""#))
        XCTAssertTrue(payloads[1].contains(#""content":"done""#))
        XCTAssertEqual(payloads[2], "data: [DONE]\n\n")
    }
}
