import XCTest
import Combine
import Darwin
import Foundation
@testable import SwiftBuddy
@testable import MLXInferenceCore

/// Verifies `ServerManager`'s active model ID resolution during `.generating` and its
/// start/stop/restart lifecycle (same-port restarts, rapid restarts, rapid double start,
/// bind failure handling, immediate stop / start→stop→start before first bind, and
/// stopping while a restart is still waiting on a retiring run).
final class ServerManagerLifecycleTests: XCTestCase {

    // MARK: - Helpers

    private final class ModelStateBox: @unchecked Sendable {
        private let lock = NSLock()
        private var state: ModelState
        private var loadedModelId: String?

        init(state: ModelState, loadedModelId: String? = nil) {
            self.state = state
            self.loadedModelId = loadedModelId
        }

        func set(state: ModelState, loadedModelId: String?) {
            lock.withLock {
                self.state = state
                self.loadedModelId = loadedModelId
            }
        }

        func snapshot() -> (ModelState, String?) {
            lock.withLock { (state, loadedModelId) }
        }
    }

    private func pickEphemeralPort() throws -> Int {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { Darwin.close(fd) }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(bindRes, 0, "ephemeral bind failed: errno=\(errno)")

        var bound = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameRes = withUnsafeMutablePointer(to: &bound) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &len)
            }
        }
        XCTAssertEqual(nameRes, 0, "getsockname failed: errno=\(errno)")
        return Int(UInt16(bigEndian: bound.sin_port))
    }

    private func occupyPort(_ port: Int) throws -> Int32 {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = UInt16(port).bigEndian
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        if bindRes != 0 {
            Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        if Darwin.listen(fd, 1) != 0 {
            Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        return fd
    }

    /// Returns `true` when binding `127.0.0.1:<port>` with `SO_REUSEADDR` succeeds, proving
    /// no active listening socket remains bound to that address/port.
    private func isPortFree(_ port: Int) -> Bool {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { Darwin.close(fd) }

        var reuse: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = UInt16(port).bigEndian
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return bindRes == 0
    }

    private func rawHTTP(
        port: Int,
        method: String = "GET",
        path: String,
        headers: [(String, String)] = [],
        body: String? = nil
    ) async throws -> (statusCode: Int, headers: String, body: String) {
        // Run blocking POSIX socket I/O off @MainActor so server handlers that hop to
        // MainActor (e.g. reading engine.state / engine.loadedModelId) never deadlock.
        try await Task.detached {
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
            defer { Darwin.close(fd) }

            var tv = timeval(tv_sec: 5, tv_usec: 0)
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = UInt16(port).bigEndian
            addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

            let rc = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard rc == 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }

            var req = "\(method) \(path) HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n"
            for (name, value) in headers {
                req += "\(name): \(value)\r\n"
            }
            let bodyBytes = body.map { Array($0.utf8) } ?? []
            if !bodyBytes.isEmpty {
                req += "Content-Type: application/json\r\nContent-Length: \(bodyBytes.count)\r\n"
            }
            req += "\r\n"

            var wire = Array(req.utf8)
            wire.append(contentsOf: bodyBytes)
            var offset = 0
            while offset < wire.count {
                let sent = wire.withUnsafeBytes { ptr in
                    Darwin.send(fd, ptr.baseAddress!.advanced(by: offset), wire.count - offset, 0)
                }
                guard sent > 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
                offset += sent
            }

            var data = Data()
            var buf = [UInt8](repeating: 0, count: 4096)
            while true {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { break }
                data.append(buf, count: n)
            }

            let separator = Data([13, 10, 13, 10]) // \r\n\r\n
            let headerData: Data
            let rawBodyData: Data
            if let range = data.range(of: separator) {
                headerData = data[..<range.lowerBound]
                rawBodyData = Data(data[range.upperBound...])
            } else {
                headerData = data
                rawBodyData = Data()
            }

            let headerBlock = String(decoding: headerData, as: UTF8.self)
            let statusLine = headerBlock.split(separator: "\r\n", maxSplits: 1).first ?? ""
            let statusCode = Int(statusLine.split(separator: " ").dropFirst().first ?? "") ?? 0
            let decodedBodyData = headerBlock.lowercased().contains("transfer-encoding: chunked")
                ? Self.decodeChunkedData(rawBodyData)
                : rawBodyData
            return (statusCode, headerBlock, String(decoding: decodedBodyData, as: UTF8.self))
        }.value
    }

    private nonisolated static func decodeChunkedData(_ raw: Data) -> Data {
        let bytes = Array(raw)
        var result = Data()
        var i = 0
        while i < bytes.count {
            var lineEnd = i
            while lineEnd + 1 < bytes.count && !(bytes[lineEnd] == 13 && bytes[lineEnd + 1] == 10) {
                lineEnd += 1
            }
            guard lineEnd + 1 < bytes.count else { break }
            let sizeStr = String(decoding: bytes[i..<lineEnd], as: UTF8.self)
                .trimmingCharacters(in: .whitespaces)
            guard let size = Int(sizeStr, radix: 16), size > 0 else { break }
            let chunkStart = lineEnd + 2
            let chunkEnd = min(chunkStart + size, bytes.count)
            result.append(contentsOf: bytes[chunkStart..<chunkEnd])
            i = chunkEnd
            if i + 1 < bytes.count && bytes[i] == 13 && bytes[i + 1] == 10 {
                i += 2
            }
        }
        return result
    }

    private func parseJSONObject(_ text: String, file: StaticString = #filePath, line: UInt = #line) throws -> [String: Any] {
        let data = Data(text.utf8)
        let obj = try JSONSerialization.jsonObject(with: data)
        guard let dict = obj as? [String: Any] else {
            XCTFail("Expected JSON object, got: \(text)", file: file, line: line)
            return [:]
        }
        return dict
    }

    @MainActor
    private func waitUntil(
        timeoutNanoseconds: UInt64 = 5_000_000_000,
        condition: @MainActor () -> Bool
    ) async -> Bool {
        let step: UInt64 = 10_000_000
        var elapsed: UInt64 = 0
        while elapsed < timeoutNanoseconds {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: step)
            elapsed += step
        }
        return condition()
    }

    private func waitForShutdownWithTimeout(
        _ server: ServerManager,
        timeoutNanoseconds: UInt64 = 5_000_000_000,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async {
        let shutdownTask = Task { @MainActor in
            await server.waitForShutdown()
        }
        let step: UInt64 = 10_000_000
        var elapsed: UInt64 = 0
        let completed = LockedFlag()
        let observer = Task.detached {
            await shutdownTask.value
            completed.set()
        }
        while elapsed < timeoutNanoseconds {
            if completed.isSet {
                observer.cancel()
                return
            }
            try? await Task.sleep(nanoseconds: step)
            elapsed += step
        }
        shutdownTask.cancel()
        observer.cancel()
        XCTFail("Timed out waiting for ServerManager shutdown", file: file, line: line)
    }

    private final class LockedFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        func set() { lock.withLock { value = true } }
        var isSet: Bool { lock.withLock { value } }
    }

    private final class StreamGate: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: AsyncStream<GenerationToken>.Continuation?
        private var finished = false

        func attach(_ cont: AsyncStream<GenerationToken>.Continuation) {
            let shouldFinishImmediately: Bool = lock.withLock {
                if finished { return true }
                continuation = cont
                return false
            }
            if shouldFinishImmediately {
                cont.finish()
            }
        }

        func finish() {
            let cont: AsyncStream<GenerationToken>.Continuation? = lock.withLock {
                finished = true
                let existing = continuation
                continuation = nil
                return existing
            }
            cont?.finish()
        }
    }

    // MARK: - 1. Active model ID during `.generating`

    func testActiveModelIdPreservesLoadedModelWhileGenerating() {
        let loaded = "mlx-community/Qwen3.5-4B-MLX-4bit"

        XCTAssertEqual(
            ServerManager.activeModelId(state: .ready(modelId: loaded), loadedModelId: loaded, fallback: "none"),
            loaded
        )
        XCTAssertEqual(
            ServerManager.activeModelId(state: .generating, loadedModelId: loaded, fallback: "none"),
            loaded,
            "/v1/models must continue reporting the loaded model while generating"
        )
        XCTAssertEqual(
            ServerManager.activeModelId(state: .generating, loadedModelId: loaded, fallback: "local"),
            loaded,
            "/v1/chat/completions must report the loaded model for requests queued while generating"
        )
        XCTAssertEqual(
            ServerManager.activeModelId(state: .generating, loadedModelId: nil, fallback: "none"),
            "none"
        )
        XCTAssertEqual(
            ServerManager.activeModelId(state: .generating, loadedModelId: nil, fallback: "local"),
            "local"
        )

        // Provisional or stale `loadedModelId` must NOT leak when the model is not ready/generating.
        for nonServingState: ModelState in [
            .idle,
            .downloading(progress: 0.5, speed: "10 MB/s"),
            .loading(progress: 0.4, stage: "Loading weights"),
            .error("oom")
        ] {
            XCTAssertEqual(
                ServerManager.activeModelId(state: nonServingState, loadedModelId: loaded, fallback: "none"),
                "none"
            )
            XCTAssertEqual(
                ServerManager.activeModelId(state: nonServingState, loadedModelId: loaded, fallback: "local"),
                "local"
            )
        }
    }

    @MainActor
    func testEndpointsReportLoadedModelDuringGeneratingAndFallbackWhenNotReady() async throws {
        let port = try pickEphemeralPort()
        let config = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port)
        let server = ServerManager(configuration: config, persistConfiguration: { _ in })
        let stateBox = ModelStateBox(state: .idle, loadedModelId: nil)

        server.start(
            modelState: { stateBox.snapshot() },
            generate: { _, _ in
                AsyncStream<GenerationToken> { cont in
                    cont.yield(GenerationToken(text: "hello"))
                    cont.finish()
                }
            }
        )
        let online = await waitUntil { server.isOnline }
        XCTAssertTrue(online, "server should come online")

        // 1. Idle -> "none" for /v1/models and "local" for /v1/chat/completions
        let idleModels = try await rawHTTP(port: port, path: "/v1/models")
        XCTAssertEqual(idleModels.statusCode, 200)
        let idleModelsJSON = try parseJSONObject(idleModels.body)
        let idleModelsData = try XCTUnwrap(idleModelsJSON["data"] as? [[String: Any]])
        XCTAssertEqual(idleModelsData.first?["id"] as? String, "none")

        let idleChat = try await rawHTTP(
            port: port,
            method: "POST",
            path: "/v1/chat/completions",
            body: #"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#
        )
        XCTAssertEqual(idleChat.statusCode, 200)
        let idleChatJSON = try parseJSONObject(idleChat.body)
        XCTAssertEqual(idleChatJSON["model"] as? String, "local")

        // 2. Loading with provisional loadedModelId -> still fallback ("none")
        let modelId = "mlx-community/Qwen3.5-4B-MLX-4bit"
        stateBox.set(state: .loading(progress: 0.6, stage: "Loading weights"), loadedModelId: modelId)
        let loadingModels = try await rawHTTP(port: port, path: "/v1/models")
        XCTAssertEqual(loadingModels.statusCode, 200)
        let loadingModelsJSON = try parseJSONObject(loadingModels.body)
        let loadingModelsData = try XCTUnwrap(loadingModelsJSON["data"] as? [[String: Any]])
        XCTAssertEqual(loadingModelsData.first?["id"] as? String, "none")

        // 3. Generating -> /v1/models + non-streaming + streaming /v1/chat/completions all report loaded model
        stateBox.set(state: .generating, loadedModelId: modelId)

        let genModels = try await rawHTTP(port: port, path: "/v1/models")
        XCTAssertEqual(genModels.statusCode, 200)
        let genModelsJSON = try parseJSONObject(genModels.body)
        let genModelsData = try XCTUnwrap(genModelsJSON["data"] as? [[String: Any]])
        XCTAssertEqual(genModelsData.first?["id"] as? String, modelId)

        let genChat = try await rawHTTP(
            port: port,
            method: "POST",
            path: "/v1/chat/completions",
            body: #"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#
        )
        XCTAssertEqual(genChat.statusCode, 200)
        let genChatJSON = try parseJSONObject(genChat.body)
        XCTAssertEqual(genChatJSON["model"] as? String, modelId)
        let choices = try XCTUnwrap(genChatJSON["choices"] as? [[String: Any]])
        let message = try XCTUnwrap(choices.first?["message"] as? [String: Any])
        XCTAssertEqual(message["content"] as? String, "hello")

        let genSSE = try await rawHTTP(
            port: port,
            method: "POST",
            path: "/v1/chat/completions",
            body: #"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#
        )
        XCTAssertEqual(genSSE.statusCode, 200)
        let sseLines = genSSE.body
            .components(separatedBy: "\n")
            .filter { $0.hasPrefix("data: ") }
        XCTAssertEqual(sseLines.count, 3, "expected token, stop, [DONE], got: \(genSSE.body)")
        let chunkJSON = try parseJSONObject(String(sseLines[0].dropFirst("data: ".count)))
        XCTAssertEqual(chunkJSON["model"] as? String, modelId)
        let terminalJSON = try parseJSONObject(String(sseLines[1].dropFirst("data: ".count)))
        let terminalChoices = try XCTUnwrap(terminalJSON["choices"] as? [[String: Any]])
        XCTAssertEqual(terminalChoices.first?["finish_reason"] as? String, "stop")
        XCTAssertEqual(sseLines.last, "data: [DONE]")

        server.stop()
        await waitForShutdownWithTimeout(server)
    }

    // MARK: - 2. Lifecycle: restart, rapid restart, double start, bind failure, stop before bind

    @MainActor
    func testSamePortRestartWaitsForShutdownAppliesNewConfigAndStaysOnline() async throws {
        let port = try pickEphemeralPort()
        let initial = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port, apiKey: "")
        let server = ServerManager(configuration: initial, persistConfiguration: { _ in })
        let engine = InferenceEngine()

        server.start(engine: engine)
        let firstOnline = await waitUntil { server.isOnline }
        XCTAssertTrue(firstOnline)
        XCTAssertEqual(server.runningConfiguration, initial)
        XCTAssertFalse(server.restartRequired)

        let beforeRestart = try await rawHTTP(port: port, path: "/v1/models")
        XCTAssertEqual(beforeRestart.statusCode, 200)

        // Update API key on the exact same port.
        var updated = initial
        updated.apiKey = "secret-token"
        XCTAssertTrue(server.saveStartupConfiguration(updated))
        XCTAssertTrue(server.restartRequired)

        server.restart(engine: engine)
        let restartedOnline = await waitUntil {
            server.isOnline && server.runningConfiguration == updated
        }
        XCTAssertTrue(restartedOnline, "server must come back online on the same port after restart")
        XCTAssertFalse(server.restartRequired)

        // Give any unwinding old task time to run; it must NOT clobber the new run's online state.
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertTrue(server.isOnline, "unwinding previous server task must not clobber isOnline")
        XCTAssertEqual(server.runningConfiguration, updated)

        let unauth = try await rawHTTP(port: port, path: "/v1/models")
        XCTAssertEqual(unauth.statusCode, 401, "restarted server must enforce updated apiKey")

        let authed = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer secret-token")])
        XCTAssertEqual(authed.statusCode, 200)

        let health = try await rawHTTP(port: port, path: "/health")
        XCTAssertEqual(health.statusCode, 200)
        XCTAssertTrue(health.body.contains(#""auth":"enabled""#))

        server.stop()
        await waitForShutdownWithTimeout(server)
        XCTAssertFalse(server.isOnline)
    }

    @MainActor
    func testRapidConsecutiveRestartsOnSamePortSettleOnLatestConfiguration() async throws {
        let port = try pickEphemeralPort()
        let base = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port, apiKey: "")
        let server = ServerManager(configuration: base, persistConfiguration: { _ in })
        let engine = InferenceEngine()

        server.start(engine: engine)
        let initialOnline = await waitUntil { server.isOnline }
        XCTAssertTrue(initialOnline)

        var latest = base
        for key in ["key-1", "key-2", "key-3"] {
            var next = base
            next.apiKey = key
            server.saveStartupConfiguration(next)
            server.restart(engine: engine)
            latest = next
        }

        let settled = await waitUntil {
            server.isOnline && server.runningConfiguration == latest
        }
        XCTAssertTrue(settled, "rapid same-port restarts must settle online with the final config")
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertTrue(server.isOnline)
        XCTAssertEqual(server.runningConfiguration, latest)

        let staleKey = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer key-1")])
        XCTAssertEqual(staleKey.statusCode, 401)

        let finalKey = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer key-3")])
        XCTAssertEqual(finalKey.statusCode, 200)

        server.stop()
        await waitForShutdownWithTimeout(server)
    }

    @MainActor
    func testRapidDoubleStartDoesNotSpawnDuplicateOrLeakServer() async throws {
        let port = try pickEphemeralPort()
        let config = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port)
        let server = ServerManager(configuration: config, persistConfiguration: { _ in })
        let engine = InferenceEngine()

        // Invoke start twice synchronously before `isOnline` becomes true.
        server.start(engine: engine)
        server.start(engine: engine)

        let online = await waitUntil { server.isOnline }
        XCTAssertTrue(online)
        let health = try await rawHTTP(port: port, path: "/health")
        XCTAssertEqual(health.statusCode, 200)

        // A single stop() must release the listening socket completely (no leaked duplicate task).
        server.stop()
        await waitForShutdownWithTimeout(server)
        XCTAssertFalse(server.isOnline)
        XCTAssertTrue(isPortFree(port), "port must be released after single stop() — no leaked duplicate server")
    }

    @MainActor
    func testBindFailureKeepsIsOnlineFalseAndAllowsSubsequentStart() async throws {
        let port = try pickEphemeralPort()
        var blocker: Int32 = try occupyPort(port)
        defer {
            if blocker >= 0 { Darwin.close(blocker) }
        }

        let config = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port)
        let server = ServerManager(configuration: config, persistConfiguration: { _ in })
        let engine = InferenceEngine()

        var observedOnline = false
        let cancellable = server.$isOnline.sink { if $0 { observedOnline = true } }
        defer { cancellable.cancel() }

        server.start(engine: engine)
        await waitForShutdownWithTimeout(server)

        XCTAssertFalse(observedOnline, "isOnline must never flip true when binding fails with EADDRINUSE")
        XCTAssertFalse(server.isOnline)
        XCTAssertNil(server.runningConfiguration)

        // Release the occupied port; calling start() again must succeed cleanly.
        Darwin.close(blocker)
        blocker = -1

        server.start(engine: engine)
        let recovered = await waitUntil { server.isOnline }
        XCTAssertTrue(recovered, "ServerManager must allow starting again after a prior bind failure")
        let health = try await rawHTTP(port: port, path: "/health")
        XCTAssertEqual(health.statusCode, 200)

        server.stop()
        await waitForShutdownWithTimeout(server)
    }

    @MainActor
    func testStopImmediatelyAfterStartPreventsStaleOnlineTransition() async throws {
        let port = try pickEphemeralPort()
        let config = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port)
        let server = ServerManager(configuration: config, persistConfiguration: { _ in })
        let engine = InferenceEngine()

        var observedOnline = false
        let cancellable = server.$isOnline.sink { if $0 { observedOnline = true } }
        defer { cancellable.cancel() }

        server.start(engine: engine)
        server.stop()
        await waitForShutdownWithTimeout(server)
        try? await Task.sleep(nanoseconds: 50_000_000)

        XCTAssertFalse(observedOnline, "stopping immediately after start must not allow a stale onServerRunning to mark isOnline true")
        XCTAssertFalse(server.isOnline)
        XCTAssertNil(server.runningConfiguration)
        XCTAssertTrue(isPortFree(port))
    }

    @MainActor
    func testStartStopStartBeforeFirstBindSettlesOnSecondConfiguration() async throws {
        let port = try pickEphemeralPort()
        let first = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port, apiKey: "first-key")
        let server = ServerManager(configuration: first, persistConfiguration: { _ in })
        let engine = InferenceEngine()

        var observedFirstConfig = false
        let cancellable = server.$runningConfiguration.sink { config in
            if config == first { observedFirstConfig = true }
        }
        defer { cancellable.cancel() }

        // Synchronously start, stop, update config, and start again before the first run binds.
        server.start(engine: engine)
        server.stop()

        var second = first
        second.apiKey = "second-key"
        XCTAssertTrue(server.saveStartupConfiguration(second))
        server.start(engine: engine)

        let settled = await waitUntil {
            server.isOnline && server.runningConfiguration == second
        }
        XCTAssertTrue(settled, "start -> stop -> start before first bind must settle online on the second configuration")
        XCTAssertFalse(server.restartRequired)

        // Allow any unwinding first task time to run; it must not surface or clobber the second run.
        try? await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertFalse(observedFirstConfig, "aborted first start must never become runningConfiguration")
        XCTAssertTrue(server.isOnline, "unwinding first start must not clobber second start's isOnline")
        XCTAssertEqual(server.runningConfiguration, second)

        let rejectedOldKey = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer first-key")])
        XCTAssertEqual(rejectedOldKey.statusCode, 401)
        let acceptedNewKey = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer second-key")])
        XCTAssertEqual(acceptedNewKey.statusCode, 200)

        server.stop()
        await waitForShutdownWithTimeout(server)
        XCTAssertFalse(server.isOnline)
        XCTAssertNil(server.runningConfiguration)
        XCTAssertTrue(isPortFree(port))
    }

    @MainActor
    func testStopWhileRestartIsWaitingOnRetiringRunPreventsBindAndWaitsForRetiringShutdown() async throws {
        let port = try pickEphemeralPort()
        let initial = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port, apiKey: "")
        let server = ServerManager(configuration: initial, persistConfiguration: { _ in })
        // Long grace window ensures the retiring run stays open deterministically until `streamGate.finish()`
        // instead of racing a short fallback timer on slow CI runners.
        server.shutdownGracePeriodNanoseconds = 5_000_000_000

        let streamStarted = LockedFlag()
        let streamTerminated = LockedFlag()
        let streamGate = StreamGate()
        let stateBox = ModelStateBox(state: .generating, loadedModelId: "mock/model")

        let startWithControlledStream = {
            server.start(
                modelState: { stateBox.snapshot() },
                generate: { _, _ in
                    AsyncStream<GenerationToken> { cont in
                        streamStarted.set()
                        cont.onTermination = { _ in
                            streamTerminated.set()
                        }
                        streamGate.attach(cont)
                        cont.yield(GenerationToken(text: "part1"))
                    }
                }
            )
        }

        startWithControlledStream()
        let firstOnline = await waitUntil { server.isOnline }
        XCTAssertTrue(firstOnline)

        // Open a real streaming SSE request so graceful shutdown of run 1 waits on `streamGate.finish()`.
        let sseClientTask = Task.detached { [port] in
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { return }
            defer { Darwin.close(fd) }

            var tv = timeval(tv_sec: 5, tv_usec: 0)
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = UInt16(port).bigEndian
            addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
            let rc = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard rc == 0 else { return }

            let payload = #"{"messages":[{"role":"user","content":"hold"}],"stream":true}"#
            let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nContent-Type: application/json\r\nContent-Length: \(payload.utf8.count)\r\nConnection: close\r\n\r\n\(payload)"
            let wire = Array(req.utf8)
            _ = wire.withUnsafeBytes { Darwin.send(fd, $0.baseAddress, $0.count, 0) }

            var buf = [UInt8](repeating: 0, count: 1024)
            while Darwin.recv(fd, &buf, buf.count, 0) > 0 {}
        }
        defer {
            streamGate.finish()
            sseClientTask.cancel()
        }

        let started = await waitUntil { streamStarted.isSet }
        XCTAssertTrue(started, "SSE handler should have entered generate()")

        var updated = initial
        updated.apiKey = "after-aborted-restart"
        XCTAssertTrue(server.saveStartupConfiguration(updated))

        // Begin restart: stop() puts run 1 into retiring shutdown while the open SSE stream holds it;
        // start() queues run 2 behind run 1's shutdown.
        server.stop()
        XCTAssertFalse(server.isOnline)

        var observedOnlineDuringAbortedRestart = false
        let onlineCancellable = server.$isOnline.dropFirst().sink { isOnline in
            if isOnline { observedOnlineDuringAbortedRestart = true }
        }

        startWithControlledStream()
        // Let run 2's detached task enter `await previousTask?.value` while run 1 is still retiring.
        try? await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertFalse(streamTerminated.isSet, "retiring run 1 should still be waiting on the open SSE stream")
        XCTAssertFalse(server.isOnline)

        // Stop while run 2 is still waiting on retiring run 1.
        server.stop()

        let shutdownDone = LockedFlag()
        let shutdownWait = Task { @MainActor in
            await server.waitForShutdown()
            shutdownDone.set()
        }

        // waitForShutdown() must remain blocked through run 2 -> run 1 until run 1 finishes.
        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertFalse(shutdownDone.isSet, "waitForShutdown must wait for retiring run 1 even after stopping waiting run 2")
        XCTAssertFalse(observedOnlineDuringAbortedRestart)

        // Release run 1 cleanly; run 2 must exit without binding and waitForShutdown must complete
        // well before the 5 s fallback grace period.
        streamGate.finish()
        let completed = await waitUntil(timeoutNanoseconds: 2_000_000_000) { shutdownDone.isSet }
        XCTAssertTrue(completed, "waitForShutdown must complete promptly once retiring run 1 finishes")
        guard completed else {
            shutdownWait.cancel()
            onlineCancellable.cancel()
            return
        }
        await shutdownWait.value
        await sseClientTask.value

        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertTrue(streamTerminated.isSet)
        XCTAssertFalse(observedOnlineDuringAbortedRestart, "stopping a restart waiting on a retiring run must not allow the restarted run to come online")
        XCTAssertFalse(server.isOnline)
        XCTAssertNil(server.runningConfiguration)
        XCTAssertFalse(server.restartRequired)
        XCTAssertTrue(isPortFree(port), "port must be free after aborting a restart waiting on a retiring run")

        onlineCancellable.cancel()

        // Verify ServerManager remains healthy and can cleanly start afterward on the same port.
        startWithControlledStream()
        let recovered = await waitUntil {
            server.isOnline && server.runningConfiguration == updated
        }
        XCTAssertTrue(recovered, "ServerManager should recover cleanly on a subsequent start")
        let authed = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer after-aborted-restart")])
        XCTAssertEqual(authed.statusCode, 200)

        server.stop()
        await waitForShutdownWithTimeout(server)
        XCTAssertFalse(server.isOnline)
        XCTAssertTrue(isPortFree(port))
    }

    @MainActor
    func testSamePortRestartWithOpenSSEConnectionFallsBackToCancellationAndRecovers() async throws {
        let port = try pickEphemeralPort()
        let initial = ServerStartupConfiguration(autoStart: false, host: "127.0.0.1", port: port, apiKey: "")
        let server = ServerManager(configuration: initial, persistConfiguration: { _ in })
        server.shutdownGracePeriodNanoseconds = 150_000_000 // 150ms grace window for fast hermetic test

        let streamStarted = LockedFlag()
        let streamTerminated = LockedFlag()
        let stateBox = ModelStateBox(state: .generating, loadedModelId: "mock/model")

        let startWithSlowStream = {
            server.start(
                modelState: { stateBox.snapshot() },
                generate: { _, _ in
                    AsyncStream<GenerationToken> { cont in
                        streamStarted.set()
                        cont.onTermination = { _ in
                            streamTerminated.set()
                        }
                        // Yield one token so headers + first chunk flush, then stay open indefinitely.
                        cont.yield(GenerationToken(text: "part1"))
                    }
                }
            )
        }

        startWithSlowStream()
        let firstOnline = await waitUntil { server.isOnline }
        XCTAssertTrue(firstOnline)

        // Open a real streaming SSE request that will hang open until server forces teardown.
        let sseClientTask = Task.detached { [port] in
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else { return }
            defer { Darwin.close(fd) }

            var tv = timeval(tv_sec: 3, tv_usec: 0)
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = UInt16(port).bigEndian
            addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
            let rc = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard rc == 0 else { return }

            let payload = #"{"messages":[{"role":"user","content":"hold"}],"stream":true}"#
            let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nContent-Type: application/json\r\nContent-Length: \(payload.utf8.count)\r\nConnection: close\r\n\r\n\(payload)"
            let wire = Array(req.utf8)
            _ = wire.withUnsafeBytes { Darwin.send(fd, $0.baseAddress, $0.count, 0) }

            var buf = [UInt8](repeating: 0, count: 1024)
            while Darwin.recv(fd, &buf, buf.count, 0) > 0 {}
        }

        let started = await waitUntil { streamStarted.isSet }
        XCTAssertTrue(started, "SSE handler should have entered generate()")

        // Trigger restart on the exact same port while the SSE client is still open.
        var updated = initial
        updated.apiKey = "after-sse"
        server.saveStartupConfiguration(updated)
        server.stop()
        startWithSlowStream()

        let restarted = await waitUntil {
            server.isOnline && server.runningConfiguration == updated
        }
        XCTAssertTrue(restarted, "restart must not hang forever when an SSE connection stays open")
        let terminated = await waitUntil { streamTerminated.isSet }
        XCTAssertTrue(terminated, "forced shutdown after grace period must cancel the stuck SSE token stream")

        let authed = try await rawHTTP(port: port, path: "/v1/models", headers: [("Authorization", "Bearer after-sse")])
        XCTAssertEqual(authed.statusCode, 200)

        server.stop()
        await waitForShutdownWithTimeout(server)
        sseClientTask.cancel()
    }
}
