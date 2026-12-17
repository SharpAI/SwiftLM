import Combine
import Foundation
import XCTest
@testable import MLXInferenceCore

/// Deterministic lifecycle regression tests for `ModelDownloadManager`:
/// synchronous 0% registration, task/token cleanup on completion and failure,
/// immediate cancel before attempt start, superseded download isolation against late
/// progress and unwind cleanup, delete cancelling in-flight downloads, and retry/backoff
/// cancellation semantics.
final class ModelDownloadManagerLifecycleTests: XCTestCase {

    // MARK: - Helpers

    private final class LockedBox<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var value: T

        init(_ value: T) {
            self.value = value
        }

        func get() -> T {
            lock.withLock { value }
        }

        func withLock<R>(_ body: (inout T) -> R) -> R {
            lock.withLock { body(&value) }
        }
    }

    private final class AsyncGate: @unchecked Sendable {
        private let lock = NSLock()
        private var opened = false
        private var waiters: [CheckedContinuation<Void, Never>] = []

        var isOpened: Bool {
            lock.withLock { opened }
        }

        func wait() async {
            await withCheckedContinuation { cont in
                let shouldResume: Bool = lock.withLock {
                    if opened { return true }
                    waiters.append(cont)
                    return false
                }
                if shouldResume {
                    cont.resume()
                }
            }
        }

        func open() {
            let pending: [CheckedContinuation<Void, Never>] = lock.withLock {
                opened = true
                let existing = waiters
                waiters.removeAll()
                return existing
            }
            for cont in pending {
                cont.resume()
            }
        }
    }

    private func makeIsolatedDefaults() -> (UserDefaults, String) {
        let suiteName = "com.sharpai.swiftlm.tests.download-manager.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        return (defaults, suiteName)
    }

    @MainActor
    private func waitUntil(
        timeoutNanoseconds: UInt64 = 2_000_000_000,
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

    private func awaitTaskWithTimeout(
        _ task: Task<Void, Error>,
        timeoutNanoseconds: UInt64 = 2_000_000_000,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async -> Result<Void, Error>? {
        let resultBox = LockedBox<Result<Void, Error>?>(nil)
        let observer = Task.detached {
            let r = await task.result
            resultBox.withLock { $0 = r }
        }
        let step: UInt64 = 10_000_000
        var elapsed: UInt64 = 0
        while elapsed < timeoutNanoseconds {
            if let result = resultBox.get() {
                observer.cancel()
                return result
            }
            try? await Task.sleep(nanoseconds: step)
            elapsed += step
        }
        task.cancel()
        observer.cancel()
        XCTFail("Timed out waiting for download task to finish", file: file, line: line)
        return nil
    }

    // MARK: - Tests

    @MainActor
    func testStartDownloadRegistersZeroProgressSynchronouslyAndCleansUpOnCompletion() async throws {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let entered = AsyncGate()
        let release = AsyncGate()
        let reportMidProgress = AsyncGate()

        let manager = ModelDownloadManager(
            snapshotAttempt: { _, _, progress in
                entered.open()
                await reportMidProgress.wait()
                progress(0.5, 5_000)
                await release.wait()
            },
            userDefaults: defaults
        )

        let modelId = "org/model-a"
        let task = manager.startDownload(modelId: modelId)
        defer { release.open(); reportMidProgress.open(); task.cancel() }

        // 0% progress and active task tracking must be visible immediately on @MainActor.
        XCTAssertEqual(manager.activeDownloads[modelId]?.fractionCompleted, 0.0)
        XCTAssertEqual(manager.activeDownloads[modelId]?.currentFile, "Preparing download...")
        XCTAssertTrue(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 1)

        let didEnter = await waitUntil { entered.isOpened }
        XCTAssertTrue(didEnter, "snapshotAttempt should have started")
        guard didEnter else { return }
        reportMidProgress.open()

        let sawMidProgress = await waitUntil {
            manager.activeDownloads[modelId]?.fractionCompleted == 0.5
        }
        XCTAssertTrue(sawMidProgress, "progress callback should update activeDownloads")

        release.open()
        guard let result = await awaitTaskWithTimeout(task) else { return }
        XCTAssertNoThrow(try result.get())

        // Completion must synchronously clear activeDownloads, downloadTasks, and tokens before returning.
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)
        XCTAssertEqual(manager.lastLoadedModelId, modelId)
    }

    @MainActor
    func testImmediateCancelAfterStartNeverStartsAttemptOrLeaksStuckBanner() async {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let attempts = LockedBox(0)
        let manager = ModelDownloadManager(
            snapshotAttempt: { _, _, _ in
                attempts.withLock { $0 += 1 }
            },
            userDefaults: defaults
        )

        let modelId = "org/immediate-cancel"
        let task = manager.startDownload(modelId: modelId)
        XCTAssertNotNil(manager.activeDownloads[modelId])
        manager.cancelDownload(modelId: modelId)
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)

        var resurrectedBanner = false
        let cancellable = manager.$activeDownloads.dropFirst().sink { active in
            if active[modelId] != nil { resurrectedBanner = true }
        }
        defer { cancellable.cancel() }

        guard let result = await awaitTaskWithTimeout(task) else { return }
        switch result {
        case .success:
            XCTFail("immediately cancelled download must throw CancellationError")
        case .failure(let error):
            XCTAssertTrue(error is CancellationError, "expected CancellationError, got \(error)")
        }

        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertEqual(attempts.get(), 0, "an immediately cancelled download must not invoke snapshotAttempt")
        XCTAssertFalse(resurrectedBanner, "cancelled download must never re-insert a 0% preparing banner")
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)
        XCTAssertNil(manager.lastLoadedModelId)
    }

    @MainActor
    func testSupersededDownloadDoesNotClobberNewerProgressOrStateOnUnwind() async {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let run1Entered = AsyncGate()
        let run1Release = AsyncGate()
        let run2Entered = AsyncGate()
        let run2Release = AsyncGate()
        let invocationCount = LockedBox(0)

        let manager = ModelDownloadManager(
            snapshotAttempt: { _, _, progress in
                let callIndex = invocationCount.withLock { value -> Int in
                    value += 1
                    return value
                }
                if callIndex == 1 {
                    run1Entered.open()
                    await run1Release.wait()
                    // Emit late progress and return normally as if HubApi.snapshot completed right
                    // after superseding happened.
                    progress(0.99, 99_000)
                } else {
                    run2Entered.open()
                    progress(0.42, 42_000)
                    await run2Release.wait()
                }
            },
            userDefaults: defaults
        )

        let modelId = "org/superseded"
        let task1 = manager.startDownload(modelId: modelId)
        defer { run1Release.open(); run2Release.open(); task1.cancel() }

        let run1Started = await waitUntil { run1Entered.isOpened }
        XCTAssertTrue(run1Started, "first download attempt should have started")
        guard run1Started else { return }

        // Supersede task1 with a fresh download for the same modelId.
        let task2 = manager.startDownload(modelId: modelId)
        defer { task2.cancel() }

        let run2Started = await waitUntil { run2Entered.isOpened }
        XCTAssertTrue(run2Started, "second download attempt should have started")
        guard run2Started else { return }
        let sawRun2Progress = await waitUntil {
            manager.activeDownloads[modelId]?.fractionCompleted == 0.42
        }
        XCTAssertTrue(sawRun2Progress)

        // Let superseded task1 emit stale progress (0.99) and unwind.
        run1Release.open()
        guard let result1 = await awaitTaskWithTimeout(task1) else { return }
        switch result1 {
        case .success:
            XCTFail("superseded download must fail with CancellationError")
        case .failure(let error):
            XCTAssertTrue(error is CancellationError, "expected CancellationError, got \(error)")
        }

        // Allow any scheduled MainActor progress tasks from task1 to drain.
        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertEqual(
            manager.activeDownloads[modelId]?.fractionCompleted,
            0.42,
            "stale progress or unwind from task1 must not overwrite or remove task2's progress"
        )
        XCTAssertTrue(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 1)
        XCTAssertNil(manager.lastLoadedModelId, "superseded task1 must not set lastLoadedModelId")

        // Finish task2 cleanly.
        run2Release.open()
        guard let result2 = await awaitTaskWithTimeout(task2) else { return }
        XCTAssertNoThrow(try result2.get())
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)
        XCTAssertEqual(manager.lastLoadedModelId, modelId)
    }

    @MainActor
    func testLateProgressAfterCancelDownloadDoesNotResurrectBanner() async {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let entered = AsyncGate()
        let release = AsyncGate()

        let manager = ModelDownloadManager(
            snapshotAttempt: { _, _, progress in
                entered.open()
                await release.wait()
                progress(0.85, 85_000)
            },
            userDefaults: defaults
        )

        let modelId = "org/late-progress"
        let task = manager.startDownload(modelId: modelId)
        defer { release.open(); task.cancel() }

        let didEnter = await waitUntil { entered.isOpened }
        XCTAssertTrue(didEnter, "snapshotAttempt should have started")
        guard didEnter else { return }
        manager.cancelDownload(modelId: modelId)
        XCTAssertNil(manager.activeDownloads[modelId])

        var resurrected = false
        let cancellable = manager.$activeDownloads.dropFirst().sink { active in
            if active[modelId] != nil { resurrected = true }
        }
        defer { cancellable.cancel() }

        release.open()
        guard let result = await awaitTaskWithTimeout(task) else { return }
        switch result {
        case .success:
            XCTFail("cancelled download must throw CancellationError even if snapshot returns normally")
        case .failure(let error):
            XCTAssertTrue(error is CancellationError, "expected CancellationError, got \(error)")
        }

        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertFalse(resurrected, "late progress after cancelDownload must not resurrect activeDownloads")
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertNil(manager.lastLoadedModelId)
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)
    }

    @MainActor
    func testDeleteCancelsInFlightDownloadAndPreventsStaleState() async throws {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let entered = AsyncGate()
        let release = AsyncGate()
        let deletedIds = LockedBox<[String]>([])

        let manager = ModelDownloadManager(
            snapshotAttempt: { _, _, progress in
                entered.open()
                await release.wait()
                progress(0.7, 70_000)
            },
            deleteModelStorage: { id in
                deletedIds.withLock { $0.append(id) }
            },
            userDefaults: defaults
        )

        let modelId = "org/to-delete"
        manager.lastLoadedModelId = modelId
        let task = manager.startDownload(modelId: modelId)
        defer { release.open(); task.cancel() }

        let didEnter = await waitUntil { entered.isOpened }
        XCTAssertTrue(didEnter, "snapshotAttempt should have started")
        guard didEnter else { return }
        try manager.delete(modelId)

        XCTAssertEqual(deletedIds.get(), [modelId])
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)
        XCTAssertNil(manager.lastLoadedModelId)

        release.open()
        guard let result = await awaitTaskWithTimeout(task) else { return }
        switch result {
        case .success:
            XCTFail("download cancelled by delete() must throw CancellationError")
        case .failure(let error):
            XCTAssertTrue(error is CancellationError, "expected CancellationError, got \(error)")
        }

        try? await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertNil(manager.lastLoadedModelId)
    }

    @MainActor
    func testTransientURLErrorRetriesAndSucceedsWhileNonURLErrorFailsImmediately() async {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let retryConfig = DownloadRetryConfig(maxRetries: 2, initialDelaySeconds: 0.01, maxDelaySeconds: 0.05)

        // 1. Transient URLError retries and succeeds on attempt 1.
        let attemptsA = LockedBox<[Int]>([])
        let managerA = ModelDownloadManager(
            snapshotAttempt: { _, attempt, progress in
                attemptsA.withLock { $0.append(attempt) }
                if attempt == 0 {
                    throw URLError(.timedOut)
                }
                progress(0.6, 6_000)
            },
            sleep: { _ in try Task.checkCancellation() },
            userDefaults: defaults
        )

        let taskA = managerA.startDownload(modelId: "org/retry-ok", retryConfig: retryConfig)
        guard let resultA = await awaitTaskWithTimeout(taskA) else { return }
        XCTAssertNoThrow(try resultA.get())
        XCTAssertEqual(attemptsA.get(), [0, 1])
        XCTAssertNil(managerA.activeDownloads["org/retry-ok"])
        XCTAssertFalse(managerA.hasActiveDownloadTask(for: "org/retry-ok"))
        XCTAssertEqual(managerA.activeDownloadTokenCount, 0)
        XCTAssertEqual(managerA.lastLoadedModelId, "org/retry-ok")

        // 2. Non-URLError (e.g. auth error) fails immediately without retrying and cleans up state.
        let attemptsB = LockedBox(0)
        let authError = NSError(domain: "AuthError", code: 401)
        let managerB = ModelDownloadManager(
            snapshotAttempt: { _, _, _ in
                attemptsB.withLock { $0 += 1 }
                throw authError
            },
            sleep: { _ in try Task.checkCancellation() },
            userDefaults: defaults
        )

        let taskB = managerB.startDownload(modelId: "org/auth-fail", retryConfig: retryConfig)
        guard let resultB = await awaitTaskWithTimeout(taskB) else { return }
        switch resultB {
        case .success:
            XCTFail("expected auth error to fail")
        case .failure(let error as NSError):
            XCTAssertEqual(error.domain, "AuthError")
            XCTAssertEqual(error.code, 401)
        }
        XCTAssertEqual(attemptsB.get(), 1, "non-URLError must not be retried")
        XCTAssertNil(managerB.activeDownloads["org/auth-fail"])
        XCTAssertFalse(managerB.hasActiveDownloadTask(for: "org/auth-fail"))
        XCTAssertEqual(managerB.activeDownloadTokenCount, 0)

        // 3. URLError(.cancelled) fails immediately without retrying and cleans up state.
        let attemptsC = LockedBox(0)
        let managerC = ModelDownloadManager(
            snapshotAttempt: { _, _, _ in
                attemptsC.withLock { $0 += 1 }
                throw URLError(.cancelled)
            },
            sleep: { _ in try Task.checkCancellation() },
            userDefaults: defaults
        )

        let taskC = managerC.startDownload(modelId: "org/url-cancel", retryConfig: retryConfig)
        guard let resultC = await awaitTaskWithTimeout(taskC) else { return }
        switch resultC {
        case .success:
            XCTFail("expected URLError.cancelled to fail")
        case .failure(let error as URLError):
            XCTAssertEqual(error.code, .cancelled)
        case .failure(let error):
            XCTFail("unexpected error: \(error)")
        }
        XCTAssertEqual(attemptsC.get(), 1, "URLError.cancelled must not be retried")
        XCTAssertNil(managerC.activeDownloads["org/url-cancel"])
        XCTAssertFalse(managerC.hasActiveDownloadTask(for: "org/url-cancel"))
        XCTAssertEqual(managerC.activeDownloadTokenCount, 0)
    }

    @MainActor
    func testCancelDuringRetryBackoffAbortsBeforeNextAttempt() async {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let attempts = LockedBox(0)
        let sleepEntered = AsyncGate()
        let sleepRelease = AsyncGate()

        let manager = ModelDownloadManager(
            snapshotAttempt: { _, _, _ in
                attempts.withLock { $0 += 1 }
                throw URLError(.networkConnectionLost)
            },
            sleep: { _ in
                sleepEntered.open()
                await sleepRelease.wait()
                try Task.checkCancellation()
            },
            userDefaults: defaults
        )

        let modelId = "org/backoff-cancel"
        let retryConfig = DownloadRetryConfig(maxRetries: 3, initialDelaySeconds: 1.0, maxDelaySeconds: 5.0)
        let task = manager.startDownload(modelId: modelId, retryConfig: retryConfig)
        defer { sleepRelease.open(); task.cancel() }

        let didEnterSleep = await waitUntil { sleepEntered.isOpened }
        XCTAssertTrue(didEnterSleep, "retry backoff sleep should have started")
        guard didEnterSleep else { return }
        manager.cancelDownload(modelId: modelId)
        sleepRelease.open()

        guard let result = await awaitTaskWithTimeout(task) else { return }
        switch result {
        case .success:
            XCTFail("cancelling during retry backoff must fail with CancellationError")
        case .failure(let error):
            XCTAssertTrue(error is CancellationError, "expected CancellationError, got \(error)")
        }

        XCTAssertEqual(attempts.get(), 1, "cancelled retry backoff must not start attempt 1")
        XCTAssertNil(manager.activeDownloads[modelId])
        XCTAssertFalse(manager.hasActiveDownloadTask(for: modelId))
        XCTAssertEqual(manager.activeDownloadTokenCount, 0)
    }
}
