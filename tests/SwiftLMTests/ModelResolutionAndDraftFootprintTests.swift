import Foundation
import MLXLMCommon
import XCTest
@testable import SwiftLM

// MARK: - Model directory resolution, CLI ModelConfiguration parity, and dense draft footprint
//
// Regression tests covering three linked gaps in CLI model resolution:
//   1. `resolveModelConfiguration` unifies `--model`, `--draft-model`, and
//      `--mtp-assistant-model` so `--draft-model` reuses validated copies from
//      `ModelStorage` (instead of re-downloading into Application Support) and regular
//      files are never misclassified as local model directories.
//   2. `resolveModelDirectory` supports all `ModelStorage` layouts (materialized
//      `models/<org>/<name>`, HF Hub `refs/main` + snapshot fallback, flat `models--...`,
//      plain `<org>/<name>`), symlinked HF blobs, and multiple cache roots (such as
//      `HF_HUB_CACHE` / `HF_HOME` and CLI Application Support).
//   3. `ModelProfiler.profile` measures top-level weight files for dense models as well
//      as MoE models, so Fix #72's `draftFootprintBytes` (and `ModelProfiler.plan`) no
//      longer see `0` for dense speculative/DFlash draft models.
final class ModelResolutionAndDraftFootprintTests: XCTestCase {

    private var tempRoot: URL!

    private let denseConfigJSON = """
    {
        "model_type": "qwen3",
        "num_hidden_layers": 28,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "intermediate_size": 3072,
        "vocab_size": 151936,
        "quantization": { "bits": 4, "group_size": 64 }
    }
    """

    override func setUpWithError() throws {
        tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftlm-model-resolution-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempRoot)
    }

    private func mkdir(_ relativePath: String) throws -> URL {
        let dir = tempRoot.appendingPathComponent(relativePath, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func write(_ content: Data, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try content.write(to: url)
    }

    private func writeConfig(in dir: URL, json: String? = nil) throws {
        try write(Data((json ?? denseConfigJSON).utf8), to: dir.appendingPathComponent("config.json"))
    }

    private func canonical(_ url: URL?) -> String? {
        url?.resolvingSymlinksInPath().standardizedFileURL.path
    }

    // MARK: - resolveModelConfiguration

    func testResolveModelConfigurationPrefersLocalDirectoryThenValidatedCacheThenID() throws {
        let localDir = try mkdir("local-draft")
        let cachedDir = try mkdir("cached-draft")
        let regularFile = tempRoot.appendingPathComponent("not-a-directory.txt")
        try write(Data("hello".utf8), to: regularFile)

        // 1. Direct local directory wins over validated cache lookup.
        var cacheLookupCalled = false
        let fromLocal = resolveModelConfiguration(for: localDir.path) { _ in
            cacheLookupCalled = true
            return cachedDir
        }
        XCTAssertFalse(cacheLookupCalled)
        guard case .directory(let resolvedLocal) = fromLocal.id else {
            return XCTFail("expected .directory for local directory, got \(fromLocal.id)")
        }
        XCTAssertEqual(canonical(resolvedLocal), canonical(localDir))

        // 2. Regular file at path is NOT treated as a model directory.
        let fromFile = resolveModelConfiguration(for: regularFile.path) { _ in nil }
        guard case .id(let fileId, _) = fromFile.id else {
            return XCTFail("expected .id fallback for regular file path, got \(fromFile.id)")
        }
        XCTAssertEqual(fileId, regularFile.path)

        // 3. Hub ID resolved via validated ModelStorage copy loads by directory (no re-download).
        let fromCache = resolveModelConfiguration(for: "mlx-community/Qwen3.5-0.8B-4bit") { id in
            XCTAssertEqual(id, "mlx-community/Qwen3.5-0.8B-4bit")
            return cachedDir
        }
        guard case .directory(let resolvedCache) = fromCache.id else {
            return XCTFail("expected .directory for validated cache copy, got \(fromCache.id)")
        }
        XCTAssertEqual(canonical(resolvedCache), canonical(cachedDir))

        // 4. Uncached Hub ID falls back to `.id(...)`.
        let fromRemote = resolveModelConfiguration(for: "mlx-community/Qwen3.5-0.8B-4bit") { _ in nil }
        guard case .id(let remoteId, _) = fromRemote.id else {
            return XCTFail("expected .id for uncached Hub model, got \(fromRemote.id)")
        }
        XCTAssertEqual(remoteId, "mlx-community/Qwen3.5-0.8B-4bit")
    }

    // MARK: - resolveModelDirectory across cache layouts

    func testResolveModelDirectoryFindsMaterializedLayoutAcrossRoots() throws {
        let primaryRoot = try mkdir("hub-root")
        let cliRoot = try mkdir("cli-root")
        let dflashDir = cliRoot.appendingPathComponent("models/z-lab/Qwen3.5-27B-DFlash", isDirectory: true)
        try writeConfig(in: dflashDir)
        try write(Data(repeating: 1, count: 4096), to: dflashDir.appendingPathComponent("weights.safetensors"))

        let resolved = resolveModelDirectory(
            modelId: "z-lab/Qwen3.5-27B-DFlash",
            searchRoots: [primaryRoot, cliRoot])
        XCTAssertEqual(canonical(resolved), canonical(dflashDir))
    }

    func testResolveModelDirectoryPrefersRefsMainOverNewerSnapshotMtimeAndResolvesRelativeSymlinks() throws {
        let root = try mkdir("hf-hub")
        let modelRoot = root.appendingPathComponent("models--mlx-community--Qwen3.5-4B-4bit", isDirectory: true)
        let blobsDir = modelRoot.appendingPathComponent("blobs", isDirectory: true)
        let olderPinned = modelRoot.appendingPathComponent("snapshots/aaa111", isDirectory: true)
        let newerUnpinned = modelRoot.appendingPathComponent("snapshots/bbb222", isDirectory: true)
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: olderPinned, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: newerUnpinned, withIntermediateDirectories: true)

        let configBlob = blobsDir.appendingPathComponent("sha256-config")
        try write(Data(denseConfigJSON.utf8), to: configBlob)
        try FileManager.default.createSymbolicLink(
            atPath: olderPinned.appendingPathComponent("config.json").path,
            withDestinationPath: "../../blobs/sha256-config")
        try writeConfig(in: newerUnpinned)

        // Make `newerUnpinned` strictly newer than `olderPinned`.
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_700_000_000)],
            ofItemAtPath: olderPinned.path)
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_800_000_000)],
            ofItemAtPath: newerUnpinned.path)

        try write(Data("aaa111\n".utf8), to: modelRoot.appendingPathComponent("refs/main"))

        let resolved = resolveModelDirectory(
            modelId: "mlx-community/Qwen3.5-4B-4bit",
            searchRoots: [root])
        XCTAssertEqual(canonical(resolved), canonical(olderPinned))
    }

    func testResolveModelDirectorySkipsIncompleteNewestSnapshotWithoutConfig() throws {
        let root = try mkdir("hf-hub-fallback")
        let modelRoot = root.appendingPathComponent("models--org--draft", isDirectory: true)
        let olderValid = modelRoot.appendingPathComponent("snapshots/older-valid", isDirectory: true)
        let newerEmpty = modelRoot.appendingPathComponent("snapshots/newer-empty", isDirectory: true)
        try FileManager.default.createDirectory(at: olderValid, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: newerEmpty, withIntermediateDirectories: true)

        try writeConfig(in: olderValid)
        // Dangling symlink in the newer snapshot must NOT count as a valid config.json.
        try FileManager.default.createSymbolicLink(
            atPath: newerEmpty.appendingPathComponent("config.json").path,
            withDestinationPath: "../../blobs/missing-blob")

        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_700_000_000)],
            ofItemAtPath: olderValid.path)
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_800_000_000)],
            ofItemAtPath: newerEmpty.path)

        let resolved = resolveModelDirectory(modelId: "org/draft", searchRoots: [root])
        XCTAssertEqual(canonical(resolved), canonical(olderValid))
    }

    func testResolveModelDirectoryFindsFlatHubAndPlainLayoutsAndRejectsTraversal() throws {
        let root = try mkdir("hand-copied")

        let flatDir = root.appendingPathComponent("models--org--flat-model", isDirectory: true)
        try writeConfig(in: flatDir)
        XCTAssertEqual(
            canonical(resolveModelDirectory(modelId: "org/flat-model", searchRoots: [root])),
            canonical(flatDir))

        let plainDir = root.appendingPathComponent("org/plain-model", isDirectory: true)
        try writeConfig(in: plainDir)
        XCTAssertEqual(
            canonical(resolveModelDirectory(modelId: "org/plain-model", searchRoots: [root])),
            canonical(plainDir))

        // Direct local directory without config.json returns nil; traversal IDs are rejected.
        let emptyLocal = try mkdir("empty-local")
        XCTAssertNil(resolveModelDirectory(modelId: emptyLocal.path, searchRoots: [root]))
        XCTAssertNil(resolveModelDirectory(modelId: "../hand-copied/org/plain-model", searchRoots: [root]))
        XCTAssertNil(resolveModelDirectory(modelId: "org//plain-model", searchRoots: [root]))
        XCTAssertNil(resolveModelDirectory(modelId: "", searchRoots: [root]))

        // Wrapper `models` or `models/org` must not match as a plain directory.
        let wrapperConfig = root.appendingPathComponent("models/org", isDirectory: true)
        try writeConfig(in: wrapperConfig)
        XCTAssertNil(resolveModelDirectory(modelId: "models/org", searchRoots: [root]))
    }

    // MARK: - Dense weight measurement & draft footprint accounting (Fix #72)

    func testDenseModelMeasuresWeightFilesIncludingSymlinksAndIgnoresDanglingOrDirectories() throws {
        let root = try mkdir("draft-hub")
        let modelRoot = root.appendingPathComponent("models--mlx-community--Qwen3.5-0.8B-4bit", isDirectory: true)
        let blobsDir = modelRoot.appendingPathComponent("blobs", isDirectory: true)
        let snapshot = modelRoot.appendingPathComponent("snapshots/rev1", isDirectory: true)
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try write(Data("rev1".utf8), to: modelRoot.appendingPathComponent("refs/main"))

        try writeConfig(in: snapshot)
        let shard1Bytes = 65_536
        let shard2Bytes = 32_768
        try write(Data(repeating: 0xAB, count: shard1Bytes), to: blobsDir.appendingPathComponent("blob1"))
        try write(Data(repeating: 0xCD, count: shard2Bytes), to: snapshot.appendingPathComponent("model-00002-of-00002.safetensors"))
        try FileManager.default.createSymbolicLink(
            atPath: snapshot.appendingPathComponent("model-00001-of-00002.safetensors").path,
            withDestinationPath: "../../blobs/blob1")

        // Dangling symlink and a directory ending in `.safetensors` must not inflate the count.
        try FileManager.default.createSymbolicLink(
            atPath: snapshot.appendingPathComponent("dangling.safetensors").path,
            withDestinationPath: "../../blobs/does-not-exist")
        try FileManager.default.createDirectory(
            at: snapshot.appendingPathComponent("bogus.safetensors"), withIntermediateDirectories: true)

        let footprint = resolveDraftFootprintBytes(
            draftModel: "mlx-community/Qwen3.5-0.8B-4bit",
            searchRoots: [root])
        XCTAssertEqual(footprint, shard1Bytes + shard2Bytes)

        let profile = try XCTUnwrap(ModelProfiler.profile(
            modelDirectory: snapshot, modelId: "mlx-community/Qwen3.5-0.8B-4bit"))
        XCTAssertFalse(profile.isMoE)
        XCTAssertEqual(profile.weightFileSizeBytes, shard1Bytes + shard2Bytes)
    }

    func testDFlashDraftWeightsSafetensorsMeasuredAcrossMaterializedCache() throws {
        let root = try mkdir("dflash-cache")
        let dflashDir = root.appendingPathComponent("models/z-lab/Qwen3.5-27B-DFlash", isDirectory: true)
        try writeConfig(in: dflashDir)
        let expectedBytes = 123_456
        try write(Data(repeating: 0x11, count: expectedBytes), to: dflashDir.appendingPathComponent("weights.safetensors"))

        let footprint = resolveDraftFootprintBytes(
            draftModel: "z-lab/Qwen3.5-27B-DFlash",
            searchRoots: [root])
        XCTAssertEqual(footprint, expectedBytes)
    }

    func testDenseModelWithoutWeightFilesStillFallsBackToEstimatedWeightInPlan() throws {
        let dir = try mkdir("config-only-dense")
        try writeConfig(in: dir)

        let profile = try XCTUnwrap(ModelProfiler.profile(
            modelDirectory: dir, modelId: "mlx-community/Qwen3-1B-4bit"))
        XCTAssertFalse(profile.isMoE)
        XCTAssertEqual(profile.weightFileSizeBytes, 0)

        let system = SystemProfile(
            totalRAMBytes: 32 * 1024 * 1024 * 1024,
            gpuArchitecture: "applegpu_g15g",
            recommendedWorkingSetBytes: 24 * 1024 * 1024 * 1024)
        let plan = ModelProfiler.plan(model: profile, system: system, contextSize: 4096)
        XCTAssertGreaterThan(plan.weightMemoryGB, 0)
    }
}
