import XCTest
import Foundation
@testable import MLXInferenceCore

// MARK: - Regression tests for Issue #110 — hand-copied models are not detected
//
// The scan only accepted `models--org--name/snapshots/<hash>/` and the Swift Hub
// `models/org/name/` layout. A user who copies a model folder into the cache root —
// with no `models--` prefix, or with the weights sitting directly inside the
// `models--org--name` folder and no `snapshots/` level — got a model the app silently
// refused to list, with no indication why.
//
// These tests build real directory trees under a temporary cache root (via
// ModelStorage.cacheRootOverride) and lock in every layout the scan accepts, plus the
// rejection diagnostics.
final class ModelStorageLayoutTests: XCTestCase {

    private var root: URL!

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("swiftlm-storage-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        ModelStorage.cacheRootOverride = root
    }

    override func tearDownWithError() throws {
        ModelStorage.cacheRootOverride = nil
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: Fixtures

    /// Writes a minimally valid single-file model (config.json + a >1KB safetensors).
    @discardableResult
    private func makeModel(at relativePath: String, weightBytes: Int = 4096) throws -> URL {
        let dir = root.appendingPathComponent(relativePath, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3","num_hidden_layers":28}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try Data(repeating: 0x7, count: weightBytes)
            .write(to: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    private func scannedIds() -> [String] {
        ModelStorage.scanDownloadedModels().map(\.modelId).sorted()
    }

    // MARK: - 1. Layouts that already worked (must not regress)

    func testHubCacheLayoutWithSnapshot() throws {
        try makeModel(at: "models--mlx-community--Qwen3-8B-4bit/snapshots/abc123")
        try "abc123".write(
            to: root.appendingPathComponent("models--mlx-community--Qwen3-8B-4bit/refs/main")
                .creatingParent(),
            atomically: true, encoding: .utf8)

        XCTAssertEqual(scannedIds(), ["mlx-community/Qwen3-8B-4bit"])
        XCTAssertTrue(ModelStorage.isDownloaded("mlx-community/Qwen3-8B-4bit"))
    }

    func testMaterializedModelsLayout() throws {
        try makeModel(at: "models/mlx-community/Qwen3-4B-4bit")
        XCTAssertEqual(scannedIds(), ["mlx-community/Qwen3-4B-4bit"])
        XCTAssertTrue(ModelStorage.isDownloaded("mlx-community/Qwen3-4B-4bit"))
    }

    // MARK: - 2. Hand-copied layouts (issue #110)

    /// The `models--org--name` folder copied by hand, weights directly inside and no
    /// `snapshots/` level at all.
    func testHubPrefixedFolderWithoutSnapshots() throws {
        try makeModel(at: "models--mlx-community--Qwen3.5-27B-oQ6")

        XCTAssertEqual(scannedIds(), ["mlx-community/Qwen3.5-27B-oQ6"])
        XCTAssertTrue(ModelStorage.isDownloaded("mlx-community/Qwen3.5-27B-oQ6"))
        XCTAssertNotNil(ModelStorage.readModelConfig(for: "mlx-community/Qwen3.5-27B-oQ6"))
    }

    /// A bare model folder dropped into the cache root, no org level.
    func testPlainFolderWithoutOrganization() throws {
        try makeModel(at: "Qwen3.5-27B-oQ6")

        XCTAssertEqual(scannedIds(), ["Qwen3.5-27B-oQ6"])
        XCTAssertTrue(ModelStorage.isDownloaded("Qwen3.5-27B-oQ6"))
    }

    /// An `org/name` pair copied in without the `models--` mangling.
    func testPlainOrganizationAndNameFolder() throws {
        try makeModel(at: "mlx-community/Qwen3.5-27B-oQ6")

        XCTAssertEqual(scannedIds(), ["mlx-community/Qwen3.5-27B-oQ6"])
        XCTAssertTrue(ModelStorage.isDownloaded("mlx-community/Qwen3.5-27B-oQ6"))
    }

    func testShardedHandCopiedModelWithIndex() throws {
        let dir = root.appendingPathComponent("mlx-community/Qwen3-32B-4bit", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        for shard in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
            try Data(repeating: 0x7, count: 4096).write(to: dir.appendingPathComponent(shard))
        }
        let index = """
        {"metadata":{"total_size":8192},"weight_map":{\
        "a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}
        """
        try index.write(to: dir.appendingPathComponent("model.safetensors.index.json"),
                        atomically: true, encoding: .utf8)

        XCTAssertEqual(scannedIds(), ["mlx-community/Qwen3-32B-4bit"])
    }

    func testScanReportsTheVerifiedCopyEvenWhenTheBrokenCopyIsNewer() throws {
        let stale = try makeModel(at: "models/org/Model", weightBytes: 0)
        let copy = try makeModel(at: "org/Model")
        let copiedAt = Date(timeIntervalSince1970: 1_700_000_000)
        try FileManager.default.setAttributes([.modificationDate: copiedAt], ofItemAtPath: copy.path)
        try FileManager.default.setAttributes(
            [.modificationDate: copiedAt.addingTimeInterval(60)], ofItemAtPath: stale.path)

        let scanned = ModelStorage.scanDownloadedModels()
        XCTAssertEqual(scanned.map(\.modelId), ["org/Model"])
        XCTAssertEqual(scanned.first?.cacheDirectory, copy)
        XCTAssertEqual(scanned.first?.modifiedDate, copiedAt)
        XCTAssertTrue(ModelStorage.diagnoseUnrecognizedDirectories(knownModels: scanned).isEmpty)
    }

    func testScanReportsTheHubRootForAVerifiedSnapshot() throws {
        try makeModel(at: "models/org/Model", weightBytes: 0)
        try makeModel(at: "models--org--Model/snapshots/abc123")

        let scanned = ModelStorage.scanDownloadedModels()
        XCTAssertEqual(scanned.map(\.modelId), ["org/Model"])
        let hub = root.appendingPathComponent("models--org--Model", isDirectory: true)
        XCTAssertEqual(scanned.first?.cacheDirectory, hub)
    }

    func testScanThroughASymlinkedCacheRoot() throws {
        let store = root.appendingPathComponent("store", isDirectory: true)
        let link = root.appendingPathComponent("hub", isDirectory: true)
        try FileManager.default.createDirectory(at: store, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: store)
        ModelStorage.cacheRootOverride = link
        try makeModel(at: "store/org/Ready")
        let pending = try makeModel(at: "store/models/org/Pending")
        try Data().write(to: pending.appendingPathComponent("download.incomplete"))
        try makeModel(at: "store/org/Broken", weightBytes: 0)

        XCTAssertTrue(ModelStorage.isDownloaded("org/Ready"))
        XCTAssertEqual(scannedIds(), ["org/Ready"])
        XCTAssertEqual(ModelStorage.scanIncompleteDownloads().map(\.id), ["org/Pending"])
        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.map { $0.directory.lastPathComponent }, ["Broken"])
    }

    // MARK: - 3. Things that must still be rejected

    func testIncompleteDownloadIsNotListed() throws {
        let dir = try makeModel(at: "mlx-community/Qwen3-8B-4bit")
        try Data(repeating: 0, count: 16)
            .write(to: dir.appendingPathComponent("model.safetensors.incomplete"))

        XCTAssertEqual(scannedIds(), [])
        XCTAssertFalse(ModelStorage.isDownloaded("mlx-community/Qwen3-8B-4bit"))
    }

    func testFolderWithoutWeightsIsNotListed() throws {
        let dir = root.appendingPathComponent("mlx-community/NoWeights", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        XCTAssertEqual(scannedIds(), [])
    }

    /// Ensures a directory's own inode byte size (`FileAttributeKey.size`) exceeds the
    /// 1024-byte shard threshold so guard tests cannot pass accidentally via the size check.
    private func inflateDirectorySizeAboveThreshold(_ dir: URL) throws {
        for i in 0..<40 {
            try Data().write(to: dir.appendingPathComponent("entry-\(i)"))
        }
        let attrs = try FileManager.default.attributesOfItem(atPath: dir.path)
        let dirSize = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        XCTAssertGreaterThan(dirSize, 1024, "expected directory metadata size > 1024 bytes, got \(dirSize)")
    }

    func testShardedIndexWithEmptyWeightMapIsRejected() throws {
        let dir = root.appendingPathComponent("mlx-community/EmptyIndex", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"metadata":{},"weight_map":{}}"#
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)

        XCTAssertFalse(ModelStorage.isDownloaded("mlx-community/EmptyIndex"))
        XCTAssertFalse(ModelStorage.validateLocalModelDirectory(dir))
        XCTAssertEqual(scannedIds(), [])

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertEqual(findings.first?.directory.lastPathComponent, "EmptyIndex")
        XCTAssertEqual(findings.first?.reason, "model.safetensors.index.json has an empty weight_map")
    }

    func testShardedIndexWithEmptyShardFilenameIsRejected() throws {
        let dir = root.appendingPathComponent("mlx-community/BlankShard", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"metadata":{},"weight_map":{"layer.0":""}}"#
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        // Inflate the directory inode size above 1024 bytes so the size check cannot mask
        // the empty-name guard if it is removed; also assert the dedicated rejection reason.
        try inflateDirectorySizeAboveThreshold(dir)

        XCTAssertFalse(ModelStorage.isDownloaded("mlx-community/BlankShard"))
        XCTAssertFalse(ModelStorage.validateLocalModelDirectory(dir))
        XCTAssertEqual(scannedIds(), [])

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertEqual(findings.first?.directory.lastPathComponent, "BlankShard")
        XCTAssertEqual(findings.first?.reason, "model.safetensors.index.json contains an empty shard filename")
    }

    func testShardedIndexWithDirectoryShardTargetIsRejected() throws {
        let dir = root.appendingPathComponent("mlx-community/DirShard", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let shardName = "model-00001-of-00001.safetensors"
        try #"{"metadata":{},"weight_map":{"layer.0":"\#(shardName)"}}"#
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        let shardDir = dir.appendingPathComponent(shardName, isDirectory: true)
        try FileManager.default.createDirectory(at: shardDir, withIntermediateDirectories: true)
        // Inflate the shard directory inode size above 1024 bytes so removing the !isDir guard
        // would falsely accept the directory as a valid weight file.
        try inflateDirectorySizeAboveThreshold(shardDir)

        XCTAssertFalse(ModelStorage.isDownloaded("mlx-community/DirShard"))
        XCTAssertFalse(ModelStorage.validateLocalModelDirectory(dir))
        XCTAssertEqual(scannedIds(), [])

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertEqual(findings.first?.directory.lastPathComponent, "DirShard")
        XCTAssertEqual(
            findings.first?.reason,
            "weight shard \(shardName) in model.safetensors.index.json is a directory, not a file"
        )
    }

    func testDiagnosticsSkipUppercaseModelsWrapper() throws {
        // On case-insensitive APFS, a capitalized "Models" wrapper is handled by
        // scanDownloadedModels() and must also be skipped by diagnoseUnrecognizedDirectories().
        try makeModel(at: "Models/mlx-community/Qwen3-4B-4bit")
        // Add a config.json directly under Models/org (not a valid model dir) to ensure
        // diagnoseUnrecognizedDirectories ignores the wrapper case-insensitively.
        let orgDir = root.appendingPathComponent("Models/mlx-community", isDirectory: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: orgDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertTrue(findings.isEmpty,
                      "capitalized Models wrapper should be skipped; got: \(findings.map(\.directory.path))")
    }

    func testDiagnosticsReportsModelPlacedDirectlyUnderModelsDirectory() throws {
        // A directory named "Models" that itself contains config.json is a model candidate
        // rather than a HubApi wrapper, so diagnostics must report it instead of skipping it.
        let modelsDir = root.appendingPathComponent("Models", isDirectory: true)
        try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: modelsDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertEqual(findings.first?.directory.lastPathComponent, "Models")
        XCTAssertTrue(findings.first?.reason.contains("no .safetensors weights") == true,
                      "got: \(findings.first?.reason ?? "nil")")
    }

    func testUnrelatedDirectoriesAreIgnored() throws {
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent(".locks/models--x"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("random-notes"), withIntermediateDirectories: true)
        try "not a model".write(to: root.appendingPathComponent("random-notes/todo.txt"),
                                atomically: true, encoding: .utf8)

        XCTAssertEqual(scannedIds(), [])
        XCTAssertTrue(ModelStorage.diagnoseUnrecognizedDirectories().isEmpty,
                      "directories with no config.json are not model candidates")
    }

    // MARK: - 4. Diagnostics

    func testDiagnosticsExplainMissingWeights() throws {
        let dir = root.appendingPathComponent("mlx-community/BrokenModel", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertEqual(findings.first?.directory.lastPathComponent, "BrokenModel")
        XCTAssertTrue(findings.first?.reason.contains("no .safetensors weights") == true,
                      "got: \(findings.first?.reason ?? "nil")")
    }

    func testDiagnosticsExplainMissingIndex() throws {
        let dir = root.appendingPathComponent("ShardedNoIndex", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try Data(repeating: 0x7, count: 4096)
            .write(to: dir.appendingPathComponent("model-00001-of-00002.safetensors"))

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertTrue(findings.first?.reason.contains("index.json is missing") == true,
                      "got: \(findings.first?.reason ?? "nil")")
    }

    func testDiagnosticsExplainIncompleteFiles() throws {
        let dir = try makeModel(at: "mlx-community/Partial")
        try Data(repeating: 0, count: 16)
            .write(to: dir.appendingPathComponent("model.safetensors.incomplete"))

        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertTrue(findings.first?.reason.contains(".incomplete") == true,
                      "got: \(findings.first?.reason ?? "nil")")
    }

    /// A model the scan *does* accept must never be reported as unrecognized.
    func testDiagnosticsAreSilentForValidModels() throws {
        try makeModel(at: "mlx-community/Qwen3-8B-4bit")
        try makeModel(at: "PlainCopy")

        XCTAssertEqual(scannedIds(), ["PlainCopy", "mlx-community/Qwen3-8B-4bit"])
        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertTrue(findings.isEmpty,
                      "got: \(findings.map { "\($0.directory.path): \($0.reason)" })")
    }

    func testDiagnosticsAreSilentForValidCopiesOfOneModel() throws {
        try makeModel(at: "models/org/Example")
        try makeModel(at: "models--org--Example")
        try makeModel(at: "org/Example")

        let scanned = ModelStorage.scanDownloadedModels()
        XCTAssertEqual(scanned.map(\.modelId), ["org/Example"])
        let findings = ModelStorage.diagnoseUnrecognizedDirectories(knownModels: scanned)
        XCTAssertTrue(findings.isEmpty, "got: \(findings)")
    }

    func testDiagnosticsStillExplainBrokenCopiesOfADownloadedModel() throws {
        try makeModel(at: "models/org/Example")
        let truncated = try makeModel(at: "org/Example", weightBytes: 32)

        XCTAssertEqual(scannedIds(), ["org/Example"])
        let findings = ModelStorage.diagnoseUnrecognizedDirectories()
        XCTAssertEqual(findings.count, 1)
        XCTAssertEqual(findings.first?.directory.resolvingSymlinksInPath(),
                       truncated.resolvingSymlinksInPath())
        XCTAssertEqual(findings.first?.reason, "model.safetensors is truncated (32 bytes)")
    }

    // MARK: - 4b. localLoadDirectory — which models must bypass the id-based loader
    //
    // A model that is on disk in a layout HubApi cannot resolve must be loaded by
    // directory, or selecting it re-downloads several GB (review finding on #116).

    func testLocalLoadDirectoryForHandCopiedLayouts() throws {
        try makeModel(at: "models--mlx-community--NoSnapshots")
        try makeModel(at: "mlx-community/PlainOrg")
        try makeModel(at: "PlainBare")

        for id in ["mlx-community/NoSnapshots", "mlx-community/PlainOrg", "PlainBare"] {
            let resolved = try XCTUnwrap(ModelStorage.localLoadDirectory(for: id),
                                         "\(id) must load by directory, not by id")
            XCTAssertTrue(
                FileManager.default.fileExists(atPath: resolved.appendingPathComponent("config.json").path),
                "\(id) resolved to \(resolved.path), which holds no config.json")
        }
    }

    /// The materialized layout is exactly what HubApi resolves, so it must keep the
    /// id-based flow (and with it the normal revision/download semantics).
    func testLocalLoadDirectoryIsNilForMaterializedLayout() throws {
        try makeModel(at: "models/mlx-community/Materialized")
        XCTAssertNil(ModelStorage.localLoadDirectory(for: "mlx-community/Materialized"))
    }

    func testLocalLoadDirectorySkipsBrokenMaterializedCopy() throws {
        let id = "mlx-community/Mixed"
        try makeModel(at: "models/\(id)", weightBytes: 0)
        let copy = try makeModel(at: id)

        XCTAssertTrue(ModelStorage.isDownloaded(id))
        XCTAssertEqual(ModelStorage.localLoadDirectory(for: id), copy)
    }

    func testLocalLoadDirectoryPrefersValidMaterializedCopy() throws {
        let id = "mlx-community/Mixed"
        try makeModel(at: "models/\(id)")
        try makeModel(at: id)

        XCTAssertNil(ModelStorage.localLoadDirectory(for: id))
    }

    func testLocalLoadDirectoryHonorsIncompleteDownloadsAcrossLayouts() throws {
        let id = "mlx-community/Mixed"
        let partial = try makeModel(at: "models/\(id)", weightBytes: 0)
        try Data().write(to: partial.appendingPathComponent("model.safetensors.incomplete"))
        try makeModel(at: id)

        XCTAssertFalse(ModelStorage.isDownloaded(id))
        XCTAssertNil(ModelStorage.localLoadDirectory(for: id))
    }

    /// A model that is not on disk at all must not be diverted from the download path.
    func testLocalLoadDirectoryIsNilWhenAbsentOrInvalid() throws {
        XCTAssertNil(ModelStorage.localLoadDirectory(for: "mlx-community/NotThere"))

        // Present but failing verification (no weights) — still nil, so the loader
        // downloads rather than pointing at a broken directory.
        let dir = root.appendingPathComponent("mlx-community/NoWeights", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3"}"#
            .write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        XCTAssertNil(ModelStorage.localLoadDirectory(for: "mlx-community/NoWeights"))
    }

    // MARK: - 5. snapshotDirectory resolution
    //
    // SSD expert streaming points its reader at snapshotDirectory(), so a path that
    // does not exist misconfigures streaming rather than failing loudly.

    func testSnapshotDirectoryResolvesForEveryLayout() throws {
        let cases: [(path: String, id: String)] = [
            ("models--mlx-community--WithSnapshot/snapshots/abc", "mlx-community/WithSnapshot"),
            ("models/mlx-community/Materialized", "mlx-community/Materialized"),
            ("models--mlx-community--NoSnapshots", "mlx-community/NoSnapshots"),
            ("mlx-community/PlainOrg", "mlx-community/PlainOrg"),
            ("PlainBare", "PlainBare"),
        ]
        for testCase in cases {
            try makeModel(at: testCase.path)
        }

        for testCase in cases {
            let resolved = ModelStorage.snapshotDirectory(for: testCase.id)
            XCTAssertTrue(
                FileManager.default.fileExists(atPath: resolved.appendingPathComponent("config.json").path),
                "\(testCase.id) resolved to \(resolved.path), which holds no config.json")
        }
    }

    /// With nothing on disk the legacy hub path is still returned, so callers that
    /// construct a download destination keep working.
    func testSnapshotDirectoryFallsBackToHubPathWhenAbsent() {
        let resolved = ModelStorage.snapshotDirectory(for: "mlx-community/NotThere")
        XCTAssertEqual(resolved.path,
                       root.appendingPathComponent("models--mlx-community--NotThere/snapshots/main").path)
    }

    // MARK: - 6. Deletion safety

    /// delete() calls removeItem on every directory associated with an id, so a bogus id
    /// must never resolve to the cache root or the shared `models/` wrapper. The earlier
    /// version of this test only checked plainDirectory's return value and never called
    /// delete(), so it passed even while `delete("models/")` wiped the whole tree.
    func testDeleteWithHostileIdsLeavesTheCacheIntact() throws {
        try makeModel(at: "models/mlx-community/Qwen3-4B-4bit")
        try makeModel(at: "models/mlx-community/Qwen3-8B-4bit")
        try makeModel(at: "HandCopied")
        let survivors = [
            root.appendingPathComponent("models/mlx-community/Qwen3-4B-4bit"),
            root.appendingPathComponent("models/mlx-community/Qwen3-8B-4bit"),
            root.appendingPathComponent("HandCopied"),
        ]

        // Each of these reduces to the cache root or the `models/` wrapper. The case
        // variants matter because APFS is case-insensitive by default: "Models" and
        // "models" are the same directory while a string compare says otherwise
        // (review finding on #116). "models/mlx-community" guards a whole org.
        for hostile in ["", "models", "models/", "/models", "models//", "./models", "..", "../..", "a/..",
                        "Models", "MODELS", "Models/", "models/mlx-community"] {
            try? ModelStorage.delete(hostile)
            XCTAssertTrue(FileManager.default.fileExists(atPath: root.path),
                          "cache root removed by delete(\"\(hostile)\")")
            for survivor in survivors {
                XCTAssertTrue(FileManager.default.fileExists(atPath: survivor.path),
                              "delete(\"\(hostile)\") removed \(survivor.lastPathComponent)")
            }
        }
        XCTAssertEqual(scannedIds().count, 3, "no model should have been deleted")
    }

    func testIsSafeModelDirectoryRejectsRootAndWrapper() {
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root))
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("models")))
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("Models")))
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("MODELS")))
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("models/mlx-community")))
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("..")))
        XCTAssertFalse(ModelStorage.isSafeModelDirectory(root.deletingLastPathComponent()))
        XCTAssertTrue(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("SomeModel")))
        XCTAssertTrue(ModelStorage.isSafeModelDirectory(root.appendingPathComponent("models/org/name")))
    }

    func testDeleteRemovesHandCopiedFolder() throws {
        let dir = try makeModel(at: "mlx-community/Qwen3.5-27B-oQ6")
        XCTAssertTrue(ModelStorage.isDownloaded("mlx-community/Qwen3.5-27B-oQ6"))

        try ModelStorage.delete("mlx-community/Qwen3.5-27B-oQ6")

        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.path))
        XCTAssertEqual(scannedIds(), [])
    }
}

private extension URL {
    /// Creates the parent directory of this URL and returns the URL unchanged.
    func creatingParent() -> URL {
        try? FileManager.default.createDirectory(
            at: deletingLastPathComponent(), withIntermediateDirectories: true)
        return self
    }
}
