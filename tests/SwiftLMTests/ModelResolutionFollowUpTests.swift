import Foundation
import Hub
import XCTest

@testable import MLXInferenceCore
@testable import SwiftLM

/// Partial, duplicated and leftover copies must not drive the memory plan or shadow a
/// complete copy.
final class ModelResolutionFollowUpTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("resolution-follow-up-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        ModelStorage.cacheRootOverride = nil
        try? FileManager.default.removeItem(at: root)
    }

    private func write(_ path: String, bytes: Int) throws {
        let url = root.appendingPathComponent(path)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 1, count: bytes).write(to: url)
    }

    func testDuplicateWeightFormatsAreCountedOnce() throws {
        try write("m/model-00001-of-00002.safetensors", bytes: 1000)
        try write("m/model-00002-of-00002.safetensors", bytes: 1000)
        try write("m/consolidated.safetensors", bytes: 2000)
        try write("m/pytorch_model.bin", bytes: 2000)
        XCTAssertEqual(
            ModelProfiler.measureWeightFiles(directory: root.appendingPathComponent("m")), 2000)
    }

    func testPartialCopyIsNotMeasured() throws {
        try write("m/model-00001-of-00008.safetensors", bytes: 1000)
        XCTAssertEqual(
            ModelProfiler.measureWeightFiles(directory: root.appendingPathComponent("m")), 0)
    }

    func testConfigOnlyLeftoverDoesNotShadowCompleteSnapshot() throws {
        try write("models/org/draft/config.json", bytes: 2)
        try write("models--org--draft/snapshots/abc/config.json", bytes: 2)
        try write("models--org--draft/snapshots/abc/weights.safetensors", bytes: 2000)
        XCTAssertEqual(
            resolveModelDirectory(modelId: "org/draft", searchRoots: [root])?.lastPathComponent,
            "abc")
    }

    func testEmptyUnnumberedWeightsDoNotShadowCompleteSnapshot() throws {
        try write("models/org/draft/config.json", bytes: 2)
        try write("models/org/draft/weights.safetensors", bytes: 0)
        try write("models--org--draft/snapshots/abc/config.json", bytes: 2)
        try write("models--org--draft/snapshots/abc/weights.safetensors", bytes: 2000)
        XCTAssertEqual(
            resolveModelDirectory(modelId: "org/draft", searchRoots: [root])?.lastPathComponent,
            "abc")
    }

    func testUnnumberedWeightsWithDanglingLinkAreNotMeasured() throws {
        try write("m/weights.00.safetensors", bytes: 1000)
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("m/weights.01.safetensors"),
            withDestinationURL: root.appendingPathComponent("gone"))
        XCTAssertEqual(
            ModelProfiler.measureWeightFiles(directory: root.appendingPathComponent("m")), 0)
    }

    private func index(_ files: [String], in directory: String) throws {
        let map = Dictionary(uniqueKeysWithValues: files.enumerated().map { ("w\($0.offset)", $0.element) })
        let url = root.appendingPathComponent("\(directory)/model.safetensors.index.json")
        try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: url)
    }

    func testPartialIndexedCopyWithUnnumberedNamesIsNotMeasured() throws {
        try write("m/weights.00.safetensors", bytes: 1000)
        try index(["weights.00.safetensors", "weights.01.safetensors"], in: "m")
        XCTAssertEqual(
            ModelProfiler.measureWeightFiles(directory: root.appendingPathComponent("m")), 0)
    }

    func testMissingNestedFileStillMeasuresTheTopLevelShards() throws {
        try write("m/model-00001-of-00001.safetensors", bytes: 1000)
        try index(["model-00001-of-00001.safetensors", "optiq/vision.safetensors"], in: "m")
        XCTAssertEqual(
            ModelProfiler.measureWeightFiles(directory: root.appendingPathComponent("m")), 1000)
    }

    func testPartialPinnedRevisionIsNotReplacedByAnotherRevision() throws {
        let repo = "models--org--pinned"
        try write("\(repo)/snapshots/old/config.json", bytes: 2)
        try write("\(repo)/snapshots/old/model.safetensors", bytes: 2000)
        try write("\(repo)/snapshots/new/config.json", bytes: 2)
        try write("\(repo)/snapshots/new/model-00001-of-00008.safetensors", bytes: 1000)
        try Data("new".utf8).write(to: {
            let url = root.appendingPathComponent("\(repo)/refs/main")
            try? FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            return url
        }())
        XCTAssertEqual(
            resolveModelDirectory(modelId: "org/pinned", searchRoots: [root])?.lastPathComponent,
            "new")
    }

    func testInProgressMarkerHoldsForACandidateWithATrailingSlash() async throws {
        // An unreachable endpoint: the test never leaves the machine.
        let hub = HubApi(downloadBase: root, endpoint: "http://127.0.0.1:1")
        let repo = hub.localRepoLocation(Hub.Repo(id: "org/partial"))
        let path = "models/org/partial"
        try write("\(path)/config.json", bytes: 2)
        try write("\(path)/tokenizer.json", bytes: 2)
        try write("\(path)/model.safetensors", bytes: 2000)
        try write("\(path)/.swiftlm-download-in-progress", bytes: 1)
        let candidate = URL(fileURLWithPath: repo.path, isDirectory: true)
        do {
            let used = try await resolveStreamingDirectory(
                modelId: "org/partial", candidate: candidate, hub: hub)
            XCTFail("a copy still marked in progress was used: \(used.directory.path)")
        } catch {}
    }

    func testCachedCopyWithoutATokenizerIsNotLoadedByDirectory() throws {
        ModelStorage.cacheRootOverride = root
        let id = "swiftlm-test/no-tokenizer-\(UUID().uuidString)"
        try write("models/\(id)/config.json", bytes: 2)
        try write("models/\(id)/model.safetensors", bytes: 2000)
        XCTAssertNotNil(ModelStorage.validatedContentDirectory(for: id))
        XCTAssertNil(validatedLoadableDirectory(for: id))
        try write("models/\(id)/tokenizer.json", bytes: 2)
        XCTAssertNotNil(validatedLoadableDirectory(for: id))
    }

    func testDefaultRootsFindAMaterializedCopy() throws {
        ModelStorage.cacheRootOverride = root
        let name = "draft-\(UUID().uuidString)"
        try write("models/swiftlm-test/\(name)/config.json", bytes: 2)
        try write("models/swiftlm-test/\(name)/weights.safetensors", bytes: 2000)
        XCTAssertEqual(
            resolveModelDirectory(modelId: "swiftlm-test/\(name)")?.lastPathComponent, name)
    }
}
