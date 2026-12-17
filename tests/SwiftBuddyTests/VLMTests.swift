import XCTest
import Foundation

final class VLMTests: XCTestCase {
    
    // Feature 1: --vision flag loads VLM instead of LLM
    func testVLM_VisionFlagLoadsVLMFactory() async throws {
        let accumulated = try await captureStartupOutput(arguments: [
            "--model", "mlx-community/Qwen2-VL-2B-Instruct-4bit", "--vision",
        ], until: ["Loading VLM"])
        XCTAssertTrue(
            accumulated.contains("Loading VLM"),
            "Output should indicate VLM is loading. Got: \(accumulated)"
        )
    }

    // Feature 2: a known VLM checkpoint loads as a VLM without --vision.
    //
    // Before this test could pass, the CLI computed the architecture probe and then
    // discarded it (`let isVision = self.vision`) — confirmed by running this exact
    // model without --vision and observing "Loading LLM" followed by a failed image
    // request. InferenceEngine.swift (SwiftBuddy's own loader) already auto-detected
    // unconditionally; the CLI now does the same while --vision/--audio remain
    // explicit overrides.
    func testVLM_AutoDetectsLFM25WithoutVisionFlag() async throws {
        let accumulated = try await captureStartupOutput(arguments: [
            "--model", "LiquidAI/LFM2.5-VL-450M-MLX-4bit",
        ], until: ["Loading VLM"], timeout: 20.0)

        XCTAssertTrue(
            accumulated.contains("Loading VLM"),
            "Output should reach VLM loading. Got: \(accumulated)"
        )
    }

    // Reads output until one of `markers` appears, the process exits (remaining output is
    // drained), or `timeout` elapses. The watchdog terminates a silent process so that the
    // blocking availableData call always returns.
    private func captureStartupOutput(
        arguments: [String],
        until markers: [String],
        timeout: TimeInterval = 15.0
    ) async throws -> String {
        let process = Process()
        let projectRoot = URL(fileURLWithPath: #file)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let debugExecutableURL = projectRoot.appendingPathComponent(".build/arm64-apple-macosx/debug/SwiftLM")
        let releaseExecutableURL = projectRoot.appendingPathComponent(".build/release/SwiftLM")
        // Prefer a binary with mlx.metallib next to it; otherwise the first existing one.
        let candidates = [debugExecutableURL, releaseExecutableURL].filter {
            FileManager.default.fileExists(atPath: $0.path)
        }
        let executableURL = candidates.first {
            FileManager.default.fileExists(
                atPath: $0.deletingLastPathComponent().appendingPathComponent("mlx.metallib").path)
        } ?? candidates.first ?? debugExecutableURL

        guard FileManager.default.fileExists(atPath: executableURL.path) else {
            XCTFail("Could not find SwiftLM executable at \(debugExecutableURL.path)")
            return ""
        }

        process.executableURL = executableURL
        process.arguments = arguments

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        try process.run()
        let watchdog = DispatchWorkItem {
            if process.isRunning {
                process.terminate()
            }
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + timeout, execute: watchdog)
        defer {
            watchdog.cancel()
            if process.isRunning {
                process.terminate()
            }
        }

        var accumulated = ""
        while true {
            let data = pipe.fileHandleForReading.availableData
            // Empty data is EOF: the process exited, or the watchdog terminated it.
            if data.isEmpty {
                break
            }
            accumulated += String(data: data, encoding: .utf8) ?? ""
            if markers.contains(where: { accumulated.contains($0) }) {
                break
            }
        }

        return accumulated
    }
}
