import XCTest
@testable import SwiftLM

/// A server with CPU layers disables MLX compile when there is no compiler, so the probe has to see
/// what MLX would see: `g++` on the shell's PATH.
final class CPUKernelCompilerTests: XCTestCase {

    func testASplitCanUseTheCPUUnlessItWasClampedOrExpertsAreStreamed() {
        XCTAssertTrue(splitMayUseCPU(requested: 12, applied: 12, expertStreaming: false))
        XCTAssertTrue(splitMayUseCPU(requested: -1, applied: 0, expertStreaming: false))
        XCTAssertFalse(splitMayUseCPU(requested: 999, applied: 24, expertStreaming: false))
        XCTAssertFalse(splitMayUseCPU(requested: 12, applied: 12, expertStreaming: true))
    }

    func testFindsTheCompilerOnTheDefaultPath() {
        XCTAssertTrue(cpuKernelCompilerAvailable())
    }

    func testReportsNoCompilerWhenThePathHasNone() {
        XCTAssertFalse(cpuKernelCompilerAvailable(environment: ["PATH": "/nonexistent"]))
    }
}
