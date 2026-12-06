import Foundation

/// Whether a `--gpu-layers` split can put layers on the CPU.
///
/// `applied` is the request clamped to the model's own layer count. The profiler's total can differ from
/// that count, so only a request that was clamped down is known to leave every layer on the GPU. Expert
/// streaming ignores the split.
func splitMayUseCPU(requested: Int, applied: Int, expertStreaming: Bool) -> Bool {
    !expertStreaming && applied >= requested
}

/// Whether MLX can build CPU kernels on this machine.
///
/// MLX builds the CPU kernels of compiled functions at run time by running `g++` through the shell, and a
/// failure there ends the process on the first request. Layers moved to the CPU (`--gpu-layers`, automatic
/// partitioning) reach that path, so without a compiler the server has to run with MLX compile disabled.
/// This asks the same shell for the same command.
func cpuKernelCompilerAvailable(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/bin/sh")
    process.arguments = ["-c", "g++ --version"]
    process.environment = environment
    process.standardOutput = FileHandle.nullDevice
    process.standardError = FileHandle.nullDevice
    do { try process.run() } catch { return false }
    process.waitUntilExit()
    return process.terminationStatus == 0
}
