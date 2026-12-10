// ModelProfiler.swift — Memory-aware model partitioning framework
//
// Reads model metadata (config.json), computes memory requirements,
// compares against system resources, and produces a PartitionPlan
// that guides loading strategy and memory limit configuration.
//
// Usage:
//   let profile = try ModelProfiler.profile(modelDirectory: dir)
//   let system = ModelProfiler.systemProfile()
//   let plan = ModelProfiler.plan(model: profile, system: system, contextSize: 4096)
//   ModelProfiler.printReport(plan: plan, model: profile, system: system)

import Foundation
import MLX

// MARK: - Model Profile

/// Characteristics of a model extracted from config.json and weight files.
struct ModelProfile: Sendable {
    let modelType: String
    let numLayers: Int
    let hiddenSize: Int
    let numAttentionHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let intermediateSize: Int
    let vocabSize: Int
    let quantBits: Int
    let isMoE: Bool
    let numExperts: Int?
    let numActiveExperts: Int?
    let weightFileSizeBytes: Int
    let modelId: String
    /// Attention layout from `layer_types`. When a config has no `layer_types`,
    /// every layer counts as full attention, which is the old estimate.
    var fullAttentionLayers: Int? = nil
    var slidingAttentionLayers: Int = 0
    var slidingWindow: Int? = nil
    /// Gemma 4 gives its full-attention layers their own KV head count and head dim.
    var globalKVHeads: Int? = nil
    var globalHeadDim: Int? = nil

    /// Estimated total parameters in billions (rough)
    var estimatedParamsB: Double {
        // Rough formula: hidden² × 12 × layers + vocab × hidden × 2
        let perLayer = Double(hiddenSize * hiddenSize) * 12.0
        let embedding = Double(vocabSize) * Double(hiddenSize) * 2.0
        let total = perLayer * Double(numLayers) + embedding
        if isMoE, let experts = numExperts {
            // MoE: FFN part is replicated across experts
            let ffnPerLayer = Double(hiddenSize) * Double(intermediateSize) * 3.0
            let densePerLayer = perLayer - ffnPerLayer
            let moeTotal = (densePerLayer + ffnPerLayer * Double(experts)) * Double(numLayers) + embedding
            return moeTotal / 1e9
        }
        return total / 1e9
    }

    /// Weight memory in GB (from actual file sizes, most accurate)
    var weightMemoryGB: Double {
        Double(weightFileSizeBytes) / 1e9
    }

    /// KV cache memory in GB for a given context length
    func kvCacheMemoryGB(contextLength: Int) -> Double {
        // KV cache = 2 (K + V) × layers × kv_heads × head_dim × tokens × 2 bytes (FP16).
        // Only attention layers hold a KV cache. Linear-attention layers (GatedDeltaNet)
        // keep a fixed-size state instead, and sliding-window layers stop growing at the
        // window size. Counting every layer as full attention overestimated Gemma 4 by
        // ~10× and Qwen3.5/3.8 by ~4×, which pushed 32 GB machines into CPU
        // partitioning they didn't need.
        let bytesPerElement = 2 // FP16
        let fullLayers = fullAttentionLayers ?? numLayers
        let fullBytes = 2 * fullLayers * (globalKVHeads ?? numKVHeads) * (globalHeadDim ?? headDim)
            * contextLength * bytesPerElement
        let slidingTokens = min(contextLength, slidingWindow ?? contextLength)
        let slidingBytes = 2 * slidingAttentionLayers * numKVHeads * headDim * slidingTokens * bytesPerElement
        return Double(fullBytes + slidingBytes) / 1e9
    }

    /// Total memory required in GB (weights + KV cache + overhead)
    func totalMemoryGB(contextLength: Int) -> Double {
        let overheadFactor = 1.2 // 20% for activations, MLX buffers, scratch space
        return weightMemoryGB * overheadFactor + kvCacheMemoryGB(contextLength: contextLength)
    }

    /// Per-layer memory in GB
    var perLayerGB: Double {
        weightMemoryGB / Double(numLayers)
    }
}

// MARK: - System Profile

/// Hardware characteristics of the current machine.
struct SystemProfile: Sendable {
    let totalRAMBytes: UInt64
    let gpuArchitecture: String
    let recommendedWorkingSetBytes: Int

    var totalRAMGB: Double { Double(totalRAMBytes) / 1e9 }
    /// RAM available for the model after reserving space for macOS (~4GB)
    var availableRAMGB: Double { max(0, totalRAMGB - 4.0) }
}

// MARK: - Partition Strategy

/// The recommended loading strategy based on model size vs available memory.
enum PartitionStrategy: String, Sendable {
    /// Model fits comfortably in memory — full GPU inference
    case fullGPU = "full_gpu"
    /// Model exceeds RAM but macOS swap can handle it with degraded performance
    case swapAssisted = "swap_assisted"
    /// Model needs layer-level CPU/GPU split (future Phase 2)
    case layerPartitioned = "layer_partitioned"
    /// Model is far too large for this machine
    case tooLarge = "too_large"

    var emoji: String {
        switch self {
        case .fullGPU: return "✅"
        case .swapAssisted: return "⚠️"
        case .layerPartitioned: return "🔀"
        case .tooLarge: return "❌"
        }
    }

    var displayName: String {
        switch self {
        case .fullGPU: return "FULL GPU"
        case .swapAssisted: return "SWAP-ASSISTED"
        case .layerPartitioned: return "LAYER PARTITIONED"
        case .tooLarge: return "TOO LARGE"
        }
    }
}

// MARK: - Partition Plan

/// The computed memory partition plan for a model on the current system.
struct PartitionPlan: Sendable {
    let strategy: PartitionStrategy
    let weightMemoryGB: Double
    let kvCacheMemoryGB: Double
    let totalRequiredGB: Double
    let systemRAMGB: Double
    let availableRAMGB: Double
    let overcommitRatio: Double
    let recommendedGPULayers: Int
    let totalLayers: Int
    let recommendedMemoryLimit: Int  // bytes
    let recommendedCacheLimit: Int   // bytes
    let estimatedTokensPerSec: Double
    let warnings: [String]

    /// Actual GPU layers after partitioning (updated by server after model load)
    var gpuLayers: Int

    var fitsInMemory: Bool { strategy == .fullGPU }

    /// JSON-compatible dictionary for the /health endpoint
    var healthInfo: [String: Any] {
        [
            "strategy": strategy.rawValue,
            "overcommit_ratio": round(overcommitRatio * 100) / 100,
            "model_weight_gb": round(weightMemoryGB * 10) / 10,
            "kv_cache_gb": round(kvCacheMemoryGB * 10) / 10,
            "total_required_gb": round(totalRequiredGB * 10) / 10,
            "system_ram_gb": round(systemRAMGB * 10) / 10,
            "gpu_layers": gpuLayers,
            "cpu_layers": totalLayers - gpuLayers,
            "total_layers": totalLayers,
            "estimated_tok_s": round(estimatedTokensPerSec * 10) / 10,
        ]
    }
}

// MARK: - Model Profiler

/// Static methods for profiling models and computing partition plans.
enum ModelProfiler {

    // MARK: Config.json parsing

    /// Minimal struct to decode the parts of config.json we need
    private struct ModelConfig: Decodable {
        let modelType: String?
        let numHiddenLayers: Int?
        let hiddenSize: Int?
        let numAttentionHeads: Int?
        let numKeyValueHeads: Int?
        let headDim: Int?
        let intermediateSize: Int?
        let vocabSize: Int?
        let textConfig: TextConfig?
        let layerTypes: [String]?
        let slidingWindow: Int?
        let numGlobalKeyValueHeads: Int?
        let globalHeadDim: Int?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case numHiddenLayers = "num_hidden_layers"
            case hiddenSize = "hidden_size"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case intermediateSize = "intermediate_size"
            case vocabSize = "vocab_size"
            case textConfig = "text_config"
            case layerTypes = "layer_types"
            case slidingWindow = "sliding_window"
            case numGlobalKeyValueHeads = "num_global_key_value_heads"
            case globalHeadDim = "global_head_dim"
        }
    }

    private struct TextConfig: Decodable {
        let numHiddenLayers: Int?
        let hiddenSize: Int?
        let numAttentionHeads: Int?
        let numKeyValueHeads: Int?
        let headDim: Int?
        let intermediateSize: Int?
        let vocabSize: Int?
        let layerTypes: [String]?
        let slidingWindow: Int?
        let numGlobalKeyValueHeads: Int?
        let globalHeadDim: Int?

        enum CodingKeys: String, CodingKey {
            case numHiddenLayers = "num_hidden_layers"
            case hiddenSize = "hidden_size"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case intermediateSize = "intermediate_size"
            case vocabSize = "vocab_size"
            case layerTypes = "layer_types"
            case slidingWindow = "sliding_window"
            case numGlobalKeyValueHeads = "num_global_key_value_heads"
            case globalHeadDim = "global_head_dim"
        }
    }

    // MARK: Profiling

    /// Profile a model from its local directory (after download).
    /// Returns nil if config.json cannot be parsed.
    static func profile(modelDirectory: URL, modelId: String) -> ModelProfile? {
        let configURL = modelDirectory.appendingPathComponent("config.json")
        guard let configData = try? Data(contentsOf: configURL) else {
            return nil
        }

        let config: ModelConfig
        do {
            config = try JSONDecoder().decode(ModelConfig.self, from: configData)
        } catch {
            // Silence here meant a profile of nil with no explanation, on the very code
            // path whose original bug (#112) was a diagnosability failure.
            print("[ModelProfiler] Could not parse \(configURL.path): \(error)")
            return nil
        }

        let numLayers = config.numHiddenLayers ?? config.textConfig?.numHiddenLayers ?? 32
        let hiddenSize = config.hiddenSize ?? config.textConfig?.hiddenSize ?? 4096
        let numHeads = config.numAttentionHeads ?? config.textConfig?.numAttentionHeads ?? 32
        let numKVHeads = config.numKeyValueHeads ?? config.textConfig?.numKeyValueHeads ?? numHeads
        let headDim = config.headDim ?? config.textConfig?.headDim ?? (hiddenSize / numHeads)
        let intermediateSize = config.intermediateSize ?? config.textConfig?.intermediateSize ?? (hiddenSize * 4)
        let vocabSize = config.vocabSize ?? config.textConfig?.vocabSize ?? 32000

        let rawConfig = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any]

        // Detect quantization: check explicit config.json objects (`quantization` used by
        // MLX checkpoints as well as HuggingFace `quantization_config`, top-level or nested
        // under language sub-configs) before falling back to model ID heuristics.
        let quantBits =
            rawConfig.flatMap(findQuantizationBits(in:))
            ?? detectQuantBits(modelId: modelId)

        // Detect MoE.
        //
        // Issue #112: expert counts are spelled differently per architecture family,
        // so relying on a single key silently misclassified Qwen3.5-MoE / DeepSeek /
        // GLM MoE models as dense. That disabled --stream-experts and made the server
        // materialise the full model, which the OS then OOM-killed. findExpertCounts
        // walks the raw config for every known spelling, at any nesting depth.
        //
        // An explicit count is authoritative in both directions: a config that says it
        // has one expert is dense, whatever its model_type is called. The model_type
        // heuristic applies only when no known key was present at all.
        let expertCounts: (total: Int?, active: Int?) =
            rawConfig.map { findExpertCounts(in: $0) } ?? (total: nil, active: nil)
        let numExperts = expertCounts.total
        let numActiveExperts = expertCounts.active
        let modelType = config.modelType ?? "unknown"
        let isMoE = numExperts.map { $0 > 1 } ?? modelTypeImpliesMoE(modelType)

        // Measure weight file sizes on disk (shallow single-directory stat, resolving HF Hub
        // symlinks). Dense draft models (Fix #72) and local dense models rely on the exact
        // on-disk byte count too; when no weight files exist yet this returns 0 and `plan()`
        // falls back to `estimatedParamsB`.
        let weightSize = measureWeightFiles(directory: modelDirectory)

        let layerTypes = config.layerTypes ?? config.textConfig?.layerTypes
        var profile = ModelProfile(
            modelType: modelType,
            numLayers: numLayers,
            hiddenSize: hiddenSize,
            numAttentionHeads: numHeads,
            numKVHeads: numKVHeads,
            headDim: headDim,
            intermediateSize: intermediateSize,
            vocabSize: vocabSize,
            quantBits: quantBits,
            isMoE: isMoE,
            numExperts: numExperts,
            numActiveExperts: numActiveExperts,
            weightFileSizeBytes: weightSize,
            modelId: modelId
        )
        if let layerTypes, layerTypes.count == numLayers {
            // Anything that isn't sliding or linear attention is treated as full attention.
            let sliding = layerTypes.filter { $0 == "sliding_attention" }.count
            let linear = layerTypes.filter { $0 == "linear_attention" }.count
            profile.slidingAttentionLayers = sliding
            profile.fullAttentionLayers = layerTypes.count - sliding - linear
            profile.slidingWindow = config.slidingWindow ?? config.textConfig?.slidingWindow
            if sliding > 0 && profile.slidingWindow == nil {
                // Can't cap a window we don't know, so count those layers as full.
                profile.fullAttentionLayers = layerTypes.count - linear
                profile.slidingAttentionLayers = 0
            }
        }
        profile.globalKVHeads = config.numGlobalKeyValueHeads ?? config.textConfig?.numGlobalKeyValueHeads
        profile.globalHeadDim = config.globalHeadDim ?? config.textConfig?.globalHeadDim
        return profile
    }

    /// Routed-expert count keys, in precedence order within a container.
    private static let expertTotalKeys = ["num_local_experts", "num_experts", "n_routed_experts"]

    /// Sub-config containers that hold a language model, tried before other children so
    /// the result does not depend on dictionary iteration order. Qwen3-Omni carries a
    /// count under both `talker_config` and `thinker_config` with *different* active
    /// counts, so an unordered walk would report a different number run to run.
    private static let languageContainerPriority = [
        "text_config", "thinker_config", "language_config", "language_model",
        "llm_config", "decoder_config",
    ]

    /// Containers that are definitely not the language model. Without this, a count in a
    /// shallower non-LM container outranks the real one nested deeper — the priority list
    /// only orders siblings within a level, it cannot stop the walk descending into an
    /// encoder that happens to be MoE.
    private static let nonLanguageContainers: Set<String> = [
        "vision_config", "audio_config", "code2wav_config", "projector_config",
        "visual", "vision_tower", "audio_tower", "speech_config", "image_config",
    ]

    /// Finds the routed-expert count by walking nested containers breadth-first.
    ///
    /// Multimodal wrappers nest the language model at varying depths and under varying
    /// names — `text_config` (Qwen3.5-VL), `language_config` (DeepSeek-VL2, whose
    /// model_type contains no "moe" so nothing else would catch it), and
    /// `thinker_config.text_config` two levels down (Qwen3-Omni). Breadth-first keeps an
    /// outer explicit count authoritative over one nested deeper, and non-positive
    /// values are skipped as placeholders (issue #112 and its review follow-ups).
    static func findExpertCounts(in root: [String: Any], maxDepth: Int = 3)
        -> (total: Int?, active: Int?)
    {
        // Carried down so a container that declares a total but no per-token count can
        // inherit one from an ancestor, which is how wrappers that hoist
        // `num_experts_per_tok` to the top level are written.
        var level: [(container: [String: Any], inheritedActive: Int?)] = [(root, nil)]
        var depth = 0
        while !level.isEmpty && depth <= maxDepth {
            for (container, inheritedActive) in level {
                for key in expertTotalKeys {
                    guard let total = intValue(container[key]), total > 0 else { continue }
                    // Prefer this container's own per-token count; fall back to the
                    // nearest ancestor that had one.
                    let own = intValue(container["num_experts_per_tok"]).flatMap { $0 > 0 ? $0 : nil }
                    return (total, own ?? inheritedActive)
                }
            }
            var next: [(container: [String: Any], inheritedActive: Int?)] = []
            for (container, inheritedActive) in level {
                let childKeys = container.keys.filter {
                    container[$0] is [String: Any] && !nonLanguageContainers.contains($0)
                }
                let ordered =
                    languageContainerPriority.filter(childKeys.contains)
                    + childKeys.filter { !languageContainerPriority.contains($0) }.sorted()
                let activeHere =
                    intValue(container["num_experts_per_tok"]).flatMap { $0 > 0 ? $0 : nil }
                    ?? inheritedActive
                for key in ordered {
                    if let child = container[key] as? [String: Any] {
                        next.append((child, activeHere))
                    }
                }
            }
            level = next
            depth += 1
        }
        return (nil, nil)
    }

    private static func intValue(_ value: Any?) -> Int? {
        if let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() {
            return nil
        }
        switch value {
        case let v as Int: return v
        case let v as NSNumber: return Int(exactly: v.doubleValue)
        case let v as String: return Int(v)
        default: return nil
        }
    }

    /// Last-resort MoE detection for configs whose expert-count key we do not know.
    /// Reached only when no known expert key was present at all.
    ///
    /// A false positive is not free: it clears the guard in Server.swift, which then
    /// enables lazy loading, activates SSD expert streaming and overrides the MLX
    /// memory and cache limits. It is still the safer direction — that path only runs
    /// when the user explicitly passed --stream-experts, whereas a false negative
    /// materialises the whole model and gets the process OOM-killed (issue #112).
    static func modelTypeImpliesMoE(_ modelType: String) -> Bool {
        let normalized = modelType.lowercased()
        if normalized.contains("moe") { return true }
        return ["mixtral", "dbrx", "grok"].contains { normalized.contains($0) }
    }

    /// Reads positive quantization bit-width from MLX `quantization` or HuggingFace
    /// `quantization_config` dictionaries (top-level or nested under language sub-configs
    /// such as `text_config` or `thinker_config.text_config`), ignoring non-dictionary
    /// values such as `"none"` and non-language encoders.
    private static func findQuantizationBits(in rawConfig: [String: Any]) -> Int? {
        var scopes: [[String: Any]] = [rawConfig]
        for key in languageContainerPriority {
            if let child = rawConfig[key] as? [String: Any] {
                scopes.append(child)
                if let nestedText = child["text_config"] as? [String: Any] {
                    scopes.append(nestedText)
                }
            }
        }
        for scope in scopes {
            for key in ["quantization", "quantization_config"] {
                if let container = scope[key] as? [String: Any],
                   let bits = intValue(container["bits"]),
                   bits > 0
                {
                    return bits
                }
            }
        }
        return nil
    }

    /// Detect quantization bits from model ID string patterns using alphanumeric token
    /// boundaries so parameter-size tags like `-2b-` or wider bit suffixes like `16bit`
    /// and `32bit` are never misread as lower bit-widths.
    private static func detectQuantBits(modelId: String) -> Int {
        let lower = modelId.lowercased()
        let rules: [(tokens: [String], bits: Int)] = [
            (["2bit", "2-bit", "q2", "iq2"], 2),
            (["3bit", "3-bit", "q3", "iq3"], 3),
            (["4bit", "4-bit", "q4", "iq4", "int4", "fp4", "mxfp4", "nvfp4"], 4),
            (["6bit", "6-bit", "q6"], 6),
            // No bare "fp8": official FP8 checkpoints (e.g. Qwen3.6-27B-FP8) are
            // dequantized to bfloat16 at load, so they must be planned as 16-bit.
            (["8bit", "8-bit", "q8", "int8", "mxfp8"], 8),
            (["16bit", "16-bit", "bf16", "fp16", "f16"], 16),
            (["32bit", "32-bit", "fp32", "f32"], 32),
        ]
        for rule in rules {
            if rule.tokens.contains(where: { hasIsolatedToken($0, in: lower) }) {
                return rule.bits
            }
        }
        // Default to 16-bit if unknown
        return 16
    }

    private static func hasIsolatedToken(_ token: String, in text: String) -> Bool {
        // Tags are often written with a short tail: "4bits", "4bitDWQ", "int8sym", "q4km".
        let isBitTag = token.hasSuffix("bit")
        let tails: [String]
        if isBitTag {
            tails = ["", "s", "dwq"]
        } else if token.hasPrefix("int") {
            tails = ["", "sym"]
        } else if token.hasPrefix("q") {
            tails = ["", "km", "ks"]
        } else {
            tails = [""]
        }

        var searchStart = text.startIndex
        while searchStart < text.endIndex,
              let range = text.range(of: token, range: searchStart..<text.endIndex)
        {
            // A "bit" tag may follow letters ("qwen4bit") but never a digit
            // ("16bit" is not "6bit"). Other tags need a non-alphanumeric before.
            let beforeOK: Bool
            if range.lowerBound == text.startIndex {
                beforeOK = true
            } else {
                let previous = text[text.index(before: range.lowerBound)]
                beforeOK = isBitTag ? !previous.isNumber : !isASCIIAlphanumeric(previous)
            }
            let rest = text[range.upperBound...]
            let afterOK = tails.contains { tail in
                guard rest.hasPrefix(tail) else { return false }
                guard let next = rest.dropFirst(tail.count).first else { return true }
                return !isASCIIAlphanumeric(next)
            }
            if beforeOK && afterOK {
                return true
            }
            searchStart = text.index(after: range.lowerBound)
        }
        return false
    }

    private static func isASCIIAlphanumeric(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first, ch.unicodeScalars.count == 1 else {
            return false
        }
        switch scalar.value {
        case 0x30...0x39, 0x41...0x5A, 0x61...0x7A:
            return true
        default:
            return false
        }
    }

    /// Sum the sizes of all top-level weight files (.safetensors, .bin, .gguf) in the directory.
    /// Handles HuggingFace Hub's symlink-to-blobs structure and ignores dangling symlinks or
    /// directories whose name happens to end in a weight extension.
    static func measureWeightFiles(directory: URL) -> Int {
        let fm = FileManager.default
        var totalSize = 0

        // Look for .safetensors, .bin, or .gguf files
        if let enumerator = fm.enumerator(at: directory, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsSubdirectoryDescendants]) {
            for case let fileURL as URL in enumerator {
                let name = fileURL.lastPathComponent
                if name.hasSuffix(".safetensors") || name.hasSuffix(".bin") || name.hasSuffix(".gguf") {
                    // Resolve symlinks (HF Hub stores weights as symlinks to blobs/)
                    let resolvedURL = fileURL.resolvingSymlinksInPath()
                    if let attrs = try? fm.attributesOfItem(atPath: resolvedURL.path),
                       (attrs[.type] as? FileAttributeType) == .typeRegular,
                       let size = attrs[.size] as? Int {
                        totalSize += size
                    }
                }
            }
        }

        // If no weight files found, estimate from config
        if totalSize == 0 {
            // Will use estimated params for weight size calculation upstream
            return 0
        }

        return totalSize
    }

    // MARK: System Profile

    /// Get the current system's hardware profile.
    static func systemProfile() -> SystemProfile {
        let totalRAM = ProcessInfo.processInfo.physicalMemory
        let deviceInfo = GPU.deviceInfo()
        // IMPORTANT: GPU.deviceInfo().memorySize returns Apple's artificially capped
        // Metal Working Set limit (~22-23GB on a 64GB M5 Pro), NOT the full physical RAM.
        // For SSD streaming mode, we must use the actual physical RAM budget:
        // 85% of total RAM, minus a 4GB OS reservation = realistic GPU pressure limit.
        let physicalBudget = Int(Double(totalRAM) * 0.85) - (4 * 1024 * 1024 * 1024)
        let recommended = max(physicalBudget, Int(deviceInfo.memorySize))

        return SystemProfile(
            totalRAMBytes: totalRAM,
            gpuArchitecture: deviceInfo.architecture,
            recommendedWorkingSetBytes: recommended
        )
    }

    // MARK: Partition Planning

    /// Compute a partition plan for the given model on the current system.
    static func plan(model: ModelProfile, system: SystemProfile, contextSize: Int, draftWeightBytes: Int = 0) -> PartitionPlan {
        let weightGB = model.weightMemoryGB > 0
            ? model.weightMemoryGB
            : model.estimatedParamsB * (Double(model.quantBits) / 8.0)
        let draftGB = Double(draftWeightBytes) / 1e9
        let kvGB = model.kvCacheMemoryGB(contextLength: contextSize)
        let overheadFactor = 1.2
        let totalGB = (weightGB + draftGB) * overheadFactor + kvGB
        let availableGB = system.availableRAMGB
        let overcommit = totalGB / availableGB

        var warnings: [String] = []

        // Determine strategy
        let strategy: PartitionStrategy
        if totalGB <= availableGB * 0.85 {
            strategy = .fullGPU
        } else if totalGB <= availableGB {
            strategy = .fullGPU
            warnings.append("Model uses >\(Int(totalGB / availableGB * 100))% of available RAM. Performance may degrade under memory pressure.")
        } else if totalGB <= availableGB * 2.0 {
            strategy = .swapAssisted
            warnings.append("Model exceeds RAM by \(Int((overcommit - 1) * 100))%. macOS swap will be used. Expect 2-4× slowdown.")
        } else if totalGB <= availableGB * 4.0 {
            strategy = .layerPartitioned
            warnings.append("Model is \(String(format: "%.1f", overcommit))× system RAM. Layer partitioning needed for usable performance.")
            warnings.append("GPU/CPU layer split is not yet available in MLX Swift. Falling back to swap-assisted mode.")
        } else {
            strategy = .tooLarge
            warnings.append("Model is \(String(format: "%.1f", overcommit))× system RAM. Not recommended for this machine.")
            warnings.append("Consider: distributed inference (exo), smaller quantization, or more RAM.")
        }

        // MoE-specific warnings
        if model.isMoE {
            if let total = model.numExperts, let active = model.numActiveExperts {
                warnings.append("MoE model: \(active) of \(total) experts active per token. SSD streaming possible for very large MoE models.")
            }
        }

        // Compute GPU layers (for Phase 2 readiness)
        let perLayerGB = weightGB / Double(model.numLayers)
        let kvPerLayerGB = kvGB / Double(model.numLayers)
        let perLayerTotal = (perLayerGB + kvPerLayerGB) * overheadFactor
        let maxGPULayers = perLayerTotal > 0 ? Int(availableGB / perLayerTotal) : model.numLayers
        let gpuLayers = min(model.numLayers, max(0, maxGPULayers))

        // Memory limit recommendations
        let memoryLimit: Int
        let cacheLimit: Int
        switch strategy {
        case .fullGPU:
            memoryLimit = Int(Double(system.recommendedWorkingSetBytes) * 1.5)
            // MLX's default cache limit is the whole working set. Prefill chunk
            // buffers change shape as the KV offset grows, so they are rarely
            // reused and the cache just keeps growing. On a 32 GB machine that
            // pushed macOS into swap by ~8K tokens. Give the cache half of what
            // is left after weights, KV and an 8 GB OS reserve, and never more
            // than the old default.
            let headroomGB = system.totalRAMGB - (weightGB + draftGB) - kvGB - 8.0
            let budget = Int(max(1.0, headroomGB / 2) * 1e9)
            cacheLimit = min(system.recommendedWorkingSetBytes, budget)
        case .swapAssisted:
            memoryLimit = 200 * 1024 * 1024 * 1024 // 200 GB sentinel to bypass MLX eval_impl spin loop (let macOS swap handle it)
            cacheLimit = 2 * 1024 * 1024 // 2MB — let OS manage caching
        case .layerPartitioned:
            memoryLimit = Int(availableGB * 0.85 * 1e9)
            cacheLimit = 2 * 1024 * 1024
        case .tooLarge:
            memoryLimit = Int(availableGB * 0.85 * 1e9)
            cacheLimit = 0
        }

        // Estimate speed (rough heuristic)
        let estimatedSpeed: Double
        switch strategy {
        case .fullGPU:
            // Rough: smaller models faster. 7B ≈ 50 tok/s, 70B ≈ 15 tok/s at Q4
            estimatedSpeed = max(5, 100 / max(1, weightGB / 2))
        case .swapAssisted:
            let baseSpeed = max(5, 100 / max(1, weightGB / 2))
            estimatedSpeed = baseSpeed / min(4, overcommit * 1.5)
        case .layerPartitioned:
            // GPU layers at full speed, CPU layers at ~1/6 speed
            let gpuFrac = Double(gpuLayers) / Double(model.numLayers)
            let cpuFrac = 1.0 - gpuFrac
            let baseSpeed = max(5, 100 / max(1, weightGB / 2))
            estimatedSpeed = baseSpeed * gpuFrac + (baseSpeed / 6) * cpuFrac
        case .tooLarge:
            estimatedSpeed = 1.0
        }

        return PartitionPlan(
            strategy: strategy,
            weightMemoryGB: weightGB,
            kvCacheMemoryGB: kvGB,
            totalRequiredGB: totalGB,
            systemRAMGB: system.totalRAMGB,
            availableRAMGB: availableGB,
            overcommitRatio: overcommit,
            recommendedGPULayers: gpuLayers,
            totalLayers: model.numLayers,
            recommendedMemoryLimit: memoryLimit,
            recommendedCacheLimit: cacheLimit,
            estimatedTokensPerSec: estimatedSpeed,
            warnings: warnings,
            gpuLayers: gpuLayers  // Initially same as recommended; updated after actual partitioning
        )
    }

    // MARK: Reporting

    /// Print a formatted memory analysis report to stdout.
    static func printReport(plan: PartitionPlan, model: ModelProfile, system: SystemProfile) {
        let separator = String(repeating: "═", count: 60)
        let thinSep = String(repeating: "─", count: 56)

        print("╔\(separator)╗")
        print("║  SwiftLM Model Memory Analysis\(String(repeating: " ", count: 25))║")
        print("╠\(separator)╣")

        // Model info
        print("║\(String(repeating: " ", count: 60))║")
        printLine("Model:", model.modelId)
        printLine("Type:", "\(model.modelType)\(model.isMoE ? " (MoE)" : " (dense)")")
        printLine("Layers:", "\(model.numLayers)")
        printLine("Params:", "~\(String(format: "%.0f", model.estimatedParamsB))B")
        printLine("Quant:", "\(model.quantBits)-bit")
        if model.isMoE, let total = model.numExperts, let active = model.numActiveExperts {
            printLine("Experts:", "\(active) active / \(total) total per layer")
        }

        // Memory requirements
        print("║\(String(repeating: " ", count: 60))║")
        print("║  \(thinSep)  ║")
        print("║  Memory Requirements\(String(repeating: " ", count: 39))║")
        print("║  \(thinSep)  ║")
        printLine("Weight files:", String(format: "%.1f GB", plan.weightMemoryGB))
        printLine("KV cache:", String(format: "%.1f GB", plan.kvCacheMemoryGB))
        printLine("Overhead (~20%):", String(format: "%.1f GB", plan.weightMemoryGB * 0.2))
        printLine("Total required:", String(format: "%.1f GB", plan.totalRequiredGB))

        // System resources
        print("║\(String(repeating: " ", count: 60))║")
        print("║  \(thinSep)  ║")
        print("║  System Resources\(String(repeating: " ", count: 42))║")
        print("║  \(thinSep)  ║")
        printLine("Total RAM:", String(format: "%.1f GB", system.totalRAMGB))
        printLine("Available:", String(format: "%.1f GB", plan.availableRAMGB) + "  (after OS reservation)")
        printLine("GPU:", system.gpuArchitecture)

        // Partition plan
        print("║\(String(repeating: " ", count: 60))║")
        print("║  \(thinSep)  ║")
        print("║  Partition Plan\(String(repeating: " ", count: 44))║")
        print("║  \(thinSep)  ║")
        printLine("Strategy:", "\(plan.strategy.emoji)  \(plan.strategy.displayName)")
        printLine("Overcommit:", String(format: "%.2f×", plan.overcommitRatio) +
                  (plan.overcommitRatio > 1 ? " (model is \(Int((plan.overcommitRatio - 1) * 100))% larger than RAM)" : " (fits)"))
        printLine("GPU layers:", "\(plan.recommendedGPULayers)/\(plan.totalLayers)")
        printLine("Est. speed:", String(format: "~%.0f tok/s", plan.estimatedTokensPerSec))

        // Warnings
        if !plan.warnings.isEmpty {
            print("║\(String(repeating: " ", count: 60))║")
            print("║  \(thinSep)  ║")
            print("║  Notes\(String(repeating: " ", count: 53))║")
            print("║  \(thinSep)  ║")
            for warning in plan.warnings {
                // Word-wrap warnings to fit in the box
                let maxLen = 54
                var remaining = warning
                while !remaining.isEmpty {
                    let line: String
                    if remaining.count <= maxLen {
                        line = remaining
                        remaining = ""
                    } else {
                        let cutIdx = remaining.index(remaining.startIndex, offsetBy: maxLen)
                        if let spaceIdx = remaining[..<cutIdx].lastIndex(of: " ") {
                            line = String(remaining[..<spaceIdx])
                            remaining = String(remaining[remaining.index(after: spaceIdx)...])
                        } else {
                            line = String(remaining.prefix(maxLen))
                            remaining = String(remaining.dropFirst(maxLen))
                        }
                    }
                    let pad = String(repeating: " ", count: max(0, 56 - line.count))
                    print("║  • \(line)\(pad)║")
                }
            }
        }

        print("║\(String(repeating: " ", count: 60))║")
        print("╚\(separator)╝")
    }

    private static func printLine(_ label: String, _ value: String) {
        let labelPad = String(repeating: " ", count: max(0, 18 - label.count))
        let totalContent = "  \(label)\(labelPad)\(value)"
        let rightPad = String(repeating: " ", count: max(0, 60 - totalContent.count))
        print("║\(totalContent)\(rightPad)║")
    }
}
