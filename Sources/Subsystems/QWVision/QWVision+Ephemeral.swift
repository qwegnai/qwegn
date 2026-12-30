// QWVision+Ephemeral.swift — Vision backend protocol, reference adapter, and
// prompt-scoped on-demand residency controller (0 B steady-state text RAM).

import Foundation
import QWCore
import QWHAL
import QWQuant

/// Unified vision-tower contract: C19 patch slab in, merged visual tokens out.
public protocol QWVisionBackend: Sendable {
    func encode(patches: [Float], grid: QWVisionGridPlan,
                bins: QWVisionRef.InterpBins, posIds: [Int32]) async throws -> [Float]
    /// Prepares vision residency for the upcoming prompt: loads on demand when
    /// `hasImages == true` and unloads resident weights when `hasImages == false`.
    func prepareForPrompt(hasImages: Bool) throws
    /// Dynamically loads or unloads the vision tower weights in memory without restarting the LLM.
    func setVisionLoaded(_ loaded: Bool) throws
    /// Releases transiently loaded vision weights while preserving non-resident on-demand availability.
    func unloadTransient()
    /// True when vision tower weights are currently resident in memory.
    var isLoaded: Bool { get }
    /// True when vision tower weights are configured to stay resident across prompts.
    var keepResident: Bool { get }
    /// True when on-demand vision loading is permitted for image turns.
    var allowOnDemand: Bool { get }
    /// True when the backend is permitted to serve image requests (resident, loaded, or on-demand).
    var isVisionEnabled: Bool { get }
    /// Config-sourced vision tower geometry served by this backend.
    var visionConfig: QWVisionConfig { get }
}

extension QWVisionBackend {
    public func prepareForPrompt(hasImages: Bool) throws {}
    public func setVisionLoaded(_ loaded: Bool) throws {}
    public func unloadTransient() {}
    public var isLoaded: Bool { true }
    public var keepResident: Bool { isLoaded }
    public var allowOnDemand: Bool { true }
    public var isVisionEnabled: Bool { isLoaded || keepResident || allowOnDemand }
    public var visionConfig: QWVisionConfig { .qwen3VLReference }
}

extension QWVisionWeights {
    /// Total bytes occupied by the widened fp32 vision tower arrays in RAM.
    public var residentBytes: Int {
        var blockFloats: Int = 0
        for b in blocks {
            blockFloats += b.norm1G.count + b.norm1B.count
            blockFloats += b.norm2G.count + b.norm2B.count
            blockFloats += b.qkvW.count + b.qkvB.count
            blockFloats += b.projW.count + b.projB.count
            blockFloats += b.l1W.count + b.l1B.count
            blockFloats += b.l2W.count + b.l2B.count
        }
        var topFloats: Int = posEmbed.count + patchW.count
        topFloats += patchB.count + mergerGamma.count
        topFloats += mergerBeta.count + invFreq.count
        topFloats += fc1W.count + fc1B.count
        topFloats += fc2W.count + fc2B.count
        return (blockFloats + topFloats) * MemoryLayout<Float>.stride
    }
}

/// Prompt-scoped on-demand vision backend: unloaded by default (0 B resident),
/// loaded once when a prompt has images, and unloaded when a subsequent prompt has no images.
public final class QWVisionOnDemandBackend: QWVisionBackend, @unchecked Sendable {
    public enum Source: Sendable {
        case pack(String)
        case directory(String)
        case custom(@Sendable () throws -> QWVisionWeights)
    }

    public let source: Source
    public let estimatedOnDemandBytes: UInt64
    public let availableMemoryProvider: (@Sendable () -> Int?)?
    public let osReserveBytes: UInt64
    private static let onDemandScratchHeadroomBytes: UInt64 = 256 * 1_048_576
    private static let minGuardedFootprintBytes: UInt64 = 128 * 1_048_576

    /// Returns currently available memory via the injected provider (honoring explicit `nil`) or host admission.
    public func currentAvailableMemoryBytes() -> Int? {
        if let provider = availableMemoryProvider {
            return provider()
        }
        return QWAdmission.reclaimableMemoryBytes()
    }
    private let lock = NSLock()
    private let preferredHal: QWHal?
    private var resolvedConfig: QWVisionConfig
    private var metalBackend: QWVisionMetalBackend?
    private var residentWeights: QWVisionWeights?
    private var fallbackRef: QWVisionMetalBackend.CPURef?
    private var keepResidentFlag: Bool = false
    private var allowOnDemandFlag: Bool = true

    public var visionConfig: QWVisionConfig {
        lock.withLock { resolvedConfig }
    }

    public var isLoaded: Bool {
        lock.withLock {
            metalBackend != nil || residentWeights != nil || fallbackRef != nil
        }
    }

    public var keepResident: Bool {
        lock.withLock { keepResidentFlag }
    }

    public var allowOnDemand: Bool {
        lock.withLock { allowOnDemandFlag }
    }

    public var isVisionEnabled: Bool {
        lock.withLock {
            keepResidentFlag || allowOnDemandFlag || metalBackend != nil
                || residentWeights != nil || fallbackRef != nil
        }
    }

    public var residentBytes: Int {
        lock.withLock {
            (metalBackend?.residentBytes ?? 0)
                + (residentWeights?.residentBytes ?? 0)
                + (fallbackRef?.residentBytes ?? 0)
        }
    }

    public init(
        source: Source,
        keepResident: Bool = false,
        allowOnDemand: Bool = true,
        hal: QWHal? = nil,
        estimatedOnDemandBytes: UInt64? = nil,
        availableMemoryProvider: (@Sendable () -> Int?)? = nil,
        osReserveBytes: UInt64 = 8 * 1_073_741_824
    ) throws {
        self.source = source
        self.preferredHal = hal
        self.availableMemoryProvider = availableMemoryProvider
        self.osReserveBytes = osReserveBytes
        self.keepResidentFlag = keepResident
        self.allowOnDemandFlag = allowOnDemand
        switch source {
        case .pack(let packPath):
            let ck = try QWVisionCheckpoint(pack: packPath)
            let estWeights = ck.estimatedWeightBytes
            try Self.validate(checkpoint: ck)
            self.resolvedConfig = ck.config
            self.estimatedOnDemandBytes = estimatedOnDemandBytes
                ?? (estWeights &+ Self.onDemandScratchHeadroomBytes)
        case .directory(let dir):
            let ck = try QWVisionCheckpoint(dir: dir)
            let estWeights = ck.estimatedWeightBytes
            try Self.validate(checkpoint: ck)
            self.resolvedConfig = ck.config
            self.estimatedOnDemandBytes = estimatedOnDemandBytes
                ?? (estWeights &+ Self.onDemandScratchHeadroomBytes)
        case .custom:
            self.resolvedConfig = .qwen3VLReference
            self.estimatedOnDemandBytes = estimatedOnDemandBytes ?? 0
        }
        if keepResident {
            try loadResidentLocked()
        }
    }

    /// Resolves a model path (`.qwp` pack or `.safetensors` directory/file) into an on-demand backend.
    public convenience init(
        modelPath: String,
        keepResident: Bool = false,
        allowOnDemand: Bool = true,
        hal: QWHal? = nil,
        estimatedOnDemandBytes: UInt64? = nil,
        availableMemoryProvider: (@Sendable () -> Int?)? = nil,
        osReserveBytes: UInt64 = 8 * 1_073_741_824
    ) throws {
        let url = URL(fileURLWithPath: modelPath)
        let root = QWModelRoot(url: url)
        switch root.kind {
        case .qwp1:
            try self.init(
                source: .pack(root.weights.path),
                keepResident: keepResident, allowOnDemand: allowOnDemand, hal: hal,
                estimatedOnDemandBytes: estimatedOnDemandBytes,
                availableMemoryProvider: availableMemoryProvider, osReserveBytes: osReserveBytes
            )
        case .safetensorsSingle, .safetensorsSharded:
            let dir = root.weights.hasDirectoryPath
                ? root.weights.path
                : root.weights.deletingLastPathComponent().path
            try self.init(
                source: .directory(dir),
                keepResident: keepResident, allowOnDemand: allowOnDemand, hal: hal,
                estimatedOnDemandBytes: estimatedOnDemandBytes,
                availableMemoryProvider: availableMemoryProvider, osReserveBytes: osReserveBytes
            )
        case .coreAIModel, nil:
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: modelPath, isDirectory: &isDir), isDir.boolValue {
                try self.init(
                    source: .directory(modelPath),
                    keepResident: keepResident, allowOnDemand: allowOnDemand, hal: hal,
                    estimatedOnDemandBytes: estimatedOnDemandBytes,
                    availableMemoryProvider: availableMemoryProvider, osReserveBytes: osReserveBytes
                )
            } else {
                try self.init(
                    source: .pack(modelPath),
                    keepResident: keepResident, allowOnDemand: allowOnDemand, hal: hal,
                    estimatedOnDemandBytes: estimatedOnDemandBytes,
                    availableMemoryProvider: availableMemoryProvider, osReserveBytes: osReserveBytes
                )
            }
        }
    }

    /// True when the checkpoint at `modelPath` carries valid vision tower weights.
    public static func hasVisionWeights(modelPath: String) -> Bool {
        (try? QWVisionOnDemandBackend(modelPath: modelPath)) != nil
    }

    private static func shouldUseMetal(hal: QWHal?) -> Bool {
        if let hal {
            return !hal.caps.name.localizedCaseInsensitiveContains("paravirtual")
        }
        if ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" {
            return false
        }
        guard let caps = QWDeviceCaps.current else { return false }
        return !caps.name.localizedCaseInsensitiveContains("paravirtual")
    }

    private static func validate(checkpoint ck: QWVisionCheckpoint) throws {
        defer { ck.releaseBacking() }
        let cfg = ck.config
        let validPos = cfg.architecture == .lfm3VL || cfg.architecture == .pixtral
            || cfg.architecture == .museGlimmer || cfg.architecture == .deepseekV41 || cfg.architecture == .hyV4
            || (cfg.numPosEmbeds > 0 && cfg.posSide * cfg.posSide == cfg.numPosEmbeds)
        guard cfg.dim > 0, cfg.heads > 0, cfg.kvHeads > 0, cfg.heads % cfg.kvHeads == 0,
              cfg.headDim * cfg.heads == cfg.dim, validPos else {
            throw QWVisionError.badLayout("vision config incomplete or invalid")
        }
        if cfg.architecture == .lfm3VL {
            guard ck.has("patchifier.weight") || ck.has("patch_embed.proj.weight") || ck.has("embeddings.patch_embedding.weight"),
                  ck.has("blocks.0.norm1.weight") || ck.has("blocks.0.layer_norm1.weight") || ck.has("blocks.0.operator_norm.weight")
                      || ck.has("layers.0.norm1.weight") || ck.has("layers.0.operator_norm.weight"),
                  ck.has("merger.linear_fc1.weight"),
                  ck.has("merger.linear_fc2.weight") else {
                throw QWVisionError.missingTensor("lfm3_vl vision tensors missing")
            }
            return
        }
        if cfg.architecture == .siglip2 {
            guard ck.has("embeddings.patch_embedding.weight"),
                  ck.has("embeddings.position_embedding.weight") || ck.has("embeddings.position_embedding"),
                  ck.has("encoder.layers.0.layer_norm1.weight") || ck.has("layers.0.layer_norm1.weight") else {
                throw QWVisionError.missingTensor("siglip2 vision tensors missing")
            }
            return
        }
        if cfg.architecture == .pixtral {
            guard ck.has("patch_conv.weight"),
                  ck.has("ln_pre.weight"),
                  ck.has("transformer.layers.0.attention_norm.weight"),
                  ck.has("patch_merger.merging_layer.weight"),
                  ck.has("vision_language_adapter.w_in.weight") else {
                throw QWVisionError.missingTensor("pixtral vision tensors missing")
            }
            return
        }
        if cfg.architecture == .museGlimmer {
            guard ck.has("patch_embedder.patch_embedding.weight") || ck.has("patch_embedding.weight"),
                  ck.has("patch_embedder.position_embedding_table.weight") || ck.has("position_embedding_table.weight"),
                  ck.has("ln_pre.weight"),
                  ck.has("ln_post.weight"),
                  ck.has("layers.0.norm1.weight"),
                  ck.has("vision_adapter.fc1.weight"),
                  ck.has("vision_projection.weight") else {
                throw QWVisionError.missingTensor("muse_glimmer vision tensors missing")
            }
            return
        }
        if cfg.architecture == .hyV4 {
            guard ck.has("embeddings.patch_embedding.weight"),
                  ck.has("layers.0.input_layernorm.weight") else {
                throw QWVisionError.missingTensor("hy_v4 vision tensors missing")
            }
            return
        }
        if cfg.architecture == .deepseekV41 {
            guard ck.has("patch_embed.proj.weight"),
                  ck.has("norm.weight"),
                  ck.has("blocks.0.norm1.weight"),
                  ck.has("aligner.w1.weight"),
                  ck.has("aligner.w2.weight"),
                  ck.has("image_start"),
                  ck.has("image_end"),
                  ck.has("image_newline") else {
                throw QWVisionError.missingTensor("deepseek_v41 vision tensors missing")
            }
            return
        }
        if cfg.architecture == .inkling2 {
            guard ck.has("embeddings.patch_embedding.weight"),
                  ck.has("embeddings.position_embedding"),
                  ck.has("embeddings.class_embedding"),
                  ck.has("embeddings.cls_position_embedding"),
                  ck.has("pre_layernorm.weight"),
                  ck.has("layers.0.layernorm_before.weight"),
                  ck.has("proj_in.weight"),
                  ck.has("proj_out.weight") else {
                throw QWVisionError.missingTensor("inkling2 vision tensors missing")
            }
            return
        }
        guard ck.shape("pos_embed.weight") == [cfg.numPosEmbeds, cfg.dim] else {
            throw QWVisionError.missingTensor("pos_embed.weight")
        }
        let pw = ck.shape("patch_embed.proj.weight")
        let baseShape = [cfg.dim, 3, cfg.temporal, cfg.patch, cfg.patch]
        let legacyShape = [cfg.dim, cfg.temporal, cfg.patch, cfg.patch, 3]
        guard pw == baseShape || pw == legacyShape else {
            throw QWVisionError.badLayout("patch_embed.proj.weight \(pw.debugDescription) invalid")
        }
        guard ck.has("blocks.0.norm1.weight"),
              ck.has("merger.norm.weight"),
              ck.has("merger.norm.bias"),
              ck.has("merger.linear_fc1.weight"),
              ck.has("merger.linear_fc2.weight") else {
            throw QWVisionError.missingTensor("vision blocks/merger missing")
        }
    }

    private func openCheckpointLocked() throws -> QWVisionCheckpoint {
        switch source {
        case .pack(let packPath): return try QWVisionCheckpoint(pack: packPath)
        case .directory(let dir): return try QWVisionCheckpoint(dir: dir)
        case .custom: throw QWVisionError.badLayout("custom builder unsupported for \(resolvedConfig.architecture)")
        }
    }

    private func makeFallbackRefLocked(from ck: QWVisionCheckpoint) throws -> QWVisionMetalBackend.CPURef {
        switch ck.config.architecture {
        case .qwen3VL: return .qwen3VL(QWVisionRef(weights: try QWVisionWeights(checkpoint: ck)))
        case .inkling2: return .inkling2(QWInkling2VisionRef(weights: try QWInkling2VisionWeights(checkpoint: ck)))
        case .lfm3VL: return .lfm3VL(QWLFM3VisionRef(weights: try QWLFM3VisionWeights(checkpoint: ck)))
        case .siglip2: return .siglip2(QWSigLIP2VisionRef(weights: try QWSigLIP2VisionWeights(checkpoint: ck)))
        case .pixtral: return .pixtral(QWPixtralVisionRef(weights: try QWPixtralVisionWeights(checkpoint: ck)))
        case .museGlimmer: return .museGlimmer(QWMuseGlimmerVisionRef(weights: try QWMuseGlimmerVisionWeights(checkpoint: ck)))
        case .deepseekV41: return .deepseekV41(QWDeepSeekV41VisionRef(weights: try QWDeepSeekV41VisionWeights(checkpoint: ck)))
        case .hyV4: return .hyV4(QWHyV4VisionRef(weights: try QWHyV4VisionWeights(checkpoint: ck)))
        }
    }

    private func loadResidentLocked() throws {
        if metalBackend != nil || residentWeights != nil || fallbackRef != nil {
            return
        }
        if !keepResidentFlag && estimatedOnDemandBytes >= Self.minGuardedFootprintBytes {
            if let rawAvail = currentAvailableMemoryBytes() {
                let avail = UInt64(max(0, rawAvail))
                let required = estimatedOnDemandBytes &+ osReserveBytes
                if avail < required {
                    throw QWVisionError.insufficientMemoryForOnDemandVision(
                        requiredBytes: required,
                        availableBytes: avail
                    )
                }
            }
        }
        let forceCPU = ProcessInfo.processInfo.environment["QWG_VISION_CPU"] == "1"
        let canTryMetal = !forceCPU && Self.shouldUseMetal(hal: preferredHal)
        switch source {
        case .pack, .directory:
            let ck = try openCheckpointLocked()
            resolvedConfig = ck.config
            if canTryMetal {
                do {
                    metalBackend = try QWVisionMetalBackend(checkpoint: ck, hal: preferredHal)
                    return
                } catch is QWHalError {}
            }
            fallbackRef = try makeFallbackRefLocked(from: ck)
        case .custom(let builder):
            let loaded = try builder()
            resolvedConfig = loaded.config
            if canTryMetal {
                do {
                    metalBackend = try QWVisionMetalBackend(weights: loaded, hal: preferredHal)
                    return
                } catch is QWHalError {}
            }
            residentWeights = loaded
        }
    }

    private func unloadLocked() {
        metalBackend = nil
        residentWeights = nil
        fallbackRef = nil
    }

    public func setVisionLoaded(_ loaded: Bool) throws {
        try lock.withLock {
            keepResidentFlag = loaded
            if loaded {
                try loadResidentLocked()
            } else {
                unloadLocked()
            }
        }
    }

    public func prepareForPrompt(hasImages: Bool) throws {
        try lock.withLock {
            if hasImages {
                guard keepResidentFlag || allowOnDemandFlag || metalBackend != nil
                        || residentWeights != nil || fallbackRef != nil else {
                    throw QWVisionError.badLayout(
                        "Vision tower is disabled in Model Settings (enable 'Load Vision Tower' in Settings → Model)"
                    )
                }
                try loadResidentLocked()
            } else if !keepResidentFlag {
                unloadLocked()
            } else {
                metalBackend?.releaseScratch()
            }
        }
    }

    /// Releases transiently loaded vision weights when resident pinning (`keepResident`) is off.
    public func unloadTransient() {
        lock.withLock {
            guard !keepResidentFlag else { return }
            unloadLocked()
        }
    }

    public func unload() {
        lock.withLock {
            keepResidentFlag = false
            unloadLocked()
        }
    }

    public func encodeSync(
        patches: [Float],
        grid: QWVisionGridPlan,
        bins: QWVisionRef.InterpBins,
        posIds: [Int32]
    ) throws -> [Float] {
        enum EngineSelection {
            case metal(QWVisionMetalBackend)
            case cpu(QWVisionWeights)
            case ref(QWVisionMetalBackend.CPURef)
        }
        let selection: EngineSelection = try lock.withLock {
            guard keepResidentFlag || allowOnDemandFlag || metalBackend != nil
                    || residentWeights != nil || fallbackRef != nil else {
                throw QWVisionError.badLayout(
                    "Vision tower is disabled in Model Settings (enable 'Load Vision Tower' in Settings → Model)"
                )
            }
            try loadResidentLocked()
            if let metal = metalBackend { return .metal(metal) }
            if let ref = fallbackRef { return .ref(ref) }
            guard let weights = residentWeights else {
                throw QWVisionError.badLayout("Vision weights failed to load")
            }
            return .cpu(weights)
        }
        switch selection {
        case .metal(let metal):
            return try metal.encodeSync(patches: patches, grid: grid, bins: bins, posIds: posIds)
        case .cpu(let weights):
            return QWVisionRef(weights: weights).encode(patches: patches, plan: grid, bins: bins, posIds: posIds)
        case .ref(let ref):
            return ref.encode(patches: patches, grid: grid, bins: bins, posIds: posIds)
        }
    }

    public func encode(
        patches: [Float],
        grid: QWVisionGridPlan,
        bins: QWVisionRef.InterpBins,
        posIds: [Int32]
    ) async throws -> [Float] {
        try encodeSync(patches: patches, grid: grid, bins: bins, posIds: posIds)
    }
}
