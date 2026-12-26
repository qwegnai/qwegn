// QWVisionMetal.swift — Unified Metal FP16/NAX ViT backend across all 4
// vision architectures with compact UMA weights and lazy per-grid scratch.
import Accelerate
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public final class QWVisionMetalBackend: QWVisionBackend, @unchecked Sendable {
    struct BlockTensors: Sendable {
        let norm1G: QWTensorValue, norm1B: QWTensorValue
        let qkvW: QWTensorValue, qkvB: QWTensorValue
        let projW: QWTensorValue, projB: QWTensorValue
        let norm2G: QWTensorValue, norm2B: QWTensorValue
        let l1W: QWTensorValue, l1B: QWTensorValue
        let l2W: QWTensorValue, l2B: QWTensorValue
    }

    struct MetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let posEmbed: QWTensorValue
        let patchW: QWTensorValue
        let patchB: QWTensorValue
        let blocks: [BlockTensors]
        let mergerG: QWTensorValue
        let mergerB: QWTensorValue
        let fc1W: QWTensorValue
        let fc1B: QWTensorValue
        let fc2W: QWTensorValue
        let fc2B: QWTensorValue
        let invFreq: QWTensorValue
        let fc1Mid: Int
        let fc2Out: Int
    }

    enum PackedTower: @unchecked Sendable {
        case qwen3VL(MetalWeights)
        case siglip2(SigLIP2MetalWeights)
        case inkling2(Inkling2MetalWeights)
        case lfm3VL(LFM3MetalWeights)
        case pixtral(PixtralMetalWeights)
        case museGlimmer(MuseGlimmerMetalWeights)
        case deepseekV41(DeepSeekV41MetalWeights)
        case hyV4(HyV4MetalWeights)

        var bufferLength: Int {
            switch self {
            case .qwen3VL(let w): return w.buffer.length
            case .siglip2(let w): return w.buffer.length
            case .inkling2(let w): return w.buffer.length
            case .lfm3VL(let w): return w.buffer.length
            case .pixtral(let w): return w.buffer.length
            case .museGlimmer(let w): return w.buffer.length
            case .deepseekV41(let w): return w.buffer.length
            case .hyV4(let w): return w.buffer.length
            }
        }
    }

    public enum CPURef: @unchecked Sendable {
        case qwen3VL(QWVisionRef)
        case siglip2(QWSigLIP2VisionRef)
        case inkling2(QWInkling2VisionRef)
        case lfm3VL(QWLFM3VisionRef)
        case pixtral(QWPixtralVisionRef)
        case museGlimmer(QWMuseGlimmerVisionRef)
        case deepseekV41(QWDeepSeekV41VisionRef)
        case hyV4(QWHyV4VisionRef)

        public var residentBytes: Int {
            switch self {
            case .qwen3VL(let r): return r.w.residentBytes
            case .siglip2(let r): return r.w.residentBytes
            case .inkling2(let r): return r.w.residentBytes
            case .lfm3VL(let r): return r.w.residentBytes
            case .pixtral(let r): return r.w.residentBytes
            case .museGlimmer(let r): return r.w.residentBytes
            case .deepseekV41(let r): return r.w.residentBytes
            case .hyV4(let r): return r.w.residentBytes
            }
        }

        public func encode(
            patches: [Float],
            grid: QWVisionGridPlan,
            bins: QWVisionRef.InterpBins,
            posIds: [Int32]
        ) -> [Float] {
            switch self {
            case .qwen3VL(let r): return r.encode(patches: patches, plan: grid, bins: bins, posIds: posIds)
            case .siglip2(let r): return r.encode(patches: patches, plan: grid, bins: bins)
            case .inkling2(let r): return r.encode(patches: patches, plan: grid, bins: bins, posIds: posIds)
            case .lfm3VL(let r): return r.encode(patches: patches, plan: grid, posIds: posIds)
            case .pixtral(let r): return r.encode(patches: patches, plan: grid, posIds: posIds)
            case .museGlimmer(let r): return r.encode(patches: patches, plan: grid, posIds: posIds)
            case .deepseekV41(let r): return r.encode(patches: patches, plan: grid, posIds: posIds)
            case .hyV4(let r): return r.encode(patches: patches, plan: grid, posIds: posIds, bins: bins)
            }
        }
    }

    struct Pipelines: @unchecked Sendable {
        let gemm: any MTLComputePipelineState
        let gemmNax: (any MTLComputePipelineState)?
        let posEmbed: any MTLComputePipelineState
        let layernorm: any MTLComputePipelineState
        let rmsnorm: any MTLComputePipelineState
        let ropeQkv: any MTLComputePipelineState
        let ropeQkvEx: any MTLComputePipelineState
        let flashAttn: any MTLComputePipelineState
        let flashAttnGqa: any MTLComputePipelineState
        let flashAttnNax: (any MTLComputePipelineState)?
        let geluTanh: any MTLComputePipelineState
        let geluErf: any MTLComputePipelineState
        let prependCls: any MTLComputePipelineState
        let layerScaleAdd: any MTLComputePipelineState
        let swiglu: any MTLComputePipelineState
        let conv2dScatter: any MTLComputePipelineState
        let conv2dGather: any MTLComputePipelineState
        let patchMerge: any MTLComputePipelineState
    }

    private let lock = NSLock()
    let config: QWVisionConfig
    private let fc2Out: Int
    let hal: QWHal?
    let pipelines: Pipelines?
    private var tower: PackedTower?
    private var scratchBuffer: (any MTLBuffer)?
    private var cpuRef: CPURef?
    private var keepResidentFlag: Bool

    public var visionConfig: QWVisionConfig { config }
    public var isLoaded: Bool { lock.withLock { tower != nil || cpuRef != nil } }
    public var keepResident: Bool { lock.withLock { keepResidentFlag } }
    public var allowOnDemand: Bool { false }
    public var isVisionEnabled: Bool { isLoaded }

    public var residentBytes: Int {
        lock.withLock {
            if let tower { return tower.bufferLength + (scratchBuffer?.length ?? 0) }
            return cpuRef?.residentBytes ?? 0
        }
    }

    public init(weights w: QWVisionWeights, hal: QWHal? = nil, keepResident: Bool = true) throws {
        self.config = w.config
        self.fc2Out = w.fc2Out
        self.keepResidentFlag = keepResident
        if ProcessInfo.processInfo.environment["QWG_VISION_CPU"] == "1" {
            self.hal = hal
            self.pipelines = nil
            self.cpuRef = .qwen3VL(QWVisionRef(weights: w))
            return
        }
        let resolvedHal = try hal ?? Self.createHal(config: w.config, packDir: w.ck.dir)
        self.hal = resolvedHal
        self.pipelines = try Self.loadPipelines(hal: resolvedHal)
        self.tower = .qwen3VL(try Self.packFromWeights(w, device: resolvedHal.device))
    }

    public init(weights w: QWSigLIP2VisionWeights, hal: QWHal? = nil, keepResident: Bool = true) throws {
        self.config = w.config
        self.fc2Out = w.outDim
        self.keepResidentFlag = keepResident
        if ProcessInfo.processInfo.environment["QWG_VISION_CPU"] == "1" {
            self.hal = hal
            self.pipelines = nil
            self.cpuRef = .siglip2(QWSigLIP2VisionRef(weights: w))
            return
        }
        let resolvedHal = try hal ?? Self.createHal(config: w.config, packDir: nil)
        self.hal = resolvedHal
        self.pipelines = try Self.loadPipelines(hal: resolvedHal)
        self.tower = .siglip2(try Self.packSigLIP2(w, device: resolvedHal.device))
    }

    public init(weights w: QWInkling2VisionWeights, hal: QWHal? = nil, keepResident: Bool = true) throws {
        self.config = w.config
        self.fc2Out = w.outDim
        self.keepResidentFlag = keepResident
        if ProcessInfo.processInfo.environment["QWG_VISION_CPU"] == "1" {
            self.hal = hal
            self.pipelines = nil
            self.cpuRef = .inkling2(QWInkling2VisionRef(weights: w))
            return
        }
        let resolvedHal = try hal ?? Self.createHal(config: w.config, packDir: nil)
        self.hal = resolvedHal
        self.pipelines = try Self.loadPipelines(hal: resolvedHal)
        self.tower = .inkling2(try Self.packInkling2(w, device: resolvedHal.device))
    }

    public init(weights w: QWLFM3VisionWeights, hal: QWHal? = nil, keepResident: Bool = true) throws {
        self.config = w.config
        self.fc2Out = w.outDim
        self.keepResidentFlag = keepResident
        if ProcessInfo.processInfo.environment["QWG_VISION_CPU"] == "1" {
            self.hal = hal
            self.pipelines = nil
            self.cpuRef = .lfm3VL(QWLFM3VisionRef(weights: w))
            return
        }
        let resolvedHal = try hal ?? Self.createHal(config: w.config, packDir: nil)
        self.hal = resolvedHal
        self.pipelines = try Self.loadPipelines(hal: resolvedHal)
        self.tower = .lfm3VL(try Self.packLFM3(w, device: resolvedHal.device))
    }

    public init(checkpoint ck: QWVisionCheckpoint, hal: QWHal? = nil, keepResident: Bool = true) throws {
        let cfg = ck.config
        self.config = cfg
        self.keepResidentFlag = keepResident
        let useCPU = ProcessInfo.processInfo.environment["QWG_VISION_CPU"] == "1"
        switch cfg.architecture {
        case .qwen3VL:
            let resolvedOut = QWVisionWeights.resolveFc2Out(in: ck, config: cfg)
            self.fc2Out = resolvedOut
            if useCPU {
                self.hal = hal; self.pipelines = nil
                self.cpuRef = .qwen3VL(QWVisionRef(weights: try QWVisionWeights(checkpoint: ck)))
                return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal
            self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .qwen3VL(try Self.packFromCheckpoint(ck, fc2Out: resolvedOut, device: resolvedHal.device))
        case .siglip2:
            let sw = try QWSigLIP2VisionWeights(checkpoint: ck)
            self.fc2Out = sw.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .siglip2(QWSigLIP2VisionRef(weights: sw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .siglip2(try Self.packSigLIP2(sw, device: resolvedHal.device))
        case .inkling2:
            let iw = try QWInkling2VisionWeights(checkpoint: ck)
            self.fc2Out = iw.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .inkling2(QWInkling2VisionRef(weights: iw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .inkling2(try Self.packInkling2(iw, device: resolvedHal.device))
        case .lfm3VL:
            let lw = try QWLFM3VisionWeights(checkpoint: ck)
            self.fc2Out = lw.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .lfm3VL(QWLFM3VisionRef(weights: lw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .lfm3VL(try Self.packLFM3(lw, device: resolvedHal.device))
        case .pixtral:
            let pw = try QWPixtralVisionWeights(checkpoint: ck)
            self.fc2Out = pw.config.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .pixtral(QWPixtralVisionRef(weights: pw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .pixtral(try Self.packPixtral(pw, device: resolvedHal.device))
        case .museGlimmer:
            let mw = try QWMuseGlimmerVisionWeights(checkpoint: ck)
            self.fc2Out = mw.config.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .museGlimmer(QWMuseGlimmerVisionRef(weights: mw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .museGlimmer(try Self.packMuseGlimmer(mw, device: resolvedHal.device))
        case .deepseekV41:
            let dw = try QWDeepSeekV41VisionWeights(checkpoint: ck)
            self.fc2Out = dw.config.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .deepseekV41(QWDeepSeekV41VisionRef(weights: dw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .deepseekV41(try Self.packDeepSeekV41(dw, device: resolvedHal.device))
        case .hyV4:
            let hw = try QWHyV4VisionWeights(checkpoint: ck)
            self.fc2Out = hw.config.outDim
            if useCPU {
                self.hal = hal; self.pipelines = nil; self.cpuRef = .hyV4(QWHyV4VisionRef(weights: hw)); return
            }
            let resolvedHal = try hal ?? Self.createHal(config: cfg, packDir: ck.dir)
            self.hal = resolvedHal; self.pipelines = try Self.loadPipelines(hal: resolvedHal)
            self.tower = .hyV4(try Self.packHyV4(hw, device: resolvedHal.device))
        }
        ck.releaseBacking()
    }

    public func prepareForPrompt(hasImages: Bool) throws {
        lock.withLock {
            if !hasImages {
                scratchBuffer = nil
                if !keepResidentFlag {
                    tower = nil
                    cpuRef = nil
                }
            }
        }
    }

    public func setVisionLoaded(_ loaded: Bool) throws {
        lock.withLock {
            keepResidentFlag = loaded
            if !loaded {
                scratchBuffer = nil
                tower = nil
                cpuRef = nil
            }
        }
    }

    public func releaseScratch() {
        lock.withLock { scratchBuffer = nil }
    }

    public func encode(
        patches: [Float],
        grid: QWVisionGridPlan,
        bins: QWVisionRef.InterpBins,
        posIds: [Int32]
    ) async throws -> [Float] {
        try encodeSync(patches: patches, grid: grid, bins: bins, posIds: posIds)
    }

    public func encodeSync(
        patches: [Float],
        grid: QWVisionGridPlan,
        bins: QWVisionRef.InterpBins,
        posIds: [Int32]
    ) throws -> [Float] {
        if let ref = lock.withLock({ cpuRef }) {
            return ref.encode(patches: patches, grid: grid, bins: bins, posIds: posIds)
        }
        return try lock.withLock {
            guard let hal, let pipelines, let tower else {
                throw QWVisionError.badLayout("QWVisionMetalBackend is unloaded")
            }
            switch tower {
            case .qwen3VL(let w):
                var cu = [Int32](repeating: 0, count: grid.thw.t + 1)
                for f in 0..<grid.thw.t { cu[f + 1] = cu[f] + Int32(grid.frameLen) }
                return try runMetalEncodeLocked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, nPatch: grid.nPatch, nToken: grid.nToken,
                    cuSeqlens: cu, bins: bins, posIds: posIds
                )
            case .siglip2(let w):
                return try runSigLIP2Locked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, bins: bins
                )
            case .inkling2(let w):
                return try runInkling2Locked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, bins: bins, posIds: posIds
                )
            case .lfm3VL(let w):
                return try runLFM3Locked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, posIds: posIds
                )
            case .pixtral(let w):
                return try runPixtralLocked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, posIds: posIds
                )
            case .museGlimmer(let w):
                return try runMuseGlimmerLocked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, posIds: posIds
                )
            case .deepseekV41(let w):
                return try runDeepSeekV41Locked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, posIds: posIds
                )
            case .hyV4(let w):
                return try runHyV4Locked(
                    hal: hal, pipelines: pipelines, w: w,
                    patches: patches, grid: grid, posIds: posIds, bins: bins
                )
            }
        }
    }

    func ensureScratchLocked(device: any MTLDevice, totalBytes: Int) throws -> QWMRegion {
        if let existing = scratchBuffer, existing.length >= totalBytes {
            return QWMRegion(buffer: existing, base: 0, length: existing.length)
        }
        scratchBuffer = nil
        guard let buf = device.makeBuffer(length: max(256, totalBytes), options: .storageModeShared) else {
            throw QWHalError.noDevice
        }
        scratchBuffer = buf
        return QWMRegion(buffer: buf, base: 0, length: buf.length)
    }

    private func runMetalEncodeLocked(
        hal: QWHal, pipelines: Pipelines, w: MetalWeights,
        patches: [Float], nPatch: Int, nToken: Int,
        cuSeqlens: [Int32], bins: QWVisionRef.InterpBins, posIds: [Int32]
    ) throws -> [Float] {
        let cfg = config
        let d = cfg.dim, qkvD = cfg.qkvDim, mlp = cfg.mlpInner
        let merged = cfg.merged, fc1Mid = w.fc1Mid, outD = w.fc2Out, pc = cfg.patchChannels
        let workACount = max(nPatch * max(qkvD, mlp), nToken * fc1Mid)
        let outCount = nToken * outD
        let totalScratch =
            qwAlignUp(nPatch * pc * 2) + qwAlignUp(nPatch * 4 * 4) + qwAlignUp(nPatch * 4 * 4) +
            qwAlignUp(nPatch * 2 * 4) + qwAlignUp(cuSeqlens.count * 4) + qwAlignUp(nPatch * d * 2) +
            qwAlignUp(nPatch * d * 2) + qwAlignUp(workACount * 2) + qwAlignUp(nPatch * d * 2) +
            qwAlignUp(outCount * 2)

        let region = try ensureScratchLocked(device: hal.device, totalBytes: totalScratch)
        let sub = QWSubAllocator(region: region)
        let patchesT = try sub.allocate(QWTensorShape([nPatch * pc], .f16))
        let binsIdxT = try sub.allocate(QWTensorShape([nPatch * 4], .i32))
        let binsWgtT = try sub.allocate(QWTensorShape([nPatch * 4], .f32))
        let posIdsT = try sub.allocate(QWTensorShape([nPatch * 2], .i32))
        let cuT = try sub.allocate(QWTensorShape([cuSeqlens.count], .i32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let outT = try sub.allocate(QWTensorShape([outCount], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(bins.idx, into: binsIdxT)
        Self.writePODArray(bins.wgt, into: binsWgtT)
        Self.writePODArray(posIds, into: posIdsT)
        Self.writePODArray(cuSeqlens, into: cuT)

        let maxSegLen = zip(cuSeqlens, cuSeqlens.dropFirst()).reduce(0) { max($0, max(0, Int($1.1 - $1.0))) }
        let attnScale = Float(1.0 / Double(cfg.headDim).squareRoot())
        guard let (cb, enc) = hal.begin() else { throw QWHalError.noDevice }

        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchW,
                   bias: w.patchB, residual: nil, y: sT, m: nPatch, n: d, k: pc)
        encodePosEmbed(enc, pso: pipelines.posEmbed, s: sT, posEmbed: w.posEmbed,
                       binsIdx: binsIdxT, binsWgt: binsWgtT, nPatch: nPatch, dim: d, numPos: cfg.numPosEmbeds)

        for blk in w.blocks {
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: blk.norm1G, beta: blk.norm1B,
                            out: normedT, rows: nPatch, dim: d, eps: cfg.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.qkvW,
                       bias: blk.qkvB, residual: nil, y: workAT, m: nPatch, n: qkvD, k: d)
            encodeRoPE(enc, pso: pipelines.ropeQkv, qkv: workAT, posIds: posIdsT, invFreq: w.invFreq,
                       nPatch: nPatch, heads: cfg.heads, headDim: cfg.headDim,
                       dim: d, invFreqCount: cfg.invFreqCount)
            encodeFlashAttn(enc, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax,
                            qkv: workAT, out: attnOutT, cuSeqlens: cuT, numSegs: cuSeqlens.count - 1,
                            maxSegLen: maxSegLen, heads: cfg.heads, headDim: cfg.headDim, dim: d, scale: attnScale)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: blk.projW,
                       bias: blk.projB, residual: sT, y: sT, m: nPatch, n: d, k: d)
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: blk.norm2G, beta: blk.norm2B,
                            out: normedT, rows: nPatch, dim: d, eps: cfg.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.l1W,
                       bias: blk.l1B, residual: nil, y: workAT, m: nPatch, n: mlp, k: d)
            encodeGelu(enc, pso: pipelines.geluTanh, x: workAT, count: nPatch * mlp)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: blk.l2W,
                       bias: blk.l2B, residual: sT, y: sT, m: nPatch, n: d, k: mlp)
        }

        encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: w.mergerG, beta: w.mergerB,
                        out: normedT, rows: nPatch, dim: d, eps: cfg.eps)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: w.fc1W,
                   bias: w.fc1B, residual: nil, y: workAT, m: nToken, n: fc1Mid, k: merged)
        encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nToken * fc1Mid)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.fc2W,
                   bias: w.fc2B, residual: nil, y: outT, m: nToken, n: outD, k: fc1Mid)

        hal.end(cb, enc)
        cb.waitUntilCompleted()
        if let err = cb.error { throw err }
        return Self.readF16(from: outT, count: outCount)
    }

    private static func createHal(config: QWVisionConfig, packDir: String?) throws -> QWHal {
        let geom: QWModelGeometry
        if let dir = packDir, let loaded = try? QWModelGeometry.load(packPath: dir) {
            geom = loaded
        } else {
            let desc = QWModelDescriptor(
                family: .qwen38Dense, modelType: "qwen3_5", capabilities: [.vision],
                hidden: max(64, config.outDim), vocab: 256, denseIntermediate: max(64, config.mlpInner),
                numLayers: 1, layerTypes: ["full_attention"], fullAttentionInterval: 1,
                rmsEps: config.eps, maxPositionEmbeddings: 4096,
                qHeads: max(1, config.heads), kvHeads: max(1, config.kvHeads), headDim: max(8, config.headDim),
                attnOutputGate: false, partialRotaryFactor: 1.0, ropeTheta: config.ropeTheta,
                indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
                indexerBudget: nil, indexerCompressRatio: nil,
                numExperts: nil, expertsPerTok: nil, moeIntermediate: nil,
                sharedExpertIntermediate: nil, expertGateType: nil, hcCount: nil, hcLowrank: nil,
                gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
                pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
                ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
                makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
                mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 0,
                visDepth: config.depth, visHidden: config.dim, visHeads: config.heads,
                visIntermediate: config.mlpInner, visPatch: config.patch,
                visTemporal: config.temporal, visMerge: config.merge,
                visPosEmbeds: config.numPosEmbeds, visOut: config.outDim,
                imageTokenId: config.imageTokenId, videoTokenId: config.videoTokenId
            )
            geom = QWModelGeometry(descriptor: desc)
        }
        do {
            return try QWHal(geometry: geom, weightBasis: .rotated)
        } catch QWHalError.metallibBasisMismatch {
            return try QWHal(geometry: geom, weightBasis: .standard)
        }
    }

    public static func requiredPipelineSpecs(halCaps: QWDeviceCaps) -> [QWHalPipelineSpec] {
        var names = [
            "qwg_vis_gemm_f16", "qwg_vis_pos_embed_f16", "qwg_vis_layernorm_f16",
            "qwg_vis_rmsnorm_f16", "qwg_vis_rope_qkv_f16", "qwg_vis_rope_qkv_ex_f16",
            "qwg_vis_flash_attn_f16", "qwg_vis_flash_attn_gqa_f16", "qwg_vis_gelu_tanh_f16",
            "qwg_vis_gelu_erf_f16", "qwg_vis_prepend_cls_f16", "qwg_vis_layerscale_add_f16",
            "qwg_vis_swiglu_f16", "qwg_vis_conv2d_scatter_f16", "qwg_vis_conv2d_gather_f16",
            "qwg_vis_patch_merge_f16",
        ]
        if halCaps.isMetal4TensorCapable {
            names.append(contentsOf: ["qwg_vis_gemm_nax_f16", "qwg_vis_flash_attn_nax_f16"])
        }
        return names.map { QWHalPipelineSpec(name: $0) }
    }

    private static func loadPipelines(hal: QWHal) throws -> Pipelines {
        let useNax = hal.caps.isMetal4TensorCapable
        return Pipelines(
            gemm: try hal.pipeline("qwg_vis_gemm_f16"),
            gemmNax: useNax ? (try? hal.pipeline("qwg_vis_gemm_nax_f16")) : nil,
            posEmbed: try hal.pipeline("qwg_vis_pos_embed_f16"),
            layernorm: try hal.pipeline("qwg_vis_layernorm_f16"),
            rmsnorm: try hal.pipeline("qwg_vis_rmsnorm_f16"),
            ropeQkv: try hal.pipeline("qwg_vis_rope_qkv_f16"),
            ropeQkvEx: try hal.pipeline("qwg_vis_rope_qkv_ex_f16"),
            flashAttn: try hal.pipeline("qwg_vis_flash_attn_f16"),
            flashAttnGqa: try hal.pipeline("qwg_vis_flash_attn_gqa_f16"),
            flashAttnNax: useNax ? (try? hal.pipeline("qwg_vis_flash_attn_nax_f16")) : nil,
            geluTanh: try hal.pipeline("qwg_vis_gelu_tanh_f16"),
            geluErf: try hal.pipeline("qwg_vis_gelu_erf_f16"),
            prependCls: try hal.pipeline("qwg_vis_prepend_cls_f16"),
            layerScaleAdd: try hal.pipeline("qwg_vis_layerscale_add_f16"),
            swiglu: try hal.pipeline("qwg_vis_swiglu_f16"),
            conv2dScatter: try hal.pipeline("qwg_vis_conv2d_scatter_f16"),
            conv2dGather: try hal.pipeline("qwg_vis_conv2d_gather_f16"),
            patchMerge: try hal.pipeline("qwg_vis_patch_merge_f16")
        )
    }
}
