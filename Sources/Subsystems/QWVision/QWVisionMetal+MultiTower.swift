// QWVisionMetal+MultiTower.swift — Unified Metal packing and execution for
// SigLIP2, Inkling-2, and LFM3-VL vision towers across Apple7-Apple10+.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWVisionMetalBackend {
    struct SigLIP2BlockTensors: Sendable {
        let ln1G: QWTensorValue, ln1B: QWTensorValue
        let ln2G: QWTensorValue, ln2B: QWTensorValue
        let qkvW: QWTensorValue, qkvB: QWTensorValue?
        let outW: QWTensorValue, outB: QWTensorValue?
        let fc1W: QWTensorValue, fc1B: QWTensorValue?
        let fc2W: QWTensorValue, fc2B: QWTensorValue?
    }

    struct SigLIP2MetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchW: QWTensorValue, patchB: QWTensorValue?
        let posEmbed: QWTensorValue
        let layers: [SigLIP2BlockTensors]
        let postNormG: QWTensorValue?, postNormB: QWTensorValue?
        let projNormG: QWTensorValue?, projNormB: QWTensorValue?
        let projNormPreMerge: Bool
        let fc1W: QWTensorValue?, fc1B: QWTensorValue?
        let fc2W: QWTensorValue?, fc2B: QWTensorValue?
        let projMid: Int, outDim: Int
    }

    struct Inkling2BlockTensors: Sendable {
        let lnBeforeG: QWTensorValue, lnBeforeB: QWTensorValue
        let lnAfterG: QWTensorValue, lnAfterB: QWTensorValue
        let lambda1: QWTensorValue, lambda2: QWTensorValue
        let qkvW: QWTensorValue, qkvB: QWTensorValue
        let outW: QWTensorValue, outB: QWTensorValue
        let fc1W: QWTensorValue, fc1B: QWTensorValue
        let fc2W: QWTensorValue, fc2B: QWTensorValue
    }

    struct Inkling2MetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchW: QWTensorValue, posEmbed: QWTensorValue
        let classEmbed: QWTensorValue, clsPosEmbed: QWTensorValue
        let preNormG: QWTensorValue, preNormB: QWTensorValue
        let layers: [Inkling2BlockTensors]
        let projInW: QWTensorValue, projInB: QWTensorValue?
        let projOutW: QWTensorValue, projOutB: QWTensorValue?
        let invFreq: QWTensorValue
        let projectionHidden: Int, outDim: Int
    }

    struct LFM3BlockTensors: Sendable {
        enum Kind: Sendable {
            case conv(inProjW: QWTensorValue?, inProjB: QWTensorValue?,
                      convW: QWTensorValue, convB: QWTensorValue?,
                      outProjW: QWTensorValue, outProjB: QWTensorValue?, kSize: Int)
            case attention(qkvW: QWTensorValue, qkvB: QWTensorValue?,
                           outW: QWTensorValue, outB: QWTensorValue?,
                           qNormW: QWTensorValue?, kNormW: QWTensorValue?)
        }
        enum MLP: Sendable {
            case gelu(fc1W: QWTensorValue, fc1B: QWTensorValue?, fc2W: QWTensorValue, fc2B: QWTensorValue?)
            case swiglu(w1: QWTensorValue, w2: QWTensorValue, w3: QWTensorValue)
        }
        let norm1G: QWTensorValue, norm1B: QWTensorValue?
        let norm2G: QWTensorValue, norm2B: QWTensorValue?
        let kind: Kind
        let mlp: MLP
    }

    struct LFM3MetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchW: QWTensorValue, patchB: QWTensorValue?, embeddingNormW: QWTensorValue?
        let blocks: [LFM3BlockTensors]
        let projNormG: QWTensorValue?, projNormB: QWTensorValue?, projNormPreMerge: Bool
        let fc1W: QWTensorValue, fc1B: QWTensorValue?, fc2W: QWTensorValue, fc2B: QWTensorValue?
        let invFreq: QWTensorValue
        let projMid: Int, outDim: Int, hasSwiGLU: Bool
    }

    private static func fusedBias(_ b0: [Float]?, _ b1: [Float]?, _ b2: [Float]?, d0: Int, d1: Int) -> [Float]? {
        guard b0 != nil || b1 != nil || b2 != nil else { return nil }
        return concatF32(
            b0 ?? [Float](repeating: 0, count: d0),
            b1 ?? [Float](repeating: 0, count: d1),
            b2 ?? [Float](repeating: 0, count: d1)
        )
    }

    private static func allocateSharedSub(device: any MTLDevice, totalBytes: Int) throws -> (any MTLBuffer, QWSubAllocator) {
        guard let buf = device.makeBuffer(length: max(256, totalBytes), options: .storageModeShared) else {
            throw QWHalError.noDevice
        }
        return (buf, QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: buf.length)))
    }

    // MARK: - Pack SigLIP2 / Inkling-2 / LFM3-VL

    static func packSigLIP2(_ w: QWSigLIP2VisionWeights, device: any MTLDevice) throws -> SigLIP2MetalWeights {
        let d = w.config.dim, mlp = w.config.mlpInner, pc = w.config.patchChannels, merged = w.config.merged
        var bytes = qwAlignUp(d * pc * 2) + (w.patchB != nil ? qwAlignUp(d * 2) : 0) + qwAlignUp(w.posEmbed.count * 2)
        bytes += w.layers.count * (
            qwAlignUp(d * 2) * 5 + qwAlignUp(3 * d * d * 2) + qwAlignUp(3 * d * 2) +
            qwAlignUp(d * d * 2) + qwAlignUp(mlp * d * 2) * 2 + qwAlignUp(mlp * 2) + qwAlignUp(d * 2) * 2
        )
        bytes += (w.postNormG != nil ? qwAlignUp(d * 2) * 2 : 0)
        bytes += (w.projNormG != nil ? qwAlignUp(w.projNormG!.count * 2) * 2 : 0)
        bytes += (w.fc1W != nil ? qwAlignUp(w.projMid * merged * 2) + qwAlignUp(w.projMid * 2)
                                  + qwAlignUp(w.outDim * w.projMid * 2) + qwAlignUp(w.outDim * 2) : 0)
        let (buf, sub) = try allocateSharedSub(device: device, totalBytes: bytes)

        func opt(_ data: [Float]?, _ count: Int) throws -> QWTensorValue? {
            guard let data else { return nil }
            return try uploadF16(data, expectedCount: count, sub: sub)
        }

        let patchWT = try uploadF16(w.patchW, expectedCount: d * pc, sub: sub)
        let patchBT = try opt(w.patchB, d)
        let posT = try uploadF16(w.posEmbed, expectedCount: w.posEmbed.count, sub: sub)
        let layers: [SigLIP2BlockTensors] = try w.layers.map { l in
            let qkvB = fusedBias(l.qB, l.kB, l.vB, d0: d, d1: d)
            return SigLIP2BlockTensors(
                ln1G: try uploadF16(l.ln1G, expectedCount: d, sub: sub),
                ln1B: try uploadF16(l.ln1B, expectedCount: d, sub: sub),
                ln2G: try uploadF16(l.ln2G, expectedCount: d, sub: sub),
                ln2B: try uploadF16(l.ln2B, expectedCount: d, sub: sub),
                qkvW: try uploadF16(concatF32(l.qW, l.kW, l.vW), expectedCount: 3 * d * d, sub: sub),
                qkvB: try opt(qkvB, 3 * d),
                outW: try uploadF16(l.outW, expectedCount: d * d, sub: sub),
                outB: try opt(l.outB, d),
                fc1W: try uploadF16(l.fc1W, expectedCount: mlp * d, sub: sub),
                fc1B: try opt(l.fc1B, mlp),
                fc2W: try uploadF16(l.fc2W, expectedCount: d * mlp, sub: sub),
                fc2B: try opt(l.fc2B, d)
            )
        }
        let pnG = try opt(w.postNormG, d), pnB = try opt(w.postNormB, d)
        let mnG = try w.projNormG.map { try uploadF16($0, expectedCount: $0.count, sub: sub) }
        let mnB = try w.projNormB.map { try uploadF16($0, expectedCount: $0.count, sub: sub) }
        let fc1WT = try opt(w.fc1W, w.projMid * merged), fc1BT = try opt(w.fc1B, w.projMid)
        let fc2WT = try opt(w.fc2W, w.outDim * w.projMid), fc2BT = try opt(w.fc2B, w.outDim)
        return SigLIP2MetalWeights(
            buffer: buf, patchW: patchWT, patchB: patchBT, posEmbed: posT, layers: layers,
            postNormG: pnG, postNormB: pnB, projNormG: mnG, projNormB: mnB,
            projNormPreMerge: w.projNormPreMerge, fc1W: fc1WT, fc1B: fc1BT, fc2W: fc2WT, fc2B: fc2BT,
            projMid: w.projMid, outDim: w.outDim
        )
    }

    static func packInkling2(_ w: QWInkling2VisionWeights, device: any MTLDevice) throws -> Inkling2MetalWeights {
        let d = w.config.dim, mlp = w.config.mlpInner, pc = w.config.patchChannels
        let merged = w.config.merged, projH = w.projectionHidden, outD = w.outDim
        var bytes = qwAlignUp(d * pc * 2) + qwAlignUp(w.posEmbed.count * 2) + qwAlignUp(d * 2) * 4
        bytes += w.layers.count * (
            qwAlignUp(d * 2) * 8 + qwAlignUp(3 * d * d * 2) + qwAlignUp(3 * d * 2) +
            qwAlignUp(d * d * 2) + qwAlignUp(mlp * d * 2) * 2 + qwAlignUp(mlp * 2)
        )
        bytes += qwAlignUp(projH * merged * 2) + qwAlignUp(projH * 2) + qwAlignUp(outD * projH * 2) + qwAlignUp(outD * 2)
        bytes += qwAlignUp(w.invFreq.count * 4)
        let (buf, sub) = try allocateSharedSub(device: device, totalBytes: bytes)

        let patchWT = try uploadF16(w.patchW, expectedCount: d * pc, sub: sub)
        let posT = try uploadF16(w.posEmbed, expectedCount: w.posEmbed.count, sub: sub)
        let clsT = try uploadF16(w.classEmbed, expectedCount: d, sub: sub)
        let clsPosT = try uploadF16(w.clsPosEmbed, expectedCount: d, sub: sub)
        let preG = try uploadF16(w.preNormG, expectedCount: d, sub: sub)
        let preB = try uploadF16(w.preNormB, expectedCount: d, sub: sub)
        let layers: [Inkling2BlockTensors] = try w.layers.map { l in
            Inkling2BlockTensors(
                lnBeforeG: try uploadF16(l.lnBeforeG, expectedCount: d, sub: sub),
                lnBeforeB: try uploadF16(l.lnBeforeB, expectedCount: d, sub: sub),
                lnAfterG: try uploadF16(l.lnAfterG, expectedCount: d, sub: sub),
                lnAfterB: try uploadF16(l.lnAfterB, expectedCount: d, sub: sub),
                lambda1: try uploadF16(l.lambda1, expectedCount: d, sub: sub),
                lambda2: try uploadF16(l.lambda2, expectedCount: d, sub: sub),
                qkvW: try uploadF16(concatF32(l.qW, l.kW, l.vW), expectedCount: 3 * d * d, sub: sub),
                qkvB: try uploadF16(concatF32(l.qB, l.kB, l.vB), expectedCount: 3 * d, sub: sub),
                outW: try uploadF16(l.outW, expectedCount: d * d, sub: sub),
                outB: try uploadF16(l.outB, expectedCount: d, sub: sub),
                fc1W: try uploadF16(l.fc1W, expectedCount: mlp * d, sub: sub),
                fc1B: try uploadF16(l.fc1B, expectedCount: mlp, sub: sub),
                fc2W: try uploadF16(l.fc2W, expectedCount: d * mlp, sub: sub),
                fc2B: try uploadF16(l.fc2B, expectedCount: d, sub: sub)
            )
        }
        let projInWT = try uploadF16(w.projInW, expectedCount: projH * merged, sub: sub)
        let projInBT = try w.projInB.map { try uploadF16($0, expectedCount: projH, sub: sub) }
        let projOutWT = try uploadF16(w.projOutW, expectedCount: outD * projH, sub: sub)
        let projOutBT = try w.projOutB.map { try uploadF16($0, expectedCount: outD, sub: sub) }
        let invFreqT = try sub.allocate(QWTensorShape([w.invFreq.count], .f32))
        writePODArray(w.invFreq, into: invFreqT)
        return Inkling2MetalWeights(
            buffer: buf, patchW: patchWT, posEmbed: posT, classEmbed: clsT, clsPosEmbed: clsPosT,
            preNormG: preG, preNormB: preB, layers: layers,
            projInW: projInWT, projInB: projInBT, projOutW: projOutWT, projOutB: projOutBT,
            invFreq: invFreqT, projectionHidden: projH, outDim: outD
        )
    }

    static func packLFM3(_ w: QWLFM3VisionWeights, device: any MTLDevice) throws -> LFM3MetalWeights {
        let cfg = w.config, d = cfg.dim, kvDim = cfg.kvHeads * cfg.headDim
        let mlp = cfg.mlpInner, pc = cfg.patchChannels, merged = cfg.merged
        let qkvStride = d + 2 * kvDim
        let invCount = max(1, (cfg.headDim / 2) / 2)
        let spatialDim = max(2, cfg.headDim / 2)
        let invFreq = (0..<invCount).map { Float(1.0 / pow(cfg.ropeTheta, Double(2 * $0) / Double(spatialDim))) }

        var bytes = qwAlignUp(d * pc * 2) + qwAlignUp(d * 2) * 2 + qwAlignUp(invFreq.count * 4)
        bytes += (w.projNormG != nil ? qwAlignUp(w.projNormG!.count * 2) * 2 : 0)
        bytes += qwAlignUp(w.projMid * merged * 2) + qwAlignUp(w.projMid * 2) + qwAlignUp(w.outDim * w.projMid * 2) + qwAlignUp(w.outDim * 2)
        for blk in w.blocks {
            bytes += qwAlignUp(d * 2) * 4
            switch blk.kind {
            case .conv(_, _, let cw, _, _, _, _):
                bytes += qwAlignUp(3 * d * d * 2) + qwAlignUp(3 * d * 2) + qwAlignUp(cw.count * 2) + qwAlignUp(d * d * 2) + qwAlignUp(d * 2) * 2
            case .attention:
                bytes += qwAlignUp(qkvStride * d * 2) + qwAlignUp(qkvStride * 2) + qwAlignUp(d * d * 2) + qwAlignUp(d * 2) + qwAlignUp(cfg.headDim * 2) * 2
            }
            bytes += qwAlignUp(mlp * d * 2) * 3 + qwAlignUp(mlp * 2) + qwAlignUp(d * 2)
        }
        let (buf, sub) = try allocateSharedSub(device: device, totalBytes: bytes)

        func opt(_ data: [Float]?, _ count: Int) throws -> QWTensorValue? {
            guard let data else { return nil }
            return try uploadF16(data, expectedCount: count, sub: sub)
        }

        let patchWT = try uploadF16(w.patchW, expectedCount: d * pc, sub: sub)
        let patchBT = try opt(w.patchB, d)
        let embNT = try opt(w.embeddingNormW, d)
        var hasSwiGLU = false
        var blocks: [LFM3BlockTensors] = []
        blocks.reserveCapacity(w.blocks.count)
        for blk in w.blocks {
            let n1G = try uploadF16(blk.norm1G, expectedCount: d, sub: sub), n1B = try opt(blk.norm1B, d)
            let n2G = try uploadF16(blk.norm2G, expectedCount: d, sub: sub), n2B = try opt(blk.norm2B, d)
            let kindT: LFM3BlockTensors.Kind
            switch blk.kind {
            case .conv(let inW, let inB, let cw, let cb, let ow, let ob, let kSize):
                kindT = .conv(
                    inProjW: try opt(inW, 3 * d * d), inProjB: try opt(inB, 3 * d),
                    convW: try uploadF16(cw, expectedCount: d * kSize * kSize, sub: sub), convB: try opt(cb, d),
                    outProjW: try uploadF16(ow, expectedCount: d * d, sub: sub), outProjB: try opt(ob, d), kSize: kSize
                )
            case .attention(let qW, let qB, let kW, let kB, let vW, let vB, let oW, let oB, let qNW, let kNW):
                let qkvB = fusedBias(qB, kB, vB, d0: d, d1: kvDim)
                kindT = .attention(
                    qkvW: try uploadF16(concatF32(qW, kW, vW), expectedCount: qkvStride * d, sub: sub),
                    qkvB: try opt(qkvB, qkvStride),
                    outW: try uploadF16(oW, expectedCount: d * d, sub: sub), outB: try opt(oB, d),
                    qNormW: try opt(qNW, cfg.headDim), kNormW: try opt(kNW, cfg.headDim)
                )
            }
            let mlpT: LFM3BlockTensors.MLP
            switch blk.mlp {
            case .gelu(let fc1W, let fc1B, let fc2W, let fc2B):
                mlpT = .gelu(
                    fc1W: try uploadF16(fc1W, expectedCount: mlp * d, sub: sub), fc1B: try opt(fc1B, mlp),
                    fc2W: try uploadF16(fc2W, expectedCount: d * mlp, sub: sub), fc2B: try opt(fc2B, d)
                )
            case .swiglu(let w1, let w2, let w3):
                hasSwiGLU = true
                mlpT = .swiglu(
                    w1: try uploadF16(w1, expectedCount: mlp * d, sub: sub),
                    w2: try uploadF16(w2, expectedCount: d * mlp, sub: sub),
                    w3: try uploadF16(w3, expectedCount: mlp * d, sub: sub)
                )
            }
            blocks.append(LFM3BlockTensors(norm1G: n1G, norm1B: n1B, norm2G: n2G, norm2B: n2B, kind: kindT, mlp: mlpT))
        }
        let pnG = try w.projNormG.map { try uploadF16($0, expectedCount: $0.count, sub: sub) }
        let pnB = try w.projNormB.map { try uploadF16($0, expectedCount: $0.count, sub: sub) }
        let fc1WT = try uploadF16(w.fc1W, expectedCount: w.projMid * merged, sub: sub), fc1BT = try opt(w.fc1B, w.projMid)
        let fc2WT = try uploadF16(w.fc2W, expectedCount: w.outDim * w.projMid, sub: sub), fc2BT = try opt(w.fc2B, w.outDim)
        let invFreqT = try sub.allocate(QWTensorShape([invFreq.count], .f32))
        writePODArray(invFreq, into: invFreqT)
        return LFM3MetalWeights(
            buffer: buf, patchW: patchWT, patchB: patchBT, embeddingNormW: embNT,
            blocks: blocks, projNormG: pnG, projNormB: pnB, projNormPreMerge: w.projNormPreMerge,
            fc1W: fc1WT, fc1B: fc1BT, fc2W: fc2WT, fc2B: fc2BT, invFreq: invFreqT,
            projMid: w.projMid, outDim: w.outDim, hasSwiGLU: hasSwiGLU
        )
    }

    // MARK: - Forward Execution (SigLIP2 / Inkling-2 / LFM3-VL)

    func runSigLIP2Locked(
        hal: QWHal, pipelines: Pipelines, w: SigLIP2MetalWeights,
        patches: [Float], grid: QWVisionGridPlan, bins: QWVisionRef.InterpBins
    ) throws -> [Float] {
        let c = config, d = c.dim, nPatch = grid.nPatch, nToken = grid.nToken
        guard nPatch > 0, nToken > 0 else { return [] }
        let workACount = max(nPatch * max(3 * d, c.mlpInner), nToken * w.projMid)
        let outCount = w.fc1W != nil ? (nToken * w.outDim) : (nPatch * d)
        let total = qwAlignUp(patches.count * 2) + qwAlignUp(nPatch * 4 * 4) * 2 + qwAlignUp(8) +
            qwAlignUp(nPatch * d * 2) * 3 + qwAlignUp(workACount * 2) + qwAlignUp(outCount * 2)
        let sub = QWSubAllocator(region: try ensureScratchLocked(device: hal.device, totalBytes: total))
        let patchesT = try sub.allocate(QWTensorShape([patches.count], .f16))
        let binsIdxT = try sub.allocate(QWTensorShape([nPatch * 4], .i32))
        let binsWgtT = try sub.allocate(QWTensorShape([nPatch * 4], .f32))
        let cuT = try sub.allocate(QWTensorShape([2], .i32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let outT = try sub.allocate(QWTensorShape([outCount], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(bins.idx, into: binsIdxT)
        Self.writePODArray(bins.wgt, into: binsWgtT)
        Self.writePODArray([Int32(0), Int32(nPatch)], into: cuT)

        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb, enc) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchW,
                   bias: w.patchB, residual: nil, y: sT, m: nPatch, n: d, k: c.patchChannels)
        encodePosEmbed(enc, pso: pipelines.posEmbed, s: sT, posEmbed: w.posEmbed, binsIdx: binsIdxT,
                       binsWgt: binsWgtT, nPatch: nPatch, dim: d, numPos: c.numPosEmbeds)
        for l in w.layers {
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: l.ln1G, beta: l.ln1B,
                            out: normedT, rows: nPatch, dim: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: l.qkvW,
                       bias: l.qkvB, residual: nil, y: workAT, m: nPatch, n: 3 * d, k: d)
            encodeFlashAttn(enc, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax, qkv: workAT,
                            out: attnOutT, cuSeqlens: cuT, numSegs: 1, maxSegLen: nPatch,
                            heads: c.heads, headDim: c.headDim, dim: d, scale: scale)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: l.outW,
                       bias: l.outB, residual: sT, y: sT, m: nPatch, n: d, k: d)
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: l.ln2G, beta: l.ln2B,
                            out: normedT, rows: nPatch, dim: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: l.fc1W,
                       bias: l.fc1B, residual: nil, y: workAT, m: nPatch, n: c.mlpInner, k: d)
            encodeGelu(enc, pso: pipelines.geluTanh, x: workAT, count: nPatch * c.mlpInner)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: l.fc2W,
                       bias: l.fc2B, residual: sT, y: sT, m: nPatch, n: d, k: c.mlpInner)
        }
        if let pg = w.postNormG, let pb = w.postNormB {
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: pg, beta: pb,
                            out: sT, rows: nPatch, dim: d, eps: c.eps)
        }
        if let ng = w.projNormG, let nb = w.projNormB {
            let (rows, dim) = w.projNormPreMerge ? (nPatch, d) : (nToken, c.merged)
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: ng, beta: nb,
                            out: sT, rows: rows, dim: dim, eps: c.eps)
        }
        if let fc1W = w.fc1W, let fc2W = w.fc2W {
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: sT, w: fc1W,
                       bias: w.fc1B, residual: nil, y: workAT, m: nToken, n: w.projMid, k: c.merged)
            encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nToken * w.projMid)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: fc2W,
                       bias: w.fc2B, residual: nil, y: outT, m: nToken, n: w.outDim, k: w.projMid)
            hal.end(cb, enc); cb.waitUntilCompleted()
            if let err = cb.error { throw err }
            return Self.readF16(from: outT, count: outCount)
        }
        hal.end(cb, enc); cb.waitUntilCompleted()
        if let err = cb.error { throw err }
        return Self.readF16(from: sT, count: outCount)
    }

    func runInkling2Locked(
        hal: QWHal, pipelines: Pipelines, w: Inkling2MetalWeights,
        patches: [Float], grid: QWVisionGridPlan, bins: QWVisionRef.InterpBins, posIds: [Int32]
    ) throws -> [Float] {
        let c = config, d = c.dim, nPatch = grid.nPatch, nToken = grid.nToken, nSeq = nPatch + 1
        guard nPatch > 0, nToken > 0 else { return [] }
        let workACount = max(nSeq * max(3 * d, c.mlpInner), nToken * w.projectionHidden)
        let outCount = nToken * w.outDim
        let total = qwAlignUp(patches.count * 2) + qwAlignUp(nPatch * 4 * 4) * 2 + qwAlignUp(nPatch * 2 * 4) +
            qwAlignUp(8) + qwAlignUp(nSeq * d * 2) * 3 + qwAlignUp(workACount * 2) + qwAlignUp(outCount * 2)
        let sub = QWSubAllocator(region: try ensureScratchLocked(device: hal.device, totalBytes: total))
        let patchesT = try sub.allocate(QWTensorShape([patches.count], .f16))
        let binsIdxT = try sub.allocate(QWTensorShape([nPatch * 4], .i32))
        let binsWgtT = try sub.allocate(QWTensorShape([nPatch * 4], .f32))
        let posIdsT = try sub.allocate(QWTensorShape([nPatch * 2], .i32))
        let cuT = try sub.allocate(QWTensorShape([2], .i32))
        let sT = try sub.allocate(QWTensorShape([nSeq * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nSeq * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nSeq * d], .f16))
        let outT = try sub.allocate(QWTensorShape([outCount], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(bins.idx, into: binsIdxT)
        Self.writePODArray(bins.wgt, into: binsWgtT)
        Self.writePODArray(posIds, into: posIdsT)
        Self.writePODArray([Int32(0), Int32(nSeq)], into: cuT)

        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb, enc) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchW,
                   bias: nil, residual: nil, y: normedT, m: nPatch, n: d, k: c.patchChannels)
        encodePosEmbed(enc, pso: pipelines.posEmbed, s: normedT, posEmbed: w.posEmbed, binsIdx: binsIdxT,
                       binsWgt: binsWgtT, nPatch: nPatch, dim: d, numPos: c.numPosEmbeds)
        encodePrependCls(enc, pso: pipelines.prependCls, patches: normedT, classEmbed: w.classEmbed,
                         clsPosEmbed: w.clsPosEmbed, dst: sT, nPatch: nPatch, dim: d)
        encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: w.preNormG, beta: w.preNormB,
                        out: sT, rows: nSeq, dim: d, eps: c.eps)
        for l in w.layers {
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: l.lnBeforeG, beta: l.lnBeforeB,
                            out: normedT, rows: nSeq, dim: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: l.qkvW,
                       bias: l.qkvB, residual: nil, y: workAT, m: nSeq, n: 3 * d, k: d)
            encodeRoPEEx(enc, pso: pipelines.ropeQkvEx, qkv: workAT, posIds: posIdsT, invFreq: w.invFreq,
                         nPatch: nPatch, heads: c.heads, kvHeads: c.heads, headDim: c.headDim,
                         invFreqCount: c.invFreqCount, rowOffset: 1, mode: 1)
            encodeFlashAttn(enc, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax, qkv: workAT,
                            out: attnOutT, cuSeqlens: cuT, numSegs: 1, maxSegLen: nSeq,
                            heads: c.heads, headDim: c.headDim, dim: d, scale: scale)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: l.outW,
                       bias: l.outB, residual: nil, y: normedT, m: nSeq, n: d, k: d)
            encodeLayerScaleAdd(enc, pso: pipelines.layerScaleAdd, dst: sT, branch: normedT,
                                scale: l.lambda1, rows: nSeq, dim: d)
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: l.lnAfterG, beta: l.lnAfterB,
                            out: normedT, rows: nSeq, dim: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: l.fc1W,
                       bias: l.fc1B, residual: nil, y: workAT, m: nSeq, n: c.mlpInner, k: d)
            encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nSeq * c.mlpInner)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: l.fc2W,
                       bias: l.fc2B, residual: nil, y: normedT, m: nSeq, n: d, k: c.mlpInner)
            encodeLayerScaleAdd(enc, pso: pipelines.layerScaleAdd, dst: sT, branch: normedT,
                                scale: l.lambda2, rows: nSeq, dim: d)
        }
        let noClsT = sT.slice(byteOffset: d * 2, count: nPatch * d)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: noClsT, w: w.projInW,
                   bias: w.projInB, residual: nil, y: workAT, m: nToken, n: w.projectionHidden, k: c.merged)
        encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nToken * w.projectionHidden)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.projOutW,
                   bias: w.projOutB, residual: nil, y: outT, m: nToken, n: w.outDim, k: w.projectionHidden)
        hal.end(cb, enc); cb.waitUntilCompleted()
        if let err = cb.error { throw err }
        return Self.readF16(from: outT, count: outCount)
    }

    private func encodeLFM3Norm(
        _ enc: any MTLComputeCommandEncoder, pipelines: Pipelines,
        x: QWTensorValue, gamma: QWTensorValue, beta: QWTensorValue?,
        out: QWTensorValue, rows: Int, dim: Int, eps: Float
    ) {
        if let beta {
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: x, gamma: gamma, beta: beta,
                            out: out, rows: rows, dim: dim, eps: eps)
        } else {
            encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: x, gamma: gamma, out: out,
                          rows: rows, heads: 1, headDim: dim, colOffset: 0, rowStride: dim, eps: eps)
        }
    }

    func runLFM3Locked(
        hal: QWHal, pipelines: Pipelines, w: LFM3MetalWeights,
        patches: [Float], grid: QWVisionGridPlan, posIds: [Int32]
    ) throws -> [Float] {
        let c = config, d = c.dim, kvDim = c.kvHeads * c.headDim, qkvStride = d + 2 * kvDim
        let nPatch = grid.nPatch, nToken = grid.nToken
        guard nPatch > 0, nToken > 0 else { return [] }
        let workACount = max(nPatch * max(qkvStride, max(3 * d, c.mlpInner)), nToken * w.projMid)
        let workBCount = max(nPatch * d, w.hasSwiGLU ? (nPatch * c.mlpInner) : 0)
        let outCount = nToken * w.outDim
        let total = qwAlignUp(patches.count * 2) + qwAlignUp(posIds.count * 4) + qwAlignUp(8) +
            qwAlignUp(nPatch * d * 2) * 3 + qwAlignUp(workACount * 2) + qwAlignUp(workBCount * 2) + qwAlignUp(outCount * 2)
        let sub = QWSubAllocator(region: try ensureScratchLocked(device: hal.device, totalBytes: total))
        let patchesT = try sub.allocate(QWTensorShape([patches.count], .f16))
        let posIdsT = try sub.allocate(QWTensorShape([posIds.count], .i32))
        let cuT = try sub.allocate(QWTensorShape([2], .i32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let workBT = try sub.allocate(QWTensorShape([workBCount], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let outT = try sub.allocate(QWTensorShape([outCount], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(posIds, into: posIdsT)
        Self.writePODArray([Int32(0), Int32(nPatch)], into: cuT)

        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb, enc) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchW,
                   bias: w.patchB, residual: nil, y: sT, m: nPatch, n: d, k: c.patchChannels)
        if let embNW = w.embeddingNormW {
            encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: sT, gamma: embNW, out: sT,
                          rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
        }
        for blk in w.blocks {
            encodeLFM3Norm(enc, pipelines: pipelines, x: sT, gamma: blk.norm1G, beta: blk.norm1B,
                           out: normedT, rows: nPatch, dim: d, eps: c.eps)
            switch blk.kind {
            case .conv(let inW, let inB, let cw, let cbW, let ow, let ob, let kSize):
                if let inW {
                    encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: inW,
                               bias: inB, residual: nil, y: workAT, m: nPatch, n: 3 * d, k: d)
                }
                encodeConv2d(enc, scatterPso: pipelines.conv2dScatter, gatherPso: pipelines.conv2dGather,
                             x: normedT, bcx: inW != nil ? workAT : nil, convW: cw, convB: cbW, posIds: posIdsT,
                             raster: workBT, out: attnOutT, nPatch: nPatch, gh: grid.thw.h, gw: grid.thw.w,
                             dim: d, kSize: kSize)
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: ow,
                           bias: ob, residual: sT, y: sT, m: nPatch, n: d, k: d)
            case .attention(let qkvW, let qkvB, let outW, let outB, let qNW, let kNW):
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: qkvW,
                           bias: qkvB, residual: nil, y: workAT, m: nPatch, n: qkvStride, k: d)
                if let qNW {
                    encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: workAT, gamma: qNW, out: workAT, rows: nPatch,
                                  heads: c.heads, headDim: c.headDim, colOffset: 0, rowStride: qkvStride, eps: c.eps)
                }
                if let kNW {
                    encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: workAT, gamma: kNW, out: workAT, rows: nPatch,
                                  heads: c.kvHeads, headDim: c.headDim, colOffset: d, rowStride: qkvStride, eps: c.eps)
                }
                encodeRoPEEx(enc, pso: pipelines.ropeQkvEx, qkv: workAT, posIds: posIdsT, invFreq: w.invFreq,
                             nPatch: nPatch, heads: c.heads, kvHeads: c.kvHeads, headDim: c.headDim,
                             invFreqCount: c.invFreqCount, rowOffset: 0, mode: 0)
                encodeFlashAttn(enc, pso: pipelines.flashAttnGqa, psoNax: pipelines.flashAttnNax, qkv: workAT,
                                out: attnOutT, cuSeqlens: cuT, numSegs: 1, maxSegLen: nPatch,
                                heads: c.heads, kvHeads: c.kvHeads, headDim: c.headDim, dim: d, scale: scale)
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: outW,
                           bias: outB, residual: sT, y: sT, m: nPatch, n: d, k: d)
            }
            encodeLFM3Norm(enc, pipelines: pipelines, x: sT, gamma: blk.norm2G, beta: blk.norm2B,
                           out: normedT, rows: nPatch, dim: d, eps: c.eps)
            switch blk.mlp {
            case .gelu(let fc1W, let fc1B, let fc2W, let fc2B):
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: fc1W,
                           bias: fc1B, residual: nil, y: workAT, m: nPatch, n: c.mlpInner, k: d)
                encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nPatch * c.mlpInner)
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: fc2W,
                           bias: fc2B, residual: sT, y: sT, m: nPatch, n: d, k: c.mlpInner)
            case .swiglu(let w1, let w2, let w3):
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: w1,
                           bias: nil, residual: nil, y: workAT, m: nPatch, n: c.mlpInner, k: d)
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: w3,
                           bias: nil, residual: nil, y: workBT, m: nPatch, n: c.mlpInner, k: d)
                encodeSwiGLU(enc, pso: pipelines.swiglu, gate: workAT, up: workBT, count: nPatch * c.mlpInner)
                encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w2,
                           bias: nil, residual: sT, y: sT, m: nPatch, n: d, k: c.mlpInner)
            }
        }
        if let ng = w.projNormG, let nb = w.projNormB {
            let (rows, dim) = w.projNormPreMerge ? (nPatch, d) : (nToken, c.merged)
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: ng, beta: nb,
                            out: sT, rows: rows, dim: dim, eps: c.projectorNormEps)
        }
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: sT, w: w.fc1W,
                   bias: w.fc1B, residual: nil, y: workAT, m: nToken, n: w.projMid, k: c.merged)
        encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nToken * w.projMid)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.fc2W,
                   bias: w.fc2B, residual: nil, y: outT, m: nToken, n: w.outDim, k: w.projMid)
        hal.end(cb, enc); cb.waitUntilCompleted()
        if let err = cb.error { throw err }
        return Self.readF16(from: outT, count: outCount)
    }
}
