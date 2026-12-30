// QWGemmW4A8+GDN.swift — Scalar-decay GDN in_proj W4A8 decode, batched, and prefill encoders.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWGemmW4A8 {
    struct GdnCtrlParams {
        var rows: UInt32
        var totalN: UInt32
        var aRow0: UInt32
        var vHeads: UInt32
        var flags: UInt32
    }

    /// Encodes scalar-decay GDN `in_proj` (`[QKV | Z | A | B]`) for `rows >= 1` decode or verify tokens.
    /// Quantizes `x` once per chunk, projects `[0..<aRow0]` into `y16` and `[aRow0..<totalN]` into `ab32`,
    /// then runs `qwg_w4a8_gdn_controls` to populate `y16[:, aRow0..]`, optional `y32`, and `betas`/`glog`.
    public static func encodeGdnInProjDecode(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        weight: QWWeightView,
        x: QWTensorValue,
        y16: QWTensorValue,
        y32: QWTensorValue? = nil,
        aLog: QWTensorValue,
        dtBias: QWTensorValue,
        betas: QWTensorValue,
        glog: QWTensorValue,
        rows: Int,
        totalN: Int,
        aRow0: Int,
        vHeads: Int,
        packedControls: Bool = false,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws {
        let k = weight.k
        let grp = weight.groupSize
        let abCols = 2 * vHeads
        guard weight.isInt8NAX, rows > 0, totalN == aRow0 + abCols, totalN <= weight.n,
              aRow0 > 0, aRow0 % 16 == 0, vHeads > 0, abCols % 16 == 0,
              abCols <= QWW4A8Scratch.maxGdnAbCols,
              k > 0, k % grp == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              y16.shape.dtype == .f16 else {
            throw QWGemmError.badWeights("\(weight.formatName) GDN in_proj decode shape/dtype mismatch")
        }
        let inF32 = (x.shape.dtype == .f32)
        let xBytes = inF32 ? 4 : 2
        let scratch = try resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        let useNAX = hal.caps.isMetal4TensorCapable
        let ctrlPSO = try hal.pipeline("qwg_w4a8_gdn_controls")
        let slcChunk = w4a8RowChunk(rows: rows, k: k, gpuCores: hal.caps.gpuCores)
        let chunkCap = min(slcChunk, max(1, scratch.maxRows))
        let rowBytes = weight.rowBytes
        let wBaseOff = weight.blocks.region.base + weight.blocks.offset
        let wAbOff = wBaseOff + aRow0 * rowBytes
        let ctrlFlags: UInt32 = (y32 != nil ? 1 : 0) | (packedControls ? 2 : 0)
        let useDirectA16 = rows <= directA16MaxRows(useNAX: useNAX)
        let directBias: Bool? = (weight.isRotated != hal.weightBasis.rotatesActivations) ? weight.isRotated : nil

        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            let y16Off = y16.region.base + y16.offset + r0 * totalN * 2
            if useDirectA16 {
                let xOff = x.region.base + x.offset + r0 * k * xBytes
                let inFlag: UInt32 = inF32 ? 0x200 : 0
                try dispatchDirectA16Projection(
                    enc, hal: hal,
                    wBuffer: weight.blocks.region.buffer, wByteOffset: wBaseOff,
                    xBuffer: x.region.buffer, xByteOffset: xOff,
                    yBuffer: y16.region.buffer, yByteOffset: y16Off,
                    rows: r, n: aRow0, k: k, group: grp, bits: weight.bits,
                    xStride: k, yStride: totalN, flags: inFlag, tile16DirectBias: directBias
                )
                try dispatchDirectA16Projection(
                    enc, hal: hal,
                    wBuffer: weight.blocks.region.buffer, wByteOffset: wAbOff,
                    xBuffer: x.region.buffer, xByteOffset: xOff,
                    yBuffer: scratch.buffer, yByteOffset: scratch.ab32Offset,
                    rows: r, n: abCols, k: k, group: grp, bits: weight.bits,
                    xStride: k, yStride: abCols, flags: 0x100 | inFlag, tile16DirectBias: directBias
                )
            } else {
                try encodeQuantA8(
                    enc, hal: hal, x: x, xByteOffset: r0 * k * xBytes,
                    rows: r, k: k, group: grp, xStride: k, scratch: scratch
                )
                try dispatchQuantizedProjectionChunk(
                    enc, hal: hal, useNAX: useNAX,
                    wBuffer: weight.blocks.region.buffer, wByteOffset: wBaseOff,
                    scratch: scratch,
                    yBuffer: y16.region.buffer, yByteOffset: y16Off,
                    rows: r, n: aRow0, k: k, group: grp, bits: weight.bits, yStride: totalN,
                    outF32: false, baseFlags: 0, tile16DirectBias: directBias
                )
                try dispatchQuantizedProjectionChunk(
                    enc, hal: hal, useNAX: useNAX,
                    wBuffer: weight.blocks.region.buffer, wByteOffset: wAbOff,
                    scratch: scratch,
                    yBuffer: scratch.buffer, yByteOffset: scratch.ab32Offset,
                    rows: r, n: abCols, k: k, group: grp, bits: weight.bits, yStride: abCols,
                    outF32: true, baseFlags: 0x100, tile16DirectBias: directBias
                )
            }
            if enc.dispatchType == .concurrent {
                enc.memoryBarrier(resources: [scratch.buffer, y16.region.buffer])
            } else {
                enc.memoryBarrier(scope: .buffers)
            }
            enc.setComputePipelineState(ctrlPSO)
            enc.setBuffer(scratch.buffer, offset: scratch.ab32Offset, index: 0)
            enc.setBuffer(y16.region.buffer, offset: y16Off, index: 1)
            if let y32 {
                enc.setBuffer(y32.region.buffer, offset: y32.region.base + y32.offset + r0 * totalN * 4, index: 2)
            } else {
                enc.setBuffer(y16.region.buffer, offset: y16Off, index: 2)
            }
            aLog.bind(enc, index: 3)
            dtBias.bind(enc, index: 4)
            let bStride = packedControls ? abCols : vHeads
            enc.setBuffer(betas.region.buffer, offset: betas.region.base + betas.offset + r0 * bStride * 4, index: 5)
            let gOff = packedControls
                ? (betas.region.base + betas.offset + r0 * bStride * 4)
                : (glog.region.base + glog.offset + r0 * vHeads * 4)
            enc.setBuffer((packedControls ? betas : glog).region.buffer, offset: gOff, index: 6)
            var cp = GdnCtrlParams(
                rows: UInt32(r), totalN: UInt32(totalN), aRow0: UInt32(aRow0),
                vHeads: UInt32(vHeads), flags: ctrlFlags
            )
            enc.setBytes(&cp, length: MemoryLayout<GdnCtrlParams>.stride, index: 7)
            let tgW = min(64, max(1, abCols))
            enc.dispatchThreadgroups(
                MTLSize(width: (abCols + tgW - 1) / tgW, height: r, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1)
            )
            r0 += r
        }
    }

    /// Encodes scalar-decay GDN `in_proj` prefill (`qkv16 [m, qkvC]`, `z16 [m, zC]`, `y32 [m, abCols]`).
    public static func encodeGdnInProjPrefill(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        weight: QWWeightView,
        x: QWTensorValue,
        qkv16: QWTensorValue,
        z16: QWTensorValue,
        y32: QWTensorValue,
        rows: Int,
        totalN: Int,
        qkvChannels: Int,
        zChannels: Int,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws {
        let k = weight.k
        let grp = weight.groupSize
        let abCols = totalN - qkvChannels - zChannels
        guard weight.isInt8NAX, rows > 0, totalN <= weight.n,
              qkvChannels > 0, qkvChannels % 16 == 0,
              zChannels > 0, zChannels % 16 == 0,
              abCols >= 0, abCols % 16 == 0,
              k > 0, k % grp == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              qkv16.shape.dtype == .f16, z16.shape.dtype == .f16, y32.shape.dtype == .f32 else {
            throw QWGemmError.badWeights("\(weight.formatName) GDN in_proj prefill shape/dtype mismatch")
        }
        let xBytes = (x.shape.dtype == .f32) ? 4 : 2
        let scratch = try resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        let useNAX = hal.caps.isMetal4TensorCapable
        let slcChunk = w4a8RowChunk(rows: rows, k: k, gpuCores: hal.caps.gpuCores)
        let chunkCap = min(slcChunk, max(1, scratch.maxRows))
        let rowBytes = weight.rowBytes
        let wBaseOff = weight.blocks.region.base + weight.blocks.offset
        let wZOff = wBaseOff + qkvChannels * rowBytes
        let wAbOff = wZOff + zChannels * rowBytes
        let directBias: Bool? = (weight.isRotated != hal.weightBasis.rotatesActivations) ? weight.isRotated : nil

        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            try encodeQuantA8(
                enc, hal: hal, x: x, xByteOffset: r0 * k * xBytes,
                rows: r, k: k, group: grp, xStride: k, scratch: scratch
            )
            try dispatchQuantizedProjectionChunk(
                enc, hal: hal, useNAX: useNAX,
                wBuffer: weight.blocks.region.buffer, wByteOffset: wBaseOff,
                scratch: scratch,
                yBuffer: qkv16.region.buffer, yByteOffset: qkv16.region.base + qkv16.offset + r0 * qkvChannels * 2,
                rows: r, n: qkvChannels, k: k, group: grp, bits: weight.bits, yStride: qkvChannels,
                outF32: false, baseFlags: 0, tile16DirectBias: directBias
            )
            try dispatchQuantizedProjectionChunk(
                enc, hal: hal, useNAX: useNAX,
                wBuffer: weight.blocks.region.buffer, wByteOffset: wZOff,
                scratch: scratch,
                yBuffer: z16.region.buffer, yByteOffset: z16.region.base + z16.offset + r0 * zChannels * 2,
                rows: r, n: zChannels, k: k, group: grp, bits: weight.bits, yStride: zChannels,
                outF32: false, baseFlags: 0, tile16DirectBias: directBias
            )
            if abCols > 0 {
                try dispatchQuantizedProjectionChunk(
                    enc, hal: hal, useNAX: useNAX,
                    wBuffer: weight.blocks.region.buffer, wByteOffset: wAbOff,
                    scratch: scratch,
                    yBuffer: y32.region.buffer, yByteOffset: y32.region.base + y32.offset + r0 * abCols * 4,
                    rows: r, n: abCols, k: k, group: grp, bits: weight.bits, yStride: abCols,
                    outF32: true, baseFlags: 0x100, tile16DirectBias: directBias
                )
            }
            r0 += r
        }
    }
}
