// QWGemmW4A8.swift — Capability-generalized W4A8 (G64/G128/G256) projection, SwiGLU, and head Stage-1 encoders.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public enum QWGemmW4A8 {
    struct Params {
        var m: UInt32
        var n: UInt32
        var k: UInt32
        var yStride: UInt32
        var flags: UInt32
        var scale: Float
        var logitScale: Float
        var softcap: Float
    }

    internal static func formatPrefix(bits: Int) -> String? {
        switch bits {
        case 4: return "w4a8"
        case 8: return "w8a8"
        default: return nil
        }
    }

    internal static func supports(bits: Int, group: Int) -> Bool {
        if bits == 4 { return group == 64 || group == 128 || group == 256 }
        if bits == 8 { return group == 64 || group == 128 }
        return false
    }

    internal static func gemmNaxKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemm_\(p)_g\(group)_nax"
    }

    internal static func gemmNaxM16KernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemm_\(p)_g\(group)_nax_m16"
    }

    internal static func gemmNaxM16WK2KernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemm_\(p)_g\(group)_nax_m16_wk2"
    }

    internal static func swigluNaxKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemm_\(p)_g\(group)_swiglu_nax"
    }

    internal static func swigluNaxM16KernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemm_\(p)_g\(group)_swiglu_nax_m16"
    }

    internal static func gemvKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemv_\(p)_g\(group)"
    }

    internal static func gemvSwigluKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_gemv_\(p)_g\(group)_swiglu"
    }

    internal static func useWK2ForChunk(
        useNAX: Bool, outF32: Bool, bm: Int, nTiles: Int, k: Int, group: Int, gpuCores: Int
    ) -> Bool {
        useNAX && !outF32 && bm == 16 && ((k / group) % 2 == 0)
            && (nTiles < max(1, gpuCores) * 3 || k >= 16384)
    }

    internal static func projectionKernelName(
        group: Int, useNAX: Bool, bm: Int, useWK2: Bool, bits: Int = 4
    ) throws -> String {
        let name = useNAX
            ? (useWK2 ? gemmNaxM16WK2KernelName(group: group, bits: bits)
                : (bm == 16 ? gemmNaxM16KernelName(group: group, bits: bits) : gemmNaxKernelName(group: group, bits: bits)))
            : gemvKernelName(group: group, bits: bits)
        guard let name else { throw QWGemmError.badWeights("Unsupported W\(bits)A8 groupSize \(group)") }
        return name
    }

    internal static func groupTag(_ group: Int) throws -> String {
        switch group {
        case 64: return "g64"
        case 128: return "g128"
        case 256: return "g256"
        default:
            throw QWGemmError.badWeights("Unsupported W4A8/W8A8 groupSize \(group)")
        }
    }

    public static func requiredSpecs(
        group: Int = 256,
        bits: Int = 4,
        useNAX: Bool,
        hasGDN: Bool = false,
        swigluClamps: [QWSwiGLUClampSpec] = []
    ) -> [QWHalPipelineSpec] {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return [] }
        let tag = "g\(group)"
        var specs: [QWHalPipelineSpec] = [
            QWHalPipelineSpec(name: "qwg_quant_a8_\(tag)"),
            QWHalPipelineSpec(name: "qwg_gemv_\(p)_\(tag)"),
            QWHalPipelineSpec(name: "qwg_gemv_\(p)_\(tag)_swiglu"),
            QWHalPipelineSpec(name: "qwg_head_\(p)_\(tag)_argmax"),
        ]
        if hasGDN {
            specs.append(QWHalPipelineSpec(name: "qwg_w4a8_gdn_controls"))
        }
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_\(p)_\(tag)_swiglu", swigluClamp: clamp))
        }
        if useNAX {
            if let n = gemmNaxKernelName(group: group, bits: bits) { specs.append(QWHalPipelineSpec(name: n)) }
            if let n = gemmNaxM16KernelName(group: group, bits: bits) { specs.append(QWHalPipelineSpec(name: n)) }
            if let n = gemmNaxM16WK2KernelName(group: group, bits: bits) { specs.append(QWHalPipelineSpec(name: n)) }
            if let n = swigluNaxKernelName(group: group, bits: bits) { specs.append(QWHalPipelineSpec(name: n)) }
            if let n = swigluNaxM16KernelName(group: group, bits: bits) { specs.append(QWHalPipelineSpec(name: n)) }
            specs.append(QWHalPipelineSpec(name: "qwg_head_\(p)_\(tag)_nax_argmax"))
            for clamp in swigluClamps {
                if let n = swigluNaxKernelName(group: group, bits: bits) {
                    specs.append(QWHalPipelineSpec(name: n, swigluClamp: clamp))
                }
                if let n = swigluNaxM16KernelName(group: group, bits: bits) {
                    specs.append(QWHalPipelineSpec(name: n, swigluClamp: clamp))
                }
            }
        }
        return specs
    }

    internal static func resolveScratch(
        hal: QWHal,
        explicit: QWW4A8Scratch?,
        rows: Int,
        k: Int
    ) throws -> QWW4A8Scratch {
        if let explicit {
            guard explicit.maxK >= k else {
                throw QWGemmError.badWeights("QWW4A8Scratch maxK \(explicit.maxK) < required \(k)")
            }
            return explicit
        }
        if let existing = hal.w4a8Scratch, existing.maxK >= k {
            return existing
        }
        return try hal.prepareW4A8Scratch(maxRows: min(max(16, rows), 4096), maxK: k)
    }

    static func w4a8RowChunk(rows: Int, k: Int, gpuCores: Int) -> Int {
        let budget = QWDeviceCaps.slcBudgetBytes(forGPUCores: gpuCores)
        guard rows * k > budget else { return rows }
        let maxPerChunk = max(128, (budget / max(1, k)) / 64 * 64)
        let chunks = (rows + maxPerChunk - 1) / maxPerChunk
        let balanced = ((rows + chunks - 1) / chunks + 63) / 64 * 64
        return min(rows, max(64, balanced))
    }

    internal static func encodeQuantA8(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        xByteOffset: Int,
        rows: Int,
        k: Int,
        group: Int,
        xStride: Int,
        scratch: QWW4A8Scratch
    ) throws {
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(resources: [scratch.buffer])
        }
        let tag = try groupTag(group)
        let pso = try hal.pipeline("qwg_quant_a8_\(tag)")
        let inF32: UInt32 = (x.shape.dtype == .f32) ? 1 : 0
        enc.setComputePipelineState(pso)
        enc.setBuffer(x.region.buffer, offset: x.region.base + x.offset + xByteOffset, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 3)
        var mks = SIMD4<UInt32>(UInt32(rows), UInt32(k), UInt32(xStride), inF32)
        enc.setBytes(&mks, length: 16, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(resources: [scratch.buffer])
        }
    }

    internal static func dispatchQuantizedProjectionChunk(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        useNAX: Bool,
        wBuffer: any MTLBuffer,
        wByteOffset: Int,
        scratch: QWW4A8Scratch,
        yBuffer: any MTLBuffer,
        yByteOffset: Int,
        rows r: Int,
        n: Int,
        k: Int,
        group: Int,
        bits: Int = 4,
        yStride ys: Int,
        outF32: Bool,
        baseFlags: UInt32,
        scale: Float = 1.0,
        logitScale: Float = 1.0,
        softcap: Float = 0.0
    ) throws {
        let nTiles = (n + 63) / 64
        let bm = useNAX ? QWGemm.selectDenseNAXBm(rows: r, nTiles: nTiles, caps: hal.caps) : 0
        let useWK2 = useWK2ForChunk(
            useNAX: useNAX, outF32: outF32, bm: bm, nTiles: nTiles, k: k, group: group, gpuCores: hal.caps.gpuCores)
        let pso = try hal.pipeline(projectionKernelName(group: group, useNAX: useNAX, bm: bm, useWK2: useWK2, bits: bits))
        enc.setComputePipelineState(pso)
        enc.setBuffer(wBuffer, offset: wByteOffset, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 3)
        enc.setBuffer(yBuffer, offset: yByteOffset, index: 4)
        if useNAX {
            let modeBits: UInt32 = useWK2 ? 0x6000_0000
                : (bm == 16 ? 0x2000_0000 : (bm == 32 ? 0x4000_0000 : 0))
            var params = Params(
                m: UInt32(r), n: UInt32(n), k: UInt32(k), yStride: UInt32(ys),
                flags: baseFlags | modeBits, scale: scale, logitScale: logitScale, softcap: softcap
            )
            enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 5)
            let gridW = useWK2 ? ((n + 31) / 32) : nTiles
            enc.dispatchThreadgroups(
                MTLSize(width: gridW, height: (r + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            var params = Params(
                m: UInt32(r), n: UInt32(n), k: UInt32(k), yStride: UInt32(ys),
                flags: baseFlags, scale: scale, logitScale: logitScale, softcap: softcap
            )
            enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (n + 31) / 32, height: r, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
    }

    public static func encodeProjection(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        weight: QWWeightView,
        x: QWTensorValue,
        y: QWTensorValue,
        rows: Int,
        nOverride: Int? = nil,
        xStride: Int? = nil,
        yStride: Int? = nil,
        epi: UInt32 = 0,
        scale: Float = 1.0,
        logitScale: Float = 1.0,
        softcap: Float = 0.0,
        scratch explicitScratch: QWW4A8Scratch? = nil,
        skipQuantA8: Bool = false
    ) throws {
        let n = nOverride ?? weight.n
        let k = weight.k
        let grp = weight.groupSize
        guard weight.isInt8NAX, rows > 0, n > 0, n <= weight.n, k > 0, k % grp == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              (y.shape.dtype == .f16 || y.shape.dtype == .f32) else {
            throw QWGemmError.badWeights("\(weight.formatName) projection shape/dtype mismatch")
        }
        let xs = xStride ?? k
        let ys = yStride ?? n
        let xBytes = (x.shape.dtype == .f32) ? 4 : 2
        let outF32 = (y.shape.dtype == .f32)
        let yBytes = outF32 ? 4 : 2
        let effEpi: UInt32 = (epi == 0 && (softcap > 0 || logitScale != 1.0)) ? 4 : epi
        let baseFlags = (effEpi & 0xFF) | (outF32 ? 0x100 : 0)

        let scratch = try resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        let useNAX = hal.caps.isMetal4TensorCapable
        let slcChunk = w4a8RowChunk(rows: rows, k: k, gpuCores: hal.caps.gpuCores)
        let chunkCap = min(slcChunk, max(1, scratch.maxRows))
        let canSkipQuant = skipQuantA8 && rows <= chunkCap
        let wOff = weight.blocks.region.base + weight.blocks.offset

        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            if !canSkipQuant {
                try encodeQuantA8(
                    enc, hal: hal, x: x, xByteOffset: r0 * xs * xBytes,
                    rows: r, k: k, group: grp, xStride: xs, scratch: scratch
                )
            }
            try dispatchQuantizedProjectionChunk(
                enc, hal: hal, useNAX: useNAX,
                wBuffer: weight.blocks.region.buffer, wByteOffset: wOff,
                scratch: scratch,
                yBuffer: y.region.buffer, yByteOffset: y.region.base + y.offset + r0 * ys * yBytes,
                rows: r, n: n, k: k, group: grp, bits: weight.bits, yStride: ys,
                outF32: outF32, baseFlags: baseFlags,
                scale: scale, logitScale: logitScale, softcap: softcap
            )
            r0 += r
        }
    }

    public static func encodeSwiGLU(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        weight: QWWeightView,
        x: QWTensorValue,
        out16: QWTensorValue,
        rows: Int,
        intermediate: Int,
        xStride: Int? = nil,
        yStride: Int? = nil,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws {
        let k = weight.k
        let grp = weight.groupSize
        guard weight.isInt8NAX, rows > 0, intermediate > 0, intermediate % 16 == 0,
              weight.n == 2 * intermediate, k > 0, k % grp == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              out16.shape.dtype == .f16 else {
            throw QWGemmError.badWeights("\(weight.formatName) SwiGLU shape/dtype mismatch")
        }
        let xs = xStride ?? k
        let ys = yStride ?? intermediate
        let xBytes = (x.shape.dtype == .f32) ? 4 : 2
        let scratch = try resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        let useNAX = hal.caps.isMetal4TensorCapable
        let slcChunk = w4a8RowChunk(rows: rows, k: k, gpuCores: hal.caps.gpuCores)
        let chunkCap = min(slcChunk, max(1, scratch.maxRows))
        let nTiles32 = (intermediate + 31) / 32

        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            try encodeQuantA8(
                enc, hal: hal, x: x, xByteOffset: r0 * xs * xBytes,
                rows: r, k: k, group: grp, xStride: xs, scratch: scratch
            )
            let bm = useNAX ? QWGemm.selectDenseNAXBm(rows: r, nTiles: nTiles32, caps: hal.caps) : 0
            let resolvedKernel = useNAX
                ? (bm == 16 ? swigluNaxM16KernelName(group: grp, bits: weight.bits) : swigluNaxKernelName(group: grp, bits: weight.bits))
                : gemvSwigluKernelName(group: grp, bits: weight.bits)
            guard let kernel = resolvedKernel else {
                throw QWGemmError.badWeights("Unsupported W\(weight.bits)A8 groupSize \(grp)")
            }
            let pso = try hal.pipeline(kernel, swigluClamp: swigluClamp)
            enc.setComputePipelineState(pso)
            weight.blocks.bind(enc, index: 0)
            enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
            enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
            enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 3)
            enc.setBuffer(out16.region.buffer, offset: out16.region.base + out16.offset + r0 * ys * 2, index: 4)

            if useNAX {
                let bn = (bm == 16 && (intermediate & 63) == 0) ? 64 : 32
                let modeBits: UInt32 = bm == 16 ? 0x2000_0000 : (bm == 32 ? 0x4000_0000 : 0)
                let nTiles = (intermediate + bn - 1) / bn
                let mTiles = (r + bm - 1) / bm
                var miks = SIMD4<UInt32>(UInt32(r) | modeBits, UInt32(intermediate), UInt32(k), UInt32(ys))
                enc.setBytes(&miks, length: 16, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: nTiles, height: mTiles, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else {
                var miks = SIMD4<UInt32>(UInt32(r), UInt32(intermediate), UInt32(k), UInt32(ys))
                enc.setBytes(&miks, length: 16, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: nTiles32, height: r, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            }
            r0 += r
        }
    }

    public static func headArgmaxSlots(vocabN: Int, useNAX: Bool) -> Int {
        useNAX ? ((vocabN + 63) / 64) : ((vocabN + 127) / 128)
    }

    public static func encodeHeadStage1Argmax(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        weight: QWWeightView,
        x: QWTensorValue,
        y: QWTensorValue?,
        keysHi: QWTensorValue,
        keysLo: QWTensorValue,
        dummyY: QWTensorValue,
        rows: Int,
        vocabN: Int,
        logitScale: Float = 1.0,
        softcap: Float = 0.0,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws -> Int {
        let k = weight.k
        let grp = weight.groupSize
        guard weight.isInt8NAX, (1...16).contains(rows), vocabN > 0, vocabN <= weight.n,
              k > 0, k % grp == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              let pfx = formatPrefix(bits: weight.bits) else {
            throw QWGemmError.badWeights("\(weight.formatName) head argmax shape/dtype mismatch")
        }
        let tag = try groupTag(grp)
        let useNAX = hal.caps.isMetal4TensorCapable
        let slots = headArgmaxSlots(vocabN: vocabN, useNAX: useNAX)
        guard keysHi.shape.elementCount >= rows * slots,
              keysLo.shape.elementCount >= rows * slots else {
            throw QWGemmError.badWeights("\(weight.formatName) head keysHi/keysLo require >= \(rows * slots) elements")
        }
        let scratch = try resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        try encodeQuantA8(
            enc, hal: hal, x: x, xByteOffset: 0,
            rows: rows, k: k, group: grp, xStride: k, scratch: scratch
        )

        let pso = try hal.pipeline(useNAX ? "qwg_head_\(pfx)_\(tag)_nax_argmax" : "qwg_head_\(pfx)_\(tag)_argmax")
        enc.setComputePipelineState(pso)
        weight.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 3)
        (y ?? dummyY).bind(enc, index: 4)
        keysHi.bind(enc, index: 5)
        keysLo.bind(enc, index: 6)
        var params = Params(
            m: UInt32(rows),
            n: UInt32(vocabN),
            k: UInt32(k),
            yStride: UInt32(slots),
            flags: y != nil ? 1 : 0,
            scale: 1.0,
            logitScale: logitScale,
            softcap: softcap
        )
        enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 7)
        if useNAX {
            enc.dispatchThreadgroups(
                MTLSize(width: slots, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            enc.dispatchThreadgroups(
                MTLSize(width: slots, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }
        return slots
    }
}
