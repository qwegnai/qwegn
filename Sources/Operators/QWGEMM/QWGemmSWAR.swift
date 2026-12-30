// QWGemmSWAR.swift — RowStrip16_SWAR (SWAR_W3_G64) projection, SwiGLU, per-row A8 quant, and head encoders.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public enum QWGemmSWAR {
    public static let directA16MaxRows = 1

    public static func directA16MaxRows(useNAX: Bool) -> Int {
        useNAX ? directA16MaxRows : 4
    }

    public static func usesDirectA16(rows: Int, n: Int, k: Int, useNAX: Bool) -> Bool {
        rows <= directA16MaxRows(useNAX: useNAX)
            || (useNAX && rows <= 8 && (k <= 512 || n <= 1024))
    }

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

    struct A16Params {
        var m: UInt32
        var n: UInt32
        var k: UInt32
        var xStride: UInt32
        var yStride: UInt32
        var flags: UInt32
        var scale: Float
        var logitScale: Float
        var softcap: Float
    }

    struct A16SwiGLUParams {
        var m: UInt32
        var i: UInt32
        var k: UInt32
        var xStride: UInt32
        var yStride: UInt32
        var flags: UInt32
    }

    public static func supports(bits: Int, group: Int) -> Bool {
        bits == 3 && group == 64
    }

    public static func requiredSpecs(
        bits: Int = 3,
        useNAX: Bool,
        swigluClamps: [QWSwiGLUClampSpec] = [],
        swigluRotated: Bool? = nil
    ) -> [QWHalPipelineSpec] {
        guard bits == 3 else { return [] }
        let sr = swigluRotated
        var specs: [QWHalPipelineSpec] = [
            QWHalPipelineSpec(name: "qwg_quant_a8_perrow"),
            QWHalPipelineSpec(name: "qwg_gemv_swar3_a16"),
            QWHalPipelineSpec(name: "qwg_gemv_swar3_a16_m4"),
            QWHalPipelineSpec(name: "qwg_gemv_swar3_a16_swiglu", swigluRotated: sr),
            QWHalPipelineSpec(name: "qwg_head_swar3_a16_argmax"),
        ]
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_swar3_a16_swiglu", swigluClamp: clamp, swigluRotated: sr))
        }
        if useNAX {
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_nax"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_nax_m32"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_nax_m16"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_nax_m16_wk2"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_swiglu_nax", swigluRotated: sr))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_swiglu_nax_m32", swigluRotated: sr))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_swiglu_nax_m16", swigluRotated: sr))
            specs.append(QWHalPipelineSpec(name: "qwg_head_swar3_nax_argmax"))
            for clamp in swigluClamps {
                specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_swiglu_nax", swigluClamp: clamp, swigluRotated: sr))
                specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_swiglu_nax_m32", swigluClamp: clamp, swigluRotated: sr))
                specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_swiglu_nax_m16", swigluClamp: clamp, swigluRotated: sr))
            }
        } else {
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_swar3_a16_m4_swiglu", swigluRotated: sr))
            for clamp in swigluClamps {
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_swar3_a16_m4_swiglu", swigluClamp: clamp, swigluRotated: sr))
            }
            specs.append(QWHalPipelineSpec(name: "qwg_head_swar3_a16_m4_argmax"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_sg"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_sg_m8"))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_sg_swiglu", swigluRotated: sr))
            specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_sg_m8_swiglu", swigluRotated: sr))
            specs.append(QWHalPipelineSpec(name: "qwg_head_swar3_sg_m8_argmax"))
            for clamp in swigluClamps {
                specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_sg_swiglu", swigluClamp: clamp, swigluRotated: sr))
                specs.append(QWHalPipelineSpec(name: "qwg_gemm_swar3_sg_m8_swiglu", swigluClamp: clamp, swigluRotated: sr))
            }
        }
        return specs
    }

    public static func headArgmaxSlots(vocabN: Int, rows: Int = 1, useNAX: Bool = true) -> Int {
        _ = (rows, useNAX)
        return (vocabN + 63) / 64
    }

    public static func encodeQuantA8PerRow(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        xByteOffset: Int = 0,
        rows: Int,
        k: Int,
        xStride: Int? = nil,
        fuseFwht32: Bool = false,
        dstBuffer: any MTLBuffer,
        xqOffset: Int,
        xscOffset: Int,
        scratchForTag: QWW4A8Scratch? = nil
    ) throws {
        precondition(rows > 0 && k > 0 && k % 32 == 0, "qwg_quant_a8_perrow requires rows>0, K%32==0")
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(resources: [dstBuffer])
        }
        let pso = try hal.pipeline("qwg_quant_a8_perrow")
        let inF32: UInt32 = (x.shape.dtype == .f32) ? 1 : 0
        let flags: UInt32 = inF32 | (fuseFwht32 ? 2 : 0)
        enc.setComputePipelineState(pso)
        enc.setBuffer(x.region.buffer, offset: x.region.base + x.offset + xByteOffset, index: 0)
        enc.setBuffer(dstBuffer, offset: xqOffset, index: 1)
        enc.setBuffer(dstBuffer, offset: xscOffset, index: 2)
        var mksf = SIMD4<UInt32>(UInt32(rows), UInt32(k), UInt32(xStride ?? k), flags)
        enc.setBytes(&mksf, length: 16, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(resources: [dstBuffer])
        }
        if let scratch = scratchForTag, scratch.buffer === dstBuffer {
            if xqOffset == scratch.xqOffset && xscOffset == scratch.xscOffset {
                scratch.recordQuantTag(
                    xBuffer: x.region.buffer, xOffset: x.region.base + x.offset + xByteOffset,
                    rows: rows, k: k, granularity: .perRow, flags: flags
                )
            } else {
                scratch.invalidateQuantTag()
            }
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
        skipQuantA8: Bool = false,
        fuseInputFwht32: Bool = false
    ) throws {
        let n = nOverride ?? weight.n
        let k = weight.k
        guard weight.isSWAR, weight.bits == 3, rows > 0, n > 0, n <= weight.n, n % 16 == 0,
              k > 0, k % 64 == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              (y.shape.dtype == .f16 || y.shape.dtype == .f32 || y.shape.dtype == .bf16) else {
            throw QWGemmError.badWeights("\(weight.formatName) projection shape/dtype mismatch")
        }
        let xs = xStride ?? k
        let ys = yStride ?? n
        let inF32 = (x.shape.dtype == .f32)
        let xBytes = inF32 ? 4 : 2
        let outF32 = (y.shape.dtype == .f32)
        let outBF16 = (y.shape.dtype == .bf16)
        let yBytes = outF32 ? 4 : 2
        let effEpi: UInt32 = (epi == 0 && (softcap > 0 || logitScale != 1.0)) ? 4 : epi
        let baseFlags = (effEpi & 0xFF) | (outF32 ? 0x100 : 0) | (outBF16 ? 0x400 : 0)
        let useNAX = hal.caps.isMetal4TensorCapable

        if Self.usesDirectA16(rows: rows, n: n, k: k, useNAX: useNAX) && !fuseInputFwht32 {
            let useM4 = rows >= 2
            let pso = try hal.pipeline(useM4 ? "qwg_gemv_swar3_a16_m4" : "qwg_gemv_swar3_a16")
            enc.setComputePipelineState(pso)
            weight.blocks.bind(enc, index: 0)
            x.bind(enc, index: 1)
            y.bind(enc, index: 2)
            var params = A16Params(
                m: UInt32(rows), n: UInt32(n), k: UInt32(k),
                xStride: UInt32(xs), yStride: UInt32(ys),
                flags: baseFlags | (inF32 ? 0x200 : 0),
                scale: scale, logitScale: logitScale, softcap: softcap
            )
            enc.setBytes(&params, length: MemoryLayout<A16Params>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: (n + 15) / 16, height: useM4 ? ((rows + 3) / 4) : rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }

        let scratch = try QWGemmW4A8.resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        let slcChunk = QWGemmW4A8.w4a8RowChunk(rows: rows, k: k, gpuCores: hal.caps.gpuCores)
        let chunkCap = min(slcChunk, max(1, scratch.maxRows))
        let qFlags: UInt32 = (inF32 ? 1 : 0) | (fuseInputFwht32 ? 2 : 0)
        let canSkipQuant = skipQuantA8 && rows <= chunkCap
            && scratch.matchesQuantTag(
                xBuffer: x.region.buffer, xOffset: x.region.base + x.offset,
                rows: rows, k: k, granularity: .perRow, flags: qFlags
            )
        let nTiles = (n + 63) / 64

        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            if !canSkipQuant {
                try encodeQuantA8PerRow(
                    enc, hal: hal, x: x, xByteOffset: r0 * xs * xBytes,
                    rows: r, k: k, xStride: xs, fuseFwht32: fuseInputFwht32,
                    dstBuffer: scratch.buffer, xqOffset: scratch.xqOffset, xscOffset: scratch.xscOffset,
                    scratchForTag: scratch
                )
            }
            let useSG = !useNAX && hal.caps.supportsSimdgroupMMA
            let kName: String
            let gridW: Int
            let gridH: Int
            if useNAX {
                let bm = QWGemm.selectDenseNAXBm(rows: r, nTiles: nTiles, caps: hal.caps)
                let useWK2 = QWGemmW4A8.useWK2ForChunk(
                    useNAX: true, outF32: outF32, bm: bm, nTiles: nTiles,
                    k: k, group: 64, gpuCores: hal.caps.gpuCores
                )
                if useWK2 {
                    kName = "qwg_gemm_swar3_nax_m16_wk2"
                    gridW = (n + 31) / 32
                    gridH = (r + 15) / 16
                } else if bm == 16 {
                    kName = "qwg_gemm_swar3_nax_m16"
                    gridW = nTiles
                    gridH = (r + 15) / 16
                } else if bm == 32 {
                    kName = "qwg_gemm_swar3_nax_m32"
                    gridW = nTiles
                    gridH = (r + 31) / 32
                } else {
                    kName = "qwg_gemm_swar3_nax"
                    gridW = nTiles
                    gridH = (r + 63) / 64
                }
            } else if useSG {
                let bm = (r <= 8) ? 8 : 32
                kName = (bm == 8) ? "qwg_gemm_swar3_sg_m8" : "qwg_gemm_swar3_sg"
                gridW = nTiles
                gridH = (r + bm - 1) / bm
            } else {
                throw QWGemmError.badWeights("SWAR_W3 M=\(r) requires Metal 4 NAX or simdgroup MMA")
            }
            enc.setComputePipelineState(try hal.pipeline(kName))
            weight.blocks.bind(enc, index: 0)
            enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
            enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
            enc.setBuffer(y.region.buffer, offset: y.region.base + y.offset + r0 * ys * yBytes, index: 3)
            var params = Params(
                m: UInt32(r), n: UInt32(n), k: UInt32(k), yStride: UInt32(ys),
                flags: baseFlags, scale: scale, logitScale: logitScale, softcap: softcap
            )
            enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: gridW, height: gridH, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
        scratch explicitScratch: QWW4A8Scratch? = nil,
        rotateOut: Bool? = nil
    ) throws {
        let k = weight.k
        let effectiveRotateOut = rotateOut ?? weight.isRotated
        guard weight.isSWAR, weight.bits == 3, rows > 0, intermediate > 0, intermediate % 16 == 0,
              (!effectiveRotateOut || intermediate % 32 == 0),
              weight.n == 2 * intermediate, k > 0, k % 64 == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              out16.shape.dtype == .f16 else {
            throw QWGemmError.badWeights("\(weight.formatName) SwiGLU shape/dtype mismatch")
        }
        let swRot: Bool? = (effectiveRotateOut != hal.weightBasis.rotatesActivations) ? effectiveRotateOut : nil
        let xs = xStride ?? k
        let ys = yStride ?? intermediate
        let inF32 = (x.shape.dtype == .f32)
        let xBytes = inF32 ? 4 : 2
        let useNAX = hal.caps.isMetal4TensorCapable
        if rows <= directA16MaxRows(useNAX: useNAX) {
            let useM4 = rows >= 2
            let pso = try hal.pipeline(
                useM4 ? "qwg_gemv_swar3_a16_m4_swiglu" : "qwg_gemv_swar3_a16_swiglu",
                swigluClamp: swigluClamp, swigluRotated: swRot
            )
            enc.setComputePipelineState(pso)
            weight.blocks.bind(enc, index: 0)
            x.bind(enc, index: 1)
            out16.bind(enc, index: 2)
            var params = A16SwiGLUParams(
                m: UInt32(rows), i: UInt32(intermediate), k: UInt32(k),
                xStride: UInt32(xs), yStride: UInt32(ys), flags: inF32 ? 0x200 : 0
            )
            enc.setBytes(&params, length: MemoryLayout<A16SwiGLUParams>.stride, index: 3)
            let gridW = effectiveRotateOut ? (intermediate / 32) : ((intermediate + 15) / 16)
            enc.dispatchThreadgroups(
                MTLSize(width: gridW, height: useM4 ? ((rows + 3) / 4) : rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        let scratch = try QWGemmW4A8.resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        let slcChunk = QWGemmW4A8.w4a8RowChunk(rows: rows, k: k, gpuCores: hal.caps.gpuCores)
        let chunkCap = min(slcChunk, max(1, scratch.maxRows))
        let nTiles32 = (intermediate + 31) / 32
        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            try encodeQuantA8PerRow(
                enc, hal: hal, x: x, xByteOffset: r0 * xs * xBytes,
                rows: r, k: k, xStride: xs,
                dstBuffer: scratch.buffer, xqOffset: scratch.xqOffset, xscOffset: scratch.xscOffset,
                scratchForTag: scratch
            )
            let kName: String
            let gridW: Int
            let gridH: Int
            if useNAX {
                let bm = QWGemm.selectDenseNAXBm(rows: r, nTiles: nTiles32, caps: hal.caps)
                if bm == 16 {
                    kName = "qwg_gemm_swar3_swiglu_nax_m16"
                    gridW = (intermediate + 63) / 64
                    gridH = (r + 15) / 16
                } else if bm == 32 {
                    kName = "qwg_gemm_swar3_swiglu_nax_m32"
                    gridW = (intermediate + 63) / 64
                    gridH = (r + 31) / 32
                } else {
                    kName = "qwg_gemm_swar3_swiglu_nax"
                    gridW = nTiles32
                    gridH = (r + 63) / 64
                }
            } else {
                let bm = (r <= 8) ? 8 : 32
                kName = (bm == 8) ? "qwg_gemm_swar3_sg_m8_swiglu" : "qwg_gemm_swar3_sg_swiglu"
                gridW = nTiles32
                gridH = (r + bm - 1) / bm
            }
            let pso = try hal.pipeline(kName, swigluClamp: swigluClamp, swigluRotated: swRot)
            enc.setComputePipelineState(pso)
            weight.blocks.bind(enc, index: 0)
            enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
            enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
            enc.setBuffer(out16.region.buffer, offset: out16.region.base + out16.offset + r0 * ys * 2, index: 3)
            var params = Params(
                m: UInt32(r), n: UInt32(intermediate), k: UInt32(k), yStride: UInt32(ys),
                flags: 0, scale: 1.0, logitScale: 1.0, softcap: 0.0
            )
            enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: gridW, height: gridH, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            r0 += r
        }
    }

    @discardableResult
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
        guard weight.isSWAR, weight.bits == 3, (1...16).contains(rows),
              vocabN > 0, vocabN <= weight.n, vocabN % 16 == 0, k > 0, k % 64 == 0 else {
            throw QWGemmError.badWeights("\(weight.formatName) head argmax shape mismatch")
        }
        let inF32 = (x.shape.dtype == .f32)
        let effEpi: UInt32 = (softcap > 0 || logitScale != 1.0) ? 4 : 0
        let writeFlag: UInt32 = (y != nil) ? 0x800 : 0
        let useNAX = hal.caps.isMetal4TensorCapable
        let nSlots = (vocabN + 63) / 64
        guard keysHi.shape.elementCount >= rows * nSlots,
              keysLo.shape.elementCount >= rows * nSlots else {
            throw QWGemmError.badWeights("\(weight.formatName) head keysHi/keysLo require >= \(rows * nSlots) elements")
        }

        if rows <= directA16MaxRows(useNAX: useNAX) {
            let useM4 = rows >= 2 && !useNAX
            let pso = try hal.pipeline(useM4 ? "qwg_head_swar3_a16_m4_argmax" : "qwg_head_swar3_a16_argmax")
            enc.setComputePipelineState(pso)
            weight.blocks.bind(enc, index: 0)
            x.bind(enc, index: 1)
            (y ?? dummyY).bind(enc, index: 2)
            keysHi.bind(enc, index: 3)
            keysLo.bind(enc, index: 4)
            var params = A16Params(
                m: UInt32(rows), n: UInt32(vocabN), k: UInt32(k),
                xStride: UInt32(k), yStride: UInt32(vocabN),
                flags: effEpi | writeFlag | (inF32 ? 0x200 : 0),
                scale: 1.0, logitScale: logitScale, softcap: softcap
            )
            enc.setBytes(&params, length: MemoryLayout<A16Params>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: nSlots, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return nSlots
        }

        let scratch = try QWGemmW4A8.resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        try encodeQuantA8PerRow(
            enc, hal: hal, x: x, rows: rows, k: k,
            dstBuffer: scratch.buffer, xqOffset: scratch.xqOffset, xscOffset: scratch.xscOffset,
            scratchForTag: scratch
        )
        let kName = useNAX ? "qwg_head_swar3_nax_argmax" : "qwg_head_swar3_sg_m8_argmax"
        let pso = try hal.pipeline(kName)
        enc.setComputePipelineState(pso)
        weight.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
        (y ?? dummyY).bind(enc, index: 3)
        keysHi.bind(enc, index: 4)
        keysLo.bind(enc, index: 5)
        var params = Params(
            m: UInt32(rows), n: UInt32(vocabN), k: UInt32(k), yStride: UInt32(vocabN),
            flags: effEpi | writeFlag, scale: 1.0, logitScale: logitScale, softcap: softcap
        )
        enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 6)
        let mBlock = useNAX ? 16 : 8
        enc.dispatchThreadgroups(
            MTLSize(width: nSlots, height: (rows + mBlock - 1) / mBlock, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        return nSlots
    }
}
