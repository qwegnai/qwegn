// QWGemmH16.swift — Stateless H16/GDN/SwiGLU GEMV & GEMM encoders shared by drivers.
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWGemm {
    /// Selects rows4 / rows2 / rows1 dispatch for incumbent HQ4 decode GEMVs on M1-M4 (`!isMetal4TensorCapable`).
    /// Keeps M5+ untouched and prevents 38-80 core M2/M3 Max & Ultra dies from dropping off the rows4 cliff to rows1.
    public static func selectIncumbentGemvRowsMode(
        n: Int, isMetal4TensorCapable: Bool, gpuCores: Int
    ) -> (nArg: Int, tgCount: Int) {
        if !isMetal4TensorCapable {
            let cores = max(1, gpuCores)
            if n >= cores * 128 {
                return (n | 0x4000_0000, (n + 15) / 16)
            }
            if n >= cores * 16 {
                return (n | 0x8000_0000, (n + 7) / 8)
            }
        }
        return (n, (n + 3) / 4)
    }

    public static func encodeGemvH16(
        _ enc: any MTLComputeCommandEncoder,
        pso: any MTLComputePipelineState,
        n: Int, k: Int,
        x: QWTensorValue, wQ4: QWWeightView,
        y16: QWTensorValue, y32: QWTensorValue?
    ) {
        enc.setComputePipelineState(pso)
        enc.bindTensors(wQ4.blocks, x, startIndex: 0)
        (y32 ?? y16).bind(enc, index: 3)
        enc.setUInt32s(n, k, startIndex: 4)
        y16.bind(enc, index: 8)
    }

    private static func selectSHVQ4DecodeDispatch(
        n: Int, hal: QWHal, wQ4: QWWeightView, threads: Int
    ) -> (nArg: Int, tgCount: Int) {
        if !hal.caps.isMetal4TensorCapable && wQ4.isSHVQ && wQ4.bits == 4 {
            let simdPerTG = max(1, threads / 32)
            let useTwoRows = n < hal.caps.gpuCores * 64
            let nArg = n | (useTwoRows ? Int(bitPattern: 0x8000_0000) : 0x4000_0000)
            let rowsPerTG = useTwoRows ? (simdPerTG * 2) : (simdPerTG * 4)
            return (nArg, (n + rowsPerTG - 1) / rowsPerTG)
        }
        let mode = selectIncumbentGemvRowsMode(
            n: n,
            isMetal4TensorCapable: wQ4.isIncumbentContainer && hal.caps.isMetal4TensorCapable,
            gpuCores: hal.caps.gpuCores
        )
        return (mode.nArg, mode.tgCount)
    }

    public static func encodeGemvH16T4(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, pso: any MTLComputePipelineState,
        n: Int, k: Int, x: QWTensorValue, wQ4: QWWeightView,
        y16: QWTensorValue, y32: QWTensorValue? = nil
    ) {
        let shvq4TG = !hal.caps.isMetal4TensorCapable && wQ4.isSHVQ && wQ4.bits == 4
        let reqThreads = (n >= hal.caps.gpuCores * 256 && pso.effectiveMaxThreadsPerThreadgroup >= 1024) ? 512 : 256
        let threads = shvq4TG ? pso.clampedSimdThreads(reqThreads) : 128
        let d = selectSHVQ4DecodeDispatch(n: n, hal: hal, wQ4: wQ4, threads: threads)
        encodeGemvH16(enc, pso: pso, n: d.nArg, k: k, x: x, wQ4: wQ4, y16: y16, y32: y32)
        enc.dispatchThreadgroups(MTLSize(width: d.tgCount, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    public static func encodeGemvH16GdnInProjT4(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, pso: any MTLComputePipelineState,
        n: Int, k: Int, x: QWTensorValue, wQ4: QWWeightView,
        y16: QWTensorValue, y32: QWTensorValue? = nil,
        aLog: QWTensorValue, dtBias: QWTensorValue,
        betas: QWTensorValue, glog: QWTensorValue
    ) {
        let shvq4TG = !hal.caps.isMetal4TensorCapable && wQ4.isSHVQ && wQ4.bits == 4
        let reqThreads = (n >= hal.caps.gpuCores * 256 && pso.effectiveMaxThreadsPerThreadgroup >= 1024) ? 512 : 256
        let threads = shvq4TG ? pso.clampedSimdThreads(reqThreads) : 128
        let d = selectSHVQ4DecodeDispatch(n: n, hal: hal, wQ4: wQ4, threads: threads)
        encodeGemvH16(enc, pso: pso, n: d.nArg, k: k, x: x, wQ4: wQ4, y16: y16, y32: y32)
        enc.bindTensors(aLog, dtBias, betas, glog, startIndex: 9)
        enc.dispatchThreadgroups(MTLSize(width: d.tgCount, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    public static func encodeBatchedH16(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, pso: any MTLComputePipelineState,
        m: Int, n: Int, k: Int,
        x: QWTensorValue, wQ4: QWWeightView, y16: QWTensorValue,
        xStride: Int? = nil, yStride: Int? = nil
    ) {
        let useNAX = hal.caps.isMetal4TensorCapable
        enc.setComputePipelineState(pso)
        enc.bindTensors(wQ4.blocks, x, y16, y16, startIndex: 0)
        enc.setUInt32s(n, k, startIndex: 5)
        let xs = xStride ?? k, ys = yStride ?? n
        enc.setUInt32s(xs, ys, startIndex: 9)
        let chunk = naxRowChunk(rows: m, k: k, gpuCores: hal.caps.gpuCores)
        let nTiles = (n + 63) / 64
        var r0 = 0
        while r0 < m {
            let r = min(chunk, m - r0)
            let bm = useNAX
                ? selectDenseNAXBm(rows: r, nTiles: nTiles, caps: hal.caps)
                : selectDenseSGBm(rows: r, nTiles: nTiles, caps: hal.caps)
            let bn = (useNAX && bm == 16) ? 128 : 64
            let modeBits = bm == 16 ? 0x2000_0000 : (bm == 32 ? 0x4000_0000 : 0)
            if r0 > 0 {
                x.slice(byteOffset: r0 * xs * 2, count: r * xs).bind(enc, index: 1)
                let y = y16.slice(byteOffset: r0 * ys * 2, count: r * ys)
                y.bind(enc, index: 2); y.bind(enc, index: 3)
            }
            enc.setUInt32s(r | modeBits, startIndex: 4)
            enc.dispatchThreadgroups(MTLSize(width: (n + bn - 1) / bn, height: (r + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            r0 += r
        }
    }

    public static func encodeBatchedH16SwiGLU(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, pso: any MTLComputePipelineState,
        m: Int, i: Int, k: Int,
        x: QWTensorValue, wQ4: QWWeightView, out16: QWTensorValue,
        xStride: Int? = nil, yStride: Int? = nil
    ) {
        let useNAX = hal.caps.isMetal4TensorCapable
        enc.setComputePipelineState(pso)
        enc.bindTensors(wQ4.blocks, x, out16, startIndex: 0)
        let xs = xStride ?? k, ys = yStride ?? i
        let chunk = naxRowChunk(rows: m, k: k, gpuCores: hal.caps.gpuCores)
        var r0 = 0
        while r0 < m {
            let r = min(chunk, m - r0)
            let nTiles = i / 32
            let rawBm = useNAX
                ? selectDenseNAXBm(rows: r, nTiles: nTiles, caps: hal.caps)
                : selectDenseSGBm(rows: r, nTiles: nTiles, caps: hal.caps)
            let use64 = useNAX && rawBm == 16 && (i & 63) == 0
            let bm = (useNAX && rawBm == 16 && !use64) ? 32 : rawBm
            let bn = use64 ? 64 : 32
            let modeBits = bm == 16 ? 0x2000_0000 : (bm == 32 ? 0x4000_0000 : 0)
            if r0 > 0 {
                x.slice(byteOffset: r0 * xs * 2, count: r * xs).bind(enc, index: 1)
                out16.slice(byteOffset: r0 * ys * 2, count: r * ys).bind(enc, index: 2)
            }
            enc.setUInt32s(r | modeBits, i, k, xs, ys, startIndex: 3)
            enc.dispatchThreadgroups(MTLSize(width: i / bn, height: (r + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            r0 += r
        }
    }

    public static func encodeBatchedH16GdnInProj(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, pso: any MTLComputePipelineState,
        m: Int, n: Int, k: Int, qkvChannels: Int, zChannels: Int,
        x: QWTensorValue, wQ4: QWWeightView,
        qkv16: QWTensorValue, z16: QWTensorValue, y32: QWTensorValue
    ) {
        enc.setComputePipelineState(pso)
        enc.bindTensors(wQ4.blocks, x, qkv16, y32, startIndex: 0)
        enc.setUInt32s(n, k, startIndex: 5)
        z16.bind(enc, index: 7)
        let abCols = max(1, n - qkvChannels - zChannels)
        let useNAX = hal.caps.isMetal4TensorCapable
        let nTiles = (n + 63) / 64
        let chunk = naxRowChunk(rows: m, k: k, gpuCores: hal.caps.gpuCores)
        var r0 = 0
        while r0 < m {
            let r = min(chunk, m - r0)
            let gdnBm: Int
            let modeBits: Int
            if useNAX {
                gdnBm = 64
                modeBits = 0
            } else {
                let sgBm = selectDenseSGBm(rows: r, nTiles: nTiles, caps: hal.caps)
                gdnBm = sgBm == 64 ? 64 : 32
                modeBits = gdnBm == 64 ? 0x4000_0000 : 0
            }
            if r0 > 0 {
                x.slice(byteOffset: r0 * k * 2, count: r * k).bind(enc, index: 1)
                qkv16.slice(byteOffset: r0 * qkvChannels * 2, count: r * qkvChannels).bind(enc, index: 2)
                y32.slice(byteOffset: r0 * abCols * 4, count: r * abCols).bind(enc, index: 3)
                z16.slice(byteOffset: r0 * zChannels * 2, count: r * zChannels).bind(enc, index: 7)
            }
            enc.setUInt32s(r | modeBits, startIndex: 4)
            enc.dispatchThreadgroups(MTLSize(width: nTiles, height: (r + gdnBm - 1) / gdnBm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            r0 += r
        }
    }

    public static func encodeMlpSiluPairH16(
        _ enc: any MTLComputeCommandEncoder, pso: any MTLComputePipelineState,
        x: QWTensorValue, wQ4: QWWeightView, h16: QWTensorValue, fuseFwht32: Bool = false
    ) {
        enc.setComputePipelineState(pso)
        enc.bindTensors(wQ4.blocks, x, startIndex: 0)
        h16.bind(enc, index: 3)
        let intermediate = wQ4.n / 2
        if wQ4.isIncumbentContainer && !fuseFwht32 {
            enc.setUInt32s(wQ4.n, wQ4.k, startIndex: 4)
            h16.bind(enc, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (intermediate + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            let useFusedFwht = fuseFwht32 && intermediate > 0 && (intermediate % 32 == 0)
            let nPacked = useFusedFwht ? (wQ4.n | 0xC000_0000) : (wQ4.n | 0x8000_0000)
            enc.setUInt32s(nPacked, wQ4.k, startIndex: 4)
            h16.bind(enc, index: 8)
            let tgWidth = useFusedFwht ? (intermediate / 32) : ((intermediate + 7) / 8)
            enc.dispatchThreadgroups(MTLSize(width: tgWidth, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
}
