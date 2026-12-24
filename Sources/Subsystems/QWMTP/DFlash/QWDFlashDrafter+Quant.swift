// QWDFlashDrafter+Quant.swift — Multi-format HQ / SHVQ / AQ weight loader,
// dynamic UMA capacity sizing, and pre-warmed GEMV/GEMM dispatch for DFlash/DSpine.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWLoad
import QWQuant

enum DFlashLinearWeight: Sendable {
    case quant(QWWeightView)
    case bf16(QWGemmFP.BF16Bank)

    var quantView: QWWeightView? {
        if case let .quant(view) = self { return view }
        return nil
    }
}

struct DrafterQuantKey: Hashable, Sendable {
    let bits: Int
    let group: Int
    let isSHVQ: Bool
}

struct DrafterQuantPipelines {
    let decodeT4: any MTLComputePipelineState
    let siluPair: any MTLComputePipelineState
    let gemmBatched: (any MTLComputePipelineState)?
}

extension QWDFlashDrafter {
    public static func computeWeightCapacity(pack: QWQuant.Pack) -> Int {
        var total = 0
        for e in pack.tensors.values {
            let bytes: Int
            if let resolved = PlaneLayout.resolve(e), let b = resolved.byteCount(e) {
                bytes = b
            } else {
                bytes = (e.hq8PayloadBytes ?? 0) + (e.hq8ScaleBytes ?? 0)
            }
            total += ((bytes + 16383) / 16384) * 16384
        }
        return max(64 * 1024 * 1024, total + 64 * 1024 * 1024)
    }

    public static func computeSafeTensorsWeightCapacity(st: QWSafeTensorsContainer) -> Int {
        var total = 0
        for t in st.tensors.values {
            total += ((t.byteLength + 16383) / 16384) * 16384
        }
        return max(64 * 1024 * 1024, total + 64 * 1024 * 1024)
    }

    static func loadQuantWeight(
        pack: QWQuant.Pack,
        io: PlaneIO,
        wSub: QWSubAllocator,
        hal: QWHal,
        name: String,
        n: Int,
        k: Int
    ) throws -> QWWeightView {
        let e = try pack.entry(name)
        let s = try QWCheckpointTensorLoader.span(pack, name)
        guard s.rows == n, s.cols == k else {
            throw QWDFlashError.weightMissing(name, "DFlash quant shape [\(s.rows), \(s.cols)] != [\(n), \(k)]")
        }
        let t = try wSub.allocate(QWTensorShape([s.bytes / 2], .f16))
        let dst = t.region.buffer.contents().advanced(by: t.region.base + t.offset)
        try io.load(name, layout: .hq4, into: dst)
        guard let kind = QWCheckpointTensorLoader.containerKind(from: e),
              let v = QWWeightView(blocks: t, n: n, k: k, containerKind: kind) else {
            throw QWDFlashError.weightMissing(name, "invalid DFlash quant view")
        }
        return v
    }

    static func concatQuantWeights(
        pack: QWQuant.Pack,
        io: PlaneIO,
        wSub: QWSubAllocator,
        hal: QWHal,
        specs: [(name: String, n: Int)],
        k: Int
    ) throws -> (QWWeightView, [QWWeightView]) {
        let spans = try specs.map { spec -> (name: String, n: Int, span: QWCheckpointTensorLoader.PackSpan) in
            let s = try QWCheckpointTensorLoader.span(pack, spec.name)
            guard s.rows == spec.n, s.cols == k else {
                throw QWDFlashError.weightMissing(spec.name, "DFlash concat shape mismatch")
            }
            return (spec.name, spec.n, s)
        }
        let firstEntry = try pack.entry(specs[0].name)
        guard let firstKind = QWCheckpointTensorLoader.containerKind(from: firstEntry),
              try specs.allSatisfy({ try QWCheckpointTensorLoader.containerKind(from: pack.entry($0.name)) == firstKind }) else {
            throw QWDFlashError.weightMissing(specs.first?.name ?? "concat", "mismatched DFlash concat formats")
        }
        let totalN = specs.reduce(0) { $0 + $1.n }
        let totalBytes = spans.reduce(0) { $0 + $1.span.bytes }
        let blocks = try wSub.allocate(QWTensorShape([totalBytes / 2], .f16))
        let basePtr = blocks.region.buffer.contents().advanced(by: blocks.region.base + blocks.offset)
        guard let big = QWWeightView(
            blocks: blocks, n: totalN, k: k, containerKind: firstKind
        ) else {
            throw QWDFlashError.weightMissing(specs.first?.name ?? "concat", "invalid DFlash concat")
        }
        var byteOff = 0
        var subViews: [QWWeightView] = []
        for item in spans {
            try io.load(item.name, layout: .hq4, into: basePtr.advanced(by: byteOff))
            let subT = QWTensorValue(region: blocks.region, offset: blocks.offset + byteOff,
                                     shape: QWTensorShape([item.span.bytes / 2], .f16))
            guard let sv = big.subview(blocks: subT, n: item.n, k: k) else {
                throw QWDFlashError.weightMissing(item.name, "invalid DFlash subview")
            }
            subViews.append(sv)
            byteOff += item.span.bytes
        }
        return (big, subViews)
    }

    static func loadQuantPipelines(
        hal: QWHal,
        views: [QWWeightView]
    ) throws -> [DrafterQuantKey: DrafterQuantPipelines] {
        var map: [DrafterQuantKey: DrafterQuantPipelines] = [:]
        for w in views where !Self.usesQ4GMKernel(w) && !w.isInt8NAX && !w.isSWAR {
            let key = DrafterQuantKey(bits: w.bits, group: w.groupSize, isSHVQ: w.isSHVQ)
            if map[key] != nil { continue }
            guard let decName = QWGemmAQ.decodeKernelName(bits: w.bits, group: w.groupSize, isSHVQ: w.isSHVQ),
                  let siluName = QWGemmAQ.siluPairKernelName(bits: w.bits, group: w.groupSize, isSHVQ: w.isSHVQ),
                  let gemmName = QWGemmAQ.gemmKernelName(bits: w.bits, group: w.groupSize, isSHVQ: w.isSHVQ, useNAX: hal.caps.isMetal4TensorCapable) else {
                throw QWDFlashError.state("QWDFlashDrafter: unsupported quant format \(w.formatName)")
            }
            map[key] = DrafterQuantPipelines(
                decodeT4: try hal.pipeline(decName),
                siluPair: try hal.pipeline(siluName),
                gemmBatched: hal.caps.supportsSimdgroupMMA ? try hal.pipeline(gemmName) : nil
            )
        }
        return map
    }

    func encodeSmallTileNAX(
        _ enc: any MTLComputeCommandEncoder,
        pso: any MTLComputePipelineState,
        weight: QWWeightView,
        input: QWTensorValue,
        output: QWTensorValue,
        rows: Int
    ) {
        let n = weight.n, k = weight.k
        enc.setComputePipelineState(pso)
        weight.blocks.bind(enc, index: 0)
        var nU = UInt32(n), kU = UInt32(k)
        enc.setBytes(&nU, length: 4, index: 5)
        enc.setBytes(&kU, length: 4, index: 6)
        var xs = UInt32(k), ys = UInt32(n)
        enc.setBytes(&xs, length: 4, index: 9)
        enc.setBytes(&ys, length: 4, index: 10)
        let chunk = QWGemm.naxRowChunk(rows: rows, k: k, gpuCores: gpuCores)
        let nTiles = (n + 63) / 64
        var r0 = 0
        while r0 < rows {
            let r = min(chunk, rows - r0)
            let bm = isMetal4TensorCapable
                ? QWGemm.selectDenseNAXBm(rows: r, nTiles: nTiles, gpuCores: gpuCores, supportsSmallTile: supportsSimdgroupGemm)
                : (supportsSimdgroupGemm ? (r <= 16 ? 16 : 32) : 64)
            let bn = (isMetal4TensorCapable && bm == 16) ? 128 : 64
            let modeBits = bm == 16 ? 0x2000_0000 : (bm == 32 ? 0x4000_0000 : 0)
            let xSlice = r0 == 0 ? input : input.slice(byteOffset: r0 * k * 2, count: r * k)
            let ySlice = r0 == 0 ? output : output.slice(byteOffset: r0 * n * 2, count: r * n)
            xSlice.bind(enc, index: 1)
            ySlice.bind(enc, index: 2)
            ySlice.bind(enc, index: 3)
            var mU = UInt32(r | modeBits)
            enc.setBytes(&mU, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (n + bn - 1) / bn, height: (r + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            r0 += r
        }
    }

    func encodeSiluMulF16(
        _ enc: any MTLComputeCommandEncoder,
        gu: QWTensorValue,
        out: QWTensorValue,
        rows: Int,
        i: Int
    ) {
        enc.setComputePipelineState(psoSiluMulF16)
        gu.bind(enc, index: 0)
        out.bind(enc, index: 1)
        let limBits = config.swigluLimit > 0 ? UInt32(Float16(config.swigluLimit).bitPattern) : 0
        var mU = UInt32(rows & 0xFFFF) | (limBits << 16), iU = UInt32(i)
        enc.setBytes(&mU, length: 4, index: 2)
        enc.setBytes(&iU, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: Self.siluThreadgroups(i: i), height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    func canUseNAXGateUpScratch(rows: Int, h: Int, i: Int) -> Bool {
        (2 * i) % 64 == 0 && h % 64 == 0 && draftLogits.bytes >= rows * 2 * i * 2
    }

    internal static func aqMatmulMinSimdRows(isMetal4TensorCapable: Bool) -> Int {
        isMetal4TensorCapable ? 4 : 9
    }

    func encodeAQMatmul(
        _ enc: any MTLComputeCommandEncoder,
        weight: QWWeightView,
        input: QWTensorValue,
        output: QWTensorValue,
        rows: Int,
        skipQuantA8: Bool = false
    ) throws {
        if weight.isSWAR {
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: weight, x: input, y: output,
                rows: rows, scratch: w4a8Scratch, skipQuantA8: skipQuantA8
            )
            return
        }
        if weight.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: weight, x: input, y: output,
                rows: rows, scratch: w4a8Scratch, skipQuantA8: skipQuantA8
            )
            return
        }
        let key = DrafterQuantKey(bits: weight.bits, group: weight.groupSize, isSHVQ: weight.isSHVQ)
        guard let qps = quantPSOs[key] else {
            throw QWDFlashError.state("QWDFlashDrafter: missing quant pipelines for \(weight.formatName)")
        }
        let n = weight.n, k = weight.k
        let minSimdRows = Self.aqMatmulMinSimdRows(isMetal4TensorCapable: isMetal4TensorCapable)
        let useNaxSmall = supportsSimdgroupGemm && rows >= minSimdRows && n % 64 == 0 && k % 64 == 0
        if weight.isSHVQ && !useNaxSmall {
            var r0 = 0
            while r0 < rows {
                let chunkRows = min(16, rows - r0)
                let xChunk = r0 == 0 ? input : input.slice(byteOffset: r0 * k * 2, count: chunkRows * k)
                let yChunk = r0 == 0 ? output : output.slice(byteOffset: r0 * n * 2, count: chunkRows * n)
                try QWGemmAQ.encodeDecodeT4(
                    enc, hal: hal, blocks: weight.blocks, x: xChunk, y16: yChunk,
                    n: n, k: k, bits: weight.bits, group: weight.groupSize,
                    rows: chunkRows, isSHVQ: true
                )
                r0 += chunkRows
            }
        } else if rows == 1 {
            enc.setComputePipelineState(qps.decodeT4)
            weight.blocks.bind(enc, index: 0)
            input.bind(enc, index: 1)
            output.bind(enc, index: 3)
            var nU = UInt32(n) | 0x4000_0000, kU = UInt32(k)
            enc.setBytes(&nU, length: 4, index: 4)
            enc.setBytes(&kU, length: 4, index: 5)
            output.bind(enc, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (n + 15) / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if !useNaxSmall {
            enc.setComputePipelineState(qps.decodeT4)
            weight.blocks.bind(enc, index: 0)
            var kU = UInt32(k)
            enc.setBytes(&kU, length: 4, index: 5)
            var r0 = 0
            while r0 < rows {
                let rem = rows - r0
                let chunkRows = (rem > 4 && rem - 4 == 1) ? 3 : min(4, rem)
                let xChunk = input.slice(byteOffset: r0 * k * 2, count: chunkRows * k)
                let yChunk = output.slice(byteOffset: r0 * n * 2, count: chunkRows * n)
                xChunk.bind(enc, index: 1)
                yChunk.bind(enc, index: 3)
                yChunk.bind(enc, index: 8)
                var nU = UInt32(n) | 0x4000_0000 | (UInt32(chunkRows) << 24)
                enc.setBytes(&nU, length: 4, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (n + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                r0 += chunkRows
            }
        } else if isMetal4TensorCapable && rows <= 16 && (
            (!weight.isSHVQ && (n / 128) < max(1, gpuCores))
            || (weight.isSHVQ
                && QWGemmAQ.naxTG16F32KernelName(bits: weight.bits, group: weight.groupSize, isSHVQ: true) != nil
                && n >= 1024 && k >= 1024)
        ) {
            try QWGemm.encodeNaxF32(enc, hal: hal, weight: weight, x16: input, y16: input, y32: output, rows: rows)
        } else if let pso = qps.gemmBatched {
            encodeSmallTileNAX(enc, pso: pso, weight: weight, input: input, output: output, rows: rows)
        } else {
            throw QWDFlashError.state("QWDFlashDrafter: missing NAX GEMM pipeline for \(weight.formatName)")
        }
    }

    func encodeAQGateUpMatmul(
        _ enc: any MTLComputeCommandEncoder,
        weight: QWWeightView,
        input: QWTensorValue,
        output: QWTensorValue,
        rows: Int
    ) throws {
        if weight.isSWAR {
            let clampSpec = config.swigluLimit > 0
                ? QWSwiGLUClampSpec(limit: config.swigluLimit, postSilu: false)
                : nil
            try QWGemmSWAR.encodeSwiGLU(
                enc, hal: hal, weight: weight, x: input, out16: output,
                rows: rows, intermediate: config.intermediateSize,
                swigluClamp: clampSpec, scratch: w4a8Scratch
            )
            return
        }
        if weight.isInt8NAX {
            let clampSpec = config.swigluLimit > 0
                ? QWSwiGLUClampSpec(limit: config.swigluLimit, postSilu: false)
                : nil
            try QWGemmW4A8.encodeSwiGLU(
                enc, hal: hal, weight: weight, x: input, out16: output,
                rows: rows, intermediate: config.intermediateSize,
                swigluClamp: clampSpec, scratch: w4a8Scratch
            )
            return
        }
        let key = DrafterQuantKey(bits: weight.bits, group: weight.groupSize, isSHVQ: weight.isSHVQ)
        guard let qps = quantPSOs[key] else {
            throw QWDFlashError.state("QWDFlashDrafter: missing quant pipelines for \(weight.formatName)")
        }
        let H = config.hiddenSize
        let I = config.intermediateSize
        let clampSpec = config.swigluLimit > 0
            ? QWSwiGLUClampSpec(limit: config.swigluLimit, postSilu: false)
            : nil
        let minSimdRows = isMetal4TensorCapable ? 4 : 8
        if supportsSimdgroupGemm && rows >= minSimdRows && H % 64 == 0 && I % 32 == 0
            && QWGemm.supportsDenseSwiGLUNax(weight, useNAX: isMetal4TensorCapable) {
            try QWGemm.encodeDenseSwiGLUNax(
                enc, hal: hal, weight: weight, x16: input, out16: output,
                rows: rows, intermediate: I, swigluClamp: clampSpec
            )
            return
        }
        let minMatmulSimdRows = Self.aqMatmulMinSimdRows(isMetal4TensorCapable: isMetal4TensorCapable)
        if (config.swigluLimit > 0 && draftLogits.bytes >= rows * 2 * I * 2)
            || (supportsSimdgroupGemm && rows >= minMatmulSimdRows && canUseNAXGateUpScratch(rows: rows, h: H, i: I)) {
            let guScratch = QWTensorValue(region: draftLogits.region, offset: draftLogits.offset,
                                          shape: QWTensorShape([rows * 2 * I], .f16))
            try encodeAQMatmul(enc, weight: weight, input: input, output: guScratch, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            encodeSiluMulF16(enc, gu: guScratch, out: output, rows: rows, i: I)
            return
        }
        let fuseFwht = isRotatedDrafter && !weight.isIncumbentContainer && (I % 32 == 0)
        enc.setComputePipelineState(qps.siluPair)
        weight.blocks.bind(enc, index: 0)
        var kU = UInt32(H)
        enc.setBytes(&kU, length: 4, index: 5)
        let tgWidth = (I + 31) / 32
        var r0 = 0
        while r0 < rows {
            let rem = rows - r0
            let chunkRows = (rem > 4 && rem - 4 == 1) ? 3 : min(4, rem)
            let xChunk = input.slice(byteOffset: r0 * H * 2, count: chunkRows * H)
            let yChunk = output.slice(byteOffset: r0 * I * 2, count: chunkRows * I)
            xChunk.bind(enc, index: 1)
            yChunk.bind(enc, index: 3)
            yChunk.bind(enc, index: 8)
            var nU = UInt32(2 * I) | 0x4000_0000 | (UInt32(chunkRows) << 24) | (fuseFwht ? 0x8000_0000 : 0)
            enc.setBytes(&nU, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: tgWidth, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            r0 += chunkRows
        }
    }
}
