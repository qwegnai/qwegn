// QWAttnSinkRel+Sparse.swift — Sparse LSA / e-means-4096 prefill (NAX) and Split-KV GQA decode
// encoders for QWAttnSinkRel (`f16`, `q8`, `q4`).
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWKV

extension QWAttnSinkRel {
    /// Active-length power-of-two bucket ceiling (`>= 16384`, `<= ringCap`) for global Split-KV spans.
    public static func globalSplitBucketCeiling(ringCap: Int, activeKVLen: Int) -> Int {
        let cap = max(1, ringCap)
        let clampedLen = max(1, activeKVLen)
        var bucket = 16_384
        while bucket < clampedLen && bucket < cap {
            bucket <<= 1
        }
        return min(cap, bucket)
    }

    /// Bucketed key-block span (128 sliding; active-length power-of-two global) keeping Split-KV reduction order exact.
    public static func splitSpan(
        ringCap: Int,
        slidingWindow: Int,
        activeKVLen: Int?,
        maxSplits: Int = maxSplits
    ) -> Int {
        let spanCap: Int
        if slidingWindow > 0 {
            spanCap = slidingWindow + maxDecodeBatchTokens
        } else if let kvLen = activeKVLen {
            spanCap = globalSplitBucketCeiling(ringCap: ringCap, activeKVLen: kvLen)
        } else {
            spanCap = max(1, ringCap)
        }
        let denom = slidingWindow > 0 ? max(1, maxSplits - 1) : max(1, maxSplits)
        let minSpan = (spanCap + denom - 1) / denom
        if slidingWindow > 0 { return max(128, ((minSpan + 127) / 128) * 128) }
        return max(256, ((minSpan + 255) / 256) * 256)
    }

    /// Sub-splits a linear batch (`T >= 2`) straddling a global power-of-two span bucket so `T=1 == T>=2` to 0 ULPs.
    internal func encodeDecodeAcrossBucketBoundary(
        _ enc: any MTLComputeCommandEncoder,
        config: QWSinkRelConfig,
        q: QWTensorValue,
        r: QWTensorValue?,
        relProj: QWTensorValue?,
        sink: QWTensorValue?,
        gate: QWTensorValue?,
        kv: QWSinkRelKVCache,
        partials: QWSinkRelPartials?,
        out: QWTensorValue,
        T: Int,
        posOffset: Int,
        resolvedKVLen: Int
    ) throws {
        try validateCommon(
            config: config, q: q, r: r, relProj: relProj, sink: sink, gate: gate,
            kv: kv, out: out, T: T, posOffset: posOffset, kvLen: resolvedKVLen, isPrefill: false
        )
        let firstCeiling = Self.globalSplitBucketCeiling(ringCap: kv.ringCap, activeKVLen: posOffset + 1)
        let splitIdx = max(1, min(T - 1, firstCeiling - posOffset))
        let qRowElems = config.nH * config.headDim
        let rRowElems = config.nH * config.dRel
        let sRowElems = config.nH
        func sliceBF16(_ tv: QWTensorValue?, startRow: Int, rows: Int, rowElems: Int) -> QWTensorValue? {
            guard let tv else { return nil }
            return tv.slice(byteOffset: startRow * rowElems * 2, count: rows * rowElems, dtype: .bf16)
        }
        try encodeDecode(
            enc, config: config,
            q: sliceBF16(q, startRow: 0, rows: splitIdx, rowElems: qRowElems)!,
            r: sliceBF16(r, startRow: 0, rows: splitIdx, rowElems: rRowElems),
            relProj: relProj,
            sink: sliceBF16(sink, startRow: 0, rows: splitIdx, rowElems: sRowElems),
            gate: sliceBF16(gate, startRow: 0, rows: splitIdx, rowElems: qRowElems),
            kv: kv, partials: partials,
            out: sliceBF16(out, startRow: 0, rows: splitIdx, rowElems: qRowElems)!,
            T: splitIdx, posOffset: posOffset, kvLen: posOffset + splitIdx, splits: nil, treeMeta: nil
        )
        enc.memoryBarrier(scope: .buffers)
        let tailT = T - splitIdx
        try encodeDecode(
            enc, config: config,
            q: sliceBF16(q, startRow: splitIdx, rows: tailT, rowElems: qRowElems)!,
            r: sliceBF16(r, startRow: splitIdx, rows: tailT, rowElems: rRowElems),
            relProj: relProj,
            sink: sliceBF16(sink, startRow: splitIdx, rows: tailT, rowElems: sRowElems),
            gate: sliceBF16(gate, startRow: splitIdx, rows: tailT, rowElems: qRowElems),
            kv: kv, partials: partials,
            out: sliceBF16(out, startRow: splitIdx, rows: tailT, rowElems: qRowElems)!,
            T: tailT, posOffset: posOffset + splitIdx, kvLen: resolvedKVLen, splits: nil, treeMeta: nil
        )
    }

    private struct SparseMeta {
        var listStride: UInt32
        var rowIndexed: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
    }

    private func prefillSparsePipeline(_ mode: QWKVMode) throws -> any MTLComputePipelineState {
        let pso: (any MTLComputePipelineState)? = switch mode {
        case .f16: psoPrefillSparseF16
        case .q8:  psoPrefillSparseQ8
        case .q4:  psoPrefillSparseQ4
        }
        if let pso { return pso }
        let useNAX = hal.caps.isMetal4TensorCapable
        guard useNAX || hal.caps.supportsSimdgroupMMA else {
            throw QWAttnSinkRelError.unsupportedHardware(
                "Sparse sink/rel prefill requires Apple7+ simdgroup or Apple10+ NAX hardware"
            )
        }
        return try hal.pipeline(Self.prefillSparseKernelName(mode, useNAX: useNAX))
    }

    private func decodeSparsePipeline(_ mode: QWKVMode) throws -> any MTLComputePipelineState {
        let cached: (any MTLComputePipelineState)? = switch mode {
        case .f16: psoDecodeSparseF16
        case .q8:  psoDecodeSparseQ8
        case .q4:  psoDecodeSparseQ4
        }
        return try cached ?? hal.pipeline(Self.decodeSparseKernelName(mode))
    }

    private func validateIntTensor(_ t: QWTensorValue, minElements: Int, name: String) throws {
        guard t.shape.dtype == .i32 else {
            throw QWAttnSinkRelError.badShape("\(name) must be .i32, got \(t.shape.dtype)")
        }
        let reg = t.region
        guard reg.base >= 0, reg.length >= 0,
              reg.base <= reg.buffer.length, reg.length <= reg.buffer.length - reg.base,
              t.offset >= 0, t.offset <= reg.length, t.bytes <= reg.length - t.offset,
              (reg.base + t.offset) % 4 == 0,
              t.shape.elementCount >= minElements
        else {
            throw QWAttnSinkRelError.badShape(
                "\(name) invalid bounds/alignment: elems=\(t.shape.elementCount) need=\(minElements)"
            )
        }
    }

    /// Encode sparse NAX FlashAttention prefill over LSA / e-means-4096 selected 4-token blocks plus causal tail.
    public func encodePrefillSparse(
        _ enc: any MTLComputeCommandEncoder,
        config: QWSinkRelConfig,
        q: QWTensorValue,
        r: QWTensorValue? = nil,
        relProj: QWTensorValue? = nil,
        sink: QWTensorValue? = nil,
        gate: QWTensorValue? = nil,
        kv: QWSinkRelKVCache,
        out: QWTensorValue,
        blockList: QWTensorValue,
        blockCount: QWTensorValue,
        listStride: Int,
        T: Int,
        posOffset: Int = 0,
        kvLen: Int? = nil,
        perTileBlockList: Bool? = nil
    ) throws {
        let resolvedKVLen = kvLen ?? (posOffset + T)
        try validateCommon(
            config: config, q: q, r: r, relProj: relProj, sink: sink, gate: gate,
            kv: kv, out: out, T: T, posOffset: posOffset, kvLen: resolvedKVLen, isPrefill: true
        )
        guard listStride >= 0 else {
            throw QWAttnSinkRelError.badShape("listStride \(listStride) must be >= 0")
        }
        let useNAX = hal.caps.isMetal4TensorCapable
        let pso = try prefillSparsePipeline(config.kvMode)
        let gqa = config.nH / config.nKV
        let limit = pso.effectiveMaxThreadsPerThreadgroup
        let twoSG = useNAX || (64 * gqa <= limit)
        let tileRows = useNAX ? 32 : (twoSG ? 16 : 8)
        let tgWidth = (twoSG ? 64 : 32) * gqa
        guard tgWidth <= limit else {
            throw QWAttnSinkRelError.unsupportedHardware(
                "sparse prefill threadgroup \(tgWidth) (gqa \(gqa)) exceeds PSO limit \(limit)"
            )
        }
        let listTiles = (T + 31) / 32
        let numTiles = (T + tileRows - 1) / tileRows
        let isCompactTile = perTileBlockList
            ?? (blockCount.shape.elementCount < T || blockList.shape.elementCount < T * listStride)
        let reqRows = isCompactTile ? listTiles : T
        try validateIntTensor(blockCount, minElements: reqRows, name: "blockCount")
        try validateIntTensor(blockList, minElements: reqRows * listStride, name: "blockList")

        var params = makeMetalParams(
            config: config, T: T, posOffset: posOffset, kvLen: resolvedKVLen,
            ringCap: kv.ringCap, splits: 1
        )
        var sp = SparseMeta(listStride: UInt32(listStride), rowIndexed: isCompactTile ? 0 : 1)

        enc.setComputePipelineState(pso)
        q.bind(enc, index: 0)
        bindOptionalTensor(r, active: config.hasRelBias, enc: enc, index: 1)
        bindOptionalTensor(relProj, active: config.hasRelBias, enc: enc, index: 2)
        bindOptionalTensor(sink, active: config.hasSink, enc: enc, index: 3)
        bindOptionalTensor(gate, active: config.hasOutGate, enc: enc, index: 4)
        enc.setBuffer(kv.kCache.buffer, offset: kv.kCache.base, index: 5)
        enc.setBuffer(kv.vCache.buffer, offset: kv.vCache.base, index: 6)
        bindMetaRegion(kv.kMeta, enc: enc, index: 7)
        bindMetaRegion(kv.vMeta, enc: enc, index: 8)
        out.bind(enc, index: 9)
        enc.setBytes(&params, length: MemoryLayout<MetalParams>.stride, index: 10)
        blockList.bind(enc, index: 11)
        blockCount.bind(enc, index: 12)
        enc.setBytes(&sp, length: MemoryLayout<SparseMeta>.stride, index: 13)

        enc.dispatchCheckedThreadgroups(
            MTLSize(width: numTiles, height: config.nKV, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1),
            pipeline: pso
        )
    }

    /// Encode sparse Split-KV GQA decode & verify (`T = 1...16`, optional tree mask) over selected blocks + tail.
    public func encodeDecodeSparse(
        _ enc: any MTLComputeCommandEncoder,
        config: QWSinkRelConfig,
        q: QWTensorValue,
        r: QWTensorValue? = nil,
        relProj: QWTensorValue? = nil,
        sink: QWTensorValue? = nil,
        gate: QWTensorValue? = nil,
        kv: QWSinkRelKVCache,
        partials: QWSinkRelPartials? = nil,
        out: QWTensorValue,
        blockList: QWTensorValue,
        blockCount: QWTensorValue,
        listStride: Int,
        T: Int,
        posOffset: Int,
        kvLen: Int? = nil,
        splits: Int? = nil,
        treeMeta: TreeMeta? = nil,
        effectiveBudgetTokens: Int? = nil
    ) throws {
        let resolvedKVLen = kvLen ?? (posOffset + T)
        try validateCommon(
            config: config, q: q, r: r, relProj: relProj, sink: sink, gate: gate,
            kv: kv, out: out, T: T, posOffset: posOffset, kvLen: resolvedKVLen, isPrefill: false
        )
        guard listStride >= 0 else {
            throw QWAttnSinkRelError.badShape("listStride \(listStride) must be >= 0")
        }
        try validateIntTensor(blockCount, minElements: 1, name: "blockCount")
        try validateIntTensor(blockList, minElements: listStride, name: "blockList")

        let gqa = config.nH / config.nKV
        let activeListKeys = min(listStride * 4, max(0, effectiveBudgetTokens ?? (listStride * 4)))
        let approxKeys = min(resolvedKVLen, activeListKeys + (posOffset & 3) + T)
        let resolvedSplits = splits ?? Self.splits(
            forKeys: approxKeys, kvHeads: config.nKV, batchTokens: T,
            slidingWindow: config.slidingWindow, gpuCores: hal.caps.gpuCores, gqa: gqa
        )
        guard (1...Self.maxSplits).contains(resolvedSplits) else {
            throw QWAttnSinkRelError.badShape("splits \(resolvedSplits) out of range 1...\(Self.maxSplits)")
        }

        let partO: QWMRegion
        let partML: QWMRegion
        if resolvedSplits > 1 {
            guard let partials else {
                throw QWAttnSinkRelError.badShape("splits=\(resolvedSplits) > 1 requires QWSinkRelPartials")
            }
            let need = Self.partialsBytes(
                tokens: T, qHeads: config.nH, headDim: config.headDim, splits: resolvedSplits
            )
            try validateRegion(partials.partO, minBytes: need.partOBytes, alignBytes: 4, name: "partO")
            try validateRegion(partials.partML, minBytes: need.partMLBytes, alignBytes: 8, name: "partML")
            partO = partials.partO
            partML = partials.partML
        } else {
            partO = partials?.partO ?? dummyRegion
            partML = partials?.partML ?? dummyRegion
        }

        var params = makeMetalParams(
            config: config, T: T, posOffset: posOffset, kvLen: resolvedKVLen,
            ringCap: kv.ringCap, splits: resolvedSplits
        )
        var tm = Self.packTreeMeta(treeMeta)
        let decodeSparsePSO = try decodeSparsePipeline(config.kvMode)
        enc.setComputePipelineState(decodeSparsePSO)
        q.bind(enc, index: 0)
        bindOptionalTensor(r, active: config.hasRelBias, enc: enc, index: 1)
        bindOptionalTensor(relProj, active: config.hasRelBias, enc: enc, index: 2)
        bindOptionalTensor(sink, active: config.hasSink, enc: enc, index: 3)
        bindOptionalTensor(gate, active: config.hasOutGate, enc: enc, index: 4)
        enc.setBuffer(kv.kCache.buffer, offset: kv.kCache.base, index: 5)
        enc.setBuffer(kv.vCache.buffer, offset: kv.vCache.base, index: 6)
        bindMetaRegion(kv.kMeta, enc: enc, index: 7)
        bindMetaRegion(kv.vMeta, enc: enc, index: 8)
        out.bind(enc, index: 9)
        enc.setBuffer(partO.buffer, offset: partO.base, index: 10)
        enc.setBuffer(partML.buffer, offset: partML.base, index: 11)
        enc.setBytes(&params, length: MemoryLayout<MetalParams>.stride, index: 12)
        enc.setBytes(&tm, length: MemoryLayout<MetalTreeMeta>.stride, index: 13)
        blockList.bind(enc, index: 14)
        blockCount.bind(enc, index: 15)

        let gChunks = (gqa + 3) / 4
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: resolvedSplits, height: config.nKV * gChunks, depth: (T + 15) / 16),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: decodeSparsePSO
        )

        if resolvedSplits > 1 {
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(psoCombine)
            enc.setBuffer(partO.buffer, offset: partO.base, index: 0)
            enc.setBuffer(partML.buffer, offset: partML.base, index: 1)
            bindOptionalTensor(gate, active: config.hasOutGate, enc: enc, index: 2)
            out.bind(enc, index: 3)
            enc.setBytes(&params, length: MemoryLayout<MetalParams>.stride, index: 4)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: config.nH, height: T, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                pipeline: psoCombine
            )
        }
    }
}
