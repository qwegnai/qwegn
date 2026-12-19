// QWDecisionTopologyAttn.swift — Generalized attention topology, Split-K NAX, & head-wise sigmoid gate encoder.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc

private struct QWTopoAttnMetalParams {
    var qLen: UInt32
    var kvLen: UInt32
    var qOffset: UInt32
    var qHeads: UInt32
    var kvHeads: UInt32
    var headDim: UInt32
    var topologyMode: UInt32
    var stateEndPos: UInt32
    var mediaPrefixLen: UInt32
    var slidingWindow: UInt32
    var scale: Float
    var gqaTile: UInt32
    var splitKVLen: UInt32
    var numSplits: UInt32
}

private struct QWTopoSplitCombineMetalParams {
    var qLen: UInt32
    var qHeads: UInt32
    var headDim: UInt32
    var numSplits: UInt32
}

private struct QWSigmoidGateMetalParams {
    var seqLen: UInt32
    var qHeads: UInt32
    var headDim: UInt32
}

/// Evaluates arbitrary decision attention topologies and optional head-wise sigmoid gates on Metal.
public final class QWDecisionTopologyAttn: @unchecked Sendable {
    public struct SplitKScratch: @unchecked Sendable {
        public let partialO: QWTensorValue
        public let partialM: QWTensorValue
        public let partialL: QWTensorValue
        public let maxSplits: Int

        public init(
            partialO: QWTensorValue,
            partialM: QWTensorValue,
            partialL: QWTensorValue,
            maxSplits: Int
        ) {
            self.partialO = partialO
            self.partialM = partialM
            self.partialL = partialL
            self.maxSplits = maxSplits
        }
    }

    private let hal: QWHal
    private let psoPrefill: any MTLComputePipelineState
    private let psoPrefillNAX64: (any MTLComputePipelineState)?
    private let psoPrefillNAX128: (any MTLComputePipelineState)?
    private let psoPrefillI8NAX64: (any MTLComputePipelineState)?
    private let psoPrefillI8NAX128: (any MTLComputePipelineState)?
    private let psoSplitKNAX64: (any MTLComputePipelineState)?
    private let psoSplitKNAX128: (any MTLComputePipelineState)?
    private let psoSplitKI8NAX64: (any MTLComputePipelineState)?
    private let psoSplitKI8NAX128: (any MTLComputePipelineState)?
    private let psoSplitCombine: (any MTLComputePipelineState)?
    private let psoPrefillMMA64: (any MTLComputePipelineState)?
    private let psoPrefillMMA128: (any MTLComputePipelineState)?
    private let psoSigmoidGate: any MTLComputePipelineState

    public init(hal: QWHal) throws {
        self.hal = hal
        self.psoPrefill = try hal.pipeline("qwg_attn_topology_prefill_f16")
        self.psoSigmoidGate = try hal.pipeline("qwg_attn_headwise_sigmoid_gate_f16")
        if hal.caps.isMetal4TensorCapable {
            self.psoPrefillNAX64 = try hal.pipeline("qwg_attn_topology_prefill_nax_d64")
            self.psoPrefillNAX128 = try hal.pipeline("qwg_attn_topology_prefill_nax_d128")
            self.psoPrefillI8NAX64 = try hal.pipeline("qwg_attn_topology_prefill_i8_nax_d64")
            self.psoPrefillI8NAX128 = try hal.pipeline("qwg_attn_topology_prefill_i8_nax_d128")
            self.psoSplitKNAX64 = try hal.pipeline("qwg_attn_topology_prefill_splitk_nax_d64")
            self.psoSplitKNAX128 = try hal.pipeline("qwg_attn_topology_prefill_splitk_nax_d128")
            self.psoSplitKI8NAX64 = try hal.pipeline("qwg_attn_topology_prefill_splitk_i8_nax_d64")
            self.psoSplitKI8NAX128 = try hal.pipeline("qwg_attn_topology_prefill_splitk_i8_nax_d128")
            self.psoSplitCombine = try hal.pipeline("qwg_attn_topology_splitk_combine_f16")
            self.psoPrefillMMA64 = nil
            self.psoPrefillMMA128 = nil
        } else if hal.caps.supportsSimdgroupMMA {
            self.psoPrefillNAX64 = nil
            self.psoPrefillNAX128 = nil
            self.psoPrefillI8NAX64 = nil
            self.psoPrefillI8NAX128 = nil
            self.psoSplitKNAX64 = nil
            self.psoSplitKNAX128 = nil
            self.psoSplitKI8NAX64 = nil
            self.psoSplitKI8NAX128 = nil
            self.psoSplitCombine = nil
            self.psoPrefillMMA64 = try hal.pipeline("qwg_attn_topology_prefill_mma_d64")
            self.psoPrefillMMA128 = try hal.pipeline("qwg_attn_topology_prefill_mma_d128")
        } else {
            self.psoPrefillNAX64 = nil
            self.psoPrefillNAX128 = nil
            self.psoPrefillI8NAX64 = nil
            self.psoPrefillI8NAX128 = nil
            self.psoSplitKNAX64 = nil
            self.psoSplitKNAX128 = nil
            self.psoSplitKI8NAX64 = nil
            self.psoSplitKI8NAX128 = nil
            self.psoSplitCombine = nil
            self.psoPrefillMMA64 = nil
            self.psoPrefillMMA128 = nil
        }
    }

    public static func topologyCode(for topology: QWDecisionModelConfig.AttentionTopology) -> UInt32 {
        switch topology {
        case .causal: return 0
        case .prefixBidirectional: return 1
        case .promptBidirectional: return 2
        case .packedSet: return 3
        case .bidirectionalEncoder: return 4
        case .packedSharedStateIsolated: return 5
        }
    }

    public func selectGQATile(qLen: Int, kvLen: Int, qHeads: Int, kvHeads: Int) -> Int {
        let gqaRatio = max(1, qHeads / max(1, kvHeads))
        let qTiles32 = (qLen + 31) / 32
        let cores = max(1, hal.caps.gpuCores)
        if gqaRatio % 4 == 0 && (kvLen >= 512 || (qHeads / 4) * qTiles32 >= cores * 2) {
            return 4
        }
        if gqaRatio % 2 == 0 {
            return 2
        }
        return 1
    }

    public func recommendedSplitCount(
        qLen: Int,
        kvLen: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int
    ) -> Int {
        guard hal.caps.isMetal4TensorCapable,
              headDim == 64 || headDim == 128,
              kvLen >= 1024, qLen > 0, qLen <= 1024 else {
            return 1
        }
        let gqaTile = selectGQATile(qLen: qLen, kvLen: kvLen, qHeads: qHeads, kvHeads: kvHeads)
        let bm = (gqaTile == 1) ? 64 : 32
        let baseTGs = max(1, (qHeads / gqaTile) * ((qLen + bm - 1) / bm))
        let targetTGs = max(1, hal.caps.gpuCores) * 8
        guard baseTGs < targetTGs else { return 1 }
        let desired = (targetTGs + baseTGs - 1) / baseTGs
        let maxByKV = max(1, kvLen / 512)
        return max(1, min(16, min(desired, maxByKV)))
    }

    public func encodePrefill(
        _ enc: any MTLComputeCommandEncoder,
        q: QWTensorValue,
        k: QWTensorValue,
        v: QWTensorValue,
        groupIds: QWTensorValue,
        out: QWTensorValue,
        seqLen: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        topology: QWDecisionModelConfig.AttentionTopology,
        stateEndPos: Int = 0,
        mediaPrefixLen: Int = 0,
        slidingWindow: Int = 0,
        scale: Float? = nil,
        forceScalar: Bool = false,
        forceMMA: Bool = false,
        qLen: Int? = nil,
        qOffset: Int = 0,
        kState: QWTensorValue? = nil,
        vState: QWTensorValue? = nil,
        splitKVLen: Int = 0,
        splitKScratch: SplitKScratch? = nil,
        forceSplits: Int? = nil,
        forceFP16: Bool = false,
        forceInt8QK: Bool = false
    ) throws {
        let effectiveQLen = qLen ?? seqLen
        let (kStateBound, vStateBound) = try validatePrefillInputs(
            q: q, k: k, v: v, groupIds: groupIds, out: out,
            seqLen: seqLen, effectiveQLen: effectiveQLen, qOffset: qOffset,
            qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            slidingWindow: slidingWindow, splitKVLen: splitKVLen,
            kState: kState, vState: vState
        )
        let effectiveMediaPrefixLen: Int = switch topology {
        case .bidirectionalEncoder(let isolate): isolate ? max(0, mediaPrefixLen) : 0
        default: max(0, mediaPrefixLen)
        }
        let useNAX = !forceScalar && !forceMMA && hal.caps.isMetal4TensorCapable && (headDim == 64 || headDim == 128)
        let gqaTile = useNAX ? selectGQATile(qLen: effectiveQLen, kvLen: seqLen, qHeads: qHeads, kvHeads: kvHeads) : 1
        let requestedSplits: Int
        if useNAX, let scratch = splitKScratch, scratch.maxSplits >= 2 {
            let rec = forceSplits ?? recommendedSplitCount(
                qLen: effectiveQLen, kvLen: seqLen, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim
            )
            requestedSplits = min(scratch.maxSplits, max(1, rec))
        } else {
            requestedSplits = 1
        }
        var params = QWTopoAttnMetalParams(
            qLen: UInt32(effectiveQLen), kvLen: UInt32(seqLen), qOffset: UInt32(qOffset),
            qHeads: UInt32(qHeads), kvHeads: UInt32(kvHeads), headDim: UInt32(headDim),
            topologyMode: Self.topologyCode(for: topology),
            stateEndPos: UInt32(max(0, stateEndPos)),
            mediaPrefixLen: UInt32(effectiveMediaPrefixLen),
            slidingWindow: UInt32(max(0, slidingWindow)),
            scale: scale ?? (1.0 / sqrtf(Float(headDim))),
            gqaTile: UInt32(gqaTile), splitKVLen: UInt32(splitKVLen), numSplits: UInt32(requestedSplits)
        )
        let useInt8QK = useNAX && !forceFP16 && (forceInt8QK || seqLen >= 1024)
        if useNAX, requestedSplits >= 2, let scratch = splitKScratch,
           let splitPSO = (headDim == 64
                ? (useInt8QK ? psoSplitKI8NAX64 : psoSplitKNAX64)
                : (useInt8QK ? psoSplitKI8NAX128 : psoSplitKNAX128)),
           let combinePSO = psoSplitCombine {
            try encodeSplitKNAX(
                enc, splitPSO: splitPSO, combinePSO: combinePSO,
                q: q, k: k, v: v, groupIds: groupIds, out: out,
                kState: kStateBound, vState: vStateBound, scratch: scratch,
                params: &params, effectiveQLen: effectiveQLen, qHeads: qHeads,
                headDim: headDim, gqaTile: gqaTile, requestedSplits: requestedSplits
            )
            return
        }
        try encodeSinglePassPrefill(
            enc, q: q, k: k, v: v, groupIds: groupIds, out: out,
            kState: kStateBound, vState: vStateBound, params: &params,
            effectiveQLen: effectiveQLen, qHeads: qHeads, headDim: headDim,
            gqaTile: gqaTile, useNAX: useNAX, useInt8QK: useInt8QK,
            forceScalar: forceScalar, forceMMA: forceMMA
        )
    }

    private func validatePrefillInputs(
        q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
        groupIds: QWTensorValue, out: QWTensorValue,
        seqLen: Int, effectiveQLen: Int, qOffset: Int,
        qHeads: Int, kvHeads: Int, headDim: Int,
        slidingWindow: Int, splitKVLen: Int,
        kState: QWTensorValue?, vState: QWTensorValue?
    ) throws -> (QWTensorValue, QWTensorValue) {
        guard seqLen > 0, effectiveQLen > 0, qOffset >= 0, qOffset + effectiveQLen <= seqLen,
              qHeads > 0, kvHeads > 0, headDim > 0, headDim <= 256,
              qHeads % kvHeads == 0, slidingWindow >= 0, splitKVLen >= 0, splitKVLen < seqLen,
              q.shape.dtype == .f16, k.shape.dtype == .f16, v.shape.dtype == .f16,
              out.shape.dtype == .f16, groupIds.shape.dtype == .i32,
              q.shape.elementCount == effectiveQLen * qHeads * headDim,
              out.shape.elementCount == effectiveQLen * qHeads * headDim,
              groupIds.shape.elementCount == seqLen else {
            throw QWAttnError.badShape("topology attention prefill shape/dtype mismatch")
        }
        let kvSuffixRows = seqLen - splitKVLen
        guard k.shape.elementCount == kvSuffixRows * kvHeads * headDim,
              v.shape.elementCount == kvSuffixRows * kvHeads * headDim else {
            throw QWAttnError.badShape("topology attention KV suffix shape mismatch")
        }
        guard splitKVLen > 0 else { return (k, v) }
        guard let ks = kState, let vs = vState,
              ks.shape.dtype == .f16, vs.shape.dtype == .f16,
              ks.shape.elementCount == splitKVLen * kvHeads * headDim,
              vs.shape.elementCount == splitKVLen * kvHeads * headDim else {
            throw QWAttnError.badShape("topology attention two-segment kState/vState shape mismatch")
        }
        return (ks, vs)
    }

    private func encodeSplitKNAX(
        _ enc: any MTLComputeCommandEncoder,
        splitPSO: any MTLComputePipelineState, combinePSO: any MTLComputePipelineState,
        q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
        groupIds: QWTensorValue, out: QWTensorValue,
        kState: QWTensorValue, vState: QWTensorValue, scratch: SplitKScratch,
        params: inout QWTopoAttnMetalParams,
        effectiveQLen: Int, qHeads: Int, headDim: Int, gqaTile: Int, requestedSplits: Int
    ) throws {
        let neededO = requestedSplits * effectiveQLen * qHeads * headDim
        let neededML = requestedSplits * effectiveQLen * qHeads
        guard scratch.partialO.shape.dtype == .f32, scratch.partialO.shape.elementCount >= neededO,
              scratch.partialM.shape.dtype == .f32, scratch.partialM.shape.elementCount >= neededML,
              scratch.partialL.shape.dtype == .f32, scratch.partialL.shape.elementCount >= neededML else {
            throw QWAttnError.badShape("topology Split-K scratch buffer too small")
        }
        let bm = (gqaTile == 1) ? 64 : 32
        let tptg = (gqaTile == 4) ? 256 : 128
        enc.setComputePipelineState(splitPSO)
        q.bind(enc, index: 0); k.bind(enc, index: 1); v.bind(enc, index: 2); groupIds.bind(enc, index: 3)
        scratch.partialO.bind(enc, index: 4)
        enc.setBytes(&params, length: MemoryLayout<QWTopoAttnMetalParams>.stride, index: 5)
        kState.bind(enc, index: 6); vState.bind(enc, index: 7)
        scratch.partialM.bind(enc, index: 8); scratch.partialL.bind(enc, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: qHeads / gqaTile, height: (effectiveQLen + bm - 1) / bm, depth: requestedSplits),
            threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1)
        )
        enc.memoryBarrier(scope: .buffers)
        var cParams = QWTopoSplitCombineMetalParams(
            qLen: UInt32(effectiveQLen), qHeads: UInt32(qHeads),
            headDim: UInt32(headDim), numSplits: UInt32(requestedSplits)
        )
        enc.setComputePipelineState(combinePSO)
        scratch.partialO.bind(enc, index: 0); scratch.partialM.bind(enc, index: 1)
        scratch.partialL.bind(enc, index: 2); out.bind(enc, index: 3)
        enc.setBytes(&cParams, length: MemoryLayout<QWTopoSplitCombineMetalParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: qHeads, height: effectiveQLen, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    private func encodeSinglePassPrefill(
        _ enc: any MTLComputeCommandEncoder,
        q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
        groupIds: QWTensorValue, out: QWTensorValue,
        kState: QWTensorValue, vState: QWTensorValue, params: inout QWTopoAttnMetalParams,
        effectiveQLen: Int, qHeads: Int, headDim: Int, gqaTile: Int,
        useNAX: Bool, useInt8QK: Bool, forceScalar: Bool, forceMMA: Bool
    ) throws {
        func bindCommon(_ pso: any MTLComputePipelineState) {
            enc.setComputePipelineState(pso)
            q.bind(enc, index: 0); k.bind(enc, index: 1); v.bind(enc, index: 2)
            groupIds.bind(enc, index: 3); out.bind(enc, index: 4)
            enc.setBytes(&params, length: MemoryLayout<QWTopoAttnMetalParams>.stride, index: 5)
            kState.bind(enc, index: 6); vState.bind(enc, index: 7)
        }
        if useNAX, let naxPSO = (headDim == 64
            ? (useInt8QK ? psoPrefillI8NAX64 : psoPrefillNAX64)
            : (useInt8QK ? psoPrefillI8NAX128 : psoPrefillNAX128)) {
            let bm = (gqaTile == 1) ? 64 : 32
            let tptg = (gqaTile == 4) ? 256 : 128
            bindCommon(naxPSO)
            enc.dispatchThreadgroups(
                MTLSize(width: qHeads / gqaTile, height: (effectiveQLen + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1)
            )
            return
        }
        let mmaPSO: (any MTLComputePipelineState)?
        if forceScalar {
            mmaPSO = nil
        } else if forceMMA && (headDim == 64 || headDim == 128) && hal.caps.supportsSimdgroupMMA {
            let cached = (headDim == 64) ? psoPrefillMMA64 : psoPrefillMMA128
            mmaPSO = try cached ?? hal.pipeline("qwg_attn_topology_prefill_mma_d\(headDim)")
        } else if headDim == 64 || headDim == 128 {
            mmaPSO = (headDim == 64) ? psoPrefillMMA64 : psoPrefillMMA128
        } else {
            mmaPSO = nil
        }
        if let mmaPSO {
            bindCommon(mmaPSO)
            enc.dispatchThreadgroups(
                MTLSize(width: qHeads, height: (effectiveQLen + 31) / 32, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        bindCommon(psoPrefill)
        enc.dispatchThreadgroups(
            MTLSize(width: qHeads, height: effectiveQLen, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    public func encodeHeadwiseSigmoidGate(
        _ enc: any MTLComputeCommandEncoder,
        out: QWTensorValue,
        gate: QWTensorValue,
        seqLen: Int,
        qHeads: Int,
        headDim: Int
    ) throws {
        guard seqLen > 0, qHeads > 0, headDim > 0,
              out.shape.dtype == .f16, gate.shape.dtype == .f16,
              out.shape.elementCount == seqLen * qHeads * headDim,
              gate.shape.elementCount == seqLen * qHeads else {
            throw QWAttnError.badShape("headwise sigmoid gate shape/dtype mismatch")
        }
        var params = QWSigmoidGateMetalParams(
            seqLen: UInt32(seqLen),
            qHeads: UInt32(qHeads),
            headDim: UInt32(headDim)
        )
        enc.setComputePipelineState(psoSigmoidGate)
        out.bind(enc, index: 0)
        gate.bind(enc, index: 1)
        enc.setBytes(&params, length: MemoryLayout<QWSigmoidGateMetalParams>.stride, index: 2)
        let tgX = min(headDim, 32)
        let tgY = min(qHeads, 4)
        enc.dispatchThreads(
            MTLSize(width: headDim, height: qHeads, depth: seqLen),
            threadsPerThreadgroup: MTLSize(width: tgX, height: tgY, depth: 1)
        )
    }
}
