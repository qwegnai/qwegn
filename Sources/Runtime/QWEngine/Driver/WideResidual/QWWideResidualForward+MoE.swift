// QWWideResidualForward+MoE.swift — Shortcut Latent MoE (MXFP4_G32 + clamped ReLU2) & shared expert dispatch.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

extension QWWideResidualForward {
    func encodeMoE(
        cb: any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder,
        weight: QWWideResidualWeights.MoEFFNW,
        t: Int,
        sharedRotBuf: any MTLBuffer,
        sharedRawBuf: any MTLBuffer,
        routedRotBuf: any MTLBuffer,
        routedRawBuf: any MTLBuffer
    ) throws {
        let d = session.descriptor
        let e = weight.expertsW1.experts
        let kTop = d.expertsPerTok ?? 10
        let moeI = weight.expertsW1.rowsPerExpert
        let latent = weight.expertsW1.k
        let pairs = t * kTop

        let t = t
        profiler?.switchStage("moe_route_shared", cb: cb, enc: &enc, hal: hal)
        try QWGemmFP.encodeBF16(
            enc, hal: hal, weight: weight.gate,
            x: QWFPBufferSlice(buffer: routedRawBuf, offset: 0, bytes: t * d.hidden * 2),
            y: QWFPBufferSlice(buffer: session.routerLogitsBuf, offset: 0, bytes: t * e * 4),
            m: t, inDtype: .bf16, outDtype: .f32, minNaxRows: 17
        )
        try encodeLinear(
            enc, weight: weight.routedDownProj,
            xRotF16: routedRotBuf, xRawBF16: routedRawBuf,
            yBF16: session.moeLatentBuf, m: t
        )
        let sharedI = weight.sharedW1.n
        try encodeLinear(
            enc, weight: weight.sharedW1,
            xRotF16: sharedRotBuf, xRawBF16: sharedRawBuf,
            yBF16: session.denseInterBuf, m: t
        )
        enc.memoryBarrier(scope: .buffers)

        let shFlags: UInt32 = (weight.sharedW2.needsRotation ? 1 : 0) | (weight.sharedW2.needsRotation ? 0 : 2)
        encodeClampedReLU2(enc, srcBF16: session.denseInterBuf, outRotF16: session.denseInterBuf, outRawBF16: session.denseInterBuf, rows: t, width: sharedI, outFlags: shFlags)

        var rtp = WRRouterParams(
            T: UInt32(t), E: UInt32(e), K: UInt32(kTop),
            inIsF32: 1, routedScale: d.routedScalingFactor
        )
        enc.setComputePipelineState(pRouteSigmoidBias)
        enc.setBuffer(session.routerLogitsBuf, offset: 0, index: 0)
        enc.setBuffer(weight.routerBiases.buffer, offset: weight.routerBiases.offset, index: 1)
        enc.setBuffer(session.moeTopIdsBuf, offset: 0, index: 2)
        enc.setBuffer(session.moeTopWBuf, offset: 0, index: 3)
        enc.setBytes(&rtp, length: MemoryLayout<WRRouterParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let idsTV = QWTensorValue(region: QWMRegion(buffer: session.moeTopIdsBuf, base: 0, length: session.moeTopIdsBuf.length), offset: 0, shape: QWTensorShape([pairs], .i32))
        let expOffTV = QWTensorValue(region: QWMRegion(buffer: session.moeOffsetsBuf, base: 0, length: session.moeOffsetsBuf.length), offset: 0, shape: QWTensorShape([e + 1], .i32))
        let sortedPairTV = QWTensorValue(region: QWMRegion(buffer: session.moeSortedBuf, base: 0, length: session.moeSortedBuf.length), offset: 0, shape: QWTensorShape([pairs], .i32))
        let sortedTokTV = QWTensorValue(region: QWMRegion(buffer: session.moeSortedTokBuf, base: 0, length: session.moeSortedTokBuf.length), offset: 0, shape: QWTensorShape([pairs], .i32))
        let invPermTV = QWTensorValue(region: QWMRegion(buffer: session.moeInvPermBuf, base: 0, length: session.moeInvPermBuf.length), offset: 0, shape: QWTensorShape([pairs], .i32))
        let actExpTV = QWTensorValue(region: QWMRegion(buffer: session.moeActiveExpertsBuf, base: 0, length: session.moeActiveExpertsBuf.length), offset: 0, shape: QWTensorShape([e], .i32))
        let actArgsTV = QWTensorValue(region: QWMRegion(buffer: session.moeActiveArgsBuf, base: 0, length: session.moeActiveArgsBuf.length), offset: 0, shape: QWTensorShape([QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4], .i32))

        let latentSlice = QWFPBufferSlice(buffer: session.moeLatentBuf, offset: 0, bytes: t * latent * 2)
        let actSlice = QWFPBufferSlice(buffer: session.moeActBuf, offset: 0, bytes: pairs * moeI * 2)
        let slotOutSlice = QWFPBufferSlice(buffer: session.moeSlotOutBuf, offset: 0, bytes: pairs * latent * 2)
        let usedInvPerm: Bool
        profiler?.switchStage("moe_experts", cb: cb, enc: &enc, hal: hal)

        if t == 1 {
            let idsSlice = QWFPBufferSlice(idsTV)
            try QWGemmFP.encodeMoECompactMXFP4Down(
                enc, hal: hal, actIn: latentSlice, down: weight.expertsW1,
                expertOff: QWFPBufferSlice(expOffTV), activeExperts: idsSlice, activeArgs: QWFPBufferSlice(actArgsTV),
                sortedPairIdx: QWFPBufferSlice(sortedPairTV), slotOut: actSlice,
                topK: kTop, inDtype: .bf16, outDtype: .bf16, sortedOrder: false, useIndirectDispatch: false,
                maxActiveExperts: kTop, directT1: true, clampedReLU2: true, broadcastRow0: true
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemmFP.encodeMoECompactMXFP4Down(
                enc, hal: hal, actIn: actSlice, down: weight.expertsW2,
                expertOff: QWFPBufferSlice(expOffTV), activeExperts: idsSlice, activeArgs: QWFPBufferSlice(actArgsTV),
                sortedPairIdx: QWFPBufferSlice(sortedPairTV), slotOut: slotOutSlice,
                topK: kTop, inDtype: .bf16, outDtype: .bf16, sortedOrder: false, useIndirectDispatch: false,
                maxActiveExperts: kTop, directT1: true, clampedReLU2: false
            )
            usedInvPerm = false
        } else if (t <= 12 && pairs <= 128) || !hal.caps.supportsSimdgroupMMA {
            let bucketPlan = QWGemmFP.MoEActiveBucketPlan(experts: e, intermediate: moeI, hidden: latent)
            try QWGemm.encodeMoEGroupAndActiveBuckets(
                enc, hal: hal, ids: idsTV, expertOff: expOffTV,
                activeExperts: actExpTV, activeIndirect: actArgsTV,
                sortedPairIdx: sortedPairTV, sortedTok: sortedTokTV,
                experts: e, totalPairs: pairs, routes: kTop,
                plan: bucketPlan, invPerm: invPermTV
            )
            let maxAct = min(e, pairs)
            enc.memoryBarrier(scope: .buffers)
            try QWGemmFP.encodeMoECompactMXFP4Down(
                enc, hal: hal, actIn: latentSlice, down: weight.expertsW1,
                expertOff: QWFPBufferSlice(expOffTV), activeExperts: QWFPBufferSlice(actExpTV), activeArgs: QWFPBufferSlice(actArgsTV),
                sortedPairIdx: QWFPBufferSlice(sortedPairTV), slotOut: actSlice,
                topK: kTop, inDtype: .bf16, outDtype: .bf16, sortedOrder: true, useIndirectDispatch: false,
                maxActiveExperts: maxAct, clampedReLU2: true, sortedTok: QWFPBufferSlice(sortedTokTV)
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemmFP.encodeMoECompactMXFP4Down(
                enc, hal: hal, actIn: actSlice, down: weight.expertsW2,
                expertOff: QWFPBufferSlice(expOffTV), activeExperts: QWFPBufferSlice(actExpTV), activeArgs: QWFPBufferSlice(actArgsTV),
                sortedPairIdx: QWFPBufferSlice(sortedPairTV), slotOut: slotOutSlice,
                topK: kTop, inDtype: .bf16, outDtype: .bf16, sortedOrder: true, useIndirectDispatch: false,
                maxActiveExperts: maxAct, clampedReLU2: false
            )
            usedInvPerm = true
        } else {
            let tilePlan = QWGemm.MoETilePlan(experts: e, pairs: pairs, gateUpRows: moeI, downRows: latent)
            let te = QWTensorValue(region: QWMRegion(buffer: session.moeTileEBuf, base: 0, length: session.moeTileEBuf.length), offset: 0, shape: QWTensorShape([tilePlan.maxTiles], .i32))
            let tr = QWTensorValue(region: QWMRegion(buffer: session.moeTileRBuf, base: 0, length: session.moeTileRBuf.length), offset: 0, shape: QWTensorShape([tilePlan.maxTiles], .i32))
            let tc = QWTensorValue(region: QWMRegion(buffer: session.moeTileCountBuf, base: 0, length: session.moeTileCountBuf.length), offset: 0, shape: QWTensorShape([tilePlan.scratchInts], .i32))
            try QWGemm.encodeMoEGroupPairsF32(
                enc, hal: hal, ids: idsTV, expertOff: expOffTV,
                sortedPairIdx: sortedPairTV, sortedTok: sortedTokTV,
                experts: e, totalPairs: pairs, routes: kTop,
                invPerm: invPermTV, tileE: te, tileR: tr, tileCount: tc, tilePlan: tilePlan
            )
            if let prof = profiler {
                prof.switchStage("moe_experts", cb: cb, enc: &enc, hal: hal)
            } else {
                try hal.rotateEncoder(cb, &enc)
            }
            try QWGemmFP.encodeMoENaxMXFP4(
                enc, hal: hal, bank: weight.expertsW1, x: latentSlice, y: actSlice,
                expertOff: expOffTV, tileE: te, tileR: tr, tileCount: tc, tilePlan: tilePlan,
                inDtype: .bf16, outDtype: .bf16, sortedTok: sortedTokTV, isDownIndirect: false, clampedReLU2: true
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemmFP.encodeMoENaxMXFP4(
                enc, hal: hal, bank: weight.expertsW2, x: actSlice, y: slotOutSlice,
                expertOff: expOffTV, tileE: te, tileR: tr, tileCount: tc, tilePlan: tilePlan,
                inDtype: .bf16, outDtype: .bf16, sortedTok: nil, isDownIndirect: true, clampedReLU2: false
            )
            usedInvPerm = true
        }
        enc.memoryBarrier(scope: .buffers)

        let upFlags: UInt32 = (weight.routedUpProj.needsRotation ? 1 : 0) | (weight.routedUpProj.needsRotation ? 0 : 2)
        let latentEps = d.moeRoutingConfig?.latentNormEps ?? d.rmsEps
        var lcp = WRLatentCombineParams(
            T: UInt32(t), D: UInt32(latent), K: UInt32(kTop),
            inIsF32: 0, outFlags: upFlags, hasInvPerm: usedInvPerm ? 1 : 0, eps: latentEps
        )
        enc.setComputePipelineState(pLatentCombineNorm)
        enc.setBuffer(session.moeSlotOutBuf, offset: 0, index: 0)
        enc.setBuffer(session.moeTopWBuf, offset: 0, index: 1)
        enc.setBuffer(weight.routedNormW.buffer, offset: weight.routedNormW.offset, index: 2)
        enc.setBuffer(session.moeCombRotBuf, offset: 0, index: 3)
        enc.setBuffer(session.moeCombRawBuf, offset: 0, index: 4)
        enc.setBytes(&lcp, length: MemoryLayout<WRLatentCombineParams>.stride, index: 5)
        enc.setBuffer(session.moeInvPermBuf, offset: 0, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        profiler?.switchStage("moe_up_shared2", cb: cb, enc: &enc, hal: hal)

        try encodeLinear(enc, weight: weight.routedUpProj, xRotF16: session.moeCombRotBuf, xRawBF16: session.moeCombRawBuf, yBF16: session.updABuf, m: t)
        try encodeLinear(enc, weight: weight.sharedW2, xRotF16: session.denseInterBuf, xRawBF16: session.denseInterBuf, yBF16: session.updBBuf, m: t)
    }
}
