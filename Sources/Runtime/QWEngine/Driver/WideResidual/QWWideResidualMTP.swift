// QWWideResidualMTP.swift — Native mtp.0 drafter forward, verify-rollback, and speculative decode loop.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead

final class QWWideResidualMTP: @unchecked Sendable {
    let forward: QWWideResidualForward
    let mtpW: QWWideResidualWeights.MTPW
    let hidden: Int
    let vocab: Int
    let depth: Int
    let promptHiddenBuf: any MTLBuffer
    let verifyHiddenBuf: any MTLBuffer
    let mtpStateHBuf: any MTLBuffer
    let draftTokensBuf: any MTLBuffer
    let draftEInBuf: any MTLBuffer

    var session: QWWideResidualSession { forward.session }
    var hal: QWHal { forward.hal }

    init(forward: QWWideResidualForward, mtpW: QWWideResidualWeights.MTPW, depth: Int) throws {
        self.forward = forward
        self.mtpW = mtpW
        let d = forward.session.descriptor
        self.hidden = d.hidden
        self.vocab = d.vocab
        self.depth = max(1, depth)
        let dev = forward.hal.device
        let maxChunk = forward.session.maxChunk
        let maxV = QWWideResidualSession.maxVerifySteps

        func alloc(_ bytes: Int, label: String) throws -> any MTLBuffer {
            let aligned = max(256, ((bytes + 255) / 256) * 256)
            guard let b = dev.makeBuffer(length: aligned, options: .storageModeShared) else {
                throw QWWideResidualError.allocationFailed("MTP \(label) \(aligned) B")
            }
            return b
        }

        let maxMtpRows = max(maxChunk, maxV)
        self.promptHiddenBuf = try alloc(maxChunk * d.hidden * 2, label: "promptHidden")
        self.verifyHiddenBuf = try alloc(maxV * d.hidden * 2, label: "verifyHidden")
        self.mtpStateHBuf = try alloc(maxV * d.hidden * 2, label: "mtpStateH")
        self.draftTokensBuf = try alloc(maxMtpRows * 4, label: "draftTokens")
        self.draftEInBuf = try alloc(maxMtpRows * d.hidden * 2, label: "draftEIn")
    }

    var residentBytes: Int {
        promptHiddenBuf.length + verifyHiddenBuf.length + mtpStateHBuf.length + draftTokensBuf.length + draftEInBuf.length
    }

    func forwardMTPStep(
        nextTokens: [Int],
        hiddenSrcBuf: any MTLBuffer,
        hiddenSrcOffsetRows: Int,
        mtpPosOffset: Int,
        runHeadLastRow: Bool,
        greedyHead: Bool = true
    ) throws {
        let t = nextTokens.count
        guard t > 0, let pool = session.primarySlot.mtpPool else { return }
        try validateMTPStep(t: t, mtpPosOffset: mtpPosOffset)
        copyTokensAndEmbedCPU(nextTokens)

        let (cb, initialEnc) = try makeStepEncoder()
        var enc = initialEnc
        try encodeMTPBody(
            cb: cb, enc: &enc, pool: pool, t: t,
            hiddenSrcBuf: hiddenSrcBuf, hiddenSrcOffsetBytes: hiddenSrcOffsetRows * hidden * 2,
            mtpPosOffset: mtpPosOffset, runHeadLastRow: runHeadLastRow, greedyHead: greedyHead,
            headTokenOffsetBytes: 0
        )
        try finishMTPCB(cb: cb, enc: enc, lastHiddenOffsetBytes: (t - 1) * hidden * 2, totalTokens: t, isDraft: runHeadLastRow)
    }

    /// Runs MTP sync on accepted verify tokens and chains up to `extraDrafts` sequential GPU-embedded drafts in one CB.
    func syncAndDraftChained(
        syncTokens: [Int],
        hiddenSrcBuf: any MTLBuffer,
        hiddenSrcOffsetRows: Int,
        syncPosOffset: Int,
        extraDrafts: Int,
        rollbackSnapIndex: Int? = nil
    ) throws -> [Int] {
        let t = syncTokens.count
        let totalDrafts = 1 + max(0, extraDrafts)
        guard t > 0, let pool = session.primarySlot.mtpPool else { return [] }
        guard totalDrafts * 4 <= session.headTokensBuf.length else {
            throw QWWideResidualError.badState("MTP chained draft count \(totalDrafts) exceeds headTokensBuf")
        }
        try validateMTPStep(t: t, mtpPosOffset: syncPosOffset, endPos: syncPosOffset + t + max(0, extraDrafts))
        copyTokensAndEmbedCPU(syncTokens)

        guard let cb = hal.queue.makeCommandBuffer() else {
            throw QWWideResidualError.badState("MTP failed to create command buffer")
        }
        if let snapIdx = rollbackSnapIndex {
            try encodeRollbackBlits(cb: cb, accepted: snapIdx)
        }
        var enc: any MTLComputeCommandEncoder
        if let prof = forward.profiler {
            enc = try prof.beginCB(cb: cb, stage: "mtp_proj", hal: hal)
        } else {
            guard let rawEnc = cb.makeComputeCommandEncoder() else {
                throw QWWideResidualError.badState("MTP failed to create command encoder")
            }
            hal.touchKeepAlive(rawEnc)
            enc = rawEnc
        }
        try encodeMTPBody(
            cb: cb, enc: &enc, pool: pool, t: t,
            hiddenSrcBuf: hiddenSrcBuf, hiddenSrcOffsetBytes: hiddenSrcOffsetRows * hidden * 2,
            mtpPosOffset: syncPosOffset, runHeadLastRow: true, greedyHead: true, headTokenOffsetBytes: 0
        )

        var lastOffBytes = (t - 1) * hidden * 2
        for d in 0..<max(0, extraDrafts) {
            enc.memoryBarrier(scope: .buffers)
            forward.profiler?.switchStage("mtp_proj", cb: cb, enc: &enc, hal: hal)
            encodeEmbedBF16RowGPU(enc, tokenSlotBytes: d * 4)
            enc.memoryBarrier(scope: .buffers)
            try encodeMTPBody(
                cb: cb, enc: &enc, pool: pool, t: 1,
                hiddenSrcBuf: session.normRawABuf, hiddenSrcOffsetBytes: lastOffBytes,
                mtpPosOffset: syncPosOffset + t + d, runHeadLastRow: true, greedyHead: true,
                headTokenOffsetBytes: (d + 1) * 4
            )
            lastOffBytes = 0
        }
        try finishMTPCB(
            cb: cb, enc: enc, lastHiddenOffsetBytes: lastOffBytes,
            totalTokens: t + max(0, extraDrafts), isDraft: true
        )

        let tokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        return (0..<totalDrafts).map { Int(tokPtr[$0]) }
    }

    private func validateMTPStep(t: Int, mtpPosOffset: Int, endPos: Int? = nil) throws {
        let end = endPos ?? (mtpPosOffset + t)
        guard mtpPosOffset >= 0, end <= session.capacity else {
            throw QWWideResidualError.badState("MTP posOffset \(mtpPosOffset)+\(end - mtpPosOffset) >= \(session.capacity)")
        }
        guard t * 4 <= draftTokensBuf.length,
              t * hidden * 2 <= draftEInBuf.length,
              t * hidden * 2 <= session.mtpResidBuf.length,
              t * 2 * hidden * 2 <= session.mtpFuseBuf.length else {
            throw QWWideResidualError.badState("MTP forward row count \(t) exceeds scratch capacity")
        }
    }

    private func copyTokensAndEmbedCPU(_ tokens: [Int]) {
        let t = tokens.count
        let h = hidden
        let tokPtr = draftTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<t { tokPtr[i] = Int32(tokens[i]) }
        let embBase = forward.weights.embedTokens.buffer.contents()
            .advanced(by: forward.weights.embedTokens.offset)
            .assumingMemoryBound(to: UInt16.self)
        let eDst = draftEInBuf.contents().assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(forward.weights.embedTokens.buffer) {
            withExtendedLifetime(draftEInBuf) {
                for i in 0..<t {
                    let tid = tokens[i]
                    eDst.advanced(by: i * h).update(from: embBase.advanced(by: tid * h), count: h)
                }
            }
        }
    }

    private func encodeEmbedBF16RowGPU(_ enc: any MTLComputeCommandEncoder, tokenSlotBytes: Int) {
        var dU32 = UInt32(hidden)
        enc.setComputePipelineState(forward.pEmbedBF16Row)
        enc.setBuffer(forward.weights.embedTokens.buffer, offset: forward.weights.embedTokens.offset, index: 0)
        enc.setBuffer(session.headTokensBuf, offset: tokenSlotBytes, index: 1)
        enc.setBuffer(draftEInBuf, offset: 0, index: 2)
        enc.setBytes(&dU32, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (hidden + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func makeStepEncoder() throws -> (any MTLCommandBuffer, any MTLComputeCommandEncoder) {
        guard let cb = hal.queue.makeCommandBuffer() else {
            throw QWWideResidualError.badState("MTP failed to create command buffer")
        }
        if let prof = forward.profiler {
            return (cb, try prof.beginCB(cb: cb, stage: "mtp_proj", hal: hal))
        }
        guard let rawEnc = cb.makeComputeCommandEncoder() else {
            throw QWWideResidualError.badState("MTP failed to create command encoder")
        }
        hal.touchKeepAlive(rawEnc)
        return (cb, rawEnc)
    }

    private func encodeMTPBody(
        cb: any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder,
        pool: WRKVPool,
        t: Int,
        hiddenSrcBuf: any MTLBuffer,
        hiddenSrcOffsetBytes: Int,
        mtpPosOffset: Int,
        runHeadLastRow: Bool,
        greedyHead: Bool,
        headTokenOffsetBytes: Int
    ) throws {
        let h = hidden
        let eps = Float(session.descriptor.rmsEps)
        let linRot = mtpW.linear.needsRotation
        var fp = QWWideResidualForward.WRMTPNormParams(
            T: UInt32(t), D: UInt32(h), outFlags: linRot ? 1 : 2, hasDelta: 0, eps: eps
        )
        enc.setComputePipelineState(forward.pMTPFuseNorm)
        enc.setBuffer(draftEInBuf, offset: 0, index: 0)
        enc.setBuffer(hiddenSrcBuf, offset: hiddenSrcOffsetBytes, index: 1)
        enc.setBuffer(mtpW.normE.buffer, offset: mtpW.normE.offset, index: 2)
        enc.setBuffer(mtpW.normH.buffer, offset: mtpW.normH.offset, index: 3)
        enc.setBuffer(session.mtpFuseBuf, offset: 0, index: 4)
        enc.setBuffer(session.mtpFuseBuf, offset: 0, index: 5)
        enc.setBytes(&fp, length: MemoryLayout<QWWideResidualForward.WRMTPNormParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        try forward.encodeLinear(
            enc, weight: mtpW.linear,
            xRotF16: linRot ? session.mtpFuseBuf : nil,
            xRawBF16: linRot ? nil : session.mtpFuseBuf,
            yBF16: session.mtpResidBuf, m: t
        )
        enc.memoryBarrier(scope: .buffers)

        encodeMTPNormPair(enc, t: t, eps: eps)
        enc.memoryBarrier(scope: .buffers)

        try forward.encodeSparseMQA(cb: cb, enc: &enc, weight: mtpW.attn, pool: pool, t: t, posOffset: mtpPosOffset, updateState: true)
        enc.memoryBarrier(scope: .buffers)

        var pnp = QWWideResidualForward.WRMTPNormParams(T: UInt32(t), D: UInt32(h), outFlags: 3, hasDelta: 1, eps: eps)
        enc.setComputePipelineState(forward.pMTPRmsNormAdd)
        enc.setBuffer(session.mtpResidBuf, offset: 0, index: 0)
        enc.setBuffer(session.updABuf, offset: 0, index: 1)
        enc.setBuffer(mtpW.postAttnNormW.buffer, offset: mtpW.postAttnNormW.offset, index: 2)
        enc.setBuffer(session.normRotABuf, offset: 0, index: 3)
        enc.setBuffer(session.normRawABuf, offset: 0, index: 4)
        enc.setBytes(&pnp, length: MemoryLayout<QWWideResidualForward.WRMTPNormParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        try forward.encodeMoE(
            cb: cb, enc: &enc, weight: mtpW.moe, t: t,
            sharedRotBuf: session.normRotABuf, sharedRawBuf: session.normRawABuf,
            routedRotBuf: session.normRotBBuf, routedRawBuf: session.normRawBBuf
        )
        enc.memoryBarrier(scope: .buffers)

        encodeMTPCombinePair(enc, t: t, eps: eps)
        enc.memoryBarrier(scope: .buffers)

        if runHeadLastRow {
            forward.profiler?.switchStage("mtp_head", cb: cb, enc: &enc, hal: hal)
            try forward.encodeHead(
                enc, totalRows: t, headRows: 1, greedyHead: greedyHead,
                headTokenOffsetBytes: headTokenOffsetBytes
            )
        }
    }

    private func encodeMTPNormPair(_ enc: any MTLComputeCommandEncoder, t: Int, eps: Float) {
        let h = hidden
        var np = QWWideResidualForward.WRMTPNormParams(T: UInt32(t), D: UInt32(h), outFlags: 3, hasDelta: 0, eps: eps)
        enc.setComputePipelineState(forward.pMTPRmsNormAdd)
        enc.setBuffer(session.mtpResidBuf, offset: 0, index: 0)
        enc.setBuffer(session.updABuf, offset: 0, index: 1)
        enc.setBuffer(mtpW.inputNormW.buffer, offset: mtpW.inputNormW.offset, index: 2)
        enc.setBuffer(session.normRotABuf, offset: 0, index: 3)
        enc.setBuffer(session.normRawABuf, offset: 0, index: 4)
        enc.setBytes(&np, length: MemoryLayout<QWWideResidualForward.WRMTPNormParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var scp = QWWideResidualForward.WRMTPNormParams(T: UInt32(t), D: UInt32(h), outFlags: 3, hasDelta: 0, eps: eps)
        enc.setComputePipelineState(forward.pMTPRmsNormAdd)
        enc.setBuffer(session.mtpResidBuf, offset: 0, index: 0)
        enc.setBuffer(session.updABuf, offset: 0, index: 1)
        enc.setBuffer(mtpW.moe.shortcutPreNormW.buffer, offset: mtpW.moe.shortcutPreNormW.offset, index: 2)
        enc.setBuffer(session.normRotBBuf, offset: 0, index: 3)
        enc.setBuffer(session.normRawBBuf, offset: 0, index: 4)
        enc.setBytes(&scp, length: MemoryLayout<QWWideResidualForward.WRMTPNormParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeMTPCombinePair(_ enc: any MTLComputeCommandEncoder, t: Int, eps: Float) {
        let h = hidden
        var combP = QWWideResidualForward.WRMTPNormParams(T: UInt32(t), D: UInt32(h), outFlags: 0, hasDelta: 1, eps: eps)
        enc.setComputePipelineState(forward.pMTPRmsNormAdd)
        enc.setBuffer(session.mtpResidBuf, offset: 0, index: 0)
        enc.setBuffer(session.updABuf, offset: 0, index: 1)
        enc.setBuffer(mtpW.norm.buffer, offset: mtpW.norm.offset, index: 2)
        enc.setBuffer(session.headInRotBuf, offset: 0, index: 3)
        enc.setBuffer(session.normRawABuf, offset: 0, index: 4)
        enc.setBytes(&combP, length: MemoryLayout<QWWideResidualForward.WRMTPNormParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        var combP2 = QWWideResidualForward.WRMTPNormParams(T: UInt32(t), D: UInt32(h), outFlags: 3, hasDelta: 1, eps: eps)
        enc.setComputePipelineState(forward.pMTPRmsNormAdd)
        enc.setBuffer(session.mtpResidBuf, offset: 0, index: 0)
        enc.setBuffer(session.updBBuf, offset: 0, index: 1)
        enc.setBuffer(mtpW.norm.buffer, offset: mtpW.norm.offset, index: 2)
        enc.setBuffer(session.headInRotBuf, offset: 0, index: 3)
        enc.setBuffer(session.normRawABuf, offset: 0, index: 4)
        enc.setBytes(&combP2, length: MemoryLayout<QWWideResidualForward.WRMTPNormParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func finishMTPCB(
        cb: any MTLCommandBuffer,
        enc: any MTLComputeCommandEncoder,
        lastHiddenOffsetBytes: Int,
        totalTokens: Int,
        isDraft: Bool
    ) throws {
        enc.endEncoding()
        if let blit = cb.makeBlitCommandEncoder() {
            blit.copy(from: session.normRawABuf, sourceOffset: lastHiddenOffsetBytes, to: mtpStateHBuf, destinationOffset: 0, size: hidden * 2)
            blit.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "WideResidual MTP forward failed")
        }
        forward.profiler?.recordCompletedCB(tokens: totalTokens, isMTPDraft: isDraft)
    }

    func draftFromHidden(
        anchorToken: Int,
        hiddenBuf: any MTLBuffer,
        hiddenRowOffset: Int,
        startMtpPos: Int,
        count: Int
    ) throws -> [Int] {
        guard count > 0 else { return [] }
        let tokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        var drafts: [Int] = []
        drafts.reserveCapacity(count)
        var curTok = anchorToken
        var curHBuf = hiddenBuf
        var curHOff = hiddenRowOffset
        for d in 0..<count {
            try forwardMTPStep(
                nextTokens: [curTok], hiddenSrcBuf: curHBuf, hiddenSrcOffsetRows: curHOff,
                mtpPosOffset: startMtpPos + d, runHeadLastRow: true
            )
            let pred = Int(tokPtr[0])
            drafts.append(pred)
            curTok = pred
            curHBuf = mtpStateHBuf
            curHOff = 0
        }
        return drafts
    }

    func rollbackGDPAndConvToSnap(accepted: Int) throws {
        let slot = session.primarySlot
        guard !slot.gdpStates.isEmpty,
              slot.stepGdpSnapBuf != nil,
              slot.stepConvSnapBuf != nil else { return }
        guard let cb = hal.queue.makeCommandBuffer() else {
            throw QWWideResidualError.badState("failed to create rollback command buffer")
        }
        try encodeRollbackBlits(cb: cb, accepted: accepted)
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "WideResidual GDP snapshot rollback failed")
        }
    }

    private func encodeRollbackBlits(cb: any MTLCommandBuffer, accepted: Int) throws {
        let slot = session.primarySlot
        guard !slot.gdpStates.isEmpty,
              let gSnap = slot.stepGdpSnapBuf,
              let cSnap = slot.stepConvSnapBuf else { return }
        guard accepted >= 0 && accepted < slot.maxVerifySnapSteps else {
            throw QWWideResidualError.badState("invalid snap index \(accepted)")
        }
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw QWWideResidualError.badState("failed to create rollback blit encoder")
        }
        let gdpSz = slot.gdpStateBytesPerLayer
        let convSz = slot.convStateBytesPerLayer
        for lIdx in 0..<slot.gdpStates.count {
            let gOff = (lIdx * slot.maxVerifySnapSteps + accepted) * gdpSz
            let cOff = (lIdx * slot.maxVerifySnapSteps + accepted) * convSz
            blit.copy(from: gSnap, sourceOffset: gOff, to: slot.gdpStates[lIdx], destinationOffset: 0, size: gdpSz)
            blit.copy(from: cSnap, sourceOffset: cOff, to: slot.convStates[lIdx], destinationOffset: 0, size: convSz)
        }
        blit.endEncoding()
    }
}
