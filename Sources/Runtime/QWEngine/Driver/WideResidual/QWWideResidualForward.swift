// QWWideResidualForward.swift — Forward pass coordinator, wide-residual stream ops, linear GEMM/GEMV, and head.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead

final class QWWideResidualForward: @unchecked Sendable {
    struct WRReadParams {
        var T: UInt32
        var D: UInt32
        var S: UInt32
        var outFlags: UInt32
        var eps: Float
    }

    struct WRDualReadParams {
        var T: UInt32
        var D: UInt32
        var S: UInt32
        var flagsA: UInt32
        var flagsB: UInt32
        var epsA: Float
        var epsB: Float
    }

    struct WRWriteParams {
        var T: UInt32
        var D: UInt32
        var S: UInt32
        var hasB: UInt32
        var maxForget: Float
    }

    struct WRWriteReadParams {
        var T: UInt32
        var D: UInt32
        var S: UInt32
        var hasB: UInt32
        var outFlags: UInt32
        var maxForget: Float
        var eps: Float
    }

    struct WRWriteDualReadParams {
        var T: UInt32
        var D: UInt32
        var S: UInt32
        var hasB: UInt32
        var flagsA: UInt32
        var flagsB: UInt32
        var maxForget: Float
        var epsA: Float
        var epsB: Float
    }

    struct WRActParams {
        var N: UInt32
        var outFlags: UInt32
        var clampScale: Float
    }

    struct WRRouterParams {
        var T: UInt32
        var E: UInt32
        var K: UInt32
        var inIsF32: UInt32
        var routedScale: Float
    }

    struct WRLatentCombineParams {
        var T: UInt32
        var D: UInt32
        var K: UInt32
        var inIsF32: UInt32
        var outFlags: UInt32
        var hasInvPerm: UInt32
        var eps: Float
    }

    struct WRMTPNormParams {
        var T: UInt32
        var D: UInt32
        var outFlags: UInt32
        var hasDelta: UInt32
        var eps: Float
    }

    let hal: QWHal
    let weights: QWWideResidualWeights
    let session: QWWideResidualSession
    let head: QWHead
    let profiler: QWWideResidualStageProfiler?

    let pEmbedBF16: any MTLComputePipelineState
    let pEmbedBF16Row: any MTLComputePipelineState
    let pWREnterF32: any MTLComputePipelineState
    let pWRReadNorm: any MTLComputePipelineState
    let pWRDualReadNorm: any MTLComputePipelineState
    let pWRWriteStreams: any MTLComputePipelineState
    let pWRWriteReadNorm: any MTLComputePipelineState
    let pWRWriteDualReadNorm: any MTLComputePipelineState
    let pWRExitNorm: any MTLComputePipelineState
    let pClampedReLU2: any MTLComputePipelineState
    let pRouteSigmoidBias: any MTLComputePipelineState
    let pLatentCombineNorm: any MTLComputePipelineState
    let pMTPFuseNorm: any MTLComputePipelineState
    let pMTPRmsNormAdd: any MTLComputePipelineState
    let pGDPConvDecode: any MTLComputePipelineState
    let pGDPConvPrefill: any MTLComputePipelineState
    let pGDPConvCommit: any MTLComputePipelineState
    let pGDPRecurrent: any MTLComputePipelineState
    let pGDPRecurrentPrefillVSplit: any MTLComputePipelineState
    let pGDPWYK1: any MTLComputePipelineState
    let pGDPWYK2: any MTLComputePipelineState
    let pGDPGateONormFWHT32: any MTLComputePipelineState
    let pSMQAKVWrite: any MTLComputePipelineState
    let pSMQAIdxQNorm: any MTLComputePipelineState
    let pSMQAIdxKNorm: any MTLComputePipelineState
    let pSMQAIdxScore: any MTLComputePipelineState
    let pSMQAIdxScoreTiled: any MTLComputePipelineState
    let pSMQAMZFIdxKNormPack: (any MTLComputePipelineState)?
    let pSMQAMZFIdxScoreLM4: (any MTLComputePipelineState)?
    let pSMQAMZFIdxScoreNAXLM4: (any MTLComputePipelineState)?
    let pSMQAMZFTopKPart: any MTLComputePipelineState
    let pSMQAMZFTopKMerge: any MTLComputePipelineState
    let pSMQAEmeansStageMacros: (any MTLComputePipelineState)?
    let pSMQAEmeansScoreCoarse: (any MTLComputePipelineState)?
    let pSMQAEmeansScoreCands: (any MTLComputePipelineState)?
    let pSMQAEmeansFlatFallback: (any MTLComputePipelineState)?
    let pSMQAEmeansPipes: QWCoarsePoolIndex.Pipelines?
    let pSMQAIdxSelect: any MTLComputePipelineState
    let pSMQADenseAttn: any MTLComputePipelineState
    let pSMQASparseAttn: any MTLComputePipelineState
    let pSMQANaxDenseAttn: (any MTLComputePipelineState)?
    let pSMQANaxSparseAttn: (any MTLComputePipelineState)?
    let pSMQANaxDenseSplit: (any MTLComputePipelineState)?
    let pSMQANaxSparseSplit: (any MTLComputePipelineState)?
    let pSMQASplitCombine: any MTLComputePipelineState

    init(hal: QWHal, weights: QWWideResidualWeights, session: QWWideResidualSession) throws {
        self.hal = hal
        self.weights = weights
        self.session = session
        self.head = try QWHead(hal: hal, geometry: QWModelGeometry(descriptor: session.descriptor))
        self.profiler = QWWideResidualStageProfiler(device: hal.device)

        self.pEmbedBF16 = try hal.pipeline("qwg_embed_bf16_f32")
        self.pEmbedBF16Row = try hal.pipeline("qwg_embed_bf16_row")
        self.pWREnterF32 = try hal.pipeline("qwg_wr_enter_f32")
        self.pWRReadNorm = try hal.pipeline("qwg_wr_read_rmsnorm")
        self.pWRDualReadNorm = try hal.pipeline("qwg_wr_dual_read_rmsnorm")
        self.pWRWriteStreams = try hal.pipeline("qwg_wr_write_streams")
        self.pWRWriteReadNorm = try hal.pipeline("qwg_wr_write_read_rmsnorm")
        self.pWRWriteDualReadNorm = try hal.pipeline("qwg_wr_write_dual_read_rmsnorm")
        self.pWRExitNorm = try hal.pipeline("qwg_wr_exit_rmsnorm")
        self.pClampedReLU2 = try hal.pipeline("qwg_clamped_relu2_fwht32")
        self.pRouteSigmoidBias = try hal.pipeline("qwg_moe_route_sigmoid_bias")
        self.pLatentCombineNorm = try hal.pipeline("qwg_moe_latent_combine_norm_fwht32")
        self.pMTPFuseNorm = try hal.pipeline("qwg_wr_mtp_fuse_norm_fwht32")
        self.pMTPRmsNormAdd = try hal.pipeline("qwg_wr_rmsnorm_add_fwht32")
        self.pGDPConvDecode = try hal.pipeline("qwg_gdp_conv1d_decode")
        self.pGDPConvPrefill = try hal.pipeline("qwg_gdp_conv1d_prefill")
        self.pGDPConvCommit = try hal.pipeline("qwg_gdp_conv1d_state_commit")
        self.pGDPRecurrent = try hal.pipeline("qwg_gdp_recurrent_h3_fused")
        self.pGDPRecurrentPrefillVSplit = try hal.pipeline("qwg_gdp_recurrent_h3_prefill_vsplit")
        self.pGDPWYK1 = try hal.pipeline("qwg_gdp_wy_k1")
        self.pGDPWYK2 = try hal.pipeline("qwg_gdp_wy_k2")
        self.pGDPGateONormFWHT32 = try hal.pipeline("qwg_gdp_gate_onorm_fwht32")

        let kvSfx = switch session.kvMode { case .f16: "f16"; case .q8: "q8"; case .q4: "q4" }
        self.pSMQAKVWrite = try hal.pipeline("qwg_smqa_kv_write_\(kvSfx)")
        self.pSMQAIdxQNorm = try hal.pipeline("qwg_smqa_indexer_q_layernorm_fwht32")
        self.pSMQAIdxKNorm = try hal.pipeline("qwg_smqa_indexer_knorm_cache")
        self.pSMQAIdxScore = try hal.pipeline("qwg_smqa_indexer_score")
        self.pSMQAIdxScoreTiled = try hal.pipeline("qwg_smqa_indexer_score_tiled")
        if session.mzfMode.usesPolarSidecars {
            self.pSMQAMZFIdxKNormPack = try hal.pipeline("qwg_smqa_mzf_indexer_knorm_pack")
            self.pSMQAMZFIdxScoreLM4 = try hal.pipeline("qwg_smqa_mzf_indexer_score_lm4")
            self.pSMQAMZFIdxScoreNAXLM4 = hal.caps.isMetal4TensorCapable
                ? try hal.pipeline("qwg_smqa_mzf_indexer_score_nax_lm4") : nil
        } else {
            self.pSMQAMZFIdxKNormPack = nil
            self.pSMQAMZFIdxScoreLM4 = nil
            self.pSMQAMZFIdxScoreNAXLM4 = nil
        }
        self.pSMQAMZFTopKPart = try hal.pipeline("qwg_smqa_mzf_topk_part")
        self.pSMQAMZFTopKMerge = try hal.pipeline("qwg_smqa_mzf_topk_merge")
        if session.smqaEmeansScratch != nil {
            self.pSMQAEmeansStageMacros = try hal.pipeline("qwg_smqa_emeans_stage_macros")
            self.pSMQAEmeansScoreCoarse = try hal.pipeline("qwg_smqa_emeans_score_coarse")
            self.pSMQAEmeansScoreCands = try hal.pipeline("qwg_smqa_emeans_score_cands")
            self.pSMQAEmeansFlatFallback = try hal.pipeline("qwg_smqa_emeans_flat_fallback")
            self.pSMQAEmeansPipes = try QWCoarsePoolIndex.Pipelines(hal: hal)
        } else {
            self.pSMQAEmeansStageMacros = nil
            self.pSMQAEmeansScoreCoarse = nil
            self.pSMQAEmeansScoreCands = nil
            self.pSMQAEmeansFlatFallback = nil
            self.pSMQAEmeansPipes = nil
        }
        self.pSMQAIdxSelect = try hal.pipeline("qwg_smqa_indexer_select")
        self.pSMQADenseAttn = try hal.pipeline("qwg_smqa_dense_attn_\(kvSfx)")
        self.pSMQASparseAttn = try hal.pipeline("qwg_smqa_sparse_attn_\(kvSfx)")
        if hal.caps.isMetal4TensorCapable {
            self.pSMQANaxDenseAttn = try hal.pipeline("qwg_smqa_nax_dense_attn_\(kvSfx)")
            self.pSMQANaxSparseAttn = try hal.pipeline("qwg_smqa_nax_sparse_attn_\(kvSfx)")
            self.pSMQANaxDenseSplit = try hal.pipeline("qwg_smqa_nax_dense_split_\(kvSfx)")
            self.pSMQANaxSparseSplit = try hal.pipeline("qwg_smqa_nax_sparse_split_\(kvSfx)")
        } else {
            self.pSMQANaxDenseAttn = nil
            self.pSMQANaxSparseAttn = nil
            self.pSMQANaxDenseSplit = nil
            self.pSMQANaxSparseSplit = nil
        }
        self.pSMQASplitCombine = try hal.pipeline("qwg_smqa_split_combine")
    }

    func forward(
        tokens: [Int],
        posOffset: Int,
        runHeadRows: Int,
        greedyHead: Bool,
        updateState: Bool,
        visualSpans: [QWVisualSpan] = [],
        saveVerifySnaps: Bool = false,
        captureLastHiddenBF16: (any MTLBuffer)? = nil,
        captureLastHiddenRows: Int = 0
    ) throws {
        let t = tokens.count
        guard t > 0, t <= session.maxChunk else {
            throw QWWideResidualError.badState("forward T=\(t) outside 1...\(session.maxChunk)")
        }
        guard posOffset >= 0, posOffset + t <= session.capacity else {
            throw QWWideResidualError.badState("posOffset \(posOffset)+\(t) exceeds capacity \(session.capacity)")
        }

        let tokPtr = session.tokIdsBuf.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<t { tokPtr[i] = Int32(tokens[i]) }

        guard let cb = hal.queue.makeCommandBuffer() else {
            throw QWWideResidualError.badState("failed to create MTLCommandBuffer")
        }
        var enc: any MTLComputeCommandEncoder
        if let prof = profiler {
            enc = try prof.beginCB(cb: cb, stage: "embed", hal: hal)
        } else {
            guard let rawEnc = cb.makeComputeCommandEncoder() else {
                throw QWWideResidualError.badState("failed to create compute encoder")
            }
            hal.touchKeepAlive(rawEnc)
            enc = rawEnc
        }

        let d = session.descriptor
        let h = d.hidden
        let wr = session.wrConfig
        let streams = wr.numStreams

        encodeEmbed(enc, t: t, hidden: h, streams: streams)
        encodeApplyVisualSpans(enc, tokensCount: t, posOffset: posOffset, hidden: h, streams: streams, spans: visualSpans)
        enc.memoryBarrier(scope: .buffers)

        var readDone = false
        for idx in weights.blocks.indices {
            let blk = weights.blocks[idx]
            let nextBlk = (idx + 1 < weights.blocks.count) ? weights.blocks[idx + 1] : nil
            readDone = try encodeBlock(
                blk, nextBlock: nextBlk, skipInitialRead: readDone,
                t: t, posOffset: posOffset, updateState: updateState,
                saveVerifySnaps: saveVerifySnaps, cb: cb, enc: &enc
            )
        }

        let outRotBytes = session.headInRotBuf
        profiler?.switchStage("wr_norm", cb: cb, enc: &enc, hal: hal)
        let headFlags: UInt32 = 1 | ((captureLastHiddenBF16 != nil) ? 2 : 0)
        var exitP = WRReadParams(T: UInt32(t), D: UInt32(h), S: UInt32(streams), outFlags: headFlags, eps: Float(d.rmsEps))
        enc.setComputePipelineState(pWRExitNorm)
        enc.setBuffer(session.streamsF32Buf, offset: 0, index: 0)
        enc.setBuffer(weights.readoutLogit.buffer, offset: weights.readoutLogit.offset, index: 1)
        enc.setBuffer(weights.finalNormW.buffer, offset: weights.finalNormW.offset, index: 2)
        enc.setBuffer(outRotBytes, offset: 0, index: 3)
        enc.setBuffer(session.normRawABuf, offset: 0, index: 4)
        enc.setBytes(&exitP, length: MemoryLayout<WRReadParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        if let capBuf = captureLastHiddenBF16, captureLastHiddenRows > 0 {
            let rows = min(captureLastHiddenRows, t)
            let startRow = t - rows
            enc.endEncoding()
            if let blit = cb.makeBlitCommandEncoder() {
                blit.copy(
                    from: session.normRawABuf, sourceOffset: startRow * h * 2,
                    to: capBuf, destinationOffset: 0, size: rows * h * 2
                )
                blit.endEncoding()
            }
            if runHeadRows > 0 {
                if let prof = profiler {
                    enc = try prof.resumeEncoder(cb: cb, stage: "head", hal: hal)
                } else {
                    guard let nextEnc = cb.makeComputeCommandEncoder() else {
                        throw QWWideResidualError.badState("failed to reopen compute encoder after hidden capture")
                    }
                    hal.touchKeepAlive(nextEnc)
                    enc = nextEnc
                }
                try encodeHead(enc, totalRows: t, headRows: min(runHeadRows, t), greedyHead: greedyHead)
                enc.endEncoding()
            }
        } else {
            if runHeadRows > 0 {
                profiler?.switchStage("head", cb: cb, enc: &enc, hal: hal)
                try encodeHead(enc, totalRows: t, headRows: min(runHeadRows, t), greedyHead: greedyHead)
            }
            enc.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "WideResidual forward failed")
        }
        profiler?.recordCompletedCB(tokens: t, isMTPDraft: false)
    }

    private func encodeEmbed(_ enc: any MTLComputeCommandEncoder, t: Int, hidden: Int, streams: Int) {
        var h32 = UInt32(hidden)
        var s32 = UInt32(streams)
        enc.setComputePipelineState(pEmbedBF16)
        enc.setBuffer(weights.embedTokens.buffer, offset: weights.embedTokens.offset, index: 0)
        enc.setBuffer(session.tokIdsBuf, offset: 0, index: 1)
        enc.setBuffer(session.streamsF32Buf, offset: 0, index: 2)
        enc.setBytes(&h32, length: 4, index: 3)
        enc.setBytes(&s32, length: 4, index: 4)
        let gx = min(4096, (hidden * streams + 255) / 256)
        enc.dispatchThreadgroups(MTLSize(width: gx, height: t, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeApplyVisualSpans(
        _ enc: any MTLComputeCommandEncoder, tokensCount t: Int, posOffset: Int,
        hidden: Int, streams: Int, spans: [QWVisualSpan]
    ) {
        guard !spans.isEmpty else { return }
        let capFloats = session.headLogitsF32Buf.length / 4
        var floatCursor = 0
        for span in spans {
            let spanStart = span.tokenOffset
            let spanEnd = spanStart + span.tokenCount
            let ovStart = max(posOffset, spanStart)
            let ovEnd = min(posOffset + t, spanEnd)
            let ovCount = ovEnd - ovStart
            guard ovCount > 0 else { continue }
            let neededFloats = ovCount * hidden
            guard floatCursor + neededFloats <= capFloats else { continue }
            let dstBase = session.headLogitsF32Buf.contents().assumingMemoryBound(to: Float.self)
            for idx in 0..<ovCount {
                let visRow = (ovStart + idx) - spanStart
                let srcOff = visRow * hidden
                guard srcOff + hidden <= span.embeddings.count else { continue }
                for j in 0..<hidden { dstBase[floatCursor + idx * hidden + j] = span.embeddings[srcOff + j] }
            }
            var tU = UInt32(ovCount), dU = UInt32(hidden), sU = UInt32(streams), isF32 = UInt32(1)
            let localStart = ovStart - posOffset
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pWREnterF32)
            enc.setBuffer(session.headLogitsF32Buf, offset: floatCursor * 4, index: 0)
            enc.setBuffer(session.streamsF32Buf, offset: localStart * streams * hidden * 4, index: 1)
            enc.setBytes(&tU, length: 4, index: 2)
            enc.setBytes(&dU, length: 4, index: 3)
            enc.setBytes(&sU, length: 4, index: 4)
            enc.setBytes(&isF32, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (hidden + 255) / 256, height: ovCount, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            floatCursor += neededFloats
        }
    }

    private func encodeBlock(
        _ blk: QWWideResidualWeights.BlockW,
        nextBlock: QWWideResidualWeights.BlockW?,
        skipInitialRead: Bool,
        t: Int,
        posOffset: Int,
        updateState: Bool,
        saveVerifySnaps: Bool,
        cb: any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder
    ) throws -> Bool {
        let d = session.descriptor
        let h = d.hidden
        let wr = session.wrConfig
        let streams = wr.numStreams
        let eps = Float(d.rmsEps)

        if !skipInitialRead {
            profiler?.switchStage("wr_norm", cb: cb, enc: &enc, hal: hal)
            encodeInitialBlockRead(enc, blk: blk, t: t, h: h, streams: streams, eps: eps)
            enc.memoryBarrier(scope: .buffers)
        }

        switch blk.attn {
        case .gdp(let gdpW):
            guard let gIdx = session.gdpLayerMap[blk.layerIdx] else {
                throw QWWideResidualError.badState("missing GDP slot for layer \(blk.layerIdx)")
            }
            try encodeGDP(cb: cb, enc: &enc, weight: gdpW, slotIndex: gIdx, t: t, updateState: updateState, saveSnapshots: saveVerifySnaps)
        case .sparseMQA(let smqaW):
            guard let sIdx = session.smqaLayerMap[blk.layerIdx] else {
                throw QWWideResidualError.badState("missing SMQA slot for layer \(blk.layerIdx)")
            }
            try encodeSparseMQA(
                cb: cb, enc: &enc, weight: smqaW, pool: session.primarySlot.smqaPools[sIdx],
                t: t, posOffset: posOffset, updateState: updateState
            )
        }
        enc.memoryBarrier(scope: .buffers)

        if case .none = blk.ffn {
            profiler?.switchStage("wr_norm", cb: cb, enc: &enc, hal: hal)
            return encodeTailWrite(enc, conn: blk.attnConn, hasB: false, nextBlock: nextBlock, t: t, h: h, streams: streams, maxForget: wr.maxForget, eps: eps)
        }

        profiler?.switchStage("wr_norm", cb: cb, enc: &enc, hal: hal)
        guard let ffnConn = blk.ffnConn, let postNorm = blk.postAttnNormW else {
            throw QWWideResidualError.badState("missing ffnConn/postAttnNorm for layer \(blk.layerIdx)")
        }
        encodeWriteSingleRead(enc, conn: blk.attnConn, hasB: false, readLogit: ffnConn.readLogit, normW: postNorm, outFlags: ffnFlags(for: blk), t: t, h: h, streams: streams, maxForget: wr.maxForget, eps: eps)
        enc.memoryBarrier(scope: .buffers)

        let hasB: Bool
        switch blk.ffn {
        case .none:
            hasB = false
        case .dense(let denseW):
            profiler?.switchStage("dense_ffn", cb: cb, enc: &enc, hal: hal)
            try encodeDenseFFN(enc, weight: denseW, t: t)
            hasB = false
        case .moe(let moeW):
            try encodeMoE(
                cb: cb, enc: &enc, weight: moeW, t: t,
                sharedRotBuf: session.normRotABuf, sharedRawBuf: session.normRawABuf,
                routedRotBuf: session.normRotBBuf, routedRawBuf: session.normRawBBuf
            )
            hasB = true
        }
        enc.memoryBarrier(scope: .buffers)
        profiler?.switchStage("wr_norm", cb: cb, enc: &enc, hal: hal)
        return encodeTailWrite(enc, conn: ffnConn, hasB: hasB, nextBlock: nextBlock, t: t, h: h, streams: streams, maxForget: wr.maxForget, eps: eps)
    }

    private func attnFlags(for blk: QWWideResidualWeights.BlockW) -> UInt32 {
        switch blk.attn {
        case .gdp(let g): return (g.wqkvGate.needsF16Input ? 1 : 0) | 2
        case .sparseMQA(let s): return (s.qkvProj.needsF16Input ? 1 : 0) | 2
        }
    }

    private func ffnFlags(for blk: QWWideResidualWeights.BlockW) -> UInt32 {
        switch blk.ffn {
        case .dense(let denseW): return denseW.w1.needsF16Input ? 1 : 2
        case .moe(let moeW): return moeW.sharedW1.needsF16Input ? 1 : 2
        case .none: return 3
        }
    }

    private func shortcutFlags(for moe: QWWideResidualWeights.MoEFFNW) -> UInt32 {
        (moe.routedDownProj.needsF16Input ? 1 : 0) | 2
    }

    private func encodeInitialBlockRead(
        _ enc: any MTLComputeCommandEncoder,
        blk: QWWideResidualWeights.BlockW,
        t: Int, h: Int, streams: Int, eps: Float
    ) {
        let aFlags = attnFlags(for: blk)
        if case .moe(let moe) = blk.ffn, let scLogit = moe.shortcutReadLogit {
            var dp = WRDualReadParams(T: UInt32(t), D: UInt32(h), S: UInt32(streams), flagsA: aFlags, flagsB: shortcutFlags(for: moe), epsA: eps, epsB: eps)
            enc.setComputePipelineState(pWRDualReadNorm)
            enc.setBuffer(session.streamsF32Buf, offset: 0, index: 0)
            enc.setBuffer(blk.attnConn.readLogit.buffer, offset: blk.attnConn.readLogit.offset, index: 1)
            enc.setBuffer(blk.inputNormW.buffer, offset: blk.inputNormW.offset, index: 2)
            enc.setBuffer(scLogit.buffer, offset: scLogit.offset, index: 3)
            enc.setBuffer(moe.shortcutPreNormW.buffer, offset: moe.shortcutPreNormW.offset, index: 4)
            enc.setBuffer(session.normRotABuf, offset: 0, index: 5)
            enc.setBuffer(session.normRawABuf, offset: 0, index: 6)
            enc.setBuffer(session.normRotBBuf, offset: 0, index: 7)
            enc.setBuffer(session.normRawBBuf, offset: 0, index: 8)
            enc.setBytes(&dp, length: MemoryLayout<WRDualReadParams>.stride, index: 9)
        } else {
            var rp = WRReadParams(T: UInt32(t), D: UInt32(h), S: UInt32(streams), outFlags: aFlags, eps: eps)
            enc.setComputePipelineState(pWRReadNorm)
            enc.setBuffer(session.streamsF32Buf, offset: 0, index: 0)
            enc.setBuffer(blk.attnConn.readLogit.buffer, offset: blk.attnConn.readLogit.offset, index: 1)
            enc.setBuffer(blk.inputNormW.buffer, offset: blk.inputNormW.offset, index: 2)
            enc.setBuffer(session.normRotABuf, offset: 0, index: 3)
            enc.setBuffer(session.normRawABuf, offset: 0, index: 4)
            enc.setBytes(&rp, length: MemoryLayout<WRReadParams>.stride, index: 5)
        }
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeWriteSingleRead(
        _ enc: any MTLComputeCommandEncoder,
        conn: QWWideResidualWeights.WideConnW, hasB: Bool,
        readLogit: WRSlice, normW: WRSlice, outFlags: UInt32,
        t: Int, h: Int, streams: Int, maxForget: Float, eps: Float
    ) {
        var wrp = WRWriteReadParams(
            T: UInt32(t), D: UInt32(h), S: UInt32(streams), hasB: hasB ? 1 : 0, outFlags: outFlags,
            maxForget: maxForget, eps: eps
        )
        enc.setComputePipelineState(pWRWriteReadNorm)
        enc.setBuffer(session.streamsF32Buf, offset: 0, index: 0)
        enc.setBuffer(session.updABuf, offset: 0, index: 1)
        enc.setBuffer(session.updBBuf, offset: 0, index: 2)
        enc.setBuffer(conn.writeLogit.buffer, offset: conn.writeLogit.offset, index: 3)
        enc.setBuffer(conn.retLogit.buffer, offset: conn.retLogit.offset, index: 4)
        enc.setBuffer(readLogit.buffer, offset: readLogit.offset, index: 5)
        enc.setBuffer(normW.buffer, offset: normW.offset, index: 6)
        enc.setBuffer(session.normRotABuf, offset: 0, index: 7)
        enc.setBuffer(session.normRawABuf, offset: 0, index: 8)
        enc.setBytes(&wrp, length: MemoryLayout<WRWriteReadParams>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeTailWrite(
        _ enc: any MTLComputeCommandEncoder,
        conn: QWWideResidualWeights.WideConnW, hasB: Bool,
        nextBlock: QWWideResidualWeights.BlockW?,
        t: Int, h: Int, streams: Int, maxForget: Float, eps: Float
    ) -> Bool {
        guard let next = nextBlock else {
            encodeWriteStreams(enc, conn: conn, updB: session.updBBuf, hasB: hasB, t: t)
            enc.memoryBarrier(scope: .buffers)
            return false
        }
        let nextAFlags = attnFlags(for: next)
        if case .moe(let nextMoE) = next.ffn, let scLogit = nextMoE.shortcutReadLogit {
            var wdp = WRWriteDualReadParams(
                T: UInt32(t), D: UInt32(h), S: UInt32(streams), hasB: hasB ? 1 : 0,
                flagsA: nextAFlags, flagsB: shortcutFlags(for: nextMoE), maxForget: maxForget, epsA: eps, epsB: eps
            )
            enc.setComputePipelineState(pWRWriteDualReadNorm)
            enc.setBuffer(session.streamsF32Buf, offset: 0, index: 0)
            enc.setBuffer(session.updABuf, offset: 0, index: 1)
            enc.setBuffer(session.updBBuf, offset: 0, index: 2)
            enc.setBuffer(conn.writeLogit.buffer, offset: conn.writeLogit.offset, index: 3)
            enc.setBuffer(conn.retLogit.buffer, offset: conn.retLogit.offset, index: 4)
            enc.setBuffer(next.attnConn.readLogit.buffer, offset: next.attnConn.readLogit.offset, index: 5)
            enc.setBuffer(next.inputNormW.buffer, offset: next.inputNormW.offset, index: 6)
            enc.setBuffer(scLogit.buffer, offset: scLogit.offset, index: 7)
            enc.setBuffer(nextMoE.shortcutPreNormW.buffer, offset: nextMoE.shortcutPreNormW.offset, index: 8)
            enc.setBuffer(session.normRotABuf, offset: 0, index: 9)
            enc.setBuffer(session.normRawABuf, offset: 0, index: 10)
            enc.setBuffer(session.normRotBBuf, offset: 0, index: 11)
            enc.setBuffer(session.normRawBBuf, offset: 0, index: 12)
            enc.setBytes(&wdp, length: MemoryLayout<WRWriteDualReadParams>.stride, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            encodeWriteSingleRead(
                enc, conn: conn, hasB: hasB, readLogit: next.attnConn.readLogit, normW: next.inputNormW,
                outFlags: nextAFlags, t: t, h: h, streams: streams, maxForget: maxForget, eps: eps
            )
        }
        enc.memoryBarrier(scope: .buffers)
        return true
    }

    func encodeWriteStreams(
        _ enc: any MTLComputeCommandEncoder, conn: QWWideResidualWeights.WideConnW,
        updB: any MTLBuffer, hasB: Bool, t: Int
    ) {
        let h = session.descriptor.hidden
        var wp = WRWriteParams(
            T: UInt32(t), D: UInt32(h), S: UInt32(session.wrConfig.numStreams),
            hasB: hasB ? 1 : 0, maxForget: session.wrConfig.maxForget
        )
        enc.setComputePipelineState(pWRWriteStreams)
        enc.setBuffer(session.streamsF32Buf, offset: 0, index: 0)
        enc.setBuffer(session.updABuf, offset: 0, index: 1)
        enc.setBuffer(updB, offset: 0, index: 2)
        enc.setBuffer(conn.writeLogit.buffer, offset: conn.writeLogit.offset, index: 3)
        enc.setBuffer(conn.retLogit.buffer, offset: conn.retLogit.offset, index: 4)
        enc.setBytes(&wp, length: MemoryLayout<WRWriteParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (h + 255) / 256, height: t, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeLinear(
        _ enc: any MTLComputeCommandEncoder,
        weight: QWLinearWeight,
        xRotF16: (any MTLBuffer)?,
        xRawBF16: (any MTLBuffer)?,
        xOff: Int = 0,
        yBF16: any MTLBuffer,
        yOff: Int = 0,
        m: Int
    ) throws {
        guard m > 0 else { return }
        switch weight {
        case .bf16(let bank):
            guard let xSrc = xRawBF16 else { throw QWWideResidualError.badState("BF16 linear missing raw BF16 input") }
            try QWGemmFP.encodeBF16(
                enc, hal: hal, weight: bank,
                x: QWFPBufferSlice(buffer: xSrc, offset: xOff, bytes: m * bank.k * 2),
                y: QWFPBufferSlice(buffer: yBF16, offset: yOff, bytes: m * bank.n * 2),
                m: m, inDtype: .bf16, outDtype: .bf16, minNaxRows: 17
            )
        case .quant(let view):
            guard let x16Buf = xRotF16 else { throw QWWideResidualError.badState("Quant linear missing F16 input") }
            let x16TV = QWTensorValue(region: QWMRegion(buffer: x16Buf, base: 0, length: x16Buf.length), offset: xOff, shape: QWTensorShape([m * view.k], .f16))
            let yTV = QWTensorValue(region: QWMRegion(buffer: yBF16, base: 0, length: yBF16.length), offset: yOff, shape: QWTensorShape([m * view.n], .bf16))
            if view.isSWAR {
                try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: view, x: x16TV, y: yTV, rows: m)
                return
            }
            if view.isInt8NAX {
                try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: view, x: x16TV, y: yTV, rows: m)
                return
            }
            if m > 16 && hal.caps.supportsSimdgroupMMA && (view.k % 64) == 0 {
                try QWGemm.encodeNaxF32(enc, hal: hal, weight: view, x16: x16TV, y16: x16TV, y32: yTV, rows: m)
                return
            }
            if view.isIncumbentContainer {
                if m <= 16 {
                    try QWGemm.encodeHQ4DecodeBF16(enc, hal: hal, weight: view, x16: x16TV, yBF16: yTV, rows: m)
                    return
                }
                throw QWWideResidualError.badState("WideResidual encodeLinear does not support incumbent HQ4 at m=\(m) without simdgroup MMA")
            }
            if !view.isSHVQ && view.n < (m > 1 ? (1 << 24) : (1 << 29)) {
                try QWGemmAQ.encode(enc, hal: hal, blocks: view.blocks, x: x16TV, y: yTV,
                                    n: view.n, k: view.k, bits: view.bits, group: view.groupSize,
                                    rows: m, isSHVQ: false)
                return
            }
            let maxRows = max(1, (session.gemvTmpF32Buf.length / 4) / max(1, view.n))
            var r0 = 0
            while r0 < m {
                let chunk = min(maxRows, m - r0)
                let xSub = x16TV.slice(byteOffset: r0 * view.k * 2, count: chunk * view.k, dtype: .f16)
                let ySub = QWTensorValue(region: QWMRegion(buffer: session.gemvTmpF32Buf, base: 0, length: session.gemvTmpF32Buf.length), offset: 0, shape: QWTensorShape([chunk * view.n], .f32))
                try QWGemmAQ.encode(enc, hal: hal, blocks: view.blocks, x: xSub, y: ySub, n: view.n, k: view.k, bits: view.bits, group: view.groupSize, rows: chunk, isSHVQ: view.isSHVQ)
                enc.memoryBarrier(scope: .buffers)
                try QWGemmFP.encodeCastToBF16(
                    enc, hal: hal,
                    src: QWFPBufferSlice(buffer: session.gemvTmpF32Buf, offset: 0, bytes: chunk * view.n * 4),
                    srcDtype: .f32,
                    dst: QWFPBufferSlice(buffer: yBF16, offset: yOff + r0 * view.n * 2, bytes: chunk * view.n * 2),
                    count: chunk * view.n,
                    errFlag: QWFPBufferSlice(buffer: session.errFlagBuf, offset: 0, bytes: 4)
                )
                r0 += chunk
            }
        }
    }

    func encodeClampedReLU2(
        _ enc: any MTLComputeCommandEncoder, srcBF16: any MTLBuffer, outRotF16: any MTLBuffer,
        outRawBF16: any MTLBuffer, rows: Int, width: Int, outFlags: UInt32
    ) {
        var ap = WRActParams(N: UInt32(width), outFlags: outFlags, clampScale: session.wrConfig.clampedReLU2Scale)
        enc.setComputePipelineState(pClampedReLU2)
        enc.setBuffer(srcBF16, offset: 0, index: 0)
        enc.setBuffer(outRotF16, offset: 0, index: 1)
        enc.setBuffer(outRawBF16, offset: 0, index: 2)
        enc.setBytes(&ap, length: MemoryLayout<WRActParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (width + 255) / 256, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeDenseFFN(_ enc: any MTLComputeCommandEncoder, weight: QWWideResidualWeights.DenseFFNW, t: Int) throws {
        let denseI = weight.w1.n
        try encodeLinear(enc, weight: weight.w1, xRotF16: session.normRotABuf, xRawBF16: session.normRawABuf, yBF16: session.denseInterBuf, m: t)
        enc.memoryBarrier(scope: .buffers)
        let flags: UInt32 = (weight.w2.needsF16Input ? 1 : 0) | (weight.w2.needsF16Input ? 0 : 2)
        encodeClampedReLU2(enc, srcBF16: session.denseInterBuf, outRotF16: session.denseInterBuf, outRawBF16: session.denseInterBuf, rows: t, width: denseI, outFlags: flags)
        enc.memoryBarrier(scope: .buffers)
        try encodeLinear(enc, weight: weight.w2, xRotF16: session.denseInterBuf, xRawBF16: session.denseInterBuf, yBF16: session.updABuf, m: t)
    }

    func encodeHead(
        _ enc: any MTLComputeCommandEncoder,
        totalRows: Int,
        headRows: Int,
        greedyHead: Bool,
        headTokenOffsetBytes: Int = 0
    ) throws {
        let h = session.descriptor.hidden
        let v = session.descriptor.vocab
        let startRow = totalRows - headRows
        let x16 = QWTensorValue(region: QWMRegion(buffer: session.headInRotBuf, base: 0, length: session.headInRotBuf.length),
                                offset: startRow * h * 2, shape: QWTensorShape([headRows * h], .f16))
        let y32 = QWTensorValue(region: QWMRegion(buffer: session.headLogitsF32Buf, base: 0, length: session.headLogitsF32Buf.length),
                                offset: 0, shape: QWTensorShape([headRows * v], .f32))
        let keysHi = QWTensorValue(region: QWMRegion(buffer: session.headKeysHiBuf, base: 0, length: session.headKeysHiBuf.length),
                                   offset: 0, shape: QWTensorShape([session.headKeysHiBuf.length / 4], .i32))
        let keysLo = QWTensorValue(region: QWMRegion(buffer: session.headKeysLoBuf, base: 0, length: session.headKeysLoBuf.length),
                                   offset: 0, shape: QWTensorShape([session.headKeysLoBuf.length / 4], .i32))
        let softcap = session.descriptor.finalLogitSoftcapping ?? 0.0
        let logitScale = session.descriptor.normScaleConfig?.logitOutputMultiplier ?? 1.0
        if headRows == 1, greedyHead, case .q4g(let hw) = weights.lmHeadStorage {
            let tokTV = QWTensorValue(region: QWMRegion(buffer: session.headTokensBuf, base: 0, length: session.headTokensBuf.length),
                                      offset: headTokenOffsetBytes, shape: QWTensorShape([1], .i32))
            try head.encodeGreedyQ4g(enc, x: x16, w: hw, y: y32, keysHi: keysHi, keysLo: keysLo, token: tokTV,
                                     writeLogits: false, softcap: softcap, logitScale: logitScale)
            return
        }
        if headRows >= 2, greedyHead {
            let tokTV = QWTensorValue(region: QWMRegion(buffer: session.headTokensBuf, base: 0, length: session.headTokensBuf.length),
                                      offset: headTokenOffsetBytes, shape: QWTensorShape([headRows], .i32))
            try head.encodeBatchedGreedyArgmax(enc, storage: weights.lmHeadStorage, x: x16,
                                               keysHi: keysHi, keysLo: keysLo, tokens: tokTV, M: headRows,
                                               softcap: softcap, logitScale: logitScale)
            return
        }
        try head.encode(enc, storage: weights.lmHeadStorage, x: x16, y: y32, M: headRows,
                        softcap: softcap, logitScale: logitScale)
        if greedyHead {
            enc.memoryBarrier(scope: .buffers)
            for r in 0..<headRows {
                let rowY = QWTensorValue(region: y32.region, offset: r * v * 4, shape: QWTensorShape([v], .f32))
                let tokTV = QWTensorValue(region: QWMRegion(buffer: session.headTokensBuf, base: 0, length: session.headTokensBuf.length),
                                          offset: headTokenOffsetBytes + r * 4, shape: QWTensorShape([1], .i32))
                try head.encodeArgmax(enc, y: rowY, keysHi: keysHi, keysLo: keysLo, token: tokTV, N: v)
                if r + 1 < headRows { enc.memoryBarrier(scope: .buffers) }
            }
        }
    }
}
