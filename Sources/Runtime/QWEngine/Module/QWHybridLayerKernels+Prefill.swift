// QWHybridLayerKernels+Prefill.swift — FullAttention prefill chunk encoding with
// monotonic QWA8QuantLease chaining across sibling W4A8/W8A8 projections.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWKV
import QWNorm
import QWRope

extension FullAttentionLayerKernel {
    func encodeFullAttentionPrefillImpl(_ context: QWLayerPrefillContext) throws {
        let driver = context.driver
        var enc = driver.activeEnc ?? context.enc
        let psc = driver.psc
        let geometry = driver.geometry
        let l = context.layer
        let w = context.weights.attn!
        let T = context.rows
        let pos = context.position
        let H = geometry.hidden
        let qOut = geometry.qProjOut, qC = geometry.qChannels, kvC = geometry.kvChannels
        let fullAttnIdx = driver.attnIndexMap[l]
        let views = context.session.attnKVViews[fullAttnIdx]
        var ln1Lease = driver.pendingPrefillLn1Lease
        driver.pendingPrefillLn1Lease = nil

        if let mla = driver.mlaOperator, let mlaW = w.mla {
            try encodeMLAPrefill(
                context, enc: enc, mla: mla, mlaW: mlaW, w: w, views: views,
                fullAttnIdx: fullAttnIdx, initialLn1Lease: ln1Lease)
            return
        }
        if context.weights.mhc == nil {
            driver.profileStage("attn.gqa")
            enc = driver.activeEnc ?? enc
        }
        let qkvCols = w.qkvProj.n
        let ln1Slice = driver.prefixRows(psc.ln1, rows: T, cols: H, dt: .f16)
        if let gateProj = w.gateProj {
            let gateSlice = driver.prefixRows(psc.attnGate16, rows: T, cols: geometry.qHeads, dt: .f16)
            if let lease = try driver.gemmBatchedH16(
                enc, m: T, n: geometry.qHeads, k: H, x: ln1Slice, wQ4: gateProj,
                y16: gateSlice, quantLease: ln1Lease) {
                ln1Lease = lease
            }
        }
        let prefillRopePos = max(0, pos + context.session.roundRecord.mropeDelta)
        let pkRope = driver.perKindRopeTables[w.layerKind]
        let prefillTurnTable = context.session.mropeTurnTableSlice(pos: pos, count: T, rotaryDims: geometry.rotaryDims)
        let qOutRows = driver.prefixRows(psc.attQR16, rows: T, cols: qOut, dt: .f16)
        let kOutRows = driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16)
        let vOutRows = driver.prefixRows(psc.attV16, rows: T, cols: kvC, dt: .f16)
        if prefillTurnTable == nil, let pk = pkRope, pk.rotaryDims != geometry.rotaryDims, pk.rotaryDims % 16 != 0 {
            let qTmp = driver.prefixRows(psc.attnY16, rows: T, cols: qOut, dt: .f16)
            let kOff = ((T * qOut * 2 + 15) & ~15)
            let kTmp = QWTensorValue(region: psc.attnY16.region, offset: psc.attnY16.offset + kOff,
                                     shape: QWTensorShape([T * kvC], .f16))
            if let lq = try driver.gemmBatchedH16(enc, m: T, n: qOut, k: H, x: ln1Slice, wQ4: w.q, y16: qTmp, quantLease: ln1Lease) {
                ln1Lease = lq
            }
            try driver.encodeAttnGateRank1IfNeeded(
                enc, attn: w, x: ln1Slice, y: qTmp, rows: T, yRowStride: qOut,
                uniformScale: context.session.rank1AdapterScale)
            if let lk = try driver.gemmBatchedH16(enc, m: T, n: kvC, k: H, x: ln1Slice, wQ4: w.k, y16: kTmp, quantLease: ln1Lease) {
                ln1Lease = lk
            }
            if let lv = try driver.gemmBatchedH16(enc, m: T, n: kvC, k: H, x: ln1Slice, wQ4: w.v, y16: vOutRows, quantLease: ln1Lease) {
                ln1Lease = lv
            }
            try Self.encodePerKindQKNorm(enc, driver: driver, w: w, qIn: qTmp, kIn: kTmp, vIn: vOutRows, rows: T)
            try QWRopeApply.encodeZeroTail(
                enc, hal: driver.hal, x: qTmp, out: qOutRows, table: pk.table,
                seqLen: T, numHeads: geometry.qHeads, headDim: geometry.headDim,
                rotaryDims: pk.rotaryDims, posOffset: prefillRopePos, zeroTail: false)
            try QWRopeApply.encodeZeroTail(
                enc, hal: driver.hal, x: kTmp, out: kOutRows, table: pk.table,
                seqLen: T, numHeads: geometry.kvHeads, headDim: geometry.headDim,
                rotaryDims: pk.rotaryDims, posOffset: prefillRopePos, zeroTail: false)
        } else {
            let attnYSlice = driver.prefixRows(psc.attnY16, rows: T, cols: qkvCols, dt: .f16)
            if let lqkv = try driver.gemmBatchedH16(
                enc, m: T, n: qkvCols, k: H, x: ln1Slice, wQ4: w.qkvProj, y16: attnYSlice, quantLease: ln1Lease) {
                ln1Lease = lqkv
            }
            try driver.encodeAttnGateRank1IfNeeded(
                enc, attn: w, x: ln1Slice, y: attnYSlice, rows: T, yRowStride: qkvCols,
                uniformScale: context.session.rank1AdapterScale)
            let isNoPE = geometry.virtualLayerIsNoPE(l)
            let activeTable = (isNoPE ? nil : prefillTurnTable) ?? pkRope.map {
                $0.table.slice(byteOffset: prefillRopePos * $0.rotaryDims * 4, count: T * $0.rotaryDims, dtype: .f32)
            }
            let activeRotDims: Int? = isNoPE ? 0 : ((prefillTurnTable == nil) ? pkRope?.rotaryDims : nil)
            try driver.ropeApply.encodeExtractQK(enc, hal: driver.hal, attnY: attnYSlice,
                                                  qOut: qOutRows, kOut: kOutRows, vOut: vOutRows,
                                                  wq: w.wq, wk: w.wkTiled, qkvBias: w.qkvBias,
                                                  positionStart: prefillRopePos, count: T, inRowCols: qkvCols,
                                                  customTable: activeTable, rotaryDims: activeRotDims)
        }
        if let mbsa = driver.mbsaOperator, let mbsaW = w.mbsa, pos + T <= mbsa.maxContext {
            let idxCols = geometry.mbsaIdxCols
            if let idxProj = mbsaW.qkvIdxProj {
                try driver.gemmBatchedH16(
                    enc, m: T, n: idxCols, k: H, x: ln1Slice, wQ4: idxProj,
                    y16: driver.prefixRows(mbsa.idxQKVScratch, rows: T, cols: idxCols, dt: .f16),
                    quantLease: ln1Lease)
                enc.memoryBarrier(scope: .buffers)
                mbsa.encodeIndexPrep(enc, weights: mbsaW, ropeTable: driver.ropeApply.tableTensor,
                                     layerIndex: fullAttnIdx, pos0: pos, rows: T)
            } else {
                let idxSlice = QWTensorValue(
                    region: psc.attnY16.region,
                    offset: psc.attnY16.offset + geometry.attnTotalN * 2,
                    shape: QWTensorShape([T * qkvCols - geometry.attnTotalN], .f16))
                mbsa.encodeIndexPrep(enc, weights: mbsaW, ropeTable: driver.ropeApply.tableTensor,
                                     layerIndex: fullAttnIdx, pos0: pos, rows: T,
                                     qkvSource: idxSlice, qkvRowStrideCols: qkvCols)
            }
        }
        try encodeGQAPrefillAttentionAndOutProj(
            context, enc: enc, w: w, views: views, fullAttnIdx: fullAttnIdx,
            qOut: qOut, qC: qC, kvC: kvC)
    }

    @inline(never)
    private static func resolveEnc(
        _ driver: QWEngineDriver,
        _ fallback: any MTLComputeCommandEncoder
    ) -> any MTLComputeCommandEncoder {
        driver.activeEnc ?? fallback
    }

    private func encodeMLAPrefill(
        _ context: QWLayerPrefillContext,
        enc initialEnc: any MTLComputeCommandEncoder,
        mla: QWMLAAttnOperator,
        mlaW: QWMLAAttnOperator.LayerWeights,
        w: QWEngineDriver.AttnW,
        views: (k: QWKVLayerView, v: QWKVLayerView),
        fullAttnIdx: Int,
        initialLn1Lease: QWA8QuantLease?
    ) throws {
        let driver = context.driver
        let psc = driver.psc
        let T = context.rows
        let pos = context.position
        let H = driver.geometry.hidden
        let vCols = w.o.k
        let activeLn1 = driver.prefixRows(psc.ln1, rows: T, cols: H, dt: .f16)
        let latRows = driver.prefixRows(mla.mlaLatentScratch, rows: T, cols: w.qkvProj.n, dt: .f16)
        let qFullRows = driver.prefixRows(mla.mlaQFullScratch, rows: T, cols: mlaW.qBProj.n, dt: .f16)
        let attOutRows = driver.prefixRows(psc.attOut, rows: T, cols: vCols, dt: .f16)
        let mropePos = context.session.mropeSlice(pos: pos, count: T, mropeLayout: mla.mropeLayout)
        driver.profileStage("mla.qkv_a_proj")
        let ln1Lease = try driver.gemmBatchedH16(
            Self.resolveEnc(driver, initialEnc), m: T, n: w.qkvProj.n, k: H, x: activeLn1, wQ4: w.qkvProj, y16: latRows,
            quantLease: initialLn1Lease) ?? initialLn1Lease
        driver.profileStage("mla.latent_prep")
        mla.encodeLatentPrepAndPool(
            Self.resolveEnc(driver, initialEnc), ln1: activeLn1, mlaW: mlaW, kv: views,
            fullAttnLayer: fullAttnIdx, pos0: pos, rows: T, mropePositions: mropePos)
        driver.profileStage("mla.q_b_proj")
        if mla.isDirectQ {
            try driver.gemmBatchedH16(
                Self.resolveEnc(driver, initialEnc), m: T, n: mlaW.qBProj.n, k: mlaW.qBProj.k,
                x: activeLn1, wQ4: mlaW.qBProj, y16: qFullRows, quantLease: ln1Lease)
        } else {
            let qResid = driver.prefixRows(mla.qResidScratch, rows: T, cols: mlaW.qBProj.k, dt: .f16)
            try driver.gemmBatchedH16(
                Self.resolveEnc(driver, initialEnc), m: T, n: mlaW.qBProj.n, k: mlaW.qBProj.k,
                x: qResid, wQ4: mlaW.qBProj, y16: qFullRows)
        }
        let stageCallback: ((String) -> (any MTLComputeCommandEncoder)?)? = QWEngineDriver.prefillProfileEnabled
            ? { stageName in
                driver.profileStage(stageName)
                return driver.activeEnc
            }
            : nil
        mla.encodeScoreSelectAbsorbAttendAndProjUV(
            Self.resolveEnc(driver, initialEnc), mlaW: mlaW, kv: views, attOut: attOutRows,
            fullAttnLayer: fullAttnIdx, pos0: pos, rows: T, ln1: activeLn1,
            mropePositions: mropePos,
            stage: stageCallback)
        driver.captureDFlyIndexIfNeeded(
            Self.resolveEnc(driver, initialEnc), mla: mla, session: context.session,
            virtualLayer: context.layer, srcRowOffset: T - 1, rows: 1)
        driver.profileStage("mla.o_proj")
        let o32Out: QWTensorValue? = (context.isIsolatedLayerVisit && psc.o32 != nil)
            ? driver.prefixRows(psc.o32!, rows: T, cols: H, dt: .f32) : nil
        try driver.gemmBatchedH16(
            Self.resolveEnc(driver, initialEnc), m: T, n: H, k: vCols, x: attOutRows, wQ4: w.o,
            y16: driver.prefixRows(psc.o16, rows: T, cols: H, dt: .f16), y32Out: o32Out)
    }

    private func encodeGQAPrefillAttentionAndOutProj(
        _ context: QWLayerPrefillContext,
        enc: any MTLComputeCommandEncoder,
        w: QWEngineDriver.AttnW,
        views: (k: QWKVLayerView, v: QWKVLayerView),
        fullAttnIdx: Int,
        qOut: Int, qC: Int, kvC: Int
    ) throws {
        let driver = context.driver
        let psc = driver.psc
        let geometry = driver.geometry
        let l = context.layer
        let T = context.rows
        let pos = context.position
        let H = geometry.hidden
        let layerSW = geometry.virtualLayerSlidingWindow(l)
        let effectiveCausalLen = pos + T / 2
        let supportsNAXBase = driver.hal.caps.supportsSimdgroupMMA
            && driver.geometry.supportsNAXPagedAttnPrefill
        let prefillUsesNAXSparse = supportsNAXBase
            && driver.pagedAttnPrefill.supportsPrefill(mode: views.k.mode, sparse: true)
        let prefillSparseThresh = driver.lsaOperator?.prefillSparseThreshold(
            kvBits: views.k.mode.bitsPerElement, rows: T, usesNAX: prefillUsesNAXSparse,
            sequenceLength: effectiveCausalLen)
            ?? driver.lsaConfig.denseBypassThreshold(forSequenceLength: effectiveCausalLen)
        let isLSASparse = (layerSW == 0 && driver.lsaOperator != nil && effectiveCausalLen >= prefillSparseThresh)
        let useNAX = supportsNAXBase
            && driver.pagedAttnPrefill.supportsPrefill(mode: views.k.mode, sparse: isLSASparse)
        if layerSW == 0, let lsa = driver.lsaOperator {
            let qMode: QWLSAOperator.IndexPrepQMode = !isLSASparse ? .none : (useNAX ? .tiled32 : .allRows)
            lsa.encodeIndexAndCluster(
                enc, qgate: driver.prefixRows(psc.attQR16, rows: T, cols: qOut, dt: .f16),
                kIn: driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16),
                fullAttnLayer: fullAttnIdx, pos0: pos, rows: T, qMode: qMode)
        }
        let padTile = driver.attnPrefill.tileRows
        let sp = (T + padTile - 1) / padTile * padTile
        if sp > T && QWEngineDriver.zeroPadServes(geometry: geometry) {
            try driver.encodeZeroPadAttn(enc, q: psc.attQR16, k: psc.attKR16, v: psc.attV16, t: T, sp: sp)
        }
        if let mbsa = driver.mbsaOperator, w.mbsa != nil,
           pos + T > mbsa.config.denseEquivalenceTokens, pos + T <= mbsa.maxContext {
            driver.encodePagedKVWrite(
                enc, kv: views,
                k: driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16),
                v: driver.prefixRows(psc.attV16, rows: T, cols: kvC, dt: .f16),
                startPos: pos, t: T)
            enc.memoryBarrier(scope: .buffers)
            mbsa.encodeSelectAndAttend(
                enc, qgate: driver.prefixRows(psc.attQR16, rows: T, cols: qOut, dt: .f16),
                kv: views, out: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16),
                layerIndex: fullAttnIdx, pos0: pos, rows: T,
                partials: T == 1 ? driver.sc.partials : (T <= 8 ? driver.mtpSharedAttentionPartials : nil))
        } else if isLSASparse, let lsa = driver.lsaOperator {
            driver.encodePagedKVWrite(
                enc, kv: views,
                k: driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16),
                v: driver.prefixRows(psc.attV16, rows: T, cols: kvC, dt: .f16),
                startPos: pos, t: T)
            lsa.encodeSelectBlocks(enc, fullAttnLayer: fullAttnIdx, pos0: pos, rows: T, tiled32: useNAX)
            let blockListTV = lsa.blockList(forFullAttnLayer: fullAttnIdx)
            let blockCountTV = lsa.blockCount(forFullAttnLayer: fullAttnIdx)
            if !useNAX {
                try driver.pagedAttnPrefillGeneral.encodeSparse(
                    enc, qgate: driver.prefixRows(psc.attQR16, rows: sp, cols: qOut, dt: .f16),
                    kv: views, out: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16),
                    blockList: blockListTV, blockCount: blockCountTV, pos: pos, T: T, listStride: lsa.listStride)
            } else {
                try driver.pagedAttnPrefill.encodeSparse(
                    enc, qgate: driver.prefixRows(psc.attQR16, rows: sp, cols: qOut, dt: .f16),
                    kv: views, out: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16),
                    blockList: blockListTV, blockCount: blockCountTV, pos: pos, T: T, listStride: lsa.listStride)
            }
        } else if !useNAX {
            driver.encodePagedKVWrite(
                enc, kv: views,
                k: driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16),
                v: driver.prefixRows(psc.attV16, rows: T, cols: kvC, dt: .f16),
                startPos: pos, t: T)
            try driver.pagedAttnPrefillGeneral.encode(
                enc, qgate: driver.prefixRows(psc.attQR16, rows: sp, cols: qOut, dt: .f16),
                kv: views, out: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16),
                pos: pos, T: T, slidingWindow: layerSW)
        } else if driver.hal.caps.isMetal4TensorCapable && pos == 0 && T < 128
                    && driver.geometry.matchesHead256GQA6Kernel
                    && driver.geometry.hasPackedAttnOutputGate && layerSW == 0 {
            try driver.attnPrefill.encode(
                enc, qgate: driver.prefixRows(psc.attQR16, rows: sp, cols: qOut, dt: .f16),
                k: driver.prefixRows(psc.attKR16, rows: sp, cols: kvC, dt: .f16),
                v: driver.prefixRows(psc.attV16, rows: sp, cols: kvC, dt: .f16),
                out: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16), S: T)
            driver.encodePagedKVWrite(
                enc, kv: views,
                k: driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16),
                v: driver.prefixRows(psc.attV16, rows: T, cols: kvC, dt: .f16),
                startPos: pos, t: T)
        } else {
            driver.encodePagedKVWrite(
                enc, kv: views,
                k: driver.prefixRows(psc.attKR16, rows: T, cols: kvC, dt: .f16),
                v: driver.prefixRows(psc.attV16, rows: T, cols: kvC, dt: .f16),
                startPos: pos, t: T)
            try driver.pagedAttnPrefill.encode(
                enc, qgate: driver.prefixRows(psc.attQR16, rows: sp, cols: qOut, dt: .f16),
                kv: views, out: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16),
                pos: pos, T: T, slidingWindow: layerSW)
        }
        if w.gateProj != nil, let gatePSO = driver.headwiseGatePSO {
            try Self.encodeHeadwiseGate(
                enc, hal: driver.hal, pso: gatePSO,
                attOut: driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16),
                gate: driver.prefixRows(psc.attnGate16, rows: T, cols: geometry.qHeads, dt: .f16),
                seqLen: T, qHeads: geometry.qHeads, headDim: geometry.headDim)
        }
        let hasActiveORank1 = (w.oRank1 != nil && context.session.rank1AdapterScale != 0)
        let o32Out: QWTensorValue? = (context.isIsolatedLayerVisit && psc.o32 != nil && w.oBias == nil && !hasActiveORank1)
            ? driver.prefixRows(psc.o32!, rows: T, cols: H, dt: .f32) : nil
        let activeAttOut = driver.prefixRows(psc.attOut, rows: T, cols: qC, dt: .f16)
        let activeO16 = driver.prefixRows(psc.o16, rows: T, cols: H, dt: .f16)
        try driver.gemmBatchedH16(
            enc, m: T, n: H, k: qC,
            x: activeAttOut,
            wQ4: w.o, y16: activeO16, y32Out: o32Out)
        try driver.encodeAttnORank1IfNeeded(
            enc, attn: w, x: activeAttOut, y: activeO16, rows: T,
            uniformScale: context.session.rank1AdapterScale)
        if let oBias = w.oBias {
            try QWNorm.encodeAddBiasF16(enc, hal: driver.hal, x: activeO16, bias: oBias, rows: T, cols: H)
            if context.isIsolatedLayerVisit, let o32 = psc.o32 {
                try QWGemm.encodeCastF16ToF32(
                    enc, hal: driver.hal, x16: activeO16,
                    y32: driver.prefixRows(o32, rows: T, cols: H, dt: .f32), count: T * H)
            }
        } else if hasActiveORank1, context.isIsolatedLayerVisit, let o32 = psc.o32 {
            try QWGemm.encodeCastF16ToF32(
                enc, hal: driver.hal, x16: activeO16,
                y32: driver.prefixRows(o32, rows: T, cols: H, dt: .f32), count: T * H)
        }
    }
}
