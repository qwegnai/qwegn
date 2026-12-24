// QWMoELayerKernel.swift — The sparse-MoE layer: the dense attention, then
// the routed experts.
//
// The attention is the dense full-attention kernel's own — composition, not
// a copy — so a MoE layer cannot drift from the dense layer it shares its
// tail with. Only the MLP differs.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

/// The sparse-MoE chain: the normed hidden → the routed experts' weighted
/// sum. ONE body for a decode step and a prefill chunk — only the row count
/// differs.
enum QWMoEChain {
    /// Encode the chain for `rows` rows. `x16` is the f16 normed hidden; the
    /// result lands in `dn32` (f32) and `dn16` (f16) — the layer's MLP slot.
    static let coldTimingProxy = ProcessInfo.processInfo.environment["QW_COLD_TIMING_PROXY"] == "1"

    static func encode(enc: inout any MTLComputeCommandEncoder, hal: QWHal,
                       moe: QWEngineDriver.MoEW, s: QWEngineDriver.MoEScratch,
                       x16: QWTensorValue, dn32: QWTensorValue, dn16: QWTensorValue,
                       rows: Int, geometry: QWModelGeometry,
                       driver: QWEngineDriver? = nil,
                       cb: (any MTLCommandBuffer)? = nil,
                       skipOut32: Bool = false,
                       preBridgedF32: (plain: QWTensorValue, rotated: QWTensorValue)? = nil,
                       isVerifyWindow: Bool = false,
                       imageMask: QWTensorValue? = nil) throws {
        // QW_COLD_TIMING_PROXY=1 (benchmark only): skip SSD staging and read cold ids from the
        // stale cold bank (experts - K slots, so ids stay in bounds). Same bytes and dispatches
        // as an all-resident pack; the output is not meaningful.
        let streamer = Self.coldTimingProxy ? nil : moe.coldStreamer
        if streamer == nil {
            let weights = QWMoEOperator.Weights(
                router: moe.router,
                routerBias: moe.routerBias,
                routedScaleParam: moe.routedScaleParam,
                splitFeatureRouting: moe.splitFeatureRouting,
                gateUp: moe.gateUp,
                down: moe.down,
                coldGateUp: moe.coldGateUp,
                coldDown: moe.coldDown,
                sharedGateUp: moe.sharedGateUp,
                sharedDown: moe.sharedDown,
                sharedGateScalar: moe.sharedGateScalar,
                latent: moe.latent,
                hidden: geometry.hidden,
                experts: moe.numExperts,
                topK: moe.expertsPerTok,
                intermediate: geometry.moeIntermediate,
                sharedIntermediate: geometry.sharedExpertIntermediate,
                normTopK: geometry.normTopKProb,
                reuseExpertsAcrossTokens: true,
                moeSpecExpertBudget: isVerifyWindow ? (driver?.activeMoESpecExpertBudget(rows: rows) ?? 0) : 0,
                fpGateUp: moe.fpGateUp,
                fpUp: moe.fpUp,
                fpDown: moe.fpDown,
                useSigmoidScore: moe.useSigmoidScore,
                useSqrtSoftplusScore: moe.useSqrtSoftplusScore,
                routerBiasVL: moe.routerBiasVL,
                imageMask: imageMask,
                nGroup: moe.nGroup,
                topkGroup: moe.topkGroup,
                groupTopM: moe.groupTopM,
                routedSwigluClamp: moe.routedSwigluClamp,
                sharedSwigluClamp: moe.sharedSwigluClamp,
                exactFP32Router: moe.exactFP32Router
            )
            let scratch = QWMoEOperator.Scratch(
                xRot32: s.xRot32, xPlain32: s.xPlain32,
                logits: s.logits, idx: s.idx, wts: s.wts,
                gu32: s.gu32, act32: s.act32,
                guSh32: s.guSh32, actSh32: s.actSh32,
                shared: s.shared, gate: s.gate,
                expOff: s.expOff, sortedPair: s.sortedPair,
                sortedTok: s.sortedTok, invPerm: s.invPerm,
                tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
                gu16: s.gu16, dnHi: s.dnHi, dnAcc: s.dnAcc,
                naxX16: s.naxX16, latent: s.latent,
                maxTileWidth: max(geometry.hidden, geometry.sharedExpertIntermediate),
                activeExperts: s.activeExperts, activeIndirect: s.activeIndirect
            )
            let rotateFn: ((inout any MTLComputeCommandEncoder) throws -> Void)?
            if let driver {
                rotateFn = { try driver.rotateActiveEncoder(&$0) }
            } else if let cb {
                rotateFn = { try hal.rotateEncoder(cb, &$0) }
            } else {
                rotateFn = nil
            }
            let moeInput: QWMoEOperator.Input = preBridgedF32.map {
                QWMoEOperator.Input.f32PreRotated(plain: $0.plain, rotated: $0.rotated, prefillPrecast16: x16)
            } ?? .f16Normed(x16)
            try QWMoEOperator.encodeResident(
                &enc, hal: hal, weights: weights, scratch: scratch,
                input: moeInput, out32: dn32, out16: dn16, skipOut32: skipOut32,
                rows: rows, supportsGroupedNaxPrefill: geometry.supportsGroupedNAXMoEPrefill,
                concurrentBarriers: false,
                rotateEncoder: rotateFn,
                profileStage: { stage in
                    driver?.profileStage(stage)
                    return driver?.activeEnc
                }
            )
            return
        }
        if moe.latent != nil || moe.splitFeatureRouting || moe.routedScaleParam != nil {
            throw QWEngineDriverError.unsupportedModel(
                "SSD cold expert streaming does not support Latent-MoE or split-feature routers; keep experts resident")
        }
        guard let driver else {
            throw QWEngineDriverError.state("cold expert streaming requires a driver")
        }
        let H = geometry.hidden
        let I = geometry.moeIntermediate
        let E = moe.numExperts
        let K = moe.expertsPerTok
        let ISh = geometry.sharedExpertIntermediate
        let useFusedMoE = QWMoEOperator.canFuseMoEGateUpNaxSwiglu(
            hal: hal, gateUp: moe.gateUp, coldGateUp: moe.coldGateUp, intermediate: I)
        let needsNAXForW4A8 = moe.gateUp.isInt8NAX || moe.down.isInt8NAX
        let isGroupedNax = rows > 8 && geometry.supportsGroupedNAXMoEPrefill
            && (needsNAXForW4A8 ? hal.caps.isMetal4TensorCapable : hal.caps.supportsSimdgroupMMA)
            && (streamer == nil || (moe.coldGateUp != nil && moe.coldDown != nil))
            && s.expOff != nil && s.sortedPair != nil && s.sortedTok != nil
            && s.invPerm != nil && s.tileE != nil && s.tileR != nil
            && s.tileCount != nil && (useFusedMoE || s.gu16 != nil) && s.dnHi != nil
            && s.naxX16 != nil
        let maxShTileWidth = max(H, ISh)
        let skipRot32 = isGroupedNax && (ISh == 0 || (rows >= 9 && H % 64 == 0 && (2 * ISh) % 64 == 0
            && QWMoEOperator.canUseNaxDenseProj(hal: hal, weight: moe.sharedGateUp, rows: rows,
                                                maxTileWidth: maxShTileWidth, minNaxRows: 9)))
        // The bridge: f16 normed hidden → rotated and un-rotated f32 copies.
        try QWGemm.encodeMoEBridgeF16ToF32(enc, hal: hal, x: x16,
                                           xRot32: s.xRot32, xPlain32: s.xPlain32,
                                           rows: rows, hidden: H, skipRot32: skipRot32)
        // The router: the raw plane over the un-rotated hidden (fuses shared-expert sigmoid gate).
        try QWGemm.encodeFnRouterGemm(enc, hal: hal, weight: moe.router,
                                     x: s.xPlain32, y: s.logits, rows: rows, n: E, k: H,
                                     shGateWeight: ISh > 0 ? moe.sharedGateScalar : nil,
                                     shGateOut: ISh > 0 ? s.gate : nil,
                                     exactFP32: moe.exactFP32Router)

        if isGroupedNax,
           let expOff = s.expOff, let sortedPair = s.sortedPair,
           let sortedTok = s.sortedTok, let invPerm = s.invPerm,
           let tileE = s.tileE, let tileR = s.tileR, let tileCount = s.tileCount,
           let dnHi = s.dnHi,
           let naxX16 = s.naxX16 {
            // The route: the top-k experts and their weights. The normalisation is
            // the model's own flag (`norm_topk_prob`), never a constant.
            try QWGemm.encodeFnMoeRoute(enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wts,
                                        rows: rows, experts: E, topK: K,
                                        normTopK: geometry.normTopKProb,
                                        bias: moe.routerBias,
                                        useSigmoid: moe.useSigmoidScore,
                                        useSqrtSoftplus: moe.useSqrtSoftplusScore,
                                        biasVL: moe.routerBiasVL,
                                        imageMask: imageMask,
                                        nGroup: moe.nGroup,
                                        topkGroup: moe.topkGroup, groupTopM: moe.groupTopM)
            let shScratch0 = naxX16.slice(byteOffset: 0, count: rows * H, dtype: .f16)
            let dnAcc16 = s.dnAcc.slice(byteOffset: 0, count: rows * K * H, dtype: .f16)
            let shPrecast16: QWTensorValue? = rows >= 9 ? x16 : nil
            let shAct16 = (ISh > 0
                && naxX16.shape.elementCount >= rows * (H + ISh)
                && QWMoEOperator.canUseNaxDenseProj(hal: hal, weight: moe.sharedDown, rows: rows,
                                                    maxTileWidth: maxShTileWidth, minNaxRows: 9))
                ? naxX16.slice(byteOffset: rows * H * 2, count: rows * ISh, dtype: .f16)
                : nil
            let useFusedSh = QWMoEOperator.canFuseSharedSwiGLUNax(
                hal: hal, sharedGateUp: moe.sharedGateUp, sharedIntermediate: ISh,
                shPrecast16: shPrecast16, shAct16: shAct16)
            let encodeSharedExpert: (any MTLComputeCommandEncoder) throws -> Void = { targetEnc in
                if let shGU = moe.sharedGateUp, let shDown = moe.sharedDown, ISh > 0 {
                    if useFusedSh, let x16Sh = shPrecast16, let out16Sh = shAct16 {
                        try QWGemm.encodeDenseSwiGLUNax(targetEnc, hal: hal, weight: shGU, x16: x16Sh, out16: out16Sh,
                                                        rows: rows, intermediate: ISh, swigluClamp: moe.sharedSwigluClamp)
                        try QWGemm.encodeDenseProjF32(targetEnc, hal: hal, weight: shDown, x: s.actSh32 ?? s.shared,
                                                      y: s.shared, naxX16: out16Sh, naxY16: out16Sh,
                                                      maxTileWidth: maxShTileWidth, rows: rows,
                                                      x16Precast: out16Sh, minNaxRows: 9)
                    } else if let guSh = s.guSh32, let actSh = s.actSh32 {
                        try QWGemm.encodeDenseProjF32(targetEnc, hal: hal, weight: shGU, x: s.xRot32, y: guSh,
                                                      naxX16: shScratch0, naxY16: shScratch0, maxTileWidth: maxShTileWidth,
                                                      rows: rows, x16Precast: shPrecast16, minNaxRows: 9)
                        try QWGemm.encodeSiluMulF32(targetEnc, hal: hal, gu: guSh, act: actSh, rows: rows,
                                                    intermediate: ISh, act16: shAct16,
                                                    swigluClamp: moe.sharedSwigluClamp)
                        let shScratch = shAct16 ?? shScratch0
                        try QWGemm.encodeDenseProjF32(targetEnc, hal: hal, weight: shDown, x: actSh, y: s.shared,
                                                      naxX16: shScratch, naxY16: shScratch,
                                                      maxTileWidth: shAct16 != nil ? maxShTileWidth : 0,
                                                      rows: rows, x16Precast: shAct16, minNaxRows: 9)
                    }
                }
            }
            let encodeRoutedGateUp: (
                any MTLComputeCommandEncoder, QWTensorValue, QWTensorValue?, QWTensorValue, Int,
                QWGemm.MoETilePlan, QWWeightView?, QWGemm.MoETileFilter, Bool
            ) throws -> Void = { targetEnc, xeVal, guVal, dnHiVal, pairCount, plan, coldGU, filter, applySilu in
                if useFusedMoE {
                    try QWGemm.encodeMoEGateUpNaxSwiglu(
                        targetEnc, hal: hal, xe: xeVal, bank: moe.gateUp, expertOff: expOff,
                        tileE: tileE, tileR: tileR, tileCount: tileCount, out16: dnHiVal,
                        intermediate: I, tilePlan: plan, sortedTok: sortedTok, coldBank: coldGU,
                        tileFilter: filter, swigluClamp: moe.routedSwigluClamp)
                } else {
                    guard let guVal else { throw QWEngineDriverError.state("non-fused grouped MoE requires gu16") }
                    try QWGemm.encodeMoEGateUpNax(
                        targetEnc, hal: hal, xe: xeVal, bank: moe.gateUp, expertOff: expOff,
                        tileE: tileE, tileR: tileR, tileCount: tileCount, gu16: guVal,
                        rowsPerExpert: 2 * I, tilePlan: plan, sortedTok: sortedTok, coldBank: coldGU,
                        tileFilter: filter)
                    if applySilu {
                        try QWGemm.encodeSiluMulSplitF16(
                            targetEnc, hal: hal, gu: guVal, outHi: dnHiVal, outLo: dnHiVal,
                            rows: pairCount, intermediate: I, swigluClamp: moe.routedSwigluClamp)
                    }
                }
            }

            var shEncoded = false
            let encodeSharedOnce: (any MTLComputeCommandEncoder) throws -> Void = { targetEnc in
                guard !shEncoded else { return }
                shEncoded = true
                try encodeSharedExpert(targetEnc)
            }
            let sliceSpan: (Int, Int) -> (
                spanRows: Int, spanPairs: Int, plan: QWGemm.MoETilePlan,
                x: QWTensorValue, ids: QWTensorValue, inv: QWTensorValue,
                gu: QWTensorValue?, dnHi: QWTensorValue, dnAcc: QWTensorValue
            ) = { sRow, eRow in
                let sr = eRow - sRow
                let sp = sr * K
                return (
                    sr, sp,
                    QWGemm.MoETilePlan(experts: E, pairs: sp, gateUpRows: 2 * I, downRows: H),
                    x16.slice(byteOffset: sRow * H * 2, count: sr * H, dtype: .f16),
                    s.idx.slice(byteOffset: sRow * K * 4, count: sp),
                    invPerm.slice(byteOffset: 0, count: sp),
                    s.gu16.map { $0.slice(byteOffset: 0, count: sp * 2 * I, dtype: .f16) },
                    dnHi.slice(byteOffset: 0, count: sp * I, dtype: .f16),
                    s.dnAcc.slice(byteOffset: 0, count: sp * H, dtype: .f16)
                )
            }

            if !isVerifyWindow, driver.canStageColdExpertsPrefetched(moe: moe) {
                let tilePlan = QWGemm.MoETilePlan(experts: E, pairs: rows * K, gateUpRows: 2 * I, downRows: H)
                try encodeSharedOnce(enc)
                try driver.stageColdExpertsPrefetched(moe: moe, s: s, rows: rows) { moeEnc, moeCB, ids, coldGU, coldDown in
                    try QWGemm.encodeMoEGroupPairsF32(moeEnc, hal: hal, ids: ids, expertOff: expOff,
                                                      sortedPairIdx: sortedPair, sortedTok: sortedTok,
                                                      experts: E, totalPairs: rows * K, routes: K,
                                                      invPerm: invPerm, tileE: tileE, tileR: tileR,
                                                      tileCount: tileCount, tilePlan: tilePlan)
                    try hal.rotateEncoder(moeCB, &moeEnc)
                    try encodeRoutedGateUp(moeEnc, x16, s.gu16, dnHi, rows * K, tilePlan, coldGU, .all, true)
                    try QWGemm.encodeMoENaxSplitF32(moeEnc, hal: hal, xHi: dnHi, xLo: dnHi, bank: moe.down,
                                                    expertOff: expOff, tileE: tileE, tileR: tileR,
                                                    tileCount: tileCount, y32: dnAcc16, rowsPerExpert: H,
                                                    tilePlan: tilePlan, coldBank: coldDown,
                                                    tileFilter: .all)
                    try QWGemm.encodeMoEDownReduceCombineF32(moeEnc, hal: hal, dnAcc: dnAcc16, invPerm: invPerm,
                                                             weights: s.wts, shared: s.shared, gate: s.gate,
                                                             out: dn32, hidden: H, routes: K, tokens: rows,
                                                             out16: dn16, skipOut32: skipOut32)
                }
                if let active = driver.activeEnc { enc = active }
            } else if driver.canStageColdExpertsMapped(moe: moe, isVerifyWindow: isVerifyWindow) {
                let tilePlan = QWGemm.MoETilePlan(experts: E, pairs: rows * K, gateUpRows: 2 * I, downRows: H)
                let stagedCount = try driver.stageColdExpertsMapped(
                    moe: moe, s: s, rows: rows,
                    resident: { resEnc, resCB, ids in
                        try encodeSharedOnce(resEnc)
                        try QWGemm.encodeMoEGroupPairsF32(resEnc, hal: hal, ids: ids, expertOff: expOff,
                                                          sortedPairIdx: sortedPair, sortedTok: sortedTok,
                                                          experts: E, totalPairs: rows * K, routes: K,
                                                          invPerm: invPerm, tileE: tileE, tileR: tileR,
                                                          tileCount: tileCount, tilePlan: tilePlan)
                        try hal.rotateEncoder(resCB, &resEnc)
                        try encodeRoutedGateUp(resEnc, x16, s.gu16, dnHi, rows * K, tilePlan, moe.coldGateUp, .residentOnly, true)
                        try QWGemm.encodeMoENaxSplitF32(resEnc, hal: hal, xHi: dnHi, xLo: dnHi, bank: moe.down,
                                                        expertOff: expOff, tileE: tileE, tileR: tileR,
                                                        tileCount: tileCount, y32: dnAcc16, rowsPerExpert: H,
                                                        tilePlan: tilePlan, coldBank: moe.coldDown,
                                                        tileFilter: .residentOnly)
                    },
                    coldGateUp: { guEnc in
                        try encodeRoutedGateUp(guEnc, x16, s.gu16, dnHi, rows * K, tilePlan, moe.coldGateUp, .coldOnly, false)
                    }
                )
                if let active = driver.activeEnc { enc = active }
                if stagedCount > 0 {
                    if !useFusedMoE, let gu16 = s.gu16 {
                        try QWGemm.encodeSiluMulSplitF16(enc, hal: hal, gu: gu16, outHi: dnHi, outLo: dnHi,
                                                         rows: rows * K, intermediate: I,
                                                         swigluClamp: moe.routedSwigluClamp)
                    }
                    try QWGemm.encodeMoENaxSplitF32(enc, hal: hal, xHi: dnHi, xLo: dnHi, bank: moe.down,
                                                    expertOff: expOff, tileE: tileE, tileR: tileR,
                                                    tileCount: tileCount, y32: dnAcc16, rowsPerExpert: H,
                                                    tilePlan: tilePlan, coldBank: moe.coldDown,
                                                    tileFilter: .coldOnly)
                }
                try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: dnAcc16, invPerm: invPerm,
                                                         weights: s.wts, shared: s.shared, gate: s.gate,
                                                         out: dn32, hidden: H, routes: K, tokens: rows,
                                                         out16: dn16, skipOut32: skipOut32)
                if stagedCount > 0 {
                    try driver.unloadColdExpertsIfNeeded(moe: moe, stagedCount: stagedCount)
                    if let active = driver.activeEnc { enc = active }
                }
            } else {
                var startRow = 0
                while startRow < rows {
                    var overlappedResident = false
                    var overlappedColdGateUp = false
                    let res = try driver.stageColdExpertsSpan(
                        moe: moe, s: s, startRow: startRow, totalRows: rows,
                        isVerifyWindow: isVerifyWindow,
                        onBeforeIO: { resEnc, resCB, spanEnd in
                            overlappedResident = true
                            let sp = sliceSpan(startRow, spanEnd)
                            try encodeSharedOnce(resEnc)
                            try QWGemm.encodeMoEGroupPairsF32(resEnc, hal: hal, ids: sp.ids, expertOff: expOff,
                                                              sortedPairIdx: sortedPair, sortedTok: sortedTok,
                                                              experts: E, totalPairs: sp.spanPairs, routes: K,
                                                              invPerm: sp.inv, tileE: tileE, tileR: tileR,
                                                              tileCount: tileCount, tilePlan: sp.plan)
                            try hal.rotateEncoder(resCB, &resEnc)
                            try encodeRoutedGateUp(resEnc, sp.x, sp.gu, sp.dnHi, sp.spanPairs, sp.plan, moe.coldGateUp, .residentOnly, true)
                            try QWGemm.encodeMoENaxSplitF32(resEnc, hal: hal, xHi: sp.dnHi, xLo: sp.dnHi, bank: moe.down,
                                                            expertOff: expOff, tileE: tileE, tileR: tileR,
                                                            tileCount: tileCount, y32: sp.dnAcc, rowsPerExpert: H,
                                                            tilePlan: sp.plan, coldBank: moe.coldDown,
                                                            tileFilter: .residentOnly)
                        },
                        onAfterGateUpIO: { guEnc, spanEnd in
                            overlappedColdGateUp = true
                            let sp = sliceSpan(startRow, spanEnd)
                            try encodeRoutedGateUp(guEnc, sp.x, sp.gu, sp.dnHi, sp.spanPairs, sp.plan, moe.coldGateUp, .coldOnly, false)
                        }
                    )
                    if let active = driver.activeEnc { enc = active }
                    let nextRow = res.nextRow
                    let stagedCount = res.stagedCount
                    guard nextRow > startRow else {
                        throw QWEngineDriverError.state("cold expert span made no forward progress at row \(startRow)")
                    }
                    let sp = sliceSpan(startRow, nextRow)
                    if overlappedResident {
                        if stagedCount > 0 {
                            if !overlappedColdGateUp {
                                try encodeRoutedGateUp(enc, sp.x, sp.gu, sp.dnHi, sp.spanPairs, sp.plan, moe.coldGateUp, .coldOnly, true)
                            } else if !useFusedMoE, let gu = sp.gu {
                                try QWGemm.encodeSiluMulSplitF16(enc, hal: hal, gu: gu, outHi: sp.dnHi, outLo: sp.dnHi,
                                                                 rows: sp.spanPairs, intermediate: I,
                                                                 swigluClamp: moe.routedSwigluClamp)
                            }
                            try QWGemm.encodeMoENaxSplitF32(enc, hal: hal, xHi: sp.dnHi, xLo: sp.dnHi, bank: moe.down,
                                                            expertOff: expOff, tileE: tileE, tileR: tileR,
                                                            tileCount: tileCount, y32: sp.dnAcc, rowsPerExpert: H,
                                                            tilePlan: sp.plan, coldBank: moe.coldDown,
                                                            tileFilter: .coldOnly)
                        }
                    } else {
                        try encodeSharedOnce(enc)
                        try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: sp.ids, expertOff: expOff,
                                                          sortedPairIdx: sortedPair, sortedTok: sortedTok,
                                                          experts: E, totalPairs: sp.spanPairs, routes: K,
                                                          invPerm: sp.inv, tileE: tileE, tileR: tileR,
                                                          tileCount: tileCount, tilePlan: sp.plan)
                        try driver.rotateActiveEncoder(&enc)
                        try encodeRoutedGateUp(enc, sp.x, sp.gu, sp.dnHi, sp.spanPairs, sp.plan, moe.coldGateUp, .all, true)
                        try QWGemm.encodeMoENaxSplitF32(enc, hal: hal, xHi: sp.dnHi, xLo: sp.dnHi, bank: moe.down,
                                                        expertOff: expOff, tileE: tileE, tileR: tileR,
                                                        tileCount: tileCount, y32: sp.dnAcc, rowsPerExpert: H,
                                                        tilePlan: sp.plan, coldBank: moe.coldDown)
                    }
                    let wtsSpan = s.wts.slice(byteOffset: startRow * K * 4, count: sp.spanPairs, dtype: .f32)
                    let shSpan = s.shared.slice(byteOffset: startRow * H * 4, count: sp.spanRows * H, dtype: .f32)
                    let gateSpan = s.gate.slice(byteOffset: startRow * 4, count: sp.spanRows, dtype: .f32)
                    let dn32Span = dn32.slice(byteOffset: startRow * H * 4, count: sp.spanRows * H, dtype: .f32)
                    let dn16Span = dn16.slice(byteOffset: startRow * H * 2, count: sp.spanRows * H, dtype: .f16)
                    try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: sp.dnAcc, invPerm: sp.inv,
                                                             weights: wtsSpan, shared: shSpan, gate: gateSpan,
                                                             out: dn32Span, hidden: H, routes: K, tokens: sp.spanRows,
                                                             out16: dn16Span, skipOut32: skipOut32)
                    if stagedCount > 0 {
                        try driver.unloadColdExpertsIfNeeded(moe: moe, stagedCount: stagedCount)
                        if let active = driver.activeEnc { enc = active }
                    }
                    startRow = nextRow
                }
            }
        } else {
            // Rank-1 GEMV decode / cold-streaming path
            let fuseSh = ISh > 0 && ISh <= 4096 && (ISh % 8 == 0) && moe.sharedGateUp != nil && s.guSh32 != nil && s.actSh32 != nil
            if let shGU = moe.sharedGateUp, let guSh = s.guSh32, ISh > 0 {
                try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: shGU, x: s.xRot32, y: guSh, rows: rows)
            }
            let moeSpecBudget = isVerifyWindow ? driver.activeMoESpecExpertBudget(rows: rows) : 0
            try QWGemm.encodeFnMoeRoute(enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wts,
                                        rows: rows, experts: E, topK: K,
                                        normTopK: geometry.normTopKProb,
                                        guSh: fuseSh ? s.guSh32 : nil,
                                        actSh: fuseSh ? s.actSh32 : nil,
                                        sharedIntermediate: fuseSh ? ISh : 0,
                                        bias: moe.routerBias,
                                        expertBudget: moeSpecBudget,
                                        useSigmoid: moe.useSigmoidScore,
                                        useSqrtSoftplus: moe.useSqrtSoftplusScore,
                                        biasVL: moe.routerBiasVL,
                                        imageMask: imageMask,
                                        nGroup: moe.nGroup,
                                        topkGroup: moe.topkGroup, groupTopM: moe.groupTopM,
                                        sharedSwigluClamp: moe.sharedSwigluClamp)
            var shDownEncoded = false
            let encodeSharedDown: (any MTLComputeCommandEncoder) throws -> Void = { targetEnc in
                guard !shDownEncoded else { return }
                shDownEncoded = true
                if let shDown = moe.sharedDown,
                   let guSh = s.guSh32, let actSh = s.actSh32, ISh > 0 {
                    if !fuseSh {
                        try QWGemm.encodeSiluMulF32(targetEnc, hal: hal, gu: guSh, act: actSh, rows: rows,
                                                    intermediate: ISh, swigluClamp: moe.sharedSwigluClamp)
                    }
                    try QWGemm.encodeHQ4F32V4(targetEnc, hal: hal, weight: shDown, x: actSh, y: s.shared, rows: rows)
                }
            }
            let fuseRoutedGU = I > 0 && (I % 32 == 0)
            let isInt8ColdMoE = (moe.gateUp.isInt8NAX && moe.down.isInt8NAX) || (moe.gateUp.isSWAR && moe.down.isSWAR)
            let coldBankE = min(
                E,
                (moe.gateUp.n + (moe.coldGateUp?.n ?? 0)) / max(1, 2 * I),
                (moe.down.n + (moe.coldDown?.n ?? 0)) / max(1, H)
            )
            let compactColdReady = QWGemm.supportsCompactQWP(gateUp: moe.gateUp, down: moe.down)
                && coldBankE >= 1 && coldBankE <= 1024 && rows * K <= 512
                && H > 0 && H % 32 == 0 && I > 0 && I % 32 == 0
                && moe.gateUp.k == H && moe.down.k == I
                && (moe.coldGateUp.map { $0.containerKind == moe.gateUp.containerKind && $0.k == moe.gateUp.k } ?? true)
                && (moe.coldDown.map { $0.containerKind == moe.down.containerKind && $0.k == moe.down.k } ?? true)
                && s.expOff != nil && s.sortedPair != nil && s.sortedTok != nil
                && s.activeExperts != nil && s.activeIndirect != nil
                && s.act32.shape.elementCount >= rows * K * I
                && s.dnAcc.shape.dtype == .f32 && s.dnAcc.shape.elementCount >= rows * K * H
            let xRoutedBase = moe.gateUp.isRotated ? s.xRot32 : s.xPlain32
            let encodeCompactSpan: (
                any MTLComputeCommandEncoder, QWTensorValue, QWGemm.MoETileFilter, Int, Int
            ) throws -> Bool = { targetEnc, ids, filter, startRow, spanRows in
                guard compactColdReady,
                      (isInt8ColdMoE ? (1...16).contains(spanRows) : (2...16).contains(spanRows)),
                      let expOff = s.expOff, let sortedPair = s.sortedPair,
                      let sortedTok = s.sortedTok, let actExp = s.activeExperts,
                      let actInd = s.activeIndirect else { return false }
                let xSlice = xRoutedBase.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
                let actSlice = s.act32.slice(byteOffset: startRow * K * I * 4, count: spanRows * K * I, dtype: .f32)
                let dn32Slice = s.dnAcc.slice(byteOffset: startRow * K * H * 4, count: spanRows * K * H, dtype: .f32)
                try QWGemm.encodeMoEQWPCompactGateUpDown(
                    targetEnc, hal: hal, x: xSlice, gateUp: moe.gateUp, down: moe.down,
                    ids: ids, expertOff: expOff, activeExperts: actExp, activeIndirect: actInd,
                    sortedPairIdx: sortedPair, sortedTok: sortedTok,
                    actBuf: actSlice, dnAccBuf: dn32Slice,
                    hidden: H, experts: coldBankE, routes: K, intermediate: I, tokens: spanRows,
                    coldGateUp: moe.coldGateUp, coldDown: moe.coldDown,
                    tileFilter: filter, swigluClamp: moe.routedSwigluClamp)
                return true
            }
            if driver.coldEventsUsable(moe, rows: rows, isVerifyWindow: isVerifyWindow) {
                let xSlice = xRoutedBase.slice(byteOffset: 0, count: rows * H, dtype: .f32)
                let actSlice = s.act32.slice(byteOffset: 0, count: rows * K * I, dtype: .f32)
                let guSlice = s.gu32.slice(byteOffset: 0, count: rows * K * 2 * I, dtype: .f32)
                let wtsSlice = s.wts.slice(byteOffset: 0, count: rows * K, dtype: .f32)
                let shSlice = s.shared.slice(byteOffset: 0, count: rows * H, dtype: .f32)
                let gateSlice = s.gate.slice(byteOffset: 0, count: rows, dtype: .f32)
                let dn32Slice = s.dnAcc.slice(byteOffset: 0, count: rows * K * H, dtype: .f32)
                let encodeExperts: (any MTLComputeCommandEncoder, QWTensorValue, QWGemm.MoETileFilter) throws -> Void = {
                    targetEnc, ids, filter in
                    if try encodeCompactSpan(targetEnc, ids, filter, 0, rows) { return }
                    try QWGemm.encodeMoEGateUpF32R1(targetEnc, hal: hal, x: xSlice, bank: moe.gateUp,
                                                   ids: ids, out: fuseRoutedGU ? actSlice : guSlice,
                                                   rowsPerExpert: 2 * I, routes: K, tokens: rows,
                                                   fuseSiluFwht: fuseRoutedGU, coldBank: moe.coldGateUp,
                                                   tileFilter: filter, swigluClamp: moe.routedSwigluClamp)
                    if !fuseRoutedGU {
                        try QWGemm.encodeSiluMulF32(targetEnc, hal: hal, gu: guSlice, act: actSlice,
                                                    rows: rows * K, intermediate: I,
                                                    swigluClamp: moe.routedSwigluClamp)
                    }
                    try QWGemm.encodeMoEDownSharedCombineF32(targetEnc, hal: hal, x: actSlice, bank: moe.down,
                                                            rowsPerRoute: H, routes: K, weights: wtsSlice,
                                                            shared: shSlice, gate: gateSlice, out: dn32Slice,
                                                            ids: ids, tokens: rows, out16: nil,
                                                            coldBank: moe.coldDown, tileFilter: filter,
                                                            routeOutput: true)
                }
                // Resident experts run on GPU-mapped slots while the host stages the misses.
                let overlapped = try driver.stageColdExpertsEvent(
                    moe: moe, s: s, rows: rows, isVerifyWindow: isVerifyWindow
                ) { resEnc, resIds in
                    try encodeSharedDown(resEnc)
                    try encodeExperts(resEnc, resIds, .residentOnly)
                }
                if let active = driver.activeEnc { enc = active }
                try encodeSharedDown(enc)
                try encodeExperts(enc, s.idx.slice(byteOffset: 0, count: rows * K), overlapped ? .coldOnly : .all)
                try driver.encodeEventPromotions(moe: moe)
            } else {
                var startRow = 0
                while startRow < rows {
                    var overlappedSpan = false
                    var overlappedColdGateUp = false
                    let useCompactSpan = compactColdReady && (isInt8ColdMoE || rows >= 2)
                    let (nextRow, stagedCount) = try driver.stageColdExpertsSpan(
                        moe: moe, s: s, startRow: startRow, totalRows: rows,
                        isVerifyWindow: isVerifyWindow,
                        onBeforeIO: { resEnc, _, spanEnd in
                            overlappedSpan = true
                            try encodeSharedDown(resEnc)
                            let spanRows = spanEnd - startRow
                            let idsSlice = s.idx.slice(byteOffset: startRow * K * 4, count: spanRows * K)
                            if try encodeCompactSpan(resEnc, idsSlice, .residentOnly, startRow, spanRows) { return }
                            let xSlice = xRoutedBase.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
                            let actSlice = s.act32.slice(byteOffset: startRow * K * I * 4, count: spanRows * K * I, dtype: .f32)
                            let guSlice = s.gu32.slice(byteOffset: startRow * K * 2 * I * 4, count: spanRows * K * 2 * I, dtype: .f32)
                            let wtsSlice = s.wts.slice(byteOffset: startRow * K * 4, count: spanRows * K, dtype: .f32)
                            let shSlice = s.shared.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
                            let gateSlice = s.gate.slice(byteOffset: startRow * 4, count: spanRows, dtype: .f32)
                            let dn32Slice = s.dnAcc.slice(byteOffset: startRow * K * H * 4,
                                                          count: spanRows * K * H, dtype: .f32)
                            try QWGemm.encodeMoEGateUpF32R1(resEnc, hal: hal, x: xSlice, bank: moe.gateUp,
                                                           ids: idsSlice, out: fuseRoutedGU ? actSlice : guSlice,
                                                           rowsPerExpert: 2 * I, routes: K, tokens: spanRows,
                                                           fuseSiluFwht: fuseRoutedGU, coldBank: moe.coldGateUp,
                                                           tileFilter: .residentOnly,
                                                           swigluClamp: moe.routedSwigluClamp)
                            if !fuseRoutedGU {
                                try QWGemm.encodeSiluMulF32(resEnc, hal: hal, gu: guSlice, act: actSlice,
                                                            rows: spanRows * K, intermediate: I,
                                                            swigluClamp: moe.routedSwigluClamp)
                            }
                            try QWGemm.encodeMoEDownSharedCombineF32(resEnc, hal: hal, x: actSlice, bank: moe.down,
                                                                    rowsPerRoute: H, routes: K, weights: wtsSlice,
                                                                    shared: shSlice, gate: gateSlice, out: dn32Slice,
                                                                    ids: idsSlice, tokens: spanRows,
                                                                    out16: nil, coldBank: moe.coldDown,
                                                                    tileFilter: .residentOnly, routeOutput: true)
                        },
                        onAfterGateUpIO: useCompactSpan ? nil : { guEnc, spanEnd in
                            overlappedColdGateUp = true
                            let spanRows = spanEnd - startRow
                            let xSlice = xRoutedBase.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
                            let idsSlice = s.idx.slice(byteOffset: startRow * K * 4, count: spanRows * K)
                            let actSlice = s.act32.slice(byteOffset: startRow * K * I * 4, count: spanRows * K * I, dtype: .f32)
                            let guSlice = s.gu32.slice(byteOffset: startRow * K * 2 * I * 4, count: spanRows * K * 2 * I, dtype: .f32)
                            try QWGemm.encodeMoEGateUpF32R1(guEnc, hal: hal, x: xSlice, bank: moe.gateUp,
                                                           ids: idsSlice, out: fuseRoutedGU ? actSlice : guSlice,
                                                           rowsPerExpert: 2 * I, routes: K, tokens: spanRows,
                                                           fuseSiluFwht: fuseRoutedGU, coldBank: moe.coldGateUp,
                                                           tileFilter: .coldOnly,
                                                           swigluClamp: moe.routedSwigluClamp)
                            if !fuseRoutedGU {
                                try QWGemm.encodeSiluMulF32(guEnc, hal: hal, gu: guSlice, act: actSlice,
                                                            rows: spanRows * K, intermediate: I,
                                                            swigluClamp: moe.routedSwigluClamp)
                            }
                        }
                    )
                    if let active = driver.activeEnc { enc = active }
                    guard nextRow > startRow else {
                        throw QWEngineDriverError.state("cold expert span made no forward progress at row \(startRow)")
                    }
                    if !shDownEncoded {
                        try encodeSharedDown(enc)
                    }
                    let spanRows = nextRow - startRow
                    let idsSlice = s.idx.slice(byteOffset: startRow * K * 4, count: spanRows * K)
                    if !overlappedSpan || stagedCount > 0 {
                        let filter: QWGemm.MoETileFilter = overlappedSpan ? .coldOnly : .all
                        var usedCompact = false
                        if !overlappedColdGateUp {
                            usedCompact = try encodeCompactSpan(enc, idsSlice, filter, startRow, spanRows)
                        }
                        if !usedCompact {
                            let xSlice = xRoutedBase.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
                            let actSlice = s.act32.slice(byteOffset: startRow * K * I * 4, count: spanRows * K * I, dtype: .f32)
                            let guSlice = s.gu32.slice(byteOffset: startRow * K * 2 * I * 4, count: spanRows * K * 2 * I, dtype: .f32)
                            let wtsSlice = s.wts.slice(byteOffset: startRow * K * 4, count: spanRows * K, dtype: .f32)
                            let shSlice = s.shared.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
                            let gateSlice = s.gate.slice(byteOffset: startRow * 4, count: spanRows, dtype: .f32)
                            let routeDownOffset = startRow * K * H * 4
                            let routeDownCount = spanRows * K * H
                            if !overlappedColdGateUp {
                                try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: xSlice, bank: moe.gateUp,
                                                               ids: idsSlice, out: fuseRoutedGU ? actSlice : guSlice,
                                                               rowsPerExpert: 2 * I, routes: K, tokens: spanRows,
                                                               fuseSiluFwht: fuseRoutedGU, coldBank: moe.coldGateUp,
                                                               tileFilter: filter,
                                                               swigluClamp: moe.routedSwigluClamp)
                                if !fuseRoutedGU {
                                    try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: guSlice, act: actSlice,
                                                                rows: spanRows * K, intermediate: I,
                                                                swigluClamp: moe.routedSwigluClamp)
                                }
                            }
                            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: actSlice, bank: moe.down,
                                                                    rowsPerRoute: H, routes: K, weights: wtsSlice,
                                                                    shared: shSlice, gate: gateSlice,
                                                                    out: s.dnAcc.slice(byteOffset: routeDownOffset,
                                                                                       count: routeDownCount, dtype: .f32),
                                                                    ids: idsSlice, tokens: spanRows,
                                                                    out16: nil, coldBank: moe.coldDown,
                                                                    tileFilter: filter, routeOutput: true)
                        }
                    }
                    if stagedCount > 0 {
                        try driver.unloadColdExpertsIfNeeded(moe: moe, stagedCount: stagedCount)
                        if let active = driver.activeEnc { enc = active }
                    }
                    startRow = nextRow
                }
            }
            if let active = driver.activeEnc { enc = active }
            try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: s.dnAcc, invPerm: nil,
                                                     weights: s.wts, shared: s.shared, gate: s.gate,
                                                     out: dn32, hidden: H, routes: K, tokens: rows,
                                                     out16: dn16, ids: s.idx.slice(byteOffset: 0, count: rows * K),
                                                     skipOut32: skipOut32, nofmaShared: true)
        }
    }
}

/// The hybrid GDN + sparse-MoE layer: linear attention with a gated norm, then
/// the routed experts (+ shared expert when present).
final class GDNMoELayerKernel: DenseLayerKernel, QWLayerKernel, @unchecked Sendable {
    static let key = QWEnginePlan.LayerKernelKey(attention: .gdn, mlp: .moe, ple: false)
    static func make() -> any QWLayerKernel { GDNMoELayerKernel() }

    private let attention = GDNLayerKernel()

    override func encodeAttention(_ context: QWLayerDecodeContext) throws {
        try attention.encodeAttention(context)
    }

    override func encodeAttentionPrefill(_ context: QWLayerPrefillContext) throws {
        try attention.encodeAttentionPrefill(context)
    }

    override func encodeMLP(_ context: QWLayerDecodeContext) throws {
        let driver = context.driver
        let sc = driver.sc
        guard let moe = context.weights.moe else {
            throw QWEngineDriverError.state("a GDN sparse-MoE layer has no MoE weights")
        }
        guard let s = sc.moe else {
            throw QWEngineDriverError.state("the decode scratch has no MoE tensors")
        }
        var active = driver.activeEnc ?? context.enc
        let preBridged = driver.canFusePreMoENorm(weights: context.weights, rows: 1)
            ? (plain: s.xPlain32, rotated: s.xRot32) : nil
        try QWMoEChain.encode(enc: &active, hal: driver.hal, moe: moe, s: s,
                              x16: sc.ln2, dn32: sc.dn32, dn16: sc.dn16,
                              rows: 1, geometry: driver.geometry, driver: driver, skipOut32: true,
                              preBridgedF32: preBridged)
    }

    override func encodeMLPPrefill(_ context: QWLayerPrefillContext) throws {
        let driver = context.driver
        let psc = driver.psc
        let geometry = driver.geometry
        let H = geometry.hidden
        let T = context.rows
        guard let moe = context.weights.moe else {
            throw QWEngineDriverError.state("a GDN sparse-MoE layer has no MoE weights")
        }
        guard let s = psc.moe else {
            throw QWEngineDriverError.state("the prefill scratch has no MoE tensors")
        }
        var active = driver.activeEnc ?? context.enc
        let preBridged = driver.canFusePreMoENorm(weights: context.weights, rows: T, isolated: context.isIsolatedLayerVisit)
            ? (plain: driver.prefixRows(s.xPlain32, rows: T, cols: H, dt: .f32),
               rotated: driver.prefixRows(s.xRot32, rows: T, cols: H, dt: .f32))
            : nil
        let skipOut32 = !(context.isIsolatedLayerVisit && psc.x32 != nil)
        try QWMoEChain.encode(enc: &active, hal: driver.hal, moe: moe, s: s,
                              x16: driver.prefixRows(psc.ln2, rows: T, cols: H, dt: .f16),
                              dn32: psc.dn32, dn16: psc.dn16,
                              rows: T, geometry: geometry, driver: driver, skipOut32: skipOut32,
                              preBridgedF32: preBridged)
    }
}

/// The sparse-MoE layer: the dense full attention, then the routed experts.
final class MoELayerKernel: DenseLayerKernel, QWLayerKernel, @unchecked Sendable {
    static let key = QWEnginePlan.LayerKernelKey(attention: .fullAttention, mlp: .moe, ple: false)
    static func make() -> any QWLayerKernel { MoELayerKernel() }

    /// The dense full-attention kernel: a MoE layer's attention is the same
    /// code as a dense layer's, so it is reused rather than copied.
    private let attention = FullAttentionLayerKernel()

    override func encodeAttention(_ context: QWLayerDecodeContext) throws {
        try attention.encodeAttention(context)
    }

    override func encodeAttentionPrefill(_ context: QWLayerPrefillContext) throws {
        try attention.encodeAttentionPrefill(context)
    }

    override func encodeMLP(_ context: QWLayerDecodeContext) throws {
        let driver = context.driver
        let sc = driver.sc
        guard let moe = context.weights.moe else {
            throw QWEngineDriverError.state("a sparse-MoE layer has no MoE weights")
        }
        guard let s = sc.moe else {
            throw QWEngineDriverError.state("the decode scratch has no MoE tensors")
        }
        var active = driver.activeEnc ?? context.enc
        let preBridged = driver.canFusePreMoENorm(weights: context.weights, rows: 1)
            ? (plain: s.xPlain32, rotated: s.xRot32) : nil
        try QWMoEChain.encode(enc: &active, hal: driver.hal, moe: moe, s: s,
                              x16: sc.ln2, dn32: sc.dn32, dn16: sc.dn16,
                              rows: 1, geometry: driver.geometry, driver: driver, skipOut32: true,
                              preBridgedF32: preBridged)
    }

    override func encodeMLPPrefill(_ context: QWLayerPrefillContext) throws {
        let driver = context.driver
        let psc = driver.psc
        let geometry = driver.geometry
        let H = geometry.hidden
        let T = context.rows
        guard let moe = context.weights.moe else {
            throw QWEngineDriverError.state("a sparse-MoE layer has no MoE weights")
        }
        guard let s = psc.moe else {
            throw QWEngineDriverError.state("the prefill scratch has no MoE tensors")
        }
        var active = driver.activeEnc ?? context.enc
        let preBridged = driver.canFusePreMoENorm(weights: context.weights, rows: T, isolated: context.isIsolatedLayerVisit)
            ? (plain: driver.prefixRows(s.xPlain32, rows: T, cols: H, dt: .f32),
               rotated: driver.prefixRows(s.xRot32, rows: T, cols: H, dt: .f32))
            : nil
        let skipOut32 = !(context.isIsolatedLayerVisit && psc.x32 != nil)
        try QWMoEChain.encode(enc: &active, hal: driver.hal, moe: moe, s: s,
                              x16: driver.prefixRows(psc.ln2, rows: T, cols: H, dt: .f16),
                              dn32: psc.dn32, dn16: psc.dn16,
                              rows: T, geometry: geometry, driver: driver, skipOut32: skipOut32,
                              preBridgedF32: preBridged)
    }
}
