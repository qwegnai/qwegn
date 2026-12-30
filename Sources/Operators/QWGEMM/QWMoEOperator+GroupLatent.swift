// QWMoEOperator+GroupLatent.swift — Multi-group latent Sparse-MoE execution (`latentD[NG] -> experts -> latentU[NG]`).
// Serves grouped-latent MoE layers (`numLatentGroups > 0`) for Grouped-NAX prefill (`T > 8`) and GEMV decode (`T <= 8`).

import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWMoEOperator {
    static func encodeResidentGroupLatent(
        _ encRef: inout any MTLComputeCommandEncoder,
        hal: QWHal,
        weights w: Weights,
        scratch s: Scratch,
        input: Input,
        out32: QWTensorValue,
        out16: QWTensorValue?,
        skipOut32: Bool = false,
        rows T: Int,
        supportsGroupedNaxPrefill: Bool,
        concurrentBarriers: Bool,
        rotateEncoder: ((inout any MTLComputeCommandEncoder) throws -> Void)?,
        profileStage: ((String) -> (any MTLComputeCommandEncoder)?)?
    ) throws {
        var enc = encRef
        defer { encRef = enc }

        @inline(__always) func barrier() {
            if concurrentBarriers { enc.memoryBarrier(scope: .buffers) }
        }
        let H = w.hidden, E = w.experts, K = w.topK, I = w.intermediate, ISh = w.sharedIntermediate
        let NG = w.numLatentGroups, L = w.latentDim
        let routerCols = w.splitFeatureRouting ? (2 * E) : E
        guard let latentD = w.latentD, let latentU = w.latentU, let latentLabels = w.latentLabels,
              let groupIds = s.groupIds, let onesRoute = s.onesRoute,
              let xLatent32 = s.xLatent32, let zLatent32 = s.zLatent32 else {
            throw QWGemmError.badShape("group-latent moe requires latentD, latentU, latentLabels, and latent scratch")
        }
        let useFusedMoE = Self.canFuseMoEGateUpNaxSwiglu(hal: hal, weights: w, intermediate: I)
        let isGroupedNax = T > 8 && supportsGroupedNaxPrefill && hal.caps.supportsSimdgroupMMA
            && ((!w.gateUp.isInt8NAX && !w.down.isInt8NAX && !latentD.isInt8NAX && !latentU.isInt8NAX)
                || hal.caps.isMetal4TensorCapable)
            && s.expOff != nil && s.sortedPair != nil && s.sortedTok != nil
            && s.invPerm != nil && s.tileE != nil && s.tileR != nil
            && s.tileCount != nil && (useFusedMoE || s.gu16 != nil)
            && s.dnHi != nil && s.naxX16 != nil
            && s.xLatent16 != nil && L % 64 == 0 && (NG * L) % 64 == 0 && H % 64 == 0
        let skipRot32 = isGroupedNax && (
            ISh == 0 || (T >= 9 && H % 64 == 0 && (2 * ISh) % 64 == 0 && H <= s.maxTileWidth
                && (w.sharedGateUp == nil
                    || canUseNaxDenseProj(hal: hal, weight: w.sharedGateUp, rows: T,
                                          maxTileWidth: s.maxTileWidth, minNaxRows: 9)))
        )

        let xPlain: QWTensorValue
        let xRot: QWTensorValue
        let xe16ForNax: QWTensorValue?
        let shPrecast16: QWTensorValue?
        let needsCastXe16: Bool
        switch input {
        case .f16Normed(let x16):
            (xPlain, xRot) = try Self.resolveF16NormedBridgeInputs(
                enc, hal: hal, x16: x16, scratch: s, router: w.router,
                rows: T, hidden: H, routerCols: routerCols,
                isGroupedNax: isGroupedNax, skipRot32: skipRot32,
                exactFP32Router: w.exactFP32Router)
            xe16ForNax = x16
            shPrecast16 = T >= 9 ? x16 : nil
            needsCastXe16 = false
        case .f32PreRotated(let plain, let rotated, let precast16):
            xPlain = plain
            xRot = rotated
            xe16ForNax = precast16 ?? s.naxX16
            shPrecast16 = T >= 9 ? (precast16 ?? s.naxX16) : nil
            needsCastXe16 = (precast16 == nil)
        }

        if isGroupedNax,
           let expOff = s.expOff, let sortedPair = s.sortedPair,
           let sortedTok = s.sortedTok, let invPerm = s.invPerm,
           let tileE = s.tileE, let tileR = s.tileR, let tileCount = s.tileCount,
           let dnHi = s.dnHi,
           let naxX16 = s.naxX16, let xLatent16 = s.xLatent16, let xe16 = xe16ForNax {
            if needsCastXe16 {
                try QWGemm.encodeCast(enc, hal: hal, x32: xRot, y16: naxX16, count: T * H)
                enc.memoryBarrier(scope: .buffers)
            }
            let canAliasShAct16 = ISh > 0
                && naxX16.shape.elementCount >= T * (H + ISh)
                && canUseNaxDenseProj(hal: hal, weight: w.sharedDown, rows: T,
                                      maxTileWidth: s.maxTileWidth, minNaxRows: 9)
            let shAct16 = canAliasShAct16
                ? naxX16.slice(byteOffset: T * H * 2, count: T * ISh, dtype: .f16)
                : nil
            let useFusedSh = Self.canFuseSharedSwiGLUNax(hal: hal, weights: w, shPrecast16: shPrecast16, shAct16: shAct16)
            let dnAcc16 = s.dnAcc.slice(byteOffset: 0, count: T * max(K, NG) * H, dtype: .f16)
            try QWGemm.encodeFnRouterGemm(enc, hal: hal, weight: w.router, x: xPlain, y: s.logits,
                                          rows: T, n: routerCols, k: H,
                                          shGateWeight: ISh > 0 ? w.sharedGateScalar : nil,
                                          shGateOut: ISh > 0 ? s.gate : nil,
                                          exactFP32: w.exactFP32Router)
            if concurrentBarriers, let shGU = w.sharedGateUp, ISh > 0 {
                if useFusedSh, let x16Sh = shPrecast16, let out16Sh = shAct16 {
                    try QWGemm.encodeDenseSwiGLUNax(enc, hal: hal, weight: shGU, x16: x16Sh, out16: out16Sh,
                                                    rows: T, intermediate: ISh, swigluClamp: w.sharedSwigluClamp)
                } else if let guSh = s.guSh32 {
                    let naxY = s.naxY16 ?? naxX16
                    try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shGU, x: xRot, y: guSh,
                                                  naxX16: naxX16, naxY16: naxY, maxTileWidth: s.maxTileWidth,
                                                  rows: T, x16Precast: shPrecast16, minNaxRows: 9)
                }
            }
            barrier()
            try QWGemm.encodeFnMoeRoute(enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wts,
                                        rows: T, experts: E, topK: K, normTopK: w.normTopK, bias: w.routerBias,
                                        splitFeature: w.splitFeatureRouting, routedScaleParam: w.routedScaleParam,
                                        latentLabels: latentLabels, groupIds: groupIds, numGroups: NG,
                                        useSigmoid: w.useSigmoidScore, nGroup: w.nGroup,
                                        topkGroup: w.topkGroup, groupTopM: w.groupTopM)
            if !concurrentBarriers, let shGU = w.sharedGateUp, let shDown = w.sharedDown, ISh > 0 {
                if useFusedSh, let x16Sh = shPrecast16, let out16Sh = shAct16 {
                    try QWGemm.encodeDenseSwiGLUNax(enc, hal: hal, weight: shGU, x16: x16Sh, out16: out16Sh,
                                                    rows: T, intermediate: ISh, swigluClamp: w.sharedSwigluClamp)
                    try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shDown, x: s.actSh32 ?? s.shared,
                                                  y: s.shared, naxX16: out16Sh, naxY16: out16Sh,
                                                  maxTileWidth: s.maxTileWidth, rows: T,
                                                  x16Precast: out16Sh, minNaxRows: 9)
                } else if let guSh = s.guSh32, let actSh = s.actSh32 {
                    let shScratch0 = naxX16.slice(byteOffset: 0, count: T * H, dtype: .f16)
                    try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shGU, x: xRot, y: guSh,
                                                  naxX16: shScratch0, naxY16: shScratch0, maxTileWidth: s.maxTileWidth,
                                                  rows: T, x16Precast: shPrecast16, minNaxRows: 9)
                    try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: guSh, act: actSh, rows: T,
                                                intermediate: ISh, act16: shAct16,
                                                swigluClamp: w.sharedSwigluClamp)
                    let xeAliasesNax = (xe16.region.buffer === naxX16.region.buffer)
                        && (xe16.region.base + xe16.offset == naxX16.region.base + naxX16.offset)
                    let shScratch = shAct16 ?? shScratch0
                    let shDownMaxTile = (shAct16 != nil || (!needsCastXe16 && !xeAliasesNax && shScratch0.shape.elementCount >= T * ISh))
                        ? s.maxTileWidth : 0
                    try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shDown, x: actSh, y: s.shared,
                                                  naxX16: shScratch, naxY16: shScratch,
                                                  maxTileWidth: shDownMaxTile,
                                                  rows: T, x16Precast: shAct16, minNaxRows: 9)
                }
            } else if concurrentBarriers, !useFusedSh, let guSh = s.guSh32, let actSh = s.actSh32, ISh > 0 {
                try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: guSh, act: actSh, rows: T,
                                            intermediate: ISh, act16: shAct16,
                                            swigluClamp: w.sharedSwigluClamp)
            }
            barrier()
            guard let rotateEncoder else {
                throw QWGemmError.badShape("moe grouped nax requires rotateEncoder for indirect dispatch")
            }
            let basePlan = GroupPlanBuffers(
                expOff: expOff, sortedPair: sortedPair, sortedTok: sortedTok,
                invPerm: invPerm, tileE: tileE, tileR: tileR, tileCount: tileCount)
            let coalescePlans = s.latentStage1Plan != nil && s.latentStage4Plan != nil
            let p1 = coalescePlans ? s.latentStage1Plan! : basePlan
            let p4 = coalescePlans ? s.latentStage4Plan! : basePlan
            let stage1Plan = QWGemm.MoETilePlan(experts: NG, pairs: T * NG, gateUpRows: L, downRows: 64)
            let tilePlan = QWGemm.MoETilePlan(experts: E, pairs: T * K, gateUpRows: 2 * I, downRows: L)
            let stage4Plan = QWGemm.MoETilePlan(experts: NG, pairs: T * NG, gateUpRows: H, downRows: 64)
            try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: groupIds, expertOff: p1.expOff,
                                              sortedPairIdx: p1.sortedPair, sortedTok: p1.sortedTok,
                                              experts: NG, totalPairs: T * NG, routes: NG,
                                              invPerm: p1.invPerm, tileE: p1.tileE, tileR: p1.tileR,
                                              tileCount: p1.tileCount, tilePlan: stage1Plan,
                                              directSlotTok: false)
            if coalescePlans {
                try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: s.idx, expertOff: basePlan.expOff,
                                                  sortedPairIdx: basePlan.sortedPair, sortedTok: basePlan.sortedTok,
                                                  experts: E, totalPairs: T * K, routes: K,
                                                  invPerm: basePlan.invPerm, tileE: basePlan.tileE, tileR: basePlan.tileR,
                                                  tileCount: basePlan.tileCount, tilePlan: tilePlan)
                try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: groupIds, expertOff: p4.expOff,
                                                  sortedPairIdx: p4.sortedPair, sortedTok: p4.sortedTok,
                                                  experts: NG, totalPairs: T * NG, routes: NG,
                                                  invPerm: p4.invPerm, tileE: p4.tileE, tileR: p4.tileR,
                                                  tileCount: p4.tileCount, tilePlan: stage4Plan,
                                                  directSlotTok: true)
            }
            if concurrentBarriers, let shDown = w.sharedDown, ISh > 0,
               let actSh = useFusedSh ? (s.actSh32 ?? s.shared) : s.actSh32 {
                let naxY = s.naxY16 ?? naxX16
                try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shDown, x: actSh, y: s.shared,
                                              naxX16: naxX16, naxY16: naxY,
                                              maxTileWidth: shAct16 != nil ? s.maxTileWidth : 0,
                                              rows: T, x16Precast: shAct16, minNaxRows: 9)
            }
            try rotateEncoder(&enc)
            try QWGemm.encodeMoEGateUpNax(enc, hal: hal, xe: xe16, bank: latentD, expertOff: p1.expOff,
                                          tileE: p1.tileE, tileR: p1.tileR, tileCount: p1.tileCount,
                                          gu16: dnAcc16, rowsPerExpert: L, tilePlan: stage1Plan,
                                          sortedTok: p1.sortedTok)
            barrier()
            try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: dnAcc16, invPerm: p1.invPerm,
                                                     weights: onesRoute, shared: s.shared, gate: s.gate,
                                                     out: xLatent32, hidden: L, routes: NG, tokens: T,
                                                     out16: xLatent16, ids: groupIds,
                                                     scatterPerRoute: true, skipOut32: true)
            barrier()
            if !coalescePlans {
                try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: s.idx, expertOff: basePlan.expOff,
                                                  sortedPairIdx: basePlan.sortedPair, sortedTok: basePlan.sortedTok,
                                                  experts: E, totalPairs: T * K, routes: K,
                                                  invPerm: basePlan.invPerm, tileE: basePlan.tileE, tileR: basePlan.tileR,
                                                  tileCount: basePlan.tileCount, tilePlan: tilePlan)
                try rotateEncoder(&enc)
            }
            try Self.encodeRoutedNaxGateUpAndAct(
                enc, hal: hal, weights: w, xe: xLatent16, expOff: basePlan.expOff,
                tileE: basePlan.tileE, tileR: basePlan.tileR, tileCount: basePlan.tileCount,
                gu16: s.gu16, dnHi: dnHi, intermediate: I, pairs: T * K,
                tilePlan: tilePlan, sortedTok: basePlan.sortedTok, barrier: barrier)
            barrier()
            try QWGemm.encodeMoENaxSplitF32(enc, hal: hal, xHi: dnHi, xLo: dnHi, bank: w.down,
                                            expertOff: basePlan.expOff, tileE: basePlan.tileE, tileR: basePlan.tileR,
                                            tileCount: basePlan.tileCount, y32: zLatent32, rowsPerExpert: L,
                                            tilePlan: tilePlan, coldBank: w.coldDown)
            barrier()
            try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: zLatent32, invPerm: basePlan.invPerm,
                                                     weights: s.wts, shared: s.shared, gate: s.gate,
                                                     out: xLatent32, hidden: L, routes: K, tokens: T,
                                                     out16: xLatent16, ids: s.idx, numGroups: NG)
            barrier()
            if !coalescePlans {
                try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: groupIds, expertOff: p4.expOff,
                                                  sortedPairIdx: p4.sortedPair, sortedTok: p4.sortedTok,
                                                  experts: NG, totalPairs: T * NG, routes: NG,
                                                  invPerm: p4.invPerm, tileE: p4.tileE, tileR: p4.tileR,
                                                  tileCount: p4.tileCount, tilePlan: stage4Plan,
                                                  directSlotTok: true)
                try rotateEncoder(&enc)
            }
            try QWGemm.encodeMoEGateUpNax(enc, hal: hal, xe: xLatent16, bank: latentU, expertOff: p4.expOff,
                                          tileE: p4.tileE, tileR: p4.tileR, tileCount: p4.tileCount,
                                          gu16: dnAcc16, rowsPerExpert: H, tilePlan: stage4Plan,
                                          sortedTok: p4.sortedTok)
            barrier()
            try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: dnAcc16, invPerm: p4.invPerm,
                                                     weights: onesRoute, shared: s.shared, gate: s.gate,
                                                     out: out32, hidden: H, routes: NG, tokens: T,
                                                     out16: out16, skipShared: ISh == 0,
                                                     ids: groupIds, numGroups: 0,
                                                     skipOut32: skipOut32 && out16 != nil)
            barrier()
            return
        }

        if T <= 8, let decodeRouter = w.decodeRouterOverride {
            try decodeRouter(enc, hal, w.router, xPlain, s.logits, s.gate, T, routerCols, H)
        } else {
            try QWGemm.encodeFnRouterGemm(enc, hal: hal, weight: w.router, x: xPlain, y: s.logits,
                                          rows: T, n: routerCols, k: H,
                                          shGateWeight: ISh > 0 ? w.sharedGateScalar : nil,
                                          shGateOut: ISh > 0 ? s.gate : nil,
                                          exactFP32: w.exactFP32Router)
        }
        let smallShNaxAct16: QWTensorValue? = {
            let useNAX = hal.caps.isMetal4TensorCapable
            guard T >= 4, hal.caps.supportsSimdgroupMMA, H >= 512, H % 64 == 0, ISh >= 512, ISh % 64 == 0,
                  let xe16 = xe16ForNax, xe16.shape.dtype == .f16, xe16.shape.elementCount >= T * H,
                  let shGU = w.sharedGateUp, let shDown = w.sharedDown, !shGU.isInt8NAX,
                  let guSh = s.guSh32, guSh.bytes >= T * ISh * 2,
                  QWGemm.supportsDenseSwiGLUNax(shGU, useNAX: useNAX),
                  shDown.isIncumbentContainer || shDown.isInt8NAX || shDown.isSWAR
                      || QWGemmAQ.naxF32KernelName(bits: shDown.bits, group: shDown.groupSize,
                                                   isSHVQ: shDown.isSHVQ, useNAX: useNAX) != nil else {
                return nil
            }
            return QWTensorValue(region: guSh.region, offset: guSh.offset, shape: QWTensorShape([T * ISh], .f16))
        }()
        let fuseSh = smallShNaxAct16 == nil && ISh > 0 && ISh <= 4096 && (ISh % 8 == 0)
            && w.sharedGateUp != nil && s.guSh32 != nil && s.actSh32 != nil
        if let shGU = w.sharedGateUp, ISh > 0 {
            if let shAct16 = smallShNaxAct16, let xe16 = xe16ForNax {
                let x16Sh = xe16.shape.elementCount == T * H ? xe16 : xe16.slice(byteOffset: 0, count: T * H, dtype: .f16)
                if needsCastXe16 {
                    try QWGemm.encodeCast(enc, hal: hal, x32: xRot, y16: x16Sh, count: T * H)
                    barrier()
                }
                try QWGemm.encodeDenseSwiGLUNax(enc, hal: hal, weight: shGU, x16: x16Sh, out16: shAct16,
                                                rows: T, intermediate: ISh, swigluClamp: w.sharedSwigluClamp)
            } else if let guSh = s.guSh32 {
                try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: shGU, x: xRot, y: guSh, rows: T)
            }
        }
        barrier()
        try QWGemm.encodeFnMoeRoute(enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wts,
                                    rows: T, experts: E, topK: K, normTopK: w.normTopK,
                                    guSh: fuseSh ? s.guSh32 : nil,
                                    actSh: fuseSh ? s.actSh32 : nil,
                                    sharedIntermediate: fuseSh ? ISh : 0,
                                    bias: w.routerBias, expertBudget: w.moeSpecExpertBudget,
                                    splitFeature: w.splitFeatureRouting, routedScaleParam: w.routedScaleParam,
                                    latentLabels: latentLabels, groupIds: groupIds, numGroups: NG,
                                    useSigmoid: w.useSigmoidScore, nGroup: w.nGroup,
                                    topkGroup: w.topkGroup, groupTopM: w.groupTopM,
                                    sharedSwigluClamp: w.sharedSwigluClamp)
        barrier()
        if !concurrentBarriers, let nextEnc = profileStage?("moe.latent_down") { enc = nextEnc }
        try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: xRot, bank: latentD, ids: groupIds,
                                        out: xLatent32, rowsPerExpert: L, routes: NG, tokens: T,
                                        fuseSiluFwht: false, reuseExpertsAcrossTokens: false)
        barrier()
        let encodeSharedDown: () throws -> Void = {
            if let shDown = w.sharedDown, ISh > 0 {
                if let shAct16 = smallShNaxAct16 {
                    try QWGemm.encodeNaxF32(enc, hal: hal, weight: shDown, x16: shAct16, y16: shAct16,
                                            y32: s.shared, rows: T)
                } else if let guSh = s.guSh32, let actSh = s.actSh32 {
                    if !fuseSh {
                        try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: guSh, act: actSh, rows: T,
                                                    intermediate: ISh, swigluClamp: w.sharedSwigluClamp)
                        barrier()
                    }
                    try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: shDown, x: actSh, y: s.shared, rows: T)
                }
            }
        }
        let canCompactQWP = NG == 1 && T >= 2 && T <= 8
            && QWGemm.supportsCompactQWP(gateUp: w.gateUp, down: w.down)
            && E >= 1 && E <= 1024 && L > 0 && L % 32 == 0 && I > 0 && I % 32 == 0
            && w.gateUp.k == L && w.down.k == I
            && (w.coldGateUp.map { $0.containerKind == w.gateUp.containerKind && $0.k == w.gateUp.k } ?? true)
            && (w.coldDown.map { $0.containerKind == w.down.containerKind && $0.k == w.down.k } ?? true)
            && s.act32.shape.elementCount >= T * K * I
            && s.dnAcc.shape.dtype == .f32 && s.dnAcc.shape.elementCount >= T * K * L
            && zLatent32.shape.dtype == .f32 && zLatent32.shape.elementCount >= T * L
        if canCompactQWP,
           let expOff = s.expOff, let sortedPair = s.sortedPair,
           let sortedTok = s.sortedTok, let actExp = s.activeExperts,
           let actInd = s.activeIndirect,
           expOff.shape.elementCount >= E + 1,
           actExp.shape.elementCount >= E,
           actInd.bytes >= QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes,
           sortedPair.shape.elementCount >= T * K,
           sortedTok.shape.elementCount >= T * K {
            if !concurrentBarriers, let nextEnc = profileStage?("moe.shared_down") { enc = nextEnc }
            try encodeSharedDown()
            if ISh > 0 { barrier() }
            if !concurrentBarriers, let nextEnc = profileStage?("moe.experts_gate_up") { enc = nextEnc }
            try QWGemm.encodeMoEQWPCompactRoutedCombine(
                enc, hal: hal,
                x: xLatent32, gateUp: w.gateUp, down: w.down,
                ids: s.idx, weights: s.wts,
                shared: s.shared, gate: s.gate, out: zLatent32,
                expertOff: expOff, activeExperts: actExp, activeIndirect: actInd,
                sortedPairIdx: sortedPair, sortedTok: sortedTok,
                actBuf: s.act32, dnAccBuf: s.dnAcc,
                hidden: L, experts: E, routes: K, intermediate: I, tokens: T,
                coldGateUp: w.coldGateUp, coldDown: w.coldDown,
                gateSoftcap: w.gateSoftcap, upSoftcap: w.upSoftcap,
                skipShared: true,
                concurrentBarriers: concurrentBarriers,
                nofmaShared: true,
                swigluClamp: w.routedSwigluClamp)
            barrier()
            if !concurrentBarriers, let nextEnc = profileStage?("moe.latent_up") { enc = nextEnc }
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: zLatent32, bank: latentU,
                                                     rowsPerRoute: H, routes: NG, weights: onesRoute,
                                                     shared: s.shared, gate: s.gate, out: out32,
                                                     ids: groupIds, tokens: T, out16: out16,
                                                     reuseExpertsAcrossTokens: w.reuseExpertsAcrossTokens,
                                                     skipShared: ISh == 0, numGroups: 0)
            barrier()
            return
        }
        let fuseRoutedGU = I > 0 && (I % 32 == 0)
        if concurrentBarriers {
            try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: xLatent32, bank: w.gateUp, ids: s.idx,
                                            out: fuseRoutedGU ? s.act32 : s.gu32,
                                            rowsPerExpert: 2 * I, routes: K, tokens: T,
                                            fuseSiluFwht: fuseRoutedGU, coldBank: w.coldGateUp,
                                            reuseExpertsAcrossTokens: false,
                                            swigluClamp: w.routedSwigluClamp)
            try encodeSharedDown()
            barrier()
            if !fuseRoutedGU {
                try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: s.gu32, act: s.act32, rows: T * K,
                                            intermediate: I, swigluClamp: w.routedSwigluClamp)
                barrier()
            }
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: s.act32, bank: w.down,
                                                     rowsPerRoute: L, routes: K, weights: s.wts,
                                                     shared: s.shared, gate: s.gate, out: zLatent32,
                                                     ids: s.idx, tokens: T, out16: nil,
                                                     coldBank: w.coldDown, reuseExpertsAcrossTokens: false,
                                                     numGroups: NG)
            barrier()
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: zLatent32, bank: latentU,
                                                     rowsPerRoute: H, routes: NG, weights: onesRoute,
                                                     shared: s.shared, gate: s.gate, out: out32,
                                                     ids: groupIds, tokens: T, out16: out16,
                                                     reuseExpertsAcrossTokens: w.reuseExpertsAcrossTokens,
                                                     skipShared: ISh == 0, numGroups: 0)
            barrier()
        } else {
            if let nextEnc = profileStage?("moe.shared_down") { enc = nextEnc }
            try encodeSharedDown()
            if let nextEnc = profileStage?("moe.experts_gate_up") { enc = nextEnc }
            try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: xLatent32, bank: w.gateUp, ids: s.idx,
                                            out: fuseRoutedGU ? s.act32 : s.gu32,
                                            rowsPerExpert: 2 * I, routes: K, tokens: T,
                                            fuseSiluFwht: fuseRoutedGU, coldBank: w.coldGateUp,
                                            reuseExpertsAcrossTokens: false,
                                            swigluClamp: w.routedSwigluClamp)
            if !fuseRoutedGU {
                try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: s.gu32, act: s.act32, rows: T * K,
                                            intermediate: I, swigluClamp: w.routedSwigluClamp)
            }
            if let nextEnc = profileStage?("moe.experts_down") { enc = nextEnc }
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: s.act32, bank: w.down,
                                                     rowsPerRoute: L, routes: K, weights: s.wts,
                                                     shared: s.shared, gate: s.gate, out: zLatent32,
                                                     ids: s.idx, tokens: T, out16: nil,
                                                     coldBank: w.coldDown, reuseExpertsAcrossTokens: false,
                                                     numGroups: NG)
            if let nextEnc = profileStage?("moe.latent_up") { enc = nextEnc }
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: zLatent32, bank: latentU,
                                                     rowsPerRoute: H, routes: NG, weights: onesRoute,
                                                     shared: s.shared, gate: s.gate, out: out32,
                                                     ids: groupIds, tokens: T, out16: out16,
                                                     reuseExpertsAcrossTokens: w.reuseExpertsAcrossTokens,
                                                     skipShared: ISh == 0, numGroups: 0)
        }
    }
}
