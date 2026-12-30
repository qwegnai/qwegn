// QWDenseLayerKernels+Sandwich.swift — Fused 2-dispatch/layer pre_post GatedNorm
// sandwich execution across decode, prefill, and B=2..8 batched decode.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWNorm

extension QWEngineDriver {
    var hasSandwichGatedNorm: Bool {
        geometry.useSandwichNorm && finalGatedNorm != nil
    }
}

extension DenseLayerKernel {
    func encodeDecodeSandwichGated(
        _ context: QWLayerDecodeContext,
        gatedNorms gn: QWEngineDriver.GatedLayerNorms,
        nextGatedNorm: QWGatedNormWeights?
    ) throws {
        let driver = context.driver
        var enc = driver.activeEnc ?? context.enc
        let sc = driver.sc
        let l = context.layer
        let lw = context.weights
        if l == 0 {
            driver.profileStage("norm.sandwich")
            enc = driver.activeEnc ?? context.enc
            try QWNorm.encodeGatedRMSNorm(
                enc, hal: driver.hal, x: sc.x, weights: gn.input, out: sc.ln1)
        }
        try encodeAttention(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        let moeBridge = driver.canFusePreMoENorm(weights: lw, rows: 1) ? sc.moe.map {
            (xRot32: $0.xRot32, xPlain32: $0.xPlain32, skipRot32: false)
        } : nil
        try QWNorm.encodeGatedSandwichResidual(
            enc, hal: driver.hal,
            branchOut: sc.o16, residual: sc.x,
            postWeights: gn.postSelfAttn, nextPreWeights: gn.postAttn, out: sc.ln2,
            xRot32: moeBridge?.xRot32, xPlain32: moeBridge?.xPlain32,
            skipRot32: moeBridge?.skipRot32 ?? false)
        try encodeMLP(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        try QWNorm.encodeGatedSandwichResidual(
            enc, hal: driver.hal,
            branchOut: sc.dn16, residual: sc.x,
            postWeights: gn.postFFN, nextPreWeights: nextGatedNorm, out: sc.ln1)
    }

    func encodePrefillSandwichGated(
        _ context: QWLayerPrefillContext,
        gatedNorms gn: QWEngineDriver.GatedLayerNorms,
        nextGatedNorm: QWGatedNormWeights?
    ) throws {
        let driver = context.driver
        var enc = driver.activeEnc ?? context.enc
        let psc = driver.psc
        let H = driver.geometry.hidden
        let T = context.rows
        let l = context.layer
        let lw = context.weights
        let isolated = context.isIsolatedLayerVisit
        let useF32 = isolated && psc.x32 != nil
        let activeX = useF32
            ? driver.prefixRows(psc.x32!, rows: T, cols: H, dt: .f32)
            : driver.prefixRows(psc.x, rows: T, cols: H, dt: .f16)
        let activeLn1 = driver.prefixRows(psc.ln1, rows: T, cols: H, dt: .f16)
        let activeLn2 = driver.prefixRows(psc.ln2, rows: T, cols: H, dt: .f16)
        let activeO = (useF32 && psc.o32 != nil)
            ? driver.prefixRows(psc.o32!, rows: T, cols: H, dt: .f32)
            : driver.prefixRows(psc.o16, rows: T, cols: H, dt: .f16)
        let activeDn = useF32
            ? driver.prefixRows(psc.dn32, rows: T, cols: H, dt: .f32)
            : driver.prefixRows(psc.dn16, rows: T, cols: H, dt: .f16)
        if l == 0 || isolated {
            driver.profileStage("norm.sandwich")
            enc = driver.activeEnc ?? context.enc
            try QWNorm.encodeGatedRMSNorm(
                enc, hal: driver.hal, x: activeX, weights: gn.input, out: activeLn1)
        }
        try encodeAttentionPrefill(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        let moeBridge = driver.canFusePreMoENorm(weights: lw, rows: T, isolated: isolated) ? psc.moe.map {
            (xRot32: driver.prefixRows($0.xRot32, rows: T, cols: H, dt: .f32),
             xPlain32: driver.prefixRows($0.xPlain32, rows: T, cols: H, dt: .f32),
             skipRot32: driver.canSkipPreMoERot32(weights: lw, scratch: $0, rows: T))
        } : nil
        try QWNorm.encodeGatedSandwichResidual(
            enc, hal: driver.hal,
            branchOut: activeO, residual: activeX,
            postWeights: gn.postSelfAttn, nextPreWeights: gn.postAttn, out: activeLn2,
            xRot32: moeBridge?.xRot32, xPlain32: moeBridge?.xPlain32,
            skipRot32: moeBridge?.skipRot32 ?? false)
        try encodeMLPPrefill(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        try QWNorm.encodeGatedSandwichResidual(
            enc, hal: driver.hal,
            branchOut: activeDn, residual: activeX,
            postWeights: gn.postFFN, nextPreWeights: nextGatedNorm,
            out: nextGatedNorm != nil ? activeLn1 : nil)
    }

    func encodeBatchDecodeSandwichGated(
        _ enc: any MTLComputeCommandEncoder,
        driver: QWEngineDriver,
        sessions: [QWEngineSession],
        layer l: Int,
        physicalLayer p: Int,
        weights lw: QWEngineDriver.LayerW,
        gatedNorms gn: QWEngineDriver.GatedLayerNorms,
        nextGatedNorm: QWGatedNormWeights?
    ) throws {
        var curEnc = driver.activeEnc ?? enc
        let psc = driver.psc
        let geometry = driver.geometry
        let H = geometry.hidden
        let B = sessions.count
        let activeX = driver.prefixRows(psc.x, rows: B, cols: H, dt: .f16)
        let activeLn1 = driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16)
        let activeLn2 = driver.prefixRows(psc.ln2, rows: B, cols: H, dt: .f16)
        let activeO16 = driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16)
        if l == 0 {
            try QWNorm.encodeGatedRMSNorm(
                curEnc, hal: driver.hal, x: activeX, weights: gn.input, out: activeLn1)
            curEnc.memoryBarrier(scope: .buffers)
        }
        if lw.kind == .gdn || lw.kind == .gdnMoe {
            try GDNLayerKernel.encodeAttentionBatch(
                driver: driver, enc: curEnc, sessions: sessions, layer: l, weights: lw)
        } else if lw.kind == .shortConv || lw.kind == .shortConvMoe {
            try ShortConvLayerKernel.encodeAttentionBatch(
                driver: driver, enc: curEnc, sessions: sessions, layer: l, weights: lw)
        } else {
            try FullAttentionLayerKernel.encodeAttentionBatch(
                driver: driver, enc: curEnc, sessions: sessions, layer: l, weights: lw)
        }
        curEnc = driver.activeEnc ?? curEnc
        let moeBridge = driver.canFusePreMoENorm(weights: lw, rows: B) ? psc.moe.map {
            (xRot32: driver.prefixRows($0.xRot32, rows: B, cols: H, dt: .f32),
             xPlain32: driver.prefixRows($0.xPlain32, rows: B, cols: H, dt: .f32),
             skipRot32: false)
        } : nil
        try QWNorm.encodeGatedSandwichResidual(
            curEnc, hal: driver.hal,
            branchOut: activeO16, residual: activeX,
            postWeights: gn.postSelfAttn, nextPreWeights: gn.postAttn, out: activeLn2,
            xRot32: moeBridge?.xRot32, xPlain32: moeBridge?.xPlain32,
            skipRot32: moeBridge?.skipRot32 ?? false)
        curEnc.memoryBarrier(scope: .buffers)
        let dnSource: QWTensorValue
        if lw.moe != nil {
            let mlpContext = QWLayerPrefillContext(
                driver: driver, enc: curEnc, session: sessions[0],
                position: sessions[0].position, layer: l, weights: lw, rows: B, mode: .chunked)
            try encodeMLPPrefill(mlpContext)
            curEnc = driver.activeEnc ?? curEnc
            dnSource = psc.dn16
        } else {
            let batchMLP = try driver.sharedBatchMLP()
            curEnc.useResource(batchMLP.downRows.region.buffer, usage: [.read, .write])
            curEnc.useResource(batchMLP.sums.region.buffer, usage: [.read, .write])
            let activeMlpRows = driver.prefixRows(psc.gu16, rows: B, cols: geometry.intermediate, dt: .f16)
            let fuseFwht = !lw.gu.view.isIncumbentContainer
                && geometry.intermediate > 0 && (geometry.intermediate % 32 == 0)
            try batchMLP.encodeGateUp(
                curEnc, input: activeMlpRows.shape.elementCount > 0 ? activeLn2 : activeLn2,
                weight: lw.gu.view, output: activeMlpRows, activeRows: B,
                fuseFwht32: fuseFwht, swigluClamp: geometry.routedSwiGLUClamp(layer: p))
            if !fuseFwht {
                driver.encodeFwht32Fast(curEnc, x: activeMlpRows)
                curEnc.memoryBarrier(scope: .buffers)
            }
            try batchMLP.encodeDown(curEnc, input: activeMlpRows, weight: lw.down, activeRows: B)
            dnSource = batchMLP.downRows
        }
        curEnc.memoryBarrier(scope: .buffers)
        try QWNorm.encodeGatedSandwichResidual(
            curEnc, hal: driver.hal,
            branchOut: driver.prefixRows(dnSource, rows: B, cols: H, dt: .f16),
            residual: activeX,
            postWeights: gn.postFFN, nextPreWeights: nextGatedNorm, out: activeLn1)
        curEnc.memoryBarrier(scope: .buffers)
    }

    func encodeDecodeSandwichPlain(
        _ context: QWLayerDecodeContext,
        postSelfAttn: QWTensorValue,
        postFFN: QWTensorValue,
        nextGamma: QWTensorValue
    ) throws {
        let driver = context.driver
        var enc = driver.activeEnc ?? context.enc
        let sc = driver.sc
        let H = driver.geometry.hidden
        let postEps = driver.geometry.postNormEps
        let preEps = driver.geometry.rmsEps
        let doFwht = driver.hal.weightBasis.rotatesActivations
        if context.layer == 0 {
            driver.profileStage("norm.sandwich")
            enc = driver.activeEnc ?? context.enc
            try driver.encodeRMSNormFast(enc, x: sc.x, gamma: context.weights.ln1, out: sc.ln1)
        }
        try encodeAttention(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        try QWNorm.encodePostRMSNormSandwichResidual(
            enc, hal: driver.hal, residual: sc.x, branch: sc.o16,
            postGamma: postSelfAttn, nextPreGamma: context.weights.ln2, nextOut: sc.ln2,
            rows: 1, hidden: H, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        try encodeMLP(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        try QWNorm.encodePostRMSNormSandwichResidual(
            enc, hal: driver.hal, residual: sc.x, branch: sc.dn16,
            postGamma: postFFN, nextPreGamma: nextGamma, nextOut: sc.ln1,
            rows: 1, hidden: H, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
    }

    private func canFuseSandwichA8(
        driver: QWEngineDriver,
        nextWeight: QWWeightView?,
        residual: QWTensorValue,
        branch: QWTensorValue,
        postGamma: QWTensorValue,
        nextPreGamma: QWTensorValue,
        nextOut: QWTensorValue,
        rows T: Int,
        forSwiGLU: Bool
    ) -> (scratch: QWW4A8Scratch, groupSize: Int)? {
        guard let w = nextWeight,
              let spec = QWGemmW4A8.prefillQuantSpec(
                  hal: driver.hal, weight: w, rows: T, inF32: false, forSwiGLU: forSwiGLU) else {
            return nil
        }
        let H = driver.geometry.hidden
        guard H > 0, H % 256 == 0, H % spec.group == 0, w.k == H else {
            return nil
        }
        let aligned16 = ((residual.region.base + residual.offset) & 15) == 0
            && ((branch.region.base + branch.offset) & 15) == 0
            && ((postGamma.region.base + postGamma.offset) & 15) == 0
            && ((nextPreGamma.region.base + nextPreGamma.offset) & 15) == 0
            && ((nextOut.region.base + nextOut.offset) & 15) == 0
        guard aligned16 else { return nil }
        return (spec.scratch, spec.group)
    }

    func encodePrefillMHC(
        _ context: QWLayerPrefillContext,
        mhc: QWEngineDriver.MHCLayerWeights,
        mhcCfg: QWModelDescriptor.MHCConfig,
        mhcStream: QWTensorValue,
        mhcControls: QWTensorValue,
        physicalLayer p: Int,
        nextPhysicalLayer nextP: Int?,
        nextGamma: QWTensorValue
    ) throws {
        let driver = context.driver
        var enc = driver.activeEnc ?? context.enc
        let psc = driver.psc
        let geometry = driver.geometry
        let l = context.layer
        let lw = context.weights
        let H = geometry.hidden
        let T = context.rows
        let isolated = context.isIsolatedLayerVisit
        let useF32 = isolated && psc.x32 != nil
        let plan = geometry.executionPlan
        let activeX = useF32
            ? driver.prefixRows(psc.x32!, rows: T, cols: H, dt: .f32)
            : driver.prefixRows(psc.x, rows: T, cols: H, dt: .f16)
        let activeLn1 = driver.prefixRows(psc.ln1, rows: T, cols: H, dt: .f16)
        let activeLn2 = driver.prefixRows(psc.ln2, rows: T, cols: H, dt: .f16)
        let activeO = (useF32 && psc.o32 != nil)
            ? driver.prefixRows(psc.o32!, rows: T, cols: H, dt: .f32)
            : driver.prefixRows(psc.o16, rows: T, cols: H, dt: .f16)
        let activeDn = useF32
            ? driver.prefixRows(psc.dn32, rows: T, cols: H, dt: .f32)
            : driver.prefixRows(psc.dn16, rows: T, cols: H, dt: .f16)
        let prevP = l > 0 ? (plan.indices.contains(l - 1) ? plan[l - 1] : (l - 1)) : -1
        let flushHere = driver.needsFlushBeforeLayer(p)
        let hasDeferredPrevFFN = isolated
            ? false
            : (!flushHere && (p != mhcCfg.start) && (prevP >= mhcCfg.start && prevP < mhcCfg.end - 1))
        let deferredPostFFNGamma = driver.pendingPrefillMHCPostFFNGamma
        driver.pendingPrefillMHCPostFFNGamma = nil
        let canFusePostBranch = ((T > QWMHCSplitRouter.maxRows && driver.psoMHCRouterNormRows != nil && (H % 256 == 0))
            || (T <= QWMHCSplitRouter.maxRows && driver.mhcSplit != nil))
            && geometry.useSandwichNorm
            && context.tapCapture == nil
            && context.dsparkCapture == nil
            && context.traceStep == nil

        driver.profileStage("mhc.router_norm")
        enc = driver.activeEnc ?? context.enc
        if p == mhcCfg.start {
            try driver.encodeMHCEnter(enc, x: activeX, stream: mhcStream, controls: mhcControls, rows: T)
        }
        if !isolated, lw.engram != nil {
            try driver.encodeEngramIfNeeded(
                enc, physicalLayer: p, mhcStream: mhcStream,
                imageMask: driver.activePrefillImageMask, rows: T)
        }
        if !isolated, let dCap = context.dsparkCapture,
           driver.dsparkDrafter?.config.captureBeforeLayer == true {
            driver.encodeDSparkTargetTapIfNeeded(
                enc, physicalLayer: p, nextPhysicalLayer: nextP,
                mhcStream: mhcStream, mhcControls: mhcControls,
                branchDn16: driver.prefixRows(psc.dn16, rows: T, cols: H, dt: .f16),
                residualX16: driver.prefixRows(psc.x, rows: T, cols: H, dt: .f16),
                srcRowOffset: dCap.localStart, dstRowOffset: 0, rows: dCap.captureRows, beforeLayer: true)
        }
        let preAttnPBGamma = (hasDeferredPrevFFN && canFusePostBranch && activeDn.shape.dtype == .f16)
            ? deferredPostFFNGamma : nil
        try driver.encodeMHCRouterNorm(
            enc, stream: mhcStream, w: mhc.attnW, b: mhc.attnB,
            gamma: lw.ln1, controls: mhcControls, out: activeLn1,
            rows: T, mergeBranchOut: hasDeferredPrevFFN ? activeDn : nil,
            postBranchGamma: preAttnPBGamma, postBranchEps: geometry.postNormEps)
        if let ts = context.traceStep {
            try driver.traceActivationStage(psc.ln1, step: ts, phase: "prefill", pos: context.position + T - 1,
                                            layer: l, physicalLayer: p, stage: "ln1", row: T - 1, cols: H)
            enc = driver.activeEnc ?? context.enc
        }
        driver.profileStage("attn." + Self.profileKind)
        try encodeAttentionPrefill(context)
        if let ts = context.traceStep {
            try driver.traceActivationStage(psc.o16, step: ts, phase: "prefill", pos: context.position + T - 1,
                                            layer: l, physicalLayer: p, stage: "attn", row: T - 1, cols: H)
        }
        driver.profileStage("mhc.router_norm")
        enc = driver.activeEnc ?? context.enc
        let fusePostAttn = canFusePostBranch && activeO.shape.dtype == .f16 && lw.postSelfAttnNorm != nil
        if !fusePostAttn, geometry.useSandwichNorm, let postAttn = lw.postSelfAttnNorm, activeO.shape.dtype == .f16 {
            enc.memoryBarrier(scope: .buffers)
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: driver.hal, x: activeO, gamma: postAttn, out: activeO,
                rows: T, hidden: H, eps: geometry.postNormEps, hasUnitOffset: true)
            enc.memoryBarrier(scope: .buffers)
        }
        let moeBridge = driver.canFusePreMoENorm(weights: lw, rows: T, isolated: isolated) ? psc.moe.map {
            (xRot32: driver.prefixRows($0.xRot32, rows: T, cols: H, dt: .f32),
             xPlain32: driver.prefixRows($0.xPlain32, rows: T, cols: H, dt: .f32),
             skipRot32: driver.canSkipPreMoERot32(weights: lw, scratch: $0, rows: T))
        } : nil
        try driver.encodeMHCRouterNorm(
            enc, stream: mhcStream, w: mhc.ffnW, b: mhc.ffnB,
            gamma: lw.ln2, controls: mhcControls, out: activeLn2,
            rows: T, mergeBranchOut: activeO, moeBridge: moeBridge,
            postBranchGamma: fusePostAttn ? lw.postSelfAttnNorm : nil,
            postBranchEps: geometry.postNormEps)
        if let ts = context.traceStep {
            try driver.traceActivationStage(psc.ln2, step: ts, phase: "prefill", pos: context.position + T - 1,
                                            layer: l, physicalLayer: p, stage: "ln2", row: T - 1, cols: H)
            enc = driver.activeEnc ?? context.enc
        }
        driver.profileStage("mlp." + Self.profileKind)
        try encodeMLPPrefill(context)
        if let ts = context.traceStep {
            try driver.traceActivationStage(psc.dn16, step: ts, phase: "prefill", pos: context.position + T - 1,
                                            layer: l, physicalLayer: p, stage: "mlp", row: T - 1, cols: H)
        }
        try encodePrefillMHCPostMLP(
            context, mhcCfg: mhcCfg, mhcStream: mhcStream, mhcControls: mhcControls,
            activeX: activeX, activeLn1: activeLn1, activeDn: activeDn,
            physicalLayer: p, nextPhysicalLayer: nextP, nextGamma: nextGamma,
            canFusePostBranch: canFusePostBranch)
    }

    private func encodePrefillMHCPostMLP(
        _ context: QWLayerPrefillContext,
        mhcCfg: QWModelDescriptor.MHCConfig,
        mhcStream: QWTensorValue,
        mhcControls: QWTensorValue,
        activeX: QWTensorValue,
        activeLn1: QWTensorValue,
        activeDn: QWTensorValue,
        physicalLayer p: Int,
        nextPhysicalLayer nextP: Int?,
        nextGamma: QWTensorValue,
        canFusePostBranch: Bool
    ) throws {
        let driver = context.driver
        let geometry = driver.geometry
        let lw = context.weights
        let T = context.rows
        let H = geometry.hidden
        let isolated = context.isIsolatedLayerVisit
        driver.profileStage("mhc.merge")
        let enc = driver.activeEnc ?? context.enc
        let isLeave = (p == mhcCfg.end - 1)
        let nextIsMHC = nextP.map { $0 >= mhcCfg.start && $0 < mhcCfg.end } ?? false
        let nextNeedsFlush = nextP.map { driver.needsFlushBeforeLayer($0) } ?? false
        let deferPostFFN = isolated ? false : (!isLeave && nextIsMHC && (nextP != mhcCfg.start) && !nextNeedsFlush)
        let fuseDeferredPostFFN = deferPostFFN && canFusePostBranch && activeDn.shape.dtype == .f16 && lw.postFFNNorm != nil
        if fuseDeferredPostFFN {
            driver.pendingPrefillMHCPostFFNGamma = lw.postFFNNorm
        } else if geometry.useSandwichNorm, let postFFN = lw.postFFNNorm, activeDn.shape.dtype == .f16 {
            enc.memoryBarrier(scope: .buffers)
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: driver.hal, x: activeDn, gamma: postFFN, out: activeDn,
                rows: T, hidden: H, eps: geometry.postNormEps, hasUnitOffset: true)
            enc.memoryBarrier(scope: .buffers)
        }
        guard !deferPostFFN else { return }
        if isLeave, mhcCfg.hasExitHead {
            try driver.encodeMHCMerge(enc, stream: mhcStream, branchOut: activeDn,
                                      controls: mhcControls, xOut: activeX,
                                      nextGamma: nextGamma, nextNormOut: activeLn1,
                                      rows: T, isLeave: false, sinkhornIters: mhcCfg.iterations,
                                      hasNextNorm: false)
            if !isolated, let exitH = driver.mhcExitHead {
                try driver.encodeMHCExitHead(enc, stream: mhcStream, headW: exitH.headW, headB: exitH.headB,
                                             normGamma: driver.finalNorm, outNorm: activeLn1,
                                             rows: T, applyNorm: true)
            }
        } else {
            try driver.encodeMHCMerge(enc, stream: mhcStream, branchOut: activeDn,
                                      controls: mhcControls, xOut: activeX,
                                      nextGamma: nextGamma, nextNormOut: activeLn1,
                                      rows: T, isLeave: isLeave, sinkhornIters: mhcCfg.iterations,
                                      hasNextNorm: isolated ? false : isLeave)
        }
    }

    func encodePrefillSandwichPlain(
        _ context: QWLayerPrefillContext,
        postSelfAttn: QWTensorValue,
        postFFN: QWTensorValue,
        nextGamma: QWTensorValue,
        nextAttnWeight: QWWeightView?
    ) throws {
        let driver = context.driver
        var enc = driver.activeEnc ?? context.enc
        let psc = driver.psc
        let H = driver.geometry.hidden
        let T = context.rows
        let postEps = driver.geometry.postNormEps
        let preEps = driver.geometry.rmsEps
        let doFwht = driver.hal.weightBasis.rotatesActivations
        let isolated = context.isIsolatedLayerVisit
        let activeX = driver.prefixRows(psc.x, rows: T, cols: H, dt: .f16)
        let activeLn1 = driver.prefixRows(psc.ln1, rows: T, cols: H, dt: .f16)
        let activeLn2 = driver.prefixRows(psc.ln2, rows: T, cols: H, dt: .f16)
        let activeO = driver.prefixRows(psc.o16, rows: T, cols: H, dt: .f16)
        let activeDn = driver.prefixRows(psc.dn16, rows: T, cols: H, dt: .f16)
        if context.layer == 0 || isolated {
            driver.profileStage("norm.sandwich")
            enc = driver.activeEnc ?? context.enc
            try driver.encodeRMSNormFast(enc, x: activeX, gamma: context.weights.ln1, out: activeLn1, rows: T)
        }
        try encodeAttentionPrefill(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        let mlpNextWeight: QWWeightView? = (context.weights.moe == nil) ? context.weights.gu.view : nil
        let mlpForSwiGLU = (driver.geometry.intermediate & 31) == 0 && driver.hal.caps.supportsSimdgroupMMA
        if let fused = canFuseSandwichA8(
            driver: driver, nextWeight: mlpNextWeight,
            residual: activeX, branch: activeO, postGamma: postSelfAttn,
            nextPreGamma: context.weights.ln2, nextOut: activeLn2,
            rows: T, forSwiGLU: mlpForSwiGLU) {
            driver.pendingPrefillLn2Lease = try QWNorm.encodePostRMSNormSandwichResidualA8(
                enc, hal: driver.hal, residual: activeX, branch: activeO,
                postGamma: postSelfAttn, nextPreGamma: context.weights.ln2, nextOut: activeLn2,
                scratch: fused.scratch, groupSize: fused.groupSize,
                rows: T, hidden: H, postEps: postEps, preEps: preEps,
                postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        } else {
            driver.pendingPrefillLn2Lease = nil
            try QWNorm.encodePostRMSNormSandwichResidual(
                enc, hal: driver.hal, residual: activeX, branch: activeO,
                postGamma: postSelfAttn, nextPreGamma: context.weights.ln2, nextOut: activeLn2,
                rows: T, hidden: H, postEps: postEps, preEps: preEps,
                postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        }
        try encodeMLPPrefill(context)
        driver.profileStage("norm.sandwich")
        enc = driver.activeEnc ?? context.enc
        if !isolated,
           let fused = canFuseSandwichA8(
               driver: driver, nextWeight: nextAttnWeight,
               residual: activeX, branch: activeDn, postGamma: postFFN,
               nextPreGamma: nextGamma, nextOut: activeLn1,
               rows: T, forSwiGLU: false) {
            driver.pendingPrefillLn1Lease = try QWNorm.encodePostRMSNormSandwichResidualA8(
                enc, hal: driver.hal, residual: activeX, branch: activeDn,
                postGamma: postFFN, nextPreGamma: nextGamma, nextOut: activeLn1,
                scratch: fused.scratch, groupSize: fused.groupSize,
                rows: T, hidden: H, postEps: postEps, preEps: preEps,
                postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        } else {
            driver.pendingPrefillLn1Lease = nil
            try QWNorm.encodePostRMSNormSandwichResidual(
                enc, hal: driver.hal, residual: activeX, branch: activeDn,
                postGamma: postFFN,
                nextPreGamma: isolated ? nil : nextGamma,
                nextOut: isolated ? nil : activeLn1,
                rows: T, hidden: H, postEps: postEps, preEps: preEps,
                postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        }
    }

    func encodeBatchDecodeSandwichPlain(
        _ enc: any MTLComputeCommandEncoder,
        driver: QWEngineDriver,
        sessions: [QWEngineSession],
        layer l: Int,
        physicalLayer p: Int,
        weights lw: QWEngineDriver.LayerW,
        postSelfAttn: QWTensorValue,
        postFFN: QWTensorValue,
        nextGamma: QWTensorValue
    ) throws {
        var curEnc = driver.activeEnc ?? enc
        let psc = driver.psc
        let geometry = driver.geometry
        let H = geometry.hidden
        let B = sessions.count
        let postEps = geometry.postNormEps
        let preEps = geometry.rmsEps
        let doFwht = driver.hal.weightBasis.rotatesActivations
        let activeX = driver.prefixRows(psc.x, rows: B, cols: H, dt: .f16)
        let activeLn1 = driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16)
        let activeLn2 = driver.prefixRows(psc.ln2, rows: B, cols: H, dt: .f16)
        let activeO16 = driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16)
        if l == 0 {
            try driver.encodeRMSNormFast(curEnc, x: activeX, gamma: lw.ln1, out: activeLn1, rows: B)
            curEnc.memoryBarrier(scope: .buffers)
        }
        if lw.kind == .gdn || lw.kind == .gdnMoe {
            try GDNLayerKernel.encodeAttentionBatch(
                driver: driver, enc: curEnc, sessions: sessions, layer: l, weights: lw)
        } else if lw.kind == .shortConv || lw.kind == .shortConvMoe {
            try ShortConvLayerKernel.encodeAttentionBatch(
                driver: driver, enc: curEnc, sessions: sessions, layer: l, weights: lw)
        } else {
            try FullAttentionLayerKernel.encodeAttentionBatch(
                driver: driver, enc: curEnc, sessions: sessions, layer: l, weights: lw)
        }
        curEnc = driver.activeEnc ?? curEnc
        try QWNorm.encodePostRMSNormSandwichResidual(
            curEnc, hal: driver.hal, residual: activeX, branch: activeO16,
            postGamma: postSelfAttn, nextPreGamma: lw.ln2, nextOut: activeLn2,
            rows: B, hidden: H, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        curEnc.memoryBarrier(scope: .buffers)
        let dnSource: QWTensorValue
        if lw.moe != nil {
            let mlpContext = QWLayerPrefillContext(
                driver: driver, enc: curEnc, session: sessions[0],
                position: sessions[0].position, layer: l, weights: lw, rows: B, mode: .chunked)
            try encodeMLPPrefill(mlpContext)
            curEnc = driver.activeEnc ?? curEnc
            dnSource = psc.dn16
        } else {
            let batchMLP = try driver.sharedBatchMLP()
            curEnc.useResource(batchMLP.downRows.region.buffer, usage: [.read, .write])
            curEnc.useResource(batchMLP.sums.region.buffer, usage: [.read, .write])
            let activeMlpRows = driver.prefixRows(psc.gu16, rows: B, cols: geometry.intermediate, dt: .f16)
            let fuseFwht = !lw.gu.view.isIncumbentContainer
                && geometry.intermediate > 0 && (geometry.intermediate % 32 == 0)
            try batchMLP.encodeGateUp(
                curEnc, input: activeLn2, weight: lw.gu.view, output: activeMlpRows, activeRows: B,
                fuseFwht32: fuseFwht, swigluClamp: geometry.routedSwiGLUClamp(layer: p))
            if !fuseFwht {
                driver.encodeFwht32Fast(curEnc, x: activeMlpRows)
                curEnc.memoryBarrier(scope: .buffers)
            }
            try batchMLP.encodeDown(curEnc, input: activeMlpRows, weight: lw.down, activeRows: B)
            dnSource = batchMLP.downRows
        }
        curEnc.memoryBarrier(scope: .buffers)
        try QWNorm.encodePostRMSNormSandwichResidual(
            curEnc, hal: driver.hal, residual: activeX,
            branch: driver.prefixRows(dnSource, rows: B, cols: H, dt: .f16),
            postGamma: postFFN, nextPreGamma: nextGamma, nextOut: activeLn1,
            rows: B, hidden: H, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
        curEnc.memoryBarrier(scope: .buffers)
    }
}
