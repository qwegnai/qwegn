// QWMoEOperator+FP.swift — Pure-FP and mixed-FP bank paths for QWMoEOperator.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWMoEOperator {
    static func isBlockFPBank(_ bank: QWMoEExpertBank) -> Bool {
        switch bank {
        case .mxfp4, .bf16: return true
        case .weightView, .nvfp4, .mxfp8: return false
        }
    }

    static func encodeResidentWithFPBanks(
        _ enc: inout any MTLComputeCommandEncoder,
        hal: QWHal, weights w: Weights, scratch s: Scratch, input: Input,
        fpGateUp: QWMoEExpertBank, fpUp: QWMoEExpertBank?, fpDown: QWMoEExpertBank,
        out32: QWTensorValue, out16: QWTensorValue?, skipOut32: Bool, rows T: Int,
        supportsGroupedNaxPrefill: Bool, concurrentBarriers: Bool,
        rotateEncoder: ((inout any MTLComputeCommandEncoder) throws -> Void)?
    ) throws {
        guard let expOff = s.expOff, let sortedPair = s.sortedPair,
              let sortedTok = s.sortedTok, let invPerm = s.invPerm else {
            throw QWGemmError.badShape("FP MoE resident dispatch requires expOff, sortedPair, sortedTok, invPerm scratch")
        }
        @inline(__always) func barrier() {
            if concurrentBarriers { enc.memoryBarrier(scope: .buffers) }
        }
        let H = w.hidden, E = w.experts, K = w.topK, I = w.intermediate, ISh = w.sharedIntermediate
        let routerCols = w.splitFeatureRouting ? (2 * E) : E
        let needsRot = ISh > 0 && (w.sharedGateUp?.isRotated == true)
        let xPlain: QWTensorValue, xRot: QWTensorValue
        let castSrc: QWFPBufferSlice, castSrcDtype: QWFPElemDtype
        switch input {
        case .f16Normed(let x16):
            try QWGemm.encodeMoEBridgeF16ToF32(enc, hal: hal, x: x16, xRot32: s.xRot32,
                                               xPlain32: s.xPlain32, rows: T, hidden: H, skipRot32: !needsRot)
            xPlain = s.xPlain32; xRot = s.xRot32
            castSrc = QWFPBufferSlice(x16); castSrcDtype = .f16
        case .f32PreRotated(let plain, let rotated, _):
            xPlain = plain; xRot = rotated
            castSrc = QWFPBufferSlice(plain); castSrcDtype = .f32
        }
        try QWGemm.encodeFnRouterGemm(
            enc, hal: hal, weight: w.router, x: xPlain, y: s.logits, rows: T, n: routerCols, k: H,
            shGateWeight: ISh > 0 ? w.sharedGateScalar : nil, shGateOut: ISh > 0 ? s.gate : nil,
            exactFP32: w.exactFP32Router)
        barrier()
        try QWGemm.encodeFnMoeRoute(
            enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wts, rows: T, experts: E, topK: K,
            normTopK: w.normTopK, bias: w.routerBias, expertBudget: w.moeSpecExpertBudget,
            splitFeature: w.splitFeatureRouting, routedScaleParam: w.routedScaleParam,
            useSigmoid: w.useSigmoidScore, nGroup: w.nGroup, topkGroup: w.topkGroup, groupTopM: w.groupTopM)
        if ISh > 0, let shGU = w.sharedGateUp, let shDn = w.sharedDown,
           let guSh = s.guSh32, let actSh = s.actSh32 {
            try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shGU, x: xRot, y: guSh,
                                          naxX16: s.naxX16 ?? guSh, naxY16: s.naxY16 ?? guSh,
                                          maxTileWidth: 0, rows: T)
            barrier()
            try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: guSh, act: actSh, rows: T,
                                        intermediate: ISh, swigluClamp: w.sharedSwigluClamp)
            barrier()
            try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shDn, x: actSh, y: s.shared,
                                          naxX16: s.naxX16 ?? actSh, naxY16: s.naxY16 ?? s.shared,
                                          maxTileWidth: 0, rows: T)
        }
        barrier()

        let xFP: QWFPBufferSlice
        let bf16Target: QWTensorValue? = {
            if let nax = s.naxX16, nax.bytes >= T * H * 2 { return nax }
            let aliasesPlain = (castSrc.buffer === s.xPlain32.region.buffer)
                && (castSrc.offset == s.xPlain32.region.base + s.xPlain32.offset)
            if !aliasesPlain && s.xPlain32.bytes >= T * H * 2 { return s.xPlain32 }
            let aliasesRot = (castSrc.buffer === s.xRot32.region.buffer)
                && (castSrc.offset == s.xRot32.region.base + s.xRot32.offset)
            if !aliasesRot && s.xRot32.bytes >= T * H * 2 { return s.xRot32 }
            return nil
        }()
        if let bf16Dst = bf16Target {
            xFP = QWFPBufferSlice(bf16Dst)
            try QWGemmFP.encodeCastToBF16(
                enc, hal: hal, src: castSrc, srcDtype: castSrcDtype,
                dst: xFP, count: T * H, errFlag: QWFPBufferSlice(expOff))
            barrier()
        } else {
            throw QWGemmError.badShape("FP MoE requires a non-aliasing [T, H] bf16 staging scratch buffer")
        }

        let guBuf = s.gu16 ?? s.gu32, actBuf = s.dnHi ?? s.act32
        let write16Only = skipOut32 && out16 != nil
        let targetOut = write16Only ? (out16 ?? out32) : out32
        let targetDtype: QWFPElemDtype = write16Only ? .f16 : .f32
        let minRows = (isBlockFPBank(fpGateUp) || isBlockFPBank(fpDown)) ? 1 : 9
        try QWGemm.encodeMoEBankRoutedCombine(
            &enc, hal: hal, x: xFP, xDtype: .bf16, interDtype: .bf16,
            gateUp: fpGateUp, up: fpUp, down: fpDown, idx: s.idx, wts: s.wts,
            shared: ISh > 0 ? QWFPBufferSlice(s.shared) : nil, sharedDtype: .f32,
            gate: ISh > 0 ? QWFPBufferSlice(s.gate) : nil,
            out: QWFPBufferSlice(targetOut), outDtype: targetDtype,
            expOff: expOff, sortedPair: sortedPair, sortedTok: sortedTok, invPerm: invPerm,
            tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
            activeExperts: s.activeExperts, activeIndirect: s.activeIndirect,
            guBuf: guBuf, actBuf: actBuf, dnAccBuf: s.dnAcc,
            hidden: H, experts: E, topK: K, intermediate: I, rows: T,
            gateSoftcap: w.gateSoftcap, upSoftcap: w.upSoftcap,
            swigluClamp: w.routedSwigluClamp,
            supportsGroupedNaxPrefill: supportsGroupedNaxPrefill,
            concurrentBarriers: concurrentBarriers, rotateEncoder: rotateEncoder,
            minNaxRows: minRows)
        if !write16Only, let y16 = out16 {
            barrier()
            try QWGemm.encodeCast(enc, hal: hal, x32: out32, y16: y16, count: T * H)
        }
        barrier()
    }
}
