// QWMoEOperator+FP.swift — Pure-FP and mixed-FP bank paths for QWMoEOperator.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWMoEOperator {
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
        let canShGUNax = ISh == 0 || canUseNaxDenseProj(
            hal: hal, weight: w.sharedGateUp, rows: T, maxTileWidth: s.maxTileWidth, minNaxRows: 9
        )
        let xPlain: QWTensorValue, xRot: QWTensorValue
        let castSrc: QWFPBufferSlice, castSrcDtype: QWFPElemDtype
        let shPrecast16: QWTensorValue?
        switch input {
        case .f16Normed(let x16):
            let skipBridge = T >= 9 && H % 32 == 0 && !needsRot && canShGUNax && hal.weightBasis == .standard
            if skipBridge {
                xPlain = x16; xRot = s.xRot32
                shPrecast16 = (ISh > 0) ? x16 : nil
            } else {
                let skipRot = !needsRot && (ISh == 0 || (T >= 9 && H % 32 == 0 && canShGUNax))
                (xPlain, xRot) = try Self.resolveF16NormedBridgeInputs(
                    enc, hal: hal, x16: x16, scratch: s, router: w.router,
                    rows: T, hidden: H, routerCols: routerCols,
                    isGroupedNax: supportsGroupedNaxPrefill && T >= 9,
                    skipRot32: skipRot, exactFP32Router: w.exactFP32Router)
                shPrecast16 = (T >= 9 && !needsRot && canShGUNax && xPlain.shape.dtype == .f16) ? xPlain : nil
            }
            castSrc = QWFPBufferSlice(x16); castSrcDtype = .f16
        case .f32PreRotated(let plain, let rotated, let precast16):
            xPlain = plain; xRot = rotated
            shPrecast16 = (T >= 9 && canShGUNax && (needsRot || hal.weightBasis == .standard)) ? precast16 : nil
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
            let hasNaxH = (s.naxX16?.shape.elementCount ?? 0) >= T * H
                && (s.naxY16?.shape.elementCount ?? s.naxX16?.shape.elementCount ?? 0) >= T * H
            let shGUX = shPrecast16 ?? s.naxX16 ?? guSh
            let shGUY = shPrecast16 ?? s.naxY16 ?? shGUX
            let shGUMaxTile = (shPrecast16 != nil || hasNaxH) ? s.maxTileWidth : 0
            try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shGU, x: needsRot ? xRot : xPlain, y: guSh,
                                          naxX16: shGUX, naxY16: shGUY,
                                          maxTileWidth: shGUMaxTile, rows: T,
                                          x16Precast: shPrecast16, minNaxRows: 9)
            barrier()
            let canShDnNax = canUseNaxDenseProj(hal: hal, weight: shDn, rows: T,
                                                maxTileWidth: s.maxTileWidth, minNaxRows: 9)
            let shAct16: QWTensorValue? = (canShDnNax && actSh.bytes >= T * ISh * 2)
                ? actSh.slice(byteOffset: 0, count: T * ISh, dtype: .f16)
                : nil
            try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: guSh, act: actSh, rows: T,
                                        intermediate: ISh, act16: shAct16,
                                        swigluClamp: w.sharedSwigluClamp)
            barrier()
            let hasNaxISh = (s.naxX16?.shape.elementCount ?? 0) >= T * ISh
                && (s.naxY16?.shape.elementCount ?? s.naxX16?.shape.elementCount ?? 0) >= T * ISh
            let shDnX = shAct16 ?? s.naxX16 ?? actSh
            let shDnY = shAct16 ?? s.naxY16 ?? shDnX
            let shDnMaxTile = (shAct16 != nil || hasNaxISh) ? s.maxTileWidth : 0
            try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: shDn, x: actSh, y: s.shared,
                                          naxX16: shDnX, naxY16: shDnY,
                                          maxTileWidth: shDnMaxTile, rows: T,
                                          x16Precast: shAct16, minNaxRows: 9)
        }
        barrier()

        let guBuf = s.gu16 ?? s.gu32, actBuf = s.dnHi ?? s.act32
        let minRows = 9
        let needsBF16Cast = QWGemm.needsBF16CastForMoEBank(
            hal: hal, xDtype: castSrcDtype,
            gateUp: fpGateUp, up: fpUp, down: fpDown,
            hidden: H, topK: K, intermediate: I, rows: T,
            hasActiveBuckets: s.activeExperts != nil && s.activeIndirect != nil,
            guBufBytes: guBuf.bytes,
            supportsGroupedNaxPrefill: supportsGroupedNaxPrefill,
            hasTileBuffers: s.tileE != nil && s.tileR != nil && s.tileCount != nil,
            minNaxRows: minRows)
        let xFP: QWFPBufferSlice
        let xFPDtype: QWFPElemDtype
        if needsBF16Cast {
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
                xFPDtype = .bf16
                try QWGemmFP.encodeCastToBF16(
                    enc, hal: hal, src: castSrc, srcDtype: castSrcDtype,
                    dst: xFP, count: T * H, errFlag: QWFPBufferSlice(expOff))
                barrier()
            } else {
                throw QWGemmError.badShape("FP MoE requires a non-aliasing [T, H] bf16 staging scratch buffer")
            }
        } else {
            xFP = castSrc
            xFPDtype = castSrcDtype
        }

        let write16Only = skipOut32 && out16?.shape.dtype == .f16
        let targetOut = write16Only ? (out16 ?? out32) : out32
        let targetDtype: QWFPElemDtype = write16Only ? .f16 : .f32
        let dualOut16: QWFPBufferSlice? = (!write16Only && out16?.shape.dtype == .f16)
            ? out16.map { QWFPBufferSlice($0) }
            : nil
        try QWGemm.encodeMoEBankRoutedCombine(
            &enc, hal: hal, x: xFP, xDtype: xFPDtype, interDtype: .bf16,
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
            minNaxRows: minRows, out16: dualOut16)
        if !write16Only, dualOut16 == nil, let y16 = out16 {
            barrier()
            try QWGemm.encodeCast(enc, hal: hal, x32: out32, y16: y16, count: T * H)
        }
        barrier()
    }
}
