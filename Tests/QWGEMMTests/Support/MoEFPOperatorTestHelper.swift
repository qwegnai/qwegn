// MoEFPOperatorTestHelper.swift — Local test host for pure-FP MoE operator helper moved out of Sources/.
import Foundation
import Metal
import QWAlloc
import QWCore
@testable import QWGEMM
import QWHAL

extension QWMoEOperator {
    struct FPWeights: Sendable {
        let router: QWGemmFP.BF16Bank
        let routerBias: QWTensorValue?
        let routedScaleParam: QWTensorValue?
        let splitFeatureRouting: Bool
        let gateUp: QWMoEExpertBank
        let up: QWMoEExpertBank?
        let down: QWMoEExpertBank
        let sharedGateUp: QWGemmFP.BF16Bank?
        let sharedUp: QWGemmFP.BF16Bank?
        let sharedDown: QWGemmFP.BF16Bank?
        let hidden: Int
        let experts: Int
        let topK: Int
        let intermediate: Int
        let sharedIntermediate: Int
        let gateSoftcap: Float
        let upSoftcap: Float
        let normTopK: Bool
        let moeSpecExpertBudget: Int
        let useSigmoidScore: Bool
        let nGroup: Int
        let topkGroup: Int
        let groupTopM: Int

        init(
            router: QWGemmFP.BF16Bank, routerBias: QWTensorValue? = nil,
            routedScaleParam: QWTensorValue? = nil, splitFeatureRouting: Bool = false,
            gateUp: QWMoEExpertBank, up: QWMoEExpertBank? = nil, down: QWMoEExpertBank,
            sharedGateUp: QWGemmFP.BF16Bank? = nil, sharedUp: QWGemmFP.BF16Bank? = nil,
            sharedDown: QWGemmFP.BF16Bank? = nil,
            hidden: Int, experts: Int, topK: Int,
            intermediate: Int, sharedIntermediate: Int = 0,
            gateSoftcap: Float = 0, upSoftcap: Float = 0,
            normTopK: Bool = true, moeSpecExpertBudget: Int = 0,
            useSigmoidScore: Bool = false, nGroup: Int = 1,
            topkGroup: Int = 1, groupTopM: Int = 1
        ) {
            self.router = router; self.routerBias = routerBias; self.routedScaleParam = routedScaleParam
            self.splitFeatureRouting = splitFeatureRouting; self.gateUp = gateUp; self.up = up; self.down = down
            self.sharedGateUp = sharedGateUp; self.sharedUp = sharedUp; self.sharedDown = sharedDown
            self.hidden = hidden; self.experts = experts; self.topK = topK
            self.intermediate = intermediate; self.sharedIntermediate = sharedIntermediate
            self.gateSoftcap = gateSoftcap; self.upSoftcap = upSoftcap
            self.normTopK = normTopK; self.moeSpecExpertBudget = moeSpecExpertBudget
            self.useSigmoidScore = useSigmoidScore; self.nGroup = nGroup
            self.topkGroup = topkGroup; self.groupTopM = groupTopM
        }
    }

    struct FPScratch {
        let logits: QWTensorValue
        let idx: QWTensorValue
        let wts: QWTensorValue
        let expOff: QWTensorValue
        let sortedPair: QWTensorValue
        let sortedTok: QWTensorValue
        let invPerm: QWTensorValue
        let tileE: QWTensorValue?
        let tileR: QWTensorValue?
        let tileCount: QWTensorValue?
        let activeExperts: QWTensorValue?
        let activeIndirect: QWTensorValue?
        let gu: QWTensorValue
        let act: QWTensorValue
        let dnAcc: QWTensorValue
        let guSh: QWTensorValue?
        let actSh: QWTensorValue?
        let shared: QWTensorValue?
        let gate: QWTensorValue?
        let interDtype: QWFPElemDtype

        init(
            logits: QWTensorValue, idx: QWTensorValue, wts: QWTensorValue,
            expOff: QWTensorValue, sortedPair: QWTensorValue,
            sortedTok: QWTensorValue, invPerm: QWTensorValue,
            tileE: QWTensorValue? = nil, tileR: QWTensorValue? = nil,
            tileCount: QWTensorValue? = nil,
            activeExperts: QWTensorValue? = nil, activeIndirect: QWTensorValue? = nil,
            gu: QWTensorValue, act: QWTensorValue, dnAcc: QWTensorValue,
            guSh: QWTensorValue? = nil, actSh: QWTensorValue? = nil,
            shared: QWTensorValue? = nil, gate: QWTensorValue? = nil,
            interDtype: QWFPElemDtype = .bf16
        ) {
            self.logits = logits; self.idx = idx; self.wts = wts
            self.expOff = expOff; self.sortedPair = sortedPair
            self.sortedTok = sortedTok; self.invPerm = invPerm
            self.tileE = tileE; self.tileR = tileR; self.tileCount = tileCount
            self.activeExperts = activeExperts; self.activeIndirect = activeIndirect
            self.gu = gu; self.act = act; self.dnAcc = dnAcc
            self.guSh = guSh; self.actSh = actSh
            self.shared = shared; self.gate = gate
            self.interDtype = interDtype
        }
    }

    static func encodeFPResident(
        _ enc: inout any MTLComputeCommandEncoder,
        hal: QWHal,
        weights w: FPWeights,
        scratch s: FPScratch,
        input x: QWFPBufferSlice,
        inDtype: QWFPElemDtype,
        out: QWFPBufferSlice,
        outDtype: QWFPElemDtype,
        rows T: Int,
        supportsGroupedNaxPrefill: Bool = true,
        concurrentBarriers: Bool = false,
        rotateEncoder: ((inout any MTLComputeCommandEncoder) throws -> Void)? = nil
    ) throws {
        guard T > 0 else { return }
        @inline(__always) func barrier() {
            if concurrentBarriers { enc.memoryBarrier(scope: .buffers) }
        }
        let H = w.hidden, E = w.experts, K = w.topK, I = w.intermediate, ISh = w.sharedIntermediate
        let routerCols = w.splitFeatureRouting ? (2 * E) : E
        guard w.router.n >= routerCols, w.router.k == H else {
            throw QWGemmError.badShape("FP router shape mismatch")
        }
        try QWGemmFP.encodeBF16(
            enc, hal: hal, weight: w.router, x: x, y: QWFPBufferSlice(s.logits),
            m: T, inDtype: inDtype, outDtype: .f32)
        if ISh > 0, let shDown = w.sharedDown, let guSh = s.guSh, let actSh = s.actSh,
           let shOut = s.shared, let shGateUp = w.sharedGateUp {
            if let shUp = w.sharedUp {
                let gSlice = QWFPBufferSlice(guSh)
                let uSlice = gSlice.slice(byteOffset: ISh * s.interDtype.byteSize)
                try QWGemmFP.encodeBF16(
                    enc, hal: hal, weight: shGateUp, x: x, y: gSlice,
                    m: T, inDtype: inDtype, outDtype: s.interDtype, strideY: 2 * ISh)
                try QWGemmFP.encodeBF16(
                    enc, hal: hal, weight: shUp, x: x, y: uSlice,
                    m: T, inDtype: inDtype, outDtype: s.interDtype, strideY: 2 * ISh)
            } else {
                try QWGemmFP.encodeBF16(
                    enc, hal: hal, weight: shGateUp, x: x, y: QWFPBufferSlice(guSh),
                    m: T, inDtype: inDtype, outDtype: s.interDtype)
            }
            barrier()
            try QWGemmFP.encodeSwiGLUSoftcap(
                enc, hal: hal, gu: QWFPBufferSlice(guSh), act: QWFPBufferSlice(actSh),
                rows: T, intermediate: ISh, gateCap: w.gateSoftcap, upCap: w.upSoftcap,
                inDtype: s.interDtype, outDtype: s.interDtype)
            barrier()
            try QWGemmFP.encodeBF16(
                enc, hal: hal, weight: shDown, x: QWFPBufferSlice(actSh), y: QWFPBufferSlice(shOut),
                m: T, inDtype: s.interDtype, outDtype: s.interDtype)
        }
        barrier()
        try QWGemm.encodeFnMoeRoute(
            enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wts,
            rows: T, experts: E, topK: K, normTopK: w.normTopK,
            bias: w.routerBias, expertBudget: w.moeSpecExpertBudget,
            splitFeature: w.splitFeatureRouting, routedScaleParam: w.routedScaleParam,
            useSigmoid: w.useSigmoidScore, nGroup: w.nGroup, topkGroup: w.topkGroup, groupTopM: w.groupTopM)
        barrier()
        let hasShared = ISh > 0 && s.shared != nil
        try QWGemm.encodeMoEBankRoutedCombine(
            &enc, hal: hal, x: x, xDtype: inDtype, interDtype: s.interDtype,
            gateUp: w.gateUp, up: w.up, down: w.down,
            idx: s.idx, wts: s.wts,
            shared: hasShared ? s.shared.map(QWFPBufferSlice.init) : nil,
            sharedDtype: s.interDtype,
            gate: hasShared ? s.gate.map(QWFPBufferSlice.init) : nil,
            out: out, outDtype: outDtype,
            expOff: s.expOff, sortedPair: s.sortedPair, sortedTok: s.sortedTok, invPerm: s.invPerm,
            tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
            activeExperts: s.activeExperts, activeIndirect: s.activeIndirect,
            guBuf: s.gu, actBuf: s.act, dnAccBuf: s.dnAcc,
            hidden: H, experts: E, topK: K, intermediate: I, rows: T,
            gateSoftcap: w.gateSoftcap, upSoftcap: w.upSoftcap,
            supportsGroupedNaxPrefill: supportsGroupedNaxPrefill,
            concurrentBarriers: concurrentBarriers, rotateEncoder: rotateEncoder)
        barrier()
    }
}
