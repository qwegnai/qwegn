import Foundation
import Metal
import QWCore
import QWQuant
import QWHAL
import QWAlloc
import QWGEMM
import QWGDN

/// Activation buffers for one FlashNext layer pass over T tokens (prefill / verify shape). Sized from the layer dims.
public final class FNGPUScratch {
    public static let defaultQSAScoreTileRows = max(
        1,
        Int(ProcessInfo.processInfo.environment["QW_FN_QSA_TILE_ROWS"] ?? "") ?? 256
    )
    public var T: Int
    public let maxT: Int, hidden: Int, hc: Int, width: Int, maxProjWidth: Int
    // PLE and stream
    public let pleEmbed: QWTensorValue, pleKV: QWTensorValue, pleK: QWTensorValue, pleV: QWTensorValue
    public let pleKeyN: QWTensorValue, pleQueryN: QWTensorValue, pleGV: QWTensorValue, pleGVN: QWTensorValue, pleOut: QWTensorValue
    public let h: QWTensorValue, h2: QWTensorValue
    // HC
    public let hcXN: QWTensorValue, hcLow: QWTensorValue, hcGate: QWTensorValue
    public let hcRotW: QWTensorValue
    public let mixedA: QWTensorValue, mixedB: QWTensorValue, injA: QWTensorValue, injB: QWTensorValue
    public let q32: QWTensorValue, gateF32: QWTensorValue, attnOut32: QWTensorValue, rot32: QWTensorValue
    public let oG: QWTensorValue, moeOut: QWTensorValue
    // GatedDeltaNet
    public let qkvZ32: QWTensorValue, qkv32: QWTensorValue, z32: QWTensorValue
    public let gdnBA: QWTensorValue, gdnB: QWTensorValue, gdnA: QWTensorValue
    public let yDense32: QWTensorValue, glog: QWTensorValue, beta: QWTensorValue
    public let outNorm32: QWTensorValue
    // Full attention
    public let src: QWTensorValue, q: QWTensorValue, k: QWTensorValue, v: QWTensorValue, gateF: QWTensorValue
    public let idxQ: QWTensorValue, idxK: QWTensorValue, pooled: QWTensorValue, list: QWTensorValue, qsaScores: QWTensorValue, attnOut: QWTensorValue
    public let qsaNearML: QWTensorValue
    public let cosT: QWTensorValue, sinT: QWTensorValue, bcos: QWTensorValue, bsin: QWTensorValue
    public let blocks: Int, topK: Int, bankRows: Int
    // MoE
    public let logits: QWTensorValue, idx: QWTensorValue, wRoute: QWTensorValue
    public let gu: QWTensorValue, gu32: QWTensorValue, act32: QWTensorValue, zerosRes: QWTensorValue, onesInj: QWTensorValue, routed: QWTensorValue
    public let xe16: QWTensorValue, tileE: QWTensorValue, tileR: QWTensorValue, tileCount: QWTensorValue
    public let dnHi: QWTensorValue, dnLo: QWTensorValue, dnAcc: QWTensorValue
    public let naxX16: QWTensorValue, naxY16: QWTensorValue
    public let expOff: QWTensorValue, sortedPair: QWTensorValue, sortedTok: QWTensorValue, invPerm: QWTensorValue, downPair: QWTensorValue
    public let activeExperts: QWTensorValue?, activeIndirect: QWTensorValue?
    public let guSh: QWTensorValue, actSh: QWTensorValue, sh: QWTensorValue, sg: QWTensorValue
    public let guSh32: QWTensorValue, actSh32: QWTensorValue
    public let groupIds: QWTensorValue?, onesRoute: QWTensorValue?
    public let xLatent32: QWTensorValue?, xLatent16: QWTensorValue?, zLatent32: QWTensorValue?
    public let latentStage1Plan: QWMoEOperator.GroupPlanBuffers?
    public let latentStage4Plan: QWMoEOperator.GroupPlanBuffers?

    private struct PhaseAllocator {
        let allocRaw: (QWTensorShape) throws -> QWTensorValue
        let slab: QWTensorValue?
        var cursor: Int = 0

        static func align256(_ bytes: Int) -> Int { (max(0, bytes) + 255) & ~255 }
        static func span(_ count: Int, _ elemBytes: Int) -> Int { align256(max(count, 1) * elemBytes) }

        mutating func alloc(_ count: Int, _ dtype: QWDType) throws -> QWTensorValue {
            let c = max(count, 1)
            guard let slab else { return try allocRaw(QWTensorShape([c], dtype)) }
            let elemBytes = (dtype == .f16) ? 2 : 4
            let out = slab.slice(byteOffset: cursor, count: c, dtype: dtype)
            cursor += Self.align256(c * elemBytes)
            return out
        }

        mutating func f32(_ n: Int) throws -> QWTensorValue { try alloc(n, .f32) }
        mutating func f16(_ n: Int) throws -> QWTensorValue { try alloc(n, .f16) }
        mutating func i32(_ n: Int) throws -> QWTensorValue { try alloc(n, .i32) }
    }

    private struct FFNPhaseTensors {
        let logits: QWTensorValue, idx: QWTensorValue, wRoute: QWTensorValue
        let gu: QWTensorValue, gu32: QWTensorValue, act32: QWTensorValue
        let tileE: QWTensorValue, tileR: QWTensorValue, tileCount: QWTensorValue
        let dnHi: QWTensorValue, dnLo: QWTensorValue, dnAcc: QWTensorValue
        let expOff: QWTensorValue, sortedPair: QWTensorValue, sortedTok: QWTensorValue
        let invPerm: QWTensorValue, downPair: QWTensorValue
        let activeExperts: QWTensorValue?, activeIndirect: QWTensorValue?
        let sh: QWTensorValue, sg: QWTensorValue, guSh32: QWTensorValue, actSh32: QWTensorValue
        let groupIds: QWTensorValue?, onesRoute: QWTensorValue?
        let xLatent32: QWTensorValue?, xLatent16: QWTensorValue?, zLatent32: QWTensorValue?
        let latentStage1Plan: QWMoEOperator.GroupPlanBuffers?
        let latentStage4Plan: QWMoEOperator.GroupPlanBuffers?
    }

    private static func prefillFFNPhaseBytes(T: Int, H: Int, ffn: FNGPUFFN) -> Int {
        let s = PhaseAllocator.span
        switch ffn {
        case .moe(let moe):
            let NE = moe.experts, TK = moe.topK, I = moe.intermediate, IS = moe.sharedIntermediate
            let NG = moe.numLatentGroups, L = moe.latentDim
            let maxRoutes = max(TK, NG)
            let pairP = max(T * maxRoutes, 8 * TK)
            let plan23 = QWGemm.MoETilePlan(experts: NE, pairs: T * TK, gateUpRows: 2 * I, downRows: L > 0 ? L : H).scratchInts
            let plan1 = (NG > 0 && L > 0) ? QWGemm.MoETilePlan(experts: NG, pairs: T * NG, gateUpRows: L, downRows: 64).scratchInts : 1
            let plan4 = (NG > 0 && L > 0) ? QWGemm.MoETilePlan(experts: NG, pairs: T * NG, gateUpRows: H, downRows: 64).scratchInts : 1
            let tcInts = max(plan23, max(plan1, plan4))
            let dnAccCount = max((T * maxRoutes * H + 1) / 2, min(T, 8) * TK * H)
            let r1Rows = min(T, 8) * TK
            let indirectInts = max(QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4, 1)
            var bytes: Int = s(T * NE, 4) + s(T * TK, 4) + s(T * TK, 4)
            bytes += s(NE + 1, 4) + 3 * s(pairP, 4) + s(NE, 4)
            bytes += s(indirectInts, 4) + s(T * TK * 2 * I, 2) + 2 * s(pairP, 4)
            bytes += s(tcInts, 4) + s(T * TK * I, 2) + s(dnAccCount, 4)
            bytes += s(r1Rows * 2 * I, 4) + s(r1Rows * I, 4) + s(T * H, 4)
            bytes += s(T, 4) + s(T * 2 * IS, 4) + s(T * IS, 4)
            if NG > 0 && L > 0 {
                let gp = T * NG
                bytes += s(gp, 4) + s(gp * L, 4) + s(gp * L, 2)
                bytes += s(T * TK * L, 4) + 2 * (s(NG + 1, 4) + 5 * s(gp, 4))
                bytes += s(plan1, 4) + s(plan4, 4)
            }
            return bytes
        case .dense(let dense):
            let I = dense.intermediate
            var bytes: Int = 11 * s(1, 4) + s(T * I, 2) + s(1, 2)
            bytes += s(T * 2 * I, 4) + s(T * I, 4) + 4 * s(1, 4)
            return bytes
        }
    }

    private static func allocateFFNPhase(
        ffn: FNGPUFFN, T: Int, H: Int, isPrefill: Bool,
        arena: QWArena, rawAlloc: @escaping (QWTensorShape) throws -> QWTensorValue,
        phaseSlab: QWTensorValue?
    ) throws -> FFNPhaseTensors {
        var ffnPhase = PhaseAllocator(allocRaw: rawAlloc, slab: phaseSlab)
        switch ffn {
        case .moe(let moe):
            let NE = moe.experts, TK = moe.topK, I = moe.intermediate, IS = moe.sharedIntermediate
            let NG = moe.numLatentGroups, L = moe.latentDim
            let maxRoutes = max(TK, NG)
            let logits = try ffnPhase.f32(T * NE), idx = try ffnPhase.i32(T * TK), wRoute = try ffnPhase.f32(T * TK)
            let pairP = max(isPrefill ? T * maxRoutes : T * TK, 8 * TK)
            let expOff = try ffnPhase.i32(NE + 1), sortedPair = try ffnPhase.i32(pairP)
            let sortedTok = try ffnPhase.i32(pairP), invPerm = try ffnPhase.i32(isPrefill ? pairP : 1)
            let activeExperts = try ffnPhase.i32(NE)
            let activeIndirect = try ffnPhase.i32(max(QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4, 1))
            let gu = try ffnPhase.f16(isPrefill ? T * TK * 2 * I : 1)
            let plan23 = isPrefill ? QWGemm.MoETilePlan(
                experts: NE, pairs: T * TK, gateUpRows: 2 * I, downRows: L > 0 ? L : H).scratchInts : 1
            let plan1 = (isPrefill && NG > 0 && L > 0) ? QWGemm.MoETilePlan(
                experts: NG, pairs: T * NG, gateUpRows: L, downRows: 64).scratchInts : 1
            let plan4 = (isPrefill && NG > 0 && L > 0) ? QWGemm.MoETilePlan(
                experts: NG, pairs: T * NG, gateUpRows: H, downRows: 64).scratchInts : 1
            let tcInts = max(plan23, max(plan1, plan4))
            let tileE = try ffnPhase.i32(isPrefill ? pairP : 1), tileR = try ffnPhase.i32(isPrefill ? pairP : 1)
            let tileCount = try ffnPhase.i32(tcInts)
            let dnHi = try ffnPhase.f16(isPrefill ? T * TK * I : 1)
            let dnAccF32Count = max(isPrefill ? (T * maxRoutes * H + 1) / 2 : T * TK * H, min(T, 8) * TK * H)
            let dnAcc = try ffnPhase.f32(dnAccF32Count)
            let r1Rows = min(T, 8) * TK
            let gu32 = try ffnPhase.f32(r1Rows * 2 * I), act32 = try ffnPhase.f32(r1Rows * I)
            let sh = try ffnPhase.f32(T * H), sg = try ffnPhase.f32(T)
            let guSh32 = try ffnPhase.f32(T * 2 * IS), actSh32 = try ffnPhase.f32(T * IS)
            var groupIds: QWTensorValue? = nil, onesRoute: QWTensorValue? = nil
            var xLatent32: QWTensorValue? = nil, xLatent16: QWTensorValue? = nil, zLatent32: QWTensorValue? = nil
            var st1: QWMoEOperator.GroupPlanBuffers? = nil, st4: QWMoEOperator.GroupPlanBuffers? = nil
            if NG > 0 && L > 0 {
                groupIds = try ffnPhase.i32(T * NG)
                let onesRCount = max(T, 8) * NG
                let onesR = try rawAlloc(QWTensorShape([max(onesRCount, 1)], .f32))
                arena.write(onesR, from: [Float](repeating: 1, count: onesRCount))
                onesRoute = onesR
                xLatent32 = try ffnPhase.f32(T * NG * L)
                xLatent16 = try ffnPhase.f16(isPrefill ? T * NG * L : 1)
                zLatent32 = try ffnPhase.f32((isPrefill ? T * TK : max(T, 8) * NG) * L)
                if isPrefill {
                    let gp = T * NG
                    st1 = QWMoEOperator.GroupPlanBuffers(
                        expOff: try ffnPhase.i32(NG + 1), sortedPair: try ffnPhase.i32(gp),
                        sortedTok: try ffnPhase.i32(gp), invPerm: try ffnPhase.i32(gp),
                        tileE: try ffnPhase.i32(gp), tileR: try ffnPhase.i32(gp),
                        tileCount: try ffnPhase.i32(plan1))
                    st4 = QWMoEOperator.GroupPlanBuffers(
                        expOff: try ffnPhase.i32(NG + 1), sortedPair: try ffnPhase.i32(gp),
                        sortedTok: try ffnPhase.i32(gp), invPerm: try ffnPhase.i32(gp),
                        tileE: try ffnPhase.i32(gp), tileR: try ffnPhase.i32(gp),
                        tileCount: try ffnPhase.i32(plan4))
                }
            }
            return FFNPhaseTensors(
                logits: logits, idx: idx, wRoute: wRoute, gu: gu, gu32: gu32, act32: act32,
                tileE: tileE, tileR: tileR, tileCount: tileCount, dnHi: dnHi, dnLo: dnHi, dnAcc: dnAcc,
                expOff: expOff, sortedPair: sortedPair, sortedTok: sortedTok, invPerm: invPerm, downPair: dnAcc,
                activeExperts: activeExperts, activeIndirect: activeIndirect,
                sh: sh, sg: sg, guSh32: guSh32, actSh32: actSh32,
                groupIds: groupIds, onesRoute: onesRoute, xLatent32: xLatent32, xLatent16: xLatent16, zLatent32: zLatent32,
                latentStage1Plan: st1, latentStage4Plan: st4)
        case .dense(let dense):
            let I = dense.intermediate
            let logits = try ffnPhase.f32(1), idx = try ffnPhase.i32(1), wRoute = try ffnPhase.f32(1)
            let expOff = try ffnPhase.i32(1), sortedPair = try ffnPhase.i32(1)
            let sortedTok = try ffnPhase.i32(1), invPerm = try ffnPhase.i32(1)
            let gu = try ffnPhase.f16(1), tileE = try ffnPhase.i32(1)
            let tileR = try ffnPhase.i32(1), tileCount = try ffnPhase.i32(1)
            let dnHi = try ffnPhase.f16(isPrefill ? T * I : 1), dnAcc = try ffnPhase.f16(1)
            let gu32 = try ffnPhase.f32(T * 2 * I), act32 = try ffnPhase.f32(T * I)
            let sh = try ffnPhase.f32(1), sg = try ffnPhase.f32(1)
            let guSh32 = try ffnPhase.f32(1), actSh32 = try ffnPhase.f32(1)
            return FFNPhaseTensors(
                logits: logits, idx: idx, wRoute: wRoute, gu: gu, gu32: gu32, act32: act32,
                tileE: tileE, tileR: tileR, tileCount: tileCount, dnHi: dnHi, dnLo: dnHi, dnAcc: dnAcc,
                expOff: expOff, sortedPair: sortedPair, sortedTok: sortedTok, invPerm: invPerm, downPair: dnAcc,
                activeExperts: nil, activeIndirect: nil,
                sh: sh, sg: sg, guSh32: guSh32, actSh32: actSh32,
                groupIds: nil, onesRoute: nil, xLatent32: nil, xLatent16: nil, zLatent32: nil,
                latentStage1Plan: nil, latentStage4Plan: nil)
        }
    }

    /// Allocate for T tokens. Disjoint non-PLE layer sub-phases (`HC`, `GDN`, `Attn`, `FFN`) share one slab when `T > 8`.
    public init(arena: QWArena, T: Int, hidden H: Int, hc C: Int, lowrank R: Int, ffn: FNGPUFFN, ple: FNGPUPLE?,
                gdn: FNGPUGDNMixer?, attn: FNGPUAttnMixer?, extraEmbedDim: Int = 0, maxCapacity: Int = 0,
                capQSAScoresForEmeans: Bool = false) throws {
        let W = C * H
        let denseInter: Int
        if case .dense(let d) = ffn { denseInter = d.intermediate } else { denseInter = 0 }
        self.T = T; self.maxT = T; self.hidden = H; self.hc = C; self.width = W; self.maxProjWidth = max(W, denseInter)
        let act = arena.activationsRegion()
        func f32(_ n: Int) throws -> QWTensorValue { try act.allocate(QWTensorShape([max(n, 1)], .f32)) }
        func f16(_ n: Int) throws -> QWTensorValue { try act.allocate(QWTensorShape([max(n, 1)], .f16)) }
        func zeros32(_ n: Int) throws -> QWTensorValue {
            let t = try f32(n); arena.copyIn(t, from: Data(count: n * 4)); return t
        }
        let isPrefill = T > 8
        let E = max(ple?.embedDim ?? 0, extraEmbedDim, 1)
        pleEmbed = try f32(T * E)
        pleKV = try f32(T * (W + H))
        pleK = pleKV.slice(byteOffset: 0, count: T * W, dtype: .f32)
        pleV = pleKV.slice(byteOffset: T * W * 4, count: T * H, dtype: .f32)
        pleKeyN = try f32(T * W); pleQueryN = try f32(T * W); pleGV = try f32(T * W); pleGVN = try f32(T * W); pleOut = try f32(T * W)
        h = try f32(T * W); h2 = try f32(T * W)
        mixedA = try f32(T * H); mixedB = try f32(T * H); injA = try f32(T * C); injB = try f32(T * C)
        rot32 = try f32(T * max(H, E))
        oG = try f32(T * H); moeOut = try f32(T * H)
        naxX16 = try f16(isPrefill ? T * maxProjWidth : 1); naxY16 = naxX16
        let aNH = attn?.heads ?? 1, aDA = attn?.headDim ?? 1
        let attnP = isPrefill ? T * aNH * aDA : 1
        let VH = gdn?.vHeads ?? 1, VD = gdn?.vDim ?? 1, VALUE = VH * VD, CONV = gdn?.convDim ?? 1
        let hasQSA = attn?.hasQSA == true
        let IH = hasQSA ? (attn?.indexHeads ?? 1) : 1, ID = hasQSA ? (attn?.indexHeadDim ?? 1) : 1
        bankRows = attn?.bankRows ?? 1
        topK = hasQSA ? (attn?.blockTopK ?? 1) : 1
        blocks = attn.map { T / max(1, $0.compress) } ?? 1
        let maxBlocks = hasQSA ? (attn.map { max(T, maxCapacity) / max(1, $0.compress) } ?? 1) : 1
        let scoreBlocks = capQSAScoresForEmeans ? min(maxBlocks, 65_536) : maxBlocks
        let scoreElems = (isPrefill && hasQSA) ? max(min(T, Self.defaultQSAScoreTileRows) * scoreBlocks, min(T, 4096) * 2048) : 1
        let phaseSlab: QWTensorValue?
        if isPrefill {
            let s = PhaseAllocator.span
            let hcBytes: Int = 3 * s(T * W, 4) + s(T * R, 4)
            var gdnBytes: Int = s(T * (CONV + VALUE), 4) + s(T * 2 * VH, 4) + s(T * CONV, 4)
            gdnBytes += 2 * s(T * VH, 4) + s(T * VALUE, 4)
            let idxQElems: Int = hasQSA ? (T * IH * ID) : 1
            let listElems: Int = hasQSA ? (T * topK) : 1
            let nearElems: Int = hasQSA ? (T * aNH * 2) : 1
            var attnBytes: Int = 3 * s(attnP, 4) + s(T * bankRows, 4) + s(idxQElems, 4)
            attnBytes += s(listElems, 4) + s(scoreElems, 4) + s(nearElems, 4)
            let ffnBytes: Int = Self.prefillFFNPhaseBytes(T: T, H: H, ffn: ffn)
            let maxPhaseBytes: Int = max(max(hcBytes, gdnBytes), max(attnBytes, ffnBytes))
            phaseSlab = try f32((maxPhaseBytes + 3) / 4)
        } else {
            phaseSlab = nil
        }
        let rawAlloc: (QWTensorShape) throws -> QWTensorValue = { try act.allocate($0) }
        var hcPhase = PhaseAllocator(allocRaw: rawAlloc, slab: phaseSlab)
        hcXN = try hcPhase.f32(T * W); hcLow = try hcPhase.f32(T * R)
        hcGate = try hcPhase.f32(isPrefill ? T * W : 1); hcRotW = try hcPhase.f32(T * W)
        var gdnPhase = PhaseAllocator(allocRaw: rawAlloc, slab: phaseSlab)
        qkvZ32 = try gdnPhase.f32(T * (CONV + VALUE))
        qkv32 = qkvZ32.slice(byteOffset: 0, count: T * CONV, dtype: .f32)
        z32 = qkvZ32.slice(byteOffset: T * CONV * 4, count: T * VALUE, dtype: .f32)
        gdnBA = try gdnPhase.f32(T * 2 * VH)
        gdnB = gdnBA.slice(byteOffset: 0, count: T * VH, dtype: .f32)
        gdnA = gdnBA.slice(byteOffset: T * VH * 4, count: T * VH, dtype: .f32)
        yDense32 = try gdnPhase.f32(T * CONV); glog = try gdnPhase.f32(T * VH); beta = try gdnPhase.f32(T * VH)
        outNorm32 = try gdnPhase.f32(T * VALUE)

        var attnPhase = PhaseAllocator(allocRaw: rawAlloc, slab: phaseSlab)
        q32 = try attnPhase.f32(attnP); gateF32 = try attnPhase.f32(attnP); attnOut32 = try attnPhase.f32(attnP)
        src = try attnPhase.f32(isPrefill ? T * bankRows : 1)
        idxQ = try attnPhase.f32((isPrefill && hasQSA) ? T * IH * ID : 1)
        list = try attnPhase.i32((isPrefill && hasQSA) ? T * topK : 1)
        qsaScores = try attnPhase.i32(scoreElems)
        qsaNearML = try attnPhase.f32((isPrefill && hasQSA) ? T * aNH * 2 : 1)
        q = try f16(1); k = try f16(1); v = try f16(1); gateF = try f32(1)
        idxK = try f32(1); pooled = try f32(1); attnOut = try f16(1)
        cosT = try f32(1); sinT = try f32(1); bcos = try f32(1); bsin = try f32(1)

        let ones = try f32(T); arena.write(ones, from: [Float](repeating: 1, count: T))
        onesInj = ones
        zerosRes = try zeros32(1)
        routed = try f32(1)
        guSh = try f16(1); actSh = try f16(1); xe16 = try f16(1)

        let ffnT = try Self.allocateFFNPhase(
            ffn: ffn, T: T, H: H, isPrefill: isPrefill,
            arena: arena, rawAlloc: rawAlloc, phaseSlab: phaseSlab)
        logits = ffnT.logits; idx = ffnT.idx; wRoute = ffnT.wRoute
        gu = ffnT.gu; gu32 = ffnT.gu32; act32 = ffnT.act32
        tileE = ffnT.tileE; tileR = ffnT.tileR; tileCount = ffnT.tileCount
        dnHi = ffnT.dnHi; dnLo = ffnT.dnLo; dnAcc = ffnT.dnAcc
        expOff = ffnT.expOff; sortedPair = ffnT.sortedPair; sortedTok = ffnT.sortedTok
        invPerm = ffnT.invPerm; downPair = ffnT.downPair
        activeExperts = ffnT.activeExperts; activeIndirect = ffnT.activeIndirect
        sh = ffnT.sh; sg = ffnT.sg; guSh32 = ffnT.guSh32; actSh32 = ffnT.actSh32
        groupIds = ffnT.groupIds; onesRoute = ffnT.onesRoute
        xLatent32 = ffnT.xLatent32; xLatent16 = ffnT.xLatent16; zLatent32 = ffnT.zLatent32
        latentStage1Plan = ffnT.latentStage1Plan; latentStage4Plan = ffnT.latentStage4Plan
    }
}

/// Kernel objects shared by every layer pass.
public final class FNGPUContext {
    public let hal: QWHal
    let recurrence: QWGDNDecode
    let convKernel: QWGDNConv

    /// Creates the shared kernel objects and the doors they dispatch.
    /// The doors come from the module that owns this engine: there is
    /// no second list of them here.
    public init(hal: QWHal, doors: [String], geometry: QWModelGeometry) throws {
        self.hal = hal
        self.recurrence = try QWGDNDecode(hal: hal)
        self.convKernel = try QWGDNConv(hal: hal, geometry: geometry)
        // A door that does not compile is a door this build cannot
        // dispatch: the engine says so now, not later in a turn.
        let activeDoors = hal.caps.isMetal4TensorCapable
            ? doors
            : doors.filter { !QWNaxKernelRegistry.names.contains($0) }
        if !activeDoors.isEmpty {
            try hal.prewarm(specs: activeDoors.map { QWHalPipelineSpec(name: $0) })
        }
    }
}
