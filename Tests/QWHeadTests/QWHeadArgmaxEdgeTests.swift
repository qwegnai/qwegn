// QWHeadArgmaxEdgeTests.swift — Sortable-key canonicalization, -Inf ranking, and fast-math finite checks.
import Foundation
import Metal
import XCTest
@testable import QWHead
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

final class QWHeadArgmaxEdgeTests: XCTestCase {
    private func makeHal() throws -> QWHal {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        return try QWHal(geometry: .qwen38_27b)
    }

    private func allocF32(_ arena: QWArena, _ vals: [Float]) throws -> QWTensorValue {
        let t = try arena.activationsRegion().allocate(QWTensorShape([vals.count], .f32))
        arena.write(t, from: vals)
        return t
    }

    func testArgmaxPreservesTotalOrderNegInfAndNaNRanking() throws {
        let hal = try makeHal()
        let head = try QWHead(hal: hal, geometry: .qwen38_27b)

        // TotalOrder: NaN < -Inf < -greatestFiniteMagnitude < -0.0 < +0.0 (shippingTarget).
        let cases: [([Float], UInt32)] = [
            ([-.infinity, -Float.greatestFiniteMagnitude, -.infinity, -.infinity], 1),
            ([-0.0, 0.0, -1.0, -.infinity], 1),
            ([0.0, -0.0, -1.0, -.infinity], 0),
            ([-0.0, -0.0, -1.0, -.infinity], 0),
            ([-.infinity, -120.5, -.infinity, .nan], 1),
            ([.nan, -.infinity, .nan, -.infinity], 1),
            ([-.infinity, -.infinity, -.infinity, -50.0], 3),
        ]
        for (idx, (logits, expected)) in cases.enumerated() {
            let n = logits.count
            let nTG = QWHead.argmaxSlots(n)
            let arena = try QWArena(hal: hal, weights: 0, activations: 64 << 10, kv: 0, gdnStates: 0)
            let act = arena.activationsRegion()
            let y = try allocF32(arena, logits)
            let kh = try act.allocate(QWTensorShape([nTG], .i32))
            let kl = try act.allocate(QWTensorShape([nTG], .i32))
            let tok = try act.allocate(QWTensorShape([1], .i32))

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
            try head.encodeArgmax(enc, y: y, keysHi: kh, keysLo: kl, token: tok, N: n)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error, "case \(idx) GPU error")

            let got = arena.cpuPointer(of: tok).load(as: UInt32.self)
            XCTAssertEqual(got, expected, "case \(idx) expected \(expected), got \(got)")
        }
    }

    func testVariationalArgmaxFinDisablesMinLogProbWhenNegInf() throws {
        let hal = try makeHal()
        let vocab = 128
        let rows = 2
        let nTG = QWHead.argmaxSlots(vocab)
        let arena = try QWArena(hal: hal, weights: 0, activations: 256 << 10, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        var logits = [Float](repeating: -100.0, count: rows * vocab)
        // Row 0 checks draftTokens[1] (token 5 at -0.5, within margin=1.0 of max token 10 at 0.0);
        // -inf minLogProb must disable the probability floor and accept draft 5 on row 0.
        logits[10] = 0.0
        logits[5] = -0.5
        logits[vocab + 7] = 2.0

        let logitsT = try allocF32(arena, logits)
        let kh = try act.allocate(QWTensorShape([rows * nTG], .i32))
        let kl = try act.allocate(QWTensorShape([rows * nTG], .i32))
        let tok = try act.allocate(QWTensorShape([rows], .i32))
        let draft = try act.allocate(QWTensorShape([rows], .i32))
        arena.write(draft, from: [Int32(0), Int32(5)])

        let psoAmax = try hal.pipeline("qwg_head_argmax")
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        enc.setComputePipelineState(psoAmax)
        for r in 0..<rows {
            let rY = logitsT.slice(byteOffset: r * vocab * 4, count: vocab, dtype: .f32)
            let rKh = kh.slice(byteOffset: r * nTG * 4, count: nTG, dtype: .i32)
            let rKl = kl.slice(byteOffset: r * nTG * 4, count: nTG, dtype: .i32)
            enc.bindTensors(rY, rKh, rKl, startIndex: 0)
            enc.setUInt32s(vocab, startIndex: 3)
            enc.dispatchThreadgroups(MTLSize(width: nTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.memoryBarrier(scope: .buffers)
        let varCfg = QWVariationalAcceptance(logits: logitsT, draftTokens: draft,
                                             vocab: vocab, totalRows: rows,
                                             margin: 1.0, minLogProb: -.infinity)
        try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: kh, keysLo: kl,
                                   token: tok, slots: nTG, rows: rows, variational: varCfg)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let outIds = arena.read(tok, as: Int32.self, count: rows)
        XCTAssertEqual(outIds[0], 5)
        XCTAssertEqual(outIds[1], 7)
    }

    func testMtpHeadGemvArgmaxZeroWeightsPrefersLowestIndex() throws {
        let hal = try makeHal()
        let n = 20, k = 32
        let arena = try QWArena(hal: hal, weights: n * 20 + 256, activations: 64 << 10, kv: 0, gdnStates: 0)
        let blk = try arena.weightsRegion().allocate(QWTensorShape([n * 10], .f16))
        memset(arena.cpuPointer(of: blk), 0, n * 20)
        let act = arena.activationsRegion()
        let x = try act.allocate(QWTensorShape([k], .f16))
        arena.write(x, from: [Float16](repeating: Float16(1.0), count: k))
        let y = try act.allocate(QWTensorShape([n], .f32))
        let nTG = QWHead.gemvArgmaxSlots(n)
        let kh = try act.allocate(QWTensorShape([nTG], .i32))
        let kl = try act.allocate(QWTensorShape([nTG], .i32))
        let tok = try act.allocate(QWTensorShape([1], .i32))

        let pso = try hal.pipeline("qwg_mtp_head_gemv_q4g_argmax")
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        enc.setComputePipelineState(pso)
        enc.bindTensors(blk, x, startIndex: 0)
        y.bind(enc, index: 3)
        enc.setUInt32s(n, k, startIndex: 4)
        enc.bindTensors(kh, kl, startIndex: 6)
        enc.setUInt32s(1, startIndex: 8)
        enc.dispatchThreadgroups(MTLSize(width: nTG, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: kh, keysLo: kl, token: tok, slots: nTG)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(arena.cpuPointer(of: tok).load(as: UInt32.self), 0)
    }

    func testArgmaxFinAndVariationalClampedThreadgroupParity() throws {
        let hal = try makeHal()
        let vocab = 128, rows = 2
        let nTG = QWHead.argmaxSlots(vocab)
        let arena = try QWArena(hal: hal, weights: 0, activations: 256 << 10, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        var logits = [Float](repeating: -80.0, count: rows * vocab)
        logits[10] = 0.0
        logits[5] = -0.4
        logits[vocab + 7] = 2.5

        let logitsT = try allocF32(arena, logits)
        let kh = try act.allocate(QWTensorShape([rows * nTG], .i32))
        let kl = try act.allocate(QWTensorShape([rows * nTG], .i32))
        let draft = try act.allocate(QWTensorShape([rows], .i32))
        arena.write(draft, from: [Int32(0), Int32(5)])

        let psoAmax = try hal.pipeline("qwg_head_argmax")
        let varCfg = QWVariationalAcceptance(logits: logitsT, draftTokens: draft,
                                             vocab: vocab, totalRows: rows,
                                             margin: 1.0, minLogProb: -.infinity)
        let varAcceptCfg = QWVariationalAcceptance(logits: logitsT, draftTokens: draft,
                                                   vocab: vocab, totalRows: rows,
                                                   margin: 1.0, minLogProb: -1.5)
        let varRejectCfg = QWVariationalAcceptance(logits: logitsT, draftTokens: draft,
                                                   vocab: vocab, totalRows: rows,
                                                   margin: 1.0, minLogProb: -0.2)
        for tptgCap in [256, 384, 512, 640, 896, 1024] {
            let tokPlain = try act.allocate(QWTensorShape([rows], .i32))
            let tokVar = try act.allocate(QWTensorShape([rows], .i32))
            let tokAccept = try act.allocate(QWTensorShape([rows], .i32))
            let tokReject = try act.allocate(QWTensorShape([rows], .i32))
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
            enc.setComputePipelineState(psoAmax)
            for r in 0..<rows {
                enc.bindTensors(logitsT.slice(byteOffset: r * vocab * 4, count: vocab, dtype: .f32),
                                kh.slice(byteOffset: r * nTG * 4, count: nTG, dtype: .i32),
                                kl.slice(byteOffset: r * nTG * 4, count: nTG, dtype: .i32), startIndex: 0)
                enc.setUInt32s(vocab, startIndex: 3)
                enc.dispatchThreadgroups(MTLSize(width: nTG, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            enc.memoryBarrier(scope: .buffers)
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(tptgCap) {
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: kh, keysLo: kl,
                                           token: tokPlain, slots: nTG, rows: rows)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: kh, keysLo: kl,
                                           token: tokVar, slots: nTG, rows: rows, variational: varCfg)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: kh, keysLo: kl,
                                           token: tokAccept, slots: nTG, rows: rows, variational: varAcceptCfg)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: kh, keysLo: kl,
                                           token: tokReject, slots: nTG, rows: rows, variational: varRejectCfg)
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            XCTAssertEqual(arena.read(tokPlain, as: Int32.self, count: rows), [10, 7])
            XCTAssertEqual(arena.read(tokVar, as: Int32.self, count: rows), [5, 7])
            XCTAssertEqual(arena.read(tokAccept, as: Int32.self, count: rows), [5, 7])
            XCTAssertEqual(arena.read(tokReject, as: Int32.self, count: rows), [10, 7])
        }
    }

    func testArgmaxSoftcapAndMtpRejectAllNonFiniteValues() throws {
        let hal = try makeHal()
        let n = 20, k = 32
        let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 256 << 10, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let logitsT = try act.allocate(QWTensorShape([n], .f32))
        let softcapIn = try act.allocate(QWTensorShape([n], .f32))
        let nTG = QWHead.argmaxSlots(n)
        let kh = try act.allocate(QWTensorShape([nTG], .i32))
        let kl = try act.allocate(QWTensorShape([nTG], .i32))
        let tok = try act.allocate(QWTensorShape([1], .i32))

        // qwg_head_argmax_softcap preserves IEEE totalOrder (NaN < -Inf < finite < +Inf) without clamping ±Inf.
        var softcapHost = [Float](repeating: -10.0, count: n)
        softcapHost[1] = -Float.infinity
        softcapHost[3] = 500.0
        softcapHost[7] = Float.infinity
        softcapHost[11] = Float.nan
        arena.write(logitsT, from: softcapHost)
        guard let (cbCapAmax, encCapAmax) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWHead.encodeArgmax(encCapAmax, hal: hal, y: logitsT, keysHi: kh, keysLo: kl,
                                token: tok, N: n, softcap: 30.0)
        hal.end(cbCapAmax, encCapAmax)
        cbCapAmax.waitUntilCompleted()
        XCTAssertNil(cbCapAmax.error)
        XCTAssertEqual(arena.read(tok, as: Int32.self, count: 1)[0], 7,
                       "encodeArgmax(softcap:) must keep +Inf above saturated 30.0")

        softcapHost[3] = -50.0
        softcapHost[7] = -Float.infinity
        arena.write(logitsT, from: softcapHost)
        guard let (cbCapFin, encCapFin) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWHead.encodeArgmax(encCapFin, hal: hal, y: logitsT, keysHi: kh, keysLo: kl,
                                token: tok, N: n, softcap: 30.0)
        hal.end(cbCapFin, encCapFin)
        cbCapFin.waitUntilCompleted()
        XCTAssertNil(cbCapFin.error)
        XCTAssertEqual(arena.read(tok, as: Int32.self, count: 1)[0], 0,
                       "encodeArgmax(softcap:) must rank finite -10.0 above -Inf and NaN")

        for badVal in [Float.nan, Float.infinity, -Float.infinity] {
            var host = [Float](repeating: -1.0, count: n)
            host[3] = 4.0
            host[11] = badVal
            arena.write(softcapIn, from: host)
            guard let (cbCap, encCap) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
            try QWHead.encodeSoftcapF32(encCap, hal: hal, logits: softcapIn, count: n, softcap: 30.0)
            hal.end(cbCap, encCap)
            cbCap.waitUntilCompleted()
            XCTAssertNil(cbCap.error)
            let capped = arena.read(softcapIn, as: Float.self, count: n)
            XCTAssertFalse(capped[11].isFinite, "qwg_head_softcap_f32 must preserve non-finite \(badVal)")
        }

        // qwg_head_argmax_fin_variational must keep -1 when bl2 == 0u (Stage 1 non-finite sentinel).
        let varDraft = try act.allocate(QWTensorShape([2], .i32))
        arena.write(varDraft, from: [Int32(0), Int32(3)])
        let finiteLogits = [Float](repeating: -10.0, count: 2 * n)
        let logits2 = try allocF32(arena, finiteLogits)
        let kh2 = try act.allocate(QWTensorShape([2 * nTG], .i32))
        let kl2 = try act.allocate(QWTensorShape([2 * nTG], .i32))
        let tok2 = try act.allocate(QWTensorShape([2], .i32))
        arena.write(kh2, from: [UInt32](repeating: 0xFFFF_FFFF, count: 2 * nTG))
        arena.write(kl2, from: [UInt32](repeating: 0, count: 2 * nTG))
        let varCfg = QWVariationalAcceptance(logits: logits2, draftTokens: varDraft,
                                             vocab: n, totalRows: 2,
                                             margin: 5.0, minLogProb: -.infinity)
        guard let (cbVar, encVar) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWGemm.encodeArgmaxFin(encVar, hal: hal, keysHi: kh2, keysLo: kl2,
                                   token: tok2, slots: nTG, rows: 2, variational: varCfg)
        hal.end(cbVar, encVar)
        cbVar.waitUntilCompleted()
        XCTAssertNil(cbVar.error)
        XCTAssertEqual(arena.read(tok2, as: Int32.self, count: 2)[0], -1,
                       "variational argmax fin must return -1 when stage 1 flags non-finite")

        // qwg_mtp_head_gemv_q4g_argmax must also reject NaN, +Inf, and -Inf in x.
        let blk = try arena.weightsRegion().allocate(QWTensorShape([n * 10], .f16))
        memset(arena.cpuPointer(of: blk), 0, n * 20)
        // Set row 0 HQ4 scale to 1.0 (f16 0x3C00) and non-zero nibble bytes so x * w propagates Inf/NaN.
        let wPtr = arena.cpuPointer(of: blk)
        wPtr.storeBytes(of: UInt16(0x3C00), as: UInt16.self)
        wPtr.advanced(by: 4).storeBytes(of: UInt32(0x1111_1111), as: UInt32.self)
        let xMtp = try act.allocate(QWTensorShape([k], .f16))
        let yMtp = try act.allocate(QWTensorShape([n], .f32))
        let gemvTG = QWHead.gemvArgmaxSlots(n)
        let khMtp = try act.allocate(QWTensorShape([gemvTG], .i32))
        let klMtp = try act.allocate(QWTensorShape([gemvTG], .i32))
        let psoMtp = try hal.pipeline("qwg_mtp_head_gemv_q4g_argmax")
        for badF16 in [Float16.nan, Float16.infinity, -Float16.infinity] {
            var xHost = [Float16](repeating: 0.0, count: k)
            xHost[0] = badF16
            arena.write(xMtp, from: xHost)
            guard let (cbM, encM) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
            encM.setComputePipelineState(psoMtp)
            encM.bindTensors(blk, xMtp, startIndex: 0)
            yMtp.bind(encM, index: 3)
            encM.setUInt32s(n, k, startIndex: 4)
            encM.bindTensors(khMtp, klMtp, startIndex: 6)
            encM.setUInt32s(1, startIndex: 8)
            encM.dispatchThreadgroups(MTLSize(width: gemvTG, height: 1, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encM.memoryBarrier(scope: .buffers)
            try QWGemm.encodeArgmaxFin(encM, hal: hal, keysHi: khMtp, keysLo: klMtp, token: tok, slots: gemvTG)
            hal.end(cbM, encM)
            cbM.waitUntilCompleted()
            XCTAssertNil(cbM.error)
            XCTAssertEqual(arena.read(tok, as: Int32.self, count: 1)[0], -1,
                           "qwg_mtp_head_gemv_q4g_argmax must reject \(badF16)")
        }

        // Checked F32 argmax (`rejectNonFinite: true`) and BF16 materialized softcap (`qw_head_softcap`) must handle NaN/+Inf/-Inf.
        let bfGeo = QWModelGeometry(descriptor: QWModelDescriptor(
            family: .qwen3Dense, modelType: "qwen3", capabilities: [],
            hidden: k, vocab: n, denseIntermediate: k * 2, numLayers: 1,
            layerTypes: ["full_attention"], fullAttentionInterval: 1, rmsEps: 1e-6,
            maxPositionEmbeddings: 256, qHeads: 2, kvHeads: 1, headDim: 64,
            attnOutputGate: false, partialRotaryFactor: 1.0, ropeTheta: 10000.0,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil,
            sharedExpertIntermediate: nil, expertGateType: nil,
            hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0,
            gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
        ))
        let wBF = try arena.weightsRegion().allocate(QWTensorShape([n * k], .bf16))
        var wBFHost = [UInt16](repeating: 0, count: n * k)
        wBFHost[0] = 0x3F80 // bf16 1.0 on row 0 col 0
        arena.write(wBF, from: wBFHost)
        let yBF = try act.allocate(QWTensorShape([n], .f32))
        for badF16 in [Float16.nan, Float16.infinity, -Float16.infinity] {
            var badLogits = [Float](repeating: -1.0, count: n)
            badLogits[4] = Float(badF16)
            arena.write(logitsT, from: badLogits)
            guard let (cbChk, encChk) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
            try QWHead.encodeArgmax(encChk, hal: hal, y: logitsT, keysHi: kh, keysLo: kl,
                                    token: tok, N: n, softcap: 0.0, rejectNonFinite: true)
            hal.end(cbChk, encChk)
            cbChk.waitUntilCompleted()
            XCTAssertNil(cbChk.error)
            XCTAssertEqual(arena.read(tok, as: Int32.self, count: 1)[0], -1,
                           "encodeArgmax(rejectNonFinite:true) must reject \(badF16)")

            var xHost = [Float16](repeating: 0.0, count: k)
            xHost[0] = badF16
            arena.write(xMtp, from: xHost)
            guard let (cbBF, encBF) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
            try QWHead.encodeBF16(encBF, hal: hal, w: wBF, x: xMtp, y: yBF,
                                  geometry: bfGeo, M: 1, N: n, softcap: 30.0)
            hal.end(cbBF, encBF)
            cbBF.waitUntilCompleted()
            XCTAssertNil(cbBF.error)
            XCTAssertFalse(arena.read(yBF, as: Float.self, count: n)[0].isFinite,
                           "encodeBF16 softcap must preserve non-finite \(badF16)")
        }
    }

    func testLogitScaleAndSoftcapParity() throws {
        let hal = try makeHal()
        let n = 64
        let arena = try QWArena(hal: hal, weights: 4096, activations: 64 * 1024, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let logitsT = try act.allocate(QWTensorShape([n], .f32))
        let nTG = QWHead.argmaxSlots(n)
        let kh = try act.allocate(QWTensorShape([nTG], .i32))
        let kl = try act.allocate(QWTensorShape([nTG], .i32))
        let tok = try act.allocate(QWTensorShape([1], .i32))

        let om: Float = 0.19611613513818404
        let cap: Float = 20.0
        let rawHost: [Float] = (0..<n).map { Float($0 - 30) * 3.5 }
        arena.write(logitsT, from: rawHost)
        guard let (cb1, enc1) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWHead.encodeArgmax(enc1, hal: hal, y: logitsT, keysHi: kh, keysLo: kl,
                                token: tok, N: n, softcap: cap, logitScale: om)
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)
        XCTAssertEqual(arena.read(tok, as: Int32.self, count: 1)[0], Int32(n - 1))

        guard let (cb2, enc2) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWHead.encodeSoftcapF32(enc2, hal: hal, logits: logitsT, count: n,
                                    softcap: cap, logitScale: om)
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        let got = arena.read(logitsT, as: Float.self, count: n)
        for i in 0..<n {
            let scaled = max(-15.0, min(15.0, (rawHost[i] * om) / cap))
            let want = Foundation.tanh(scaled) * cap
            XCTAssertEqual(got[i], want, accuracy: 1e-4, "softcap+scale mismatch at \(i)")
        }

        arena.write(logitsT, from: rawHost)
        guard let (cb3, enc3) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWHead.encodeSoftcapF32(enc3, hal: hal, logits: logitsT, count: n,
                                    softcap: 0.0, logitScale: 0.25)
        hal.end(cb3, enc3)
        cb3.waitUntilCompleted()
        XCTAssertNil(cb3.error)
        let gotScaled = arena.read(logitsT, as: Float.self, count: n)
        for i in 0..<n {
            XCTAssertEqual(gotScaled[i], rawHost[i] * 0.25, accuracy: 1e-6)
        }
    }
}
