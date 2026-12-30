// QWAttnPagedHD128Tests.swift — Split-plan and NAX parity tests for hd128 GQA-16
// (256-thread occupancy cap) and static minimal-TG-memory q8/q4 paged prefill.
import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWHAL
import QWKV

final class QWAttnPagedHD128Tests: XCTestCase {
    private static func makeGeometry(qHeads: Int, kvHeads: Int, headDim: Int, sw: Int? = nil) throws -> QWModelGeometry {
        var cfg: [String: Any] = [
            "model_type": sw == nil ? "llama" : "mistral",
            "hidden_size": qHeads * headDim,
            "num_hidden_layers": 1,
            "num_attention_heads": qHeads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "intermediate_size": 256,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "eos_token_id": 2,
            "vocab_size": 128,
        ]
        if let sw { cfg["sliding_window"] = sw }
        let data = try JSONSerialization.data(withJSONObject: cfg)
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
    }

    func testGQASplitPlanCapsHD128To256AndPreservesHD256() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        let geom128 = try Self.makeGeometry(qHeads: 32, kvHeads: 2, headDim: 128)
        let hal128 = try QWHal(geometry: geom128)
        try XCTSkipUnless(hal128.caps.isMetal4TensorCapable, "NAX split plan test requires Apple10+")
        let pso128 = try hal128.pipeline("qwg_attn_prefill_paged_nax_pair_hd128_q4")
        let plan16 = try XCTUnwrap(QWAttnPagedPrefill.gqaSplitPlan(16, pso: pso128, useNAX: true, headDim: 128))
        XCTAssertEqual(plan16.splits, 4)
        XCTAssertEqual(plan16.tgWidth, 256)
        XCTAssertEqual(plan16.tileRows, 32)
        let plan8 = try XCTUnwrap(QWAttnPagedPrefill.gqaSplitPlan(8, pso: pso128, useNAX: true, headDim: 128))
        XCTAssertEqual(plan8.splits, 2)
        XCTAssertEqual(plan8.tgWidth, 256)
        let plan6 = try XCTUnwrap(QWAttnPagedPrefill.gqaSplitPlan(6, pso: pso128, useNAX: true, headDim: 128))
        XCTAssertEqual(plan6.splits, 1)
        XCTAssertEqual(plan6.tgWidth, 384)
        let plan256 = try XCTUnwrap(QWAttnPagedPrefill.gqaSplitPlan(8, pso: pso128, useNAX: true, headDim: 256))
        XCTAssertEqual(plan256.splits, 1)
        XCTAssertEqual(plan256.tgWidth, 512)
    }

    private func verifyPagedNAXMatchesGeneral(
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        mode: QWKVMode,
        slidingWindow: Int?
    ) throws {
        let geom = try Self.makeGeometry(qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, sw: slidingWindow)
        let hal = try QWHal(geometry: geom)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Requires Apple10+ NAX hardware")

        let T = 48
        let sp = ((T + 31) / 32) * 32
        let qCount = sp * geom.qProjOut
        let kvCount = T * geom.kvChannels
        let outCount = T * geom.qHeads * geom.headDim
        let pageBytes = QWKVCache.pageBytes(mode: mode, geometry: geom)
        let kvBytes = pageBytes * 4 + QWKVCache.tableSlotBytes * 2 * QWKVCache.maxSeqs + 16384
        let arena = try QWArena(
            hal: hal,
            weights: 0,
            activations: (qCount + outCount * 2) * 2 + 16384,
            kv: kvBytes,
            gdnStates: 0
        )
        let act = arena.activationsRegion()
        let qT = try act.allocate(QWTensorShape([qCount], .f16))
        let outNAX = try act.allocate(QWTensorShape([outCount], .f16))
        let outGen = try act.allocate(QWTensorShape([outCount], .f16))

        let qPtr = arena.cpuPointer(of: qT).assumingMemoryBound(to: Float16.self)
        for i in 0..<qCount { qPtr[i] = Float16(sinf(Float(i) * 0.041) * 0.6) }
        var kBits = [UInt16](repeating: 0, count: kvCount)
        var vBits = [UInt16](repeating: 0, count: kvCount)
        for i in 0..<kvCount {
            kBits[i] = Float16(cosf(Float(i) * 0.037) * 0.6).bitPattern
            vBits[i] = Float16(sinf(Float(i) * 0.029 + 0.5) * 0.5).bitPattern
        }

        let kv = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: mode, geometry: geom)
        let handle = try kv.allocate(promptTokens: 256)
        try kv.append(handle, positions: 0..<T, layer: 0, kind: .k, src: kBits)
        try kv.append(handle, positions: 0..<T, layer: 0, kind: .v, src: vBits)
        let views = try kv.layerViews(handle, layer: 0)
        let naxOp = try QWAttnPagedPrefill(hal: hal, geometry: geom, kvMode: mode)
        let genOp = try QWAttnPagedPrefillGeneral(hal: hal, geometry: geom)

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try naxOp.encode(enc, qgate: qT, kv: views, out: outNAX, pos: 0, T: T, slidingWindow: slidingWindow)
        try genOp.encode(enc, qgate: qT, kv: views, out: outGen, pos: 0, T: T, slidingWindow: slidingWindow)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let nPtr = arena.cpuPointer(of: outNAX).assumingMemoryBound(to: Float16.self)
        let gPtr = arena.cpuPointer(of: outGen).assumingMemoryBound(to: Float16.self)
        var maxErr: Float = 0
        for i in 0..<outCount {
            let d = abs(Float(nPtr[i]) - Float(gPtr[i]))
            if d > maxErr { maxErr = d }
        }
        let tol: Float = (mode == .f16) ? 0.004 : 0.02
        XCTAssertLessThan(maxErr, tol, "hd=\(headDim) mode=\(mode) sw=\(String(describing: slidingWindow)) maxErr=\(maxErr)")
    }

    func testHD128GQA16AndNonPow2HD96Parity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        for mode in [QWKVMode.f16, .q8, .q4] {
            try verifyPagedNAXMatchesGeneral(qHeads: 32, kvHeads: 2, headDim: 128, mode: mode, slidingWindow: nil)
            try verifyPagedNAXMatchesGeneral(qHeads: 32, kvHeads: 2, headDim: 128, mode: mode, slidingWindow: 16)
        }
        for mode in [QWKVMode.q8, .q4] {
            try verifyPagedNAXMatchesGeneral(qHeads: 8, kvHeads: 2, headDim: 96, mode: mode, slidingWindow: nil)
        }
    }
}
