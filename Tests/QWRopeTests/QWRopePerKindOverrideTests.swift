// QWRopePerKindOverrideTests.swift — Bit-exact parity tests for runtime per-kind
// rotaryDims override and zeroTail mode in qwg_rope_qk_general & qwg_extract_rope_qk_general.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWHAL
import QWQuant
@testable import QWRope

final class QWRopePerKindOverrideTests: XCTestCase {
    private func makeGeometry(headDim: Int = 128, rotaryDims: Int = 128) throws -> QWModelGeometry {
        let cfg: [String: Any] = [
            "model_type": "qwen3_5_text",
            "hidden_size": 4 * headDim, "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": headDim, "intermediate_size": 8 * headDim,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0, "partial_rotary_factor": Double(rotaryDims) / Double(headDim),
            "attn_output_gate": false, "eos_token_id": 2, "vocab_size": 64,
        ]
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg)))
    }

    private func writeF16(_ t: QWTensorValue, _ vals: [Float16]) {
        let dst = t.region.buffer.contents().advanced(by: t.region.base + t.offset)
        withExtendedLifetime(t.region.buffer) {
            vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                dst.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
    }

    private func dataOf(_ t: QWTensorValue) -> Data {
        let src = t.region.buffer.contents().advanced(by: t.region.base + t.offset)
        return withExtendedLifetime(t.region.buffer) { Data(bytes: src, count: t.bytes) }
    }

    func testRuntimeRotaryDimsOverrideAndZeroTailParity() throws {
        let geo = try makeGeometry(headDim: 128, rotaryDims: 128)
        let hal: QWHal
        do { hal = try QWHal(geometry: geo) } catch { throw XCTSkip("QWHal unavailable: \(error)") }

        let overrideRot = 64, seqLen = 3, posStart = 5
        let qHeads = geo.qHeads, kvHeads = geo.kvHeads, hd = geo.headDim
        let qCols = geo.qProjOut, kvCols = kvHeads * hd, totalN = geo.attnTotalN
        let arena = try QWArena(hal: hal, weights: 2 << 20, activations: 2 << 20, kv: 0, gdnStates: 0)
        let baseTables = QWRopeTables(rows: 32, yarn: nil, geometry: geo)
        let ropeApply = try QWRopeApply(tables: baseTables, hal: hal, weights: arena.weightsRegion(),
                                        arena: arena, geometry: geo)

        let entry = PerKindRoPEEntry(ropeTheta: 10_000.0, partialRotaryFactor: 0.5)
        let (pkCosSin, pkRot) = try QWRopeTables.makePerKindTable(rows: 32, headDim: hd, entry: entry)
        XCTAssertEqual(pkRot, overrideRot)
        let pkTable = try arena.weightsRegion().allocate(QWTensorShape([32, overrideRot], .f32))
        pkCosSin.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in arena.copyIn(pkTable, from: Data(raw)) }
        let pkSlice = pkTable.slice(byteOffset: posStart * overrideRot * 4, count: seqLen * overrideRot, dtype: .f32)

        let act = arena.activationsRegion()
        let attnY = try act.allocate(QWTensorShape([seqLen * totalN], .f16))
        let qIn = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
        let kIn = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        let attnVals = (0..<(seqLen * totalN)).map { Float16(sin(Float($0) * 0.041) * 1.25) }
        var qVals = [Float16](repeating: 0, count: seqLen * qCols)
        var kVals = [Float16](repeating: 0, count: seqLen * kvCols)
        for s in 0..<seqLen {
            for i in 0..<qCols { qVals[s * qCols + i] = attnVals[s * totalN + i] }
            for i in 0..<kvCols { kVals[s * kvCols + i] = attnVals[s * totalN + qCols + i] }
        }
        writeF16(attnY, attnVals); writeF16(qIn, qVals); writeF16(kIn, kVals)
        let wqT = try arena.weightsRegion().allocate(QWTensorShape([hd], .f16))
        let wkT = try arena.weightsRegion().allocate(QWTensorShape([kvCols], .f16))
        let wkHead = (0..<hd).map { Float16(0.15 * cos(Float($0) * 0.11)) }
        let wkTiled = (0..<kvHeads).flatMap { _ in wkHead }
        writeF16(wqT, (0..<hd).map { Float16(0.15 * sin(Float($0) * 0.09)) })
        writeF16(wkT, wkTiled)

        for zeroTail in [false, true] {
            let qExt = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
            let kExt = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
            let vExt = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
            let qGen = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
            let kGen = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
            let qRef = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
            let kRef = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try ropeApply.encodeExtractQK(
                enc, hal: hal, attnY: attnY, qOut: qExt, kOut: kExt, vOut: vExt,
                wq: nil, wk: nil, positionStart: posStart, count: seqLen,
                customTable: pkSlice, rotaryDims: overrideRot, zeroTail: zeroTail)
            try ropeApply.encodeQK(
                enc, hal: hal, q: qIn, k: kIn, wq: nil, wk: nil, qOut: qGen, kOut: kGen,
                positionStart: posStart, count: seqLen, customTable: pkSlice,
                rotaryDims: overrideRot, zeroTail: zeroTail)
            try QWRopeApply.encodeZeroTail(
                enc, hal: hal, x: qIn, out: qRef, table: pkTable, seqLen: seqLen,
                numHeads: qHeads, headDim: hd, rotaryDims: overrideRot,
                posOffset: posStart, zeroTail: zeroTail)
            try QWRopeApply.encodeZeroTail(
                enc, hal: hal, x: kIn, out: kRef, table: pkTable, seqLen: seqLen,
                numHeads: kvHeads, headDim: hd, rotaryDims: overrideRot,
                posOffset: posStart, zeroTail: zeroTail)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            XCTAssertEqual(dataOf(qExt), dataOf(qRef), "extract Q mismatch zeroTail=\(zeroTail)")
            XCTAssertEqual(dataOf(kExt), dataOf(kRef), "extract K mismatch zeroTail=\(zeroTail)")
            XCTAssertEqual(dataOf(qGen), dataOf(qRef), "general Q mismatch zeroTail=\(zeroTail)")
            XCTAssertEqual(dataOf(kGen), dataOf(kRef), "general K mismatch zeroTail=\(zeroTail)")
        }

        let qNormExt = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
        let kNormExt = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        let vNormExt = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        let qNormGen = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
        let kNormGen = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        guard let (cbN, encN) = hal.begin() else { throw XCTSkip("no command buffer") }
        try ropeApply.encodeExtractQK(
            encN, hal: hal, attnY: attnY, qOut: qNormExt, kOut: kNormExt, vOut: vNormExt,
            wq: wqT, wk: wkT, positionStart: posStart, count: seqLen,
            customTable: pkSlice, rotaryDims: overrideRot, zeroTail: false)
        try ropeApply.encodeQK(
            encN, hal: hal, q: qIn, k: kIn, wq: wqT, wk: wkT, qOut: qNormGen, kOut: kNormGen,
            positionStart: posStart, count: seqLen, customTable: pkSlice,
            rotaryDims: overrideRot, zeroTail: false)
        hal.end(cbN, encN)
        cbN.waitUntilCompleted()
        XCTAssertNil(cbN.error)
        XCTAssertEqual(dataOf(qNormExt), dataOf(qNormGen), "normed extract vs general Q mismatch")
        XCTAssertEqual(dataOf(kNormExt), dataOf(kNormGen), "normed extract vs general K mismatch")
    }

    func testNoPERotaryDimsZeroParity() throws {
        let geo = try makeGeometry(headDim: 128, rotaryDims: 128)
        let hal: QWHal
        do { hal = try QWHal(geometry: geo) } catch { throw XCTSkip("QWHal unavailable: \(error)") }

        let seqLen = 3, posStart = 7
        let qCols = geo.qProjOut, kvCols = geo.kvHeads * geo.headDim, totalN = geo.attnTotalN
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 1 << 20, kv: 0, gdnStates: 0)
        let baseTables = QWRopeTables(rows: 32, yarn: nil, geometry: geo)
        let ropeApply = try QWRopeApply(tables: baseTables, hal: hal, weights: arena.weightsRegion(),
                                        arena: arena, geometry: geo)
        let act = arena.activationsRegion()
        let attnY = try act.allocate(QWTensorShape([seqLen * totalN], .f16))
        let qIn = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
        let kIn = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        let attnVals = (0..<(seqLen * totalN)).map { Float16(sin(Float($0) * 0.053) * 1.1) }
        var qVals = [Float16](repeating: 0, count: seqLen * qCols)
        var kVals = [Float16](repeating: 0, count: seqLen * kvCols)
        for s in 0..<seqLen {
            for i in 0..<qCols { qVals[s * qCols + i] = attnVals[s * totalN + i] }
            for i in 0..<kvCols { kVals[s * kvCols + i] = attnVals[s * totalN + qCols + i] }
        }
        writeF16(attnY, attnVals); writeF16(qIn, qVals); writeF16(kIn, kVals)

        let qExt = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
        let kExt = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        let vExt = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))
        let qGen = try act.allocate(QWTensorShape([seqLen * qCols], .f16))
        let kGen = try act.allocate(QWTensorShape([seqLen * kvCols], .f16))

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        try ropeApply.encodeExtractQK(
            enc, hal: hal, attnY: attnY, qOut: qExt, kOut: kExt, vOut: vExt,
            wq: nil, wk: nil, positionStart: posStart, count: seqLen, rotaryDims: 0)
        try ropeApply.encodeQK(
            enc, hal: hal, q: qIn, k: kIn, wq: nil, wk: nil, qOut: qGen, kOut: kGen,
            positionStart: posStart, count: seqLen, rotaryDims: 0)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(dataOf(qExt), dataOf(qIn), "NoPE extract Q must be bit-exact passthrough")
        XCTAssertEqual(dataOf(kExt), dataOf(kIn), "NoPE extract K must be bit-exact passthrough")
        XCTAssertEqual(dataOf(qGen), dataOf(qIn), "NoPE general Q must be bit-exact passthrough")
        XCTAssertEqual(dataOf(kGen), dataOf(kIn), "NoPE general K must be bit-exact passthrough")
    }
}
