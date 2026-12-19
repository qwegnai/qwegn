// QWRopeDecisionSplitQKVTests.swift — CPU-reference parity tests for qwg_decision_split_rope_qkv_f16.
import Foundation
import Metal
import XCTest
@testable import QWRope
import QWAlloc
import QWCore
import QWHAL

final class QWRopeDecisionSplitQKVTests: XCTestCase {
    private static func refRMSNorm(_ row: [Float], gamma: [Float], eps: Float, unitOffset: Float) -> [Float] {
        var acc: Float = 0
        for v in row { acc += v * v }
        let rstd = 1.0 / sqrtf(acc / Float(row.count) + eps)
        var out = [Float](repeating: 0, count: row.count)
        for i in 0..<row.count { out[i] = row[i] * rstd * (gamma[i] + unitOffset) }
        return out
    }

    private static func refHalfSplitRoPE(
        _ row: [Float], cosSin: [Float], rotaryDims: Int, zeroTail: Bool, scale: Float
    ) -> [Float] {
        let headDim = row.count
        let halfR = rotaryDims / 2
        var out = [Float](repeating: 0, count: headDim)
        for d in 0..<halfR {
            let c = cosSin[d], sn = cosSin[halfR + d]
            out[d] = (row[d] * c - row[d + halfR] * sn) * scale
            out[d + halfR] = (row[d + halfR] * c + row[d] * sn) * scale
        }
        for d in rotaryDims..<headDim {
            out[d] = zeroTail ? 0 : (row[d] * scale)
        }
        return out
    }

    private func verifyCase(
        hal: QWHal, seqLen: Int, qHeads: Int, kvHeads: Int, headDim: Int,
        rotaryDims: Int, withBias: Bool, withNorm: Bool, withPosIds: Bool, llama4Beta: Float
    ) throws {
        let qCols = qHeads * headDim
        let kvCols = kvHeads * headDim
        let inCols = qCols + 2 * kvCols
        let tableRows = max(seqLen + 16, 64)
        let bytes = (seqLen * inCols * 2 + seqLen * (qCols + 2 * kvCols) + inCols + headDim * 2) * 2
            + (tableRows * max(1, rotaryDims) + seqLen) * 4 + 16384
        let arena = try QWArena(hal: hal, weights: 0, activations: bytes, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()

        let qkvIn = try a.allocate(QWTensorShape([seqLen, inCols], .f16))
        let qOut = qHeads > 0 ? (try a.allocate(QWTensorShape([seqLen, qCols], .f16))) : nil
        let kOut = try a.allocate(QWTensorShape([seqLen, kvCols], .f16))
        let vOut = try a.allocate(QWTensorShape([seqLen, kvCols], .f16))
        let biasT = withBias ? (try a.allocate(QWTensorShape([inCols], .f16))) : nil
        let qNormT = withNorm ? (try a.allocate(QWTensorShape([headDim], .f16))) : nil
        let kNormT = withNorm ? (try a.allocate(QWTensorShape([headDim], .f16))) : nil
        let hasRoPE = rotaryDims > 0
        let tableT = hasRoPE ? (try a.allocate(QWTensorShape([tableRows, rotaryDims], .f32))) : nil
        let posIdsT = (hasRoPE && withPosIds) ? (try a.allocate(QWTensorShape([seqLen], .i32))) : nil

        let inP = arena.cpuPointer(of: qkvIn).assumingMemoryBound(to: Float16.self)
        var inH = [Float](repeating: 0, count: seqLen * inCols)
        for i in 0..<inH.count { let v = Float16(sinf(Float(i) * 0.037) * 0.9); inP[i] = v; inH[i] = Float(v) }
        var biasH = [Float](repeating: 0, count: inCols)
        if let biasT {
            let bp = arena.cpuPointer(of: biasT).assumingMemoryBound(to: Float16.self)
            for i in 0..<inCols { let v = Float16(cosf(Float(i) * 0.05) * 0.25); bp[i] = v; biasH[i] = Float(v) }
        }
        var qnH = [Float](repeating: 1, count: headDim)
        var knH = [Float](repeating: 1, count: headDim)
        if let qNormT, let kNormT {
            let qp = arena.cpuPointer(of: qNormT).assumingMemoryBound(to: Float16.self)
            let kp = arena.cpuPointer(of: kNormT).assumingMemoryBound(to: Float16.self)
            for i in 0..<headDim {
                let qv = Float16(0.8 + 0.2 * sinf(Float(i) * 0.19)); qp[i] = qv; qnH[i] = Float(qv)
                let kv = Float16(0.7 + 0.2 * cosf(Float(i) * 0.23)); kp[i] = kv; knH[i] = Float(kv)
            }
        }
        var tableH = [Float](repeating: 0, count: tableRows * max(1, rotaryDims))
        if let tableT {
            let tp = arena.cpuPointer(of: tableT).assumingMemoryBound(to: Float.self)
            let halfR = rotaryDims / 2
            for p in 0..<tableRows {
                for d in 0..<halfR {
                    let ang = Float(p) * powf(10000.0, -Float(2 * d) / Float(rotaryDims))
                    tp[p * rotaryDims + d] = cosf(ang)
                    tp[p * rotaryDims + halfR + d] = sinf(ang)
                    tableH[p * rotaryDims + d] = cosf(ang)
                    tableH[p * rotaryDims + halfR + d] = sinf(ang)
                }
            }
        }
        let posOff = 5
        var posH = [Int](repeating: 0, count: seqLen)
        if let posIdsT {
            let pp = arena.cpuPointer(of: posIdsT).assumingMemoryBound(to: Int32.self)
            for s in 0..<seqLen {
                let p = (s * 7 + 3) % tableRows
                pp[s] = Int32(p)
                posH[s] = p
            }
        } else {
            for s in 0..<seqLen { posH[s] = posOff + s }
        }

        let eps: Float = 1e-5
        let origMaxPos = 8
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWRopeApply.encodeDecisionSplitRopeQKV(
            enc, hal: hal, qkvIn: qkvIn, qOut: qOut, kOut: kOut, vOut: vOut,
            qkvBias: biasT, qNorm: qNormT, kNorm: kNormT,
            table: tableT, tableRows: hasRoPE ? tableRows : 0,
            posIds: posIdsT, posOffset: posOff,
            seqLen: seqLen, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            rotaryDims: rotaryDims, zeroTail: false, eps: eps, unitOffset: 0,
            llama4Beta: llama4Beta, llama4OrigMaxPos: origMaxPos
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let kP = arena.cpuPointer(of: kOut).assumingMemoryBound(to: Float16.self)
        let vP = arena.cpuPointer(of: vOut).assumingMemoryBound(to: Float16.self)
        let qP = qOut.map { arena.cpuPointer(of: $0).assumingMemoryBound(to: Float16.self) }
        let maxErr = Self.maxSplitRopeError(
            inH: inH, biasH: biasH, qnH: qnH, knH: knH, tableH: tableH, posH: posH,
            qP: qP, kP: kP, vP: vP,
            seqLen: seqLen, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            rotaryDims: rotaryDims, withBias: withBias, withNorm: withNorm,
            eps: eps, llama4Beta: llama4Beta, origMaxPos: origMaxPos
        )
        XCTAssertLessThan(maxErr, 2e-3, "split QKV mismatch qH=\(qHeads) kvH=\(kvHeads) D=\(headDim) R=\(rotaryDims)")
    }

    private static func maxSplitRopeError(
        inH: [Float], biasH: [Float], qnH: [Float], knH: [Float], tableH: [Float], posH: [Int],
        qP: UnsafePointer<Float16>?, kP: UnsafePointer<Float16>, vP: UnsafePointer<Float16>,
        seqLen: Int, qHeads: Int, kvHeads: Int, headDim: Int, rotaryDims: Int,
        withBias: Bool, withNorm: Bool, eps: Float, llama4Beta: Float, origMaxPos: Int
    ) -> Float {
        let qCols = qHeads * headDim
        let kvCols = kvHeads * headDim
        let inCols = qCols + 2 * kvCols
        let hasRoPE = rotaryDims > 0
        var maxErr: Float = 0
        for s in 0..<seqLen {
            let pos = posH[s]
            let cs = hasRoPE ? Array(tableH[(pos * rotaryDims)..<((pos + 1) * rotaryDims)]) : []
            let qScale: Float = (llama4Beta > 0) ? (1.0 + llama4Beta * logf(1.0 + Float(pos / origMaxPos))) : 1.0
            for h in 0..<qHeads {
                var row = [Float](repeating: 0, count: headDim)
                for d in 0..<headDim { row[d] = inH[s * inCols + h * headDim + d] + (withBias ? biasH[h * headDim + d] : 0) }
                if withNorm { row = refRMSNorm(row, gamma: qnH, eps: eps, unitOffset: 0) }
                if hasRoPE { row = refHalfSplitRoPE(row, cosSin: cs, rotaryDims: rotaryDims, zeroTail: false, scale: qScale) }
                for d in 0..<headDim { maxErr = max(maxErr, abs(Float(qP![s * qCols + h * headDim + d]) - row[d])) }
            }
            for h in 0..<kvHeads {
                var kRow = [Float](repeating: 0, count: headDim)
                for d in 0..<headDim {
                    let kIdx = qCols + h * headDim + d
                    kRow[d] = inH[s * inCols + kIdx] + (withBias ? biasH[kIdx] : 0)
                    let vIdx = qCols + kvCols + h * headDim + d
                    let vRef = inH[s * inCols + vIdx] + (withBias ? biasH[vIdx] : 0)
                    maxErr = max(maxErr, abs(Float(vP[s * kvCols + h * headDim + d]) - vRef))
                }
                if withNorm { kRow = refRMSNorm(kRow, gamma: knH, eps: eps, unitOffset: 0) }
                if hasRoPE { kRow = refHalfSplitRoPE(kRow, cosSin: cs, rotaryDims: rotaryDims, zeroTail: false, scale: 1.0) }
                for d in 0..<headDim { maxErr = max(maxErr, abs(Float(kP[s * kvCols + h * headDim + d]) - kRow[d])) }
            }
        }
        return maxErr
    }

    func testFusedDecisionSplitRopeQKVParityFullAndKVOnly() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        try verifyCase(hal: hal, seqLen: 7, qHeads: 8, kvHeads: 2, headDim: 64, rotaryDims: 64, withBias: false, withNorm: true, withPosIds: true, llama4Beta: 0)
        try verifyCase(hal: hal, seqLen: 6, qHeads: 8, kvHeads: 2, headDim: 128, rotaryDims: 128, withBias: true, withNorm: true, withPosIds: true, llama4Beta: 0.1)
        try verifyCase(hal: hal, seqLen: 5, qHeads: 4, kvHeads: 2, headDim: 128, rotaryDims: 64, withBias: true, withNorm: false, withPosIds: false, llama4Beta: 0)
        try verifyCase(hal: hal, seqLen: 6, qHeads: 0, kvHeads: 4, headDim: 128, rotaryDims: 128, withBias: true, withNorm: true, withPosIds: true, llama4Beta: 0)
        try verifyCase(hal: hal, seqLen: 4, qHeads: 4, kvHeads: 2, headDim: 64, rotaryDims: 0, withBias: false, withNorm: false, withPosIds: false, llama4Beta: 0)
    }
}
