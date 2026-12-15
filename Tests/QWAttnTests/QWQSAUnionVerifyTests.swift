// QWQSAUnionVerifyTests.swift — Exact parity tests for pairwise (G=2) QSA union merge
// and Apple10 NAX shared-KV Split-K QSA verify across f32/f16/q8/q4 and >1M positions.

import XCTest
import Metal
import Foundation
@testable import QWAttn
import QWCore
import QWHAL
import QWAlloc

final class QWQSAUnionVerifyTests: XCTestCase {
    private static func makeHal(qHeads: Int = 16, kvHeads: Int = 2) throws -> QWHal {
        let base = QWLSATests.hal.geometry.descriptor
        let desc = QWModelDescriptor(
            family: base.family, modelType: base.modelType, capabilities: base.capabilities,
            hidden: base.hidden, vocab: base.vocab, denseIntermediate: base.denseIntermediate,
            numLayers: base.numLayers, layerTypes: base.layerTypes, fullAttentionInterval: base.fullAttentionInterval,
            rmsEps: base.rmsEps, maxPositionEmbeddings: base.maxPositionEmbeddings,
            qHeads: qHeads, kvHeads: kvHeads, headDim: 256,
            attnOutputGate: base.attnOutputGate, partialRotaryFactor: base.partialRotaryFactor, ropeTheta: base.ropeTheta,
            indexerHeads: 4, indexerKvHeads: 1, indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4,
            numExperts: base.numExperts, expertsPerTok: base.expertsPerTok,
            moeIntermediate: base.moeIntermediate, sharedExpertIntermediate: base.sharedExpertIntermediate,
            expertGateType: base.expertGateType, hcCount: 1, hcLowrank: base.hcLowrank,
            gdnQKHeads: base.gdnQKHeads, gdnVHeads: base.gdnVHeads, gdnHeadDim: base.gdnHeadDim,
            gdnQKVChannels: base.gdnQKVChannels, gdnZChannels: base.gdnZChannels, gdnConvKernel: base.gdnConvKernel,
            pleLayerIds: base.pleLayerIds, pleEmbedDim: base.pleEmbedDim, pleConvKernel: base.pleConvKernel,
            ngramSize: base.ngramSize, headsPerNgram: base.headsPerNgram,
            ngramVocabSizeBase: base.ngramVocabSizeBase,
            makeNgramVocabDivisibleBy: base.makeNgramVocabDivisibleBy,
            splitNgramParts: base.splitNgramParts, mtpLayers: base.mtpLayers,
            mtpUseDedicatedEmbeddings: base.mtpUseDedicatedEmbeddings, eosTokenId: base.eosTokenId
        )
        return try QWHal(geometry: QWModelGeometry(descriptor: desc))
    }

    private static func makeLists(rows: Int, pos0: Int, overlap: Double, seed: UInt64) -> [[Int32]] {
        let topK = 512
        var rng = seed
        func nextU64() -> UInt64 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return rng
        }
        let maxBlk0 = (pos0 + 1) / 4
        var prev = Set<Int>()
        while prev.count < topK { prev.insert(Int(nextU64() % UInt64(maxBlk0))) }
        var out: [[Int32]] = []
        for r in 0..<rows {
            if r > 0 {
                let maxBlk = (pos0 + r + 1) / 4
                let dropN = Int((1.0 - overlap) * Double(topK))
                var cur = Array(prev)
                for _ in 0..<dropN {
                    cur.remove(at: Int(nextU64() % UInt64(cur.count)))
                    var cand = Int(nextU64() % UInt64(maxBlk))
                    while prev.contains(cand) { cand = (cand + 17) % maxBlk }
                    cur.append(cand)
                }
                prev = Set(cur)
                while prev.count < topK { prev.insert(Int(nextU64() % UInt64(maxBlk))) }
            }
            out.append(prev.sorted().map(Int32.init))
        }
        return out
    }

    private static func expectedPairUnion(lists: [[Int32]], pair: Int, rows: Int, pos0: Int) -> [UInt32] {
        let r0 = pair * 2
        let r1 = r0 + 1
        var maskByBlk: [UInt32: UInt32] = [:]
        func addRow(_ r: Int, _ bit: UInt32) {
            for b in lists[r] { maskByBlk[UInt32(b), default: 0] |= bit }
            let pq = pos0 + r
            if ((pq + 1) & 3) != 0 {
                maskByBlk[UInt32((pq + 1) >> 2), default: 0] |= bit
            }
        }
        addRow(r0, 1)
        if r1 < rows { addRow(r1, 2) }
        return maskByBlk.keys.sorted().map { blk in blk | (maskByBlk[blk]! << 30) }
    }

    func testUnionMergeG2ExactAcrossOverlapAndBeyond1M() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try Self.makeHal()
        let pso = try hal.pipeline(FNKVStorageMode.qsaUnionMergeG2KernelName)
        let cases: [(rows: Int, pos0: Int, overlap: Double)] = [
            (2, 4094, 0.85), (3, 4094, 0.50), (5, 262_142, 0.0),
            (8, 262_142, 0.85), (8, 2_097_150, 0.90),
        ]
        for (idx, tc) in cases.enumerated() {
            let pairs = (tc.rows + 1) / 2
            let lists = Self.makeLists(rows: tc.rows, pos0: tc.pos0, overlap: tc.overlap, seed: 0x1234 ^ UInt64(idx))
            guard let buf = hal.device.makeBuffer(length: 1 << 20, options: .storageModeShared) else {
                return XCTFail("buffer allocation failed")
            }
            memset(buf.contents(), 0, 1 << 20)
            let reg = QWMRegion(buffer: buf, base: 0, length: 1 << 20)
            let listT = QWTensorValue(region: reg, offset: 0, shape: QWTensorShape([tc.rows, 512], .i32))
            let packT = QWTensorValue(region: reg, offset: 65_536, shape: QWTensorShape([pairs, 1026], .i32))
            let cntT = QWTensorValue(region: reg, offset: 131_072, shape: QWTensorShape([pairs], .i32))
            let lPtr = reg.pointer.advanced(by: listT.offset).assumingMemoryBound(to: Int32.self)
            for r in 0..<tc.rows {
                for k in 0..<512 { lPtr[r * 512 + k] = lists[r][k] }
            }
            guard let (cb, enc) = hal.begin() else { return XCTFail("begin failed") }
            enc.setComputePipelineState(pso)
            enc.bindTensors(listT, packT, cntT, startIndex: 0)
            enc.setUInt32s(tc.rows, tc.pos0, startIndex: 3)
            enc.dispatchThreadgroups(MTLSize(width: pairs, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let pPtr = reg.pointer.advanced(by: packT.offset).assumingMemoryBound(to: UInt32.self)
            let cPtr = reg.pointer.advanced(by: cntT.offset).assumingMemoryBound(to: UInt32.self)
            for p in 0..<pairs {
                let exp = Self.expectedPairUnion(lists: lists, pair: p, rows: tc.rows, pos0: tc.pos0)
                XCTAssertEqual(Int(cPtr[p]), exp.count, "count mismatch case=\(idx) pair=\(p)")
                for i in 0..<exp.count {
                    XCTAssertEqual(pPtr[p * 1026 + i], exp[i], "entry mismatch case=\(idx) pair=\(p) i=\(i)")
                }
            }
        }
    }

    private static func fillSyntheticKV(
        reg: QWMRegion, kvMode: FNKVStorageMode, kT: QWTensorValue, vT: QWTensorValue,
        kmT: QWTensorValue, vmT: QWTensorValue, activeBlocks: Set<Int>,
        kvCap: Int, nkv: Int, D: Int, rng: inout UInt64
    ) {
        func nextU64() -> UInt64 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return rng
        }
        func nextF() -> Float { Float(Int64(bitPattern: nextU64()) >> 40) / Float(1 << 23) }
        for b in activeBlocks {
            for off in 0..<4 {
                let row = b * 4 + off
                if row >= kvCap { continue }
                for h in 0..<nkv {
                    let seg = row * nkv + h
                    switch kvMode {
                    case .f32:
                        let kp = reg.pointer.advanced(by: kT.offset).assumingMemoryBound(to: Float.self)
                        let vp = reg.pointer.advanced(by: vT.offset).assumingMemoryBound(to: Float.self)
                        for d in 0..<D { kp[seg * D + d] = nextF() * 0.4; vp[seg * D + d] = nextF() * 0.4 }
                    case .f16:
                        let kp = reg.pointer.advanced(by: kT.offset).assumingMemoryBound(to: UInt16.self)
                        let vp = reg.pointer.advanced(by: vT.offset).assumingMemoryBound(to: UInt16.self)
                        for d in 0..<D {
                            kp[seg * D + d] = Float16(nextF() * 0.4).bitPattern
                            vp[seg * D + d] = Float16(nextF() * 0.4).bitPattern
                        }
                    case .q8:
                        let kp = reg.pointer.advanced(by: kT.offset).assumingMemoryBound(to: Int8.self)
                        let vp = reg.pointer.advanced(by: vT.offset).assumingMemoryBound(to: Int8.self)
                        let kmp = reg.pointer.advanced(by: kmT.offset).assumingMemoryBound(to: UInt16.self)
                        let vmp = reg.pointer.advanced(by: vmT.offset).assumingMemoryBound(to: UInt16.self)
                        kmp[seg] = Float16(0.01).bitPattern; vmp[seg] = Float16(0.01).bitPattern
                        for d in 0..<D {
                            kp[seg * D + d] = Int8(truncatingIfNeeded: nextU64())
                            vp[seg * D + d] = Int8(truncatingIfNeeded: nextU64())
                        }
                    case .q4:
                        let kp = reg.pointer.advanced(by: kT.offset).assumingMemoryBound(to: UInt64.self)
                        let vp = reg.pointer.advanced(by: vT.offset).assumingMemoryBound(to: UInt64.self)
                        let kmp = reg.pointer.advanced(by: kmT.offset).assumingMemoryBound(to: UInt16.self)
                        let vmp = reg.pointer.advanced(by: vmT.offset).assumingMemoryBound(to: UInt16.self)
                        for g in 0..<2 {
                            kmp[(seg * 2 + g) * 2] = Float16(0.05).bitPattern
                            kmp[(seg * 2 + g) * 2 + 1] = Float16(-0.375).bitPattern
                            vmp[(seg * 2 + g) * 2] = Float16(0.05).bitPattern
                            vmp[(seg * 2 + g) * 2 + 1] = Float16(-0.375).bitPattern
                        }
                        for d in 0..<(D / 16) {
                            kp[seg * (D / 16) + d] = nextU64()
                            vp[seg * (D / 16) + d] = nextU64()
                        }
                    }
                }
            }
        }
    }

    private func verifyUnionNAXParity(
        hal: QWHal, kvMode: FNKVStorageMode, rows: Int, pos0: Int, overlap: Double, seed: UInt64
    ) throws {
        let nh = hal.geometry.qHeads, nkv = hal.geometry.kvHeads, D = 256, maxSplits = 32
        let kvCap = pos0 + rows + 4, pairs = (rows + 1) / 2, kvSegs = kvCap * nkv
        let kvBytes: Int = switch kvMode {
        case .f32: kvSegs * D * 4
        case .f16: kvSegs * D * 2
        case .q8:  kvSegs * D
        case .q4:  kvSegs * (D / 2)
        }
        let metaBytes: Int = switch kvMode {
        case .f32, .f16: 256
        case .q8: kvSegs * 2
        case .q4: kvSegs * 8
        }
        let extraBytes = (rows * nh * maxSplits * D * 4) + (rows * nh * D * 4 * 5) + 4_194_304
        let totalLen = (kvBytes * 2 + metaBytes * 2 + extraBytes + 4095) & ~4095
        guard let buf = hal.device.makeBuffer(length: totalLen, options: .storageModeShared) else {
            return XCTFail("buffer allocation failed bytes=\(totalLen)")
        }
        memset(buf.contents(), 0, totalLen)
        let reg = QWMRegion(buffer: buf, base: 0, length: totalLen)
        var cursor = 0
        func alloc(_ shape: [Int], _ dtype: QWDType) -> QWTensorValue {
            let tv = QWTensorValue(region: reg, offset: cursor, shape: QWTensorShape(shape, dtype))
            cursor = (cursor + max(256, tv.bytes) + 255) & ~255
            return tv
        }
        let kT: QWTensorValue, vT: QWTensorValue, kmT: QWTensorValue, vmT: QWTensorValue
        switch kvMode {
        case .f32:
            kT = alloc([kvSegs, D], .f32); vT = alloc([kvSegs, D], .f32); kmT = alloc([1], .f16); vmT = kmT
        case .f16:
            kT = alloc([kvSegs, D], .f16); vT = alloc([kvSegs, D], .f16); kmT = alloc([1], .f16); vmT = kmT
        case .q8:
            kT = alloc([kvSegs, D / 2], .f16); vT = alloc([kvSegs, D / 2], .f16)
            kmT = alloc([kvSegs], .f16); vmT = alloc([kvSegs], .f16)
        case .q4:
            kT = alloc([kvSegs, D / 4], .f16); vT = alloc([kvSegs, D / 4], .f16)
            kmT = alloc([kvSegs * 4], .f16); vmT = alloc([kvSegs * 4], .f16)
        }
        let qT = alloc([rows, nh, D], .f32), gT = alloc([rows, nh, D], .f32)
        let listT = alloc([rows, 512], .i32), uPackT = alloc([pairs, 1026], .i32), uCntT = alloc([pairs], .i32)
        let partO = alloc([rows, nh, maxSplits, D], .f32), partML = alloc([rows, nh, maxSplits, 2], .f32)
        let outRef = alloc([rows, nh, D], .f32), outUni = alloc([rows, nh, D], .f32)

        var rng = seed
        func nextF() -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: rng) >> 40) / Float(1 << 23)
        }
        let qPtr = reg.pointer.advanced(by: qT.offset).assumingMemoryBound(to: Float.self)
        let gPtr = reg.pointer.advanced(by: gT.offset).assumingMemoryBound(to: Float.self)
        for i in 0..<(rows * nh * D) { qPtr[i] = nextF() * 0.5; gPtr[i] = nextF() * 0.4 }
        let lists = Self.makeLists(rows: rows, pos0: pos0, overlap: overlap, seed: seed ^ 0x55AA)
        let lPtr = reg.pointer.advanced(by: listT.offset).assumingMemoryBound(to: Int32.self)
        var activeBlocks = Set<Int>()
        for r in 0..<rows {
            for k in 0..<512 { lPtr[r * 512 + k] = lists[r][k]; activeBlocks.insert(Int(lists[r][k])) }
            activeBlocks.insert((pos0 + r + 1) / 4)
        }
        Self.fillSyntheticKV(
            reg: reg, kvMode: kvMode, kT: kT, vT: vT, kmT: kmT, vmT: vmT,
            activeBlocks: activeBlocks, kvCap: kvCap, nkv: nkv, D: D, rng: &rng
        )

        guard let (cb1, enc1) = hal.begin() else { return XCTFail("begin ref failed") }
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc1, hal: hal, q: qT, k: kT, v: vT, gate: gT, list: listT, out: outRef,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: kvMode,
            kMeta: kmT, vMeta: vmT, splitPartO: partO, splitPartML: partML, maxSplits: maxSplits
        )
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)

        guard let (cb2, enc2) = hal.begin() else { return XCTFail("begin union failed") }
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc2, hal: hal, q: qT, k: kT, v: vT, gate: gT, list: listT, out: outUni,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: kvMode,
            kMeta: kmT, vMeta: vmT, splitPartO: partO, splitPartML: partML, maxSplits: maxSplits,
            unionPacked: uPackT, unionCnt: uCntT
        )
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)

        let refPtr = reg.pointer.advanced(by: outRef.offset).assumingMemoryBound(to: Float.self)
        let uniPtr = reg.pointer.advanced(by: outUni.offset).assumingMemoryBound(to: Float.self)
        var maxErr: Float = 0
        for i in 0..<(rows * nh * D) {
            maxErr = max(maxErr, abs(uniPtr[i] - refPtr[i]))
        }
        XCTAssertLessThan(maxErr, 1e-4, "NAX G=2 union parity failed mode=\(kvMode) rows=\(rows) pos0=\(pos0) maxErr=\(maxErr)")
    }

    func testUnionG2NAXVerifyParityAllKVModesAndBoundaries() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple10 NAX GPU")
        let hal = try Self.makeHal(qHeads: 16, kvHeads: 2)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Requires Metal 4 NAX hardware")
        for (i, mode) in [FNKVStorageMode.f32, .f16, .q8, .q4].enumerated() {
            try verifyUnionNAXParity(hal: hal, kvMode: mode, rows: 8, pos0: 16_386, overlap: 0.85, seed: 0xAA00 + UInt64(i))
        }
        // Odd row count + disjoint 0% overlap (tests empty-row splits & single-row tail pair).
        try verifyUnionNAXParity(hal: hal, kvMode: .q4, rows: 5, pos0: 16_386, overlap: 0.0, seed: 0xBB01)
        try verifyUnionNAXParity(hal: hal, kvMode: .q4, rows: 2, pos0: 16_387, overlap: 0.95, seed: 0xBB02)
    }

    func testUnionG2NAXVerifyBeyond1MOffset() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple10 NAX GPU")
        let hal = try Self.makeHal(qHeads: 8, kvHeads: 1)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Requires Metal 4 NAX hardware")
        try verifyUnionNAXParity(hal: hal, kvMode: .q4, rows: 4, pos0: 1_050_002, overlap: 0.85, seed: 0xCC01)
    }
}
