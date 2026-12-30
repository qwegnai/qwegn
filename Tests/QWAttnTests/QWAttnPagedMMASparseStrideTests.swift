// QWAttnPagedMMASparseStrideTests.swift — Regression tests for M1-M4 sparse paged-GQA MMA LSA rowStep=32 indexing.
import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWHAL
import QWKV
import QWQuant

final class QWAttnPagedMMASparseStrideTests: XCTestCase {
    private struct RNG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &+ 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
        mutating func nextSigned(_ scale: Float = 1.0) -> Float {
            let u = Float(next() >> 11) * (1.0 / 9007199254740992.0)
            return (u * 2.0 - 1.0) * scale
        }
    }

    override func setUpWithError() throws {
        try XCTSkipIf(
            MTLCreateSystemDefaultDevice() == nil || ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true",
            "Metal GPU required"
        )
    }

    private func makeF16Buf(_ device: any MTLDevice, _ vals: [Float]) throws -> any MTLBuffer {
        let bits = vals.map { QWQuant.f32tof16Bits($0) }
        let buf = try XCTUnwrap(device.makeBuffer(length: max(16, bits.count * 2), options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            bits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, !raw.isEmpty { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        return buf
    }

    private func makeInt32Buf(_ device: any MTLDevice, _ vals: [Int32]) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(device.makeBuffer(length: max(16, vals.count * 4), options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, !raw.isEmpty { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        return buf
    }

    private func readF16(_ buf: any MTLBuffer, count: Int) -> [Float] {
        let ptr = buf.contents().assumingMemoryBound(to: UInt16.self)
        return withExtendedLifetime(buf) {
            (0..<count).map { QWQuant.f16tof32Bits(ptr[$0]) }
        }
    }

    private func makeStdGeometry(qHeads: Int = 8, kvHeads: Int = 2, headDim: Int = 128) throws -> QWModelGeometry {
        let cfg: [String: Any] = [
            "model_type": "qwen3", "hidden_size": qHeads * headDim, "num_hidden_layers": 1,
            "num_attention_heads": qHeads, "num_key_value_heads": kvHeads, "head_dim": headDim,
            "intermediate_size": 512, "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "eos_token_id": 2, "vocab_size": 128,
        ]
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg)))
    }

    private func cpuSparseRef(
        qVals: [Float], kVals: [Float], vVals: [Float],
        pos: Int, T: Int, tileRows: Int, qH: Int, kvH: Int, hd: Int,
        rowBlocks: [Int: [Int]]
    ) -> [Float] {
        let gqa = qH / kvH
        let scale = 1.0 / Double(hd).squareRoot()
        var out = [Float](repeating: 0, count: T * qH * hd)
        for t in 0..<T {
            let tile0 = (t / tileRows) * tileRows
            let qRef = min(tile0 | 31, T - 1)
            let kEnd = pos + min(tile0 + tileRows, T)
            let complete = kEnd >> 2
            var keys: [Int] = []
            for b in rowBlocks[qRef] ?? [] where b < complete {
                keys += [b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3]
            }
            for j in (complete * 4)..<kEnd { keys.append(j) }
            let absR = pos + t
            let vis = keys.filter { $0 <= absR && $0 < pos + T }
            for head in 0..<qH {
                let kvh = head / gqa
                let qOff = (t * qH + head) * hd
                var scores = [Double](repeating: 0, count: vis.count)
                var mx = -Double.greatestFiniteMagnitude
                for (i, j) in vis.enumerated() {
                    var dot = 0.0
                    let kOff = (j * kvH + kvh) * hd
                    for d in 0..<hd { dot += Double(qVals[qOff + d]) * Double(kVals[kOff + d]) }
                    let s = dot * scale
                    scores[i] = s
                    if s > mx { mx = s }
                }
                let w = scores.map { exp($0 - mx) }
                let l = w.reduce(0, +)
                for (i, j) in vis.enumerated() {
                    let vOff = (j * kvH + kvh) * hd
                    let p = Float(w[i] / l)
                    for d in 0..<hd { out[qOff + d] += p * vVals[vOff + d] }
                }
            }
        }
        return out
    }

    func testSparsePagedMMAReadsRowStep32BlockListAcrossBothTileWidths() throws {
        var rng = RNG(state: 0xC1_32_16_08)
        let geom = try makeStdGeometry(qHeads: 8, kvHeads: 2, headDim: 128)
        let hal = try QWHal(geometry: geom, weightBasis: .standard)
        let pos = 32, T = 64, ceiling = pos + T + 64
        let qH = geom.qHeads, kvH = geom.kvHeads, hd = geom.headDim, gqa = qH / kvH

        let qVals = (0..<(T * qH * hd)).map { _ in Float(Float16(rng.nextSigned(0.3))) }
        let kVals = (0..<(pos + T) * kvH * hd).map { _ in Float(Float16(rng.nextSigned(0.3))) }
        let vVals = (0..<(pos + T) * kvH * hd).map { _ in Float(Float16(rng.nextSigned(0.35))) }
        let qBuf = try makeF16Buf(hal.device, qVals)
        let qTV = QWTensorValue(region: QWMRegion(buffer: qBuf, base: 0, length: qBuf.length),
                                offset: 0, shape: QWTensorShape([T * qH * hd], .f16))

        let pageBytes = QWKVCache.pageBytes(mode: .f16, geometry: geom)
        let tables = QWKVCache.tableSlotBytes * 2 * QWKVCache.maxSeqs
        let arena = try QWArena(hal: hal, weights: 0, activations: 0, kv: pageBytes * 4 + tables, gdnStates: 4096)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .f16, geometry: geom)
        let h = try cache.allocate(promptTokens: ceiling)
        try cache.append(h, positions: 0..<(pos + T), layer: 0, kind: .k, src: kVals.map { QWQuant.f32tof16Bits($0) })
        try cache.append(h, positions: 0..<(pos + T), layer: 0, kind: .v, src: vVals.map { QWQuant.f32tof16Bits($0) })
        let views = try cache.layerViews(h, layer: 0)

        // Populate ONLY rowStep=32 sentinel rows (31 and 63) exactly as qwlsa_select.metal does;
        // rows 0..30 and 32..62 remain zeroed (blockCount = 0) to catch any sub-32 qRef indexing bug.
        let listStride = 24
        var listArr = [Int32](repeating: 0, count: T * listStride)
        var cntArr = [Int32](repeating: 0, count: T)
        let row31Blocks = [0, 2, 4, 6, 8, 10, 12, 13, 14, 15]
        let row63Blocks = [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 22, 23]
        for (i, b) in row31Blocks.enumerated() { listArr[31 * listStride + i] = Int32(b) }
        cntArr[31] = Int32(row31Blocks.count)
        for (i, b) in row63Blocks.enumerated() { listArr[63 * listStride + i] = Int32(b) }
        cntArr[63] = Int32(row63Blocks.count)

        let listBuf = try makeInt32Buf(hal.device, listArr)
        let cntBuf = try makeInt32Buf(hal.device, cntArr)
        let listTV = QWTensorValue(region: QWMRegion(buffer: listBuf, base: 0, length: listBuf.length),
                                   offset: 0, shape: QWTensorShape([T * listStride], .i32))
        let cntTV = QWTensorValue(region: QWMRegion(buffer: cntBuf, base: 0, length: cntBuf.length),
                                  offset: 0, shape: QWTensorShape([T], .i32))
        let spPSO = try hal.pipeline("qwg_attn_prefill_paged_mma_sparse_pair_hd128")

        for (tileRows, tgThreads) in [(16, 64 * gqa), (8, 32 * gqa)] {
            let outBuf = try makeF16Buf(hal.device, [Float](repeating: 0, count: T * qH * hd))
            let outTV = QWTensorValue(region: QWMRegion(buffer: outBuf, base: 0, length: outBuf.length),
                                      offset: 0, shape: QWTensorShape([T * qH * hd], .f16))
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(spPSO)
            qTV.bind(enc, index: 0)
            enc.setBuffer(views.k.pool.buffer, offset: views.k.pool.base, index: 1)
            enc.setBuffer(views.v.pool.buffer, offset: views.v.pool.base, index: 2)
            views.k.table.bind(enc, index: 3)
            views.v.table.bind(enc, index: 4)
            outTV.bind(enc, index: 5)
            var posU = UInt32(pos), tU = UInt32(T), strU = UInt32(listStride)
            enc.setBytes(&posU, length: 4, index: 6)
            enc.setBytes(&tU, length: 4, index: 7)
            listTV.bind(enc, index: 8)
            cntTV.bind(enc, index: 9)
            enc.setBytes(&strU, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: kvH * ((T + tileRows - 1) / tileRows), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: tgThreads, height: 1, depth: 1))
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let got = readF16(outBuf, count: T * qH * hd)
            let ref = cpuSparseRef(
                qVals: qVals, kVals: kVals, vVals: vVals, pos: pos, T: T,
                tileRows: tileRows, qH: qH, kvH: kvH, hd: hd,
                rowBlocks: [31: row31Blocks, 63: row63Blocks]
            )
            var maxErr: Float = 0
            for i in 0..<got.count { maxErr = max(maxErr, abs(got[i] - ref[i])) }
            XCTAssertLessThan(maxErr, 1.5e-2, "tileRows=\(tileRows) rowStep=32 sparse paged MMA err=\(maxErr)")
        }
    }
}
