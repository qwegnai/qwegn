// QWAttnWave4PerfParityTests.swift — Wave 4 attention, SinkRel MMA sparse, and KV delta-zeroing tests.
import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWHAL
@testable import QWKV
import QWQuant

final class QWAttnWave4PerfParityTests: XCTestCase {
    private static let hal: QWHal = { try! QWHal(geometry: .qwen38_27b) }()

    private static func orderedF16Bits(_ value: Float) -> Int {
        let bits = Float16(value).bitPattern
        return bits & 0x8000 == 0 ? 0x8000 + Int(bits) : 0x8000 - Int(bits & 0x7FFF)
    }

    private static func bf16Tensor(_ hal: QWHal, _ vals: [Float]? = nil, dims: [Int]) -> QWTensorValue {
        let count = dims.reduce(1, *)
        let bytes = max(16, count * 2)
        let buf = hal.device.makeBuffer(length: bytes, options: .storageModeShared)!
        memset(buf.contents(), 0, bytes)
        if let vals {
            vals.map(QWBF16.fromFloatRNE).withUnsafeBytes { raw in
                if let src = raw.baseAddress, !raw.isEmpty { buf.contents().copyMemory(from: src, byteCount: raw.count) }
            }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: bytes), offset: 0, shape: QWTensorShape(dims, .bf16))
    }

    private static func readBF16(_ tv: QWTensorValue, count: Int) -> [Float] {
        let ptr = tv.region.buffer.contents().advanced(by: tv.region.base + tv.offset).assumingMemoryBound(to: UInt16.self)
        return (0..<count).map { Float(bitPattern: UInt32(ptr[$0]) << 16) }
    }

    private static func synthBF16(_ count: Int, seed: UInt64, scale: Double) -> [Float] {
        var rng = AttnTestFixtures.SplitMix64(state: seed)
        return (0..<count).map { _ in Float(bitPattern: UInt32(QWBF16.fromFloatRNE(rng.nextSigned(scale))) << 16) }
    }

    func testSharedPrefixStrideMismatchSubBatchingIsZeroULP() throws {
        // Covers stride-transition runs, mixed len==1/len>=2, and splits==1 (all len==1) paths.
        for (pos, T, splits) in [(252, 8, 8), (255, 6, 8), (510, 5, 8), (30, 4, 1)] {
            let q = QWAttnDecodeBatchedTests.synthRows(
                n: T, seed: 0x4A01 &+ UInt64(pos),
                qHeads: QWModelGeometry.qwen38_27b.qHeads,
                headDim: QWModelGeometry.qwen38_27b.headDim
            )
            let k = QWAttnDecodeBatchedTests.synthKV(n: T, seed: 0x4B02 &+ UInt64(pos))
            let v = QWAttnDecodeBatchedTests.synthV(n: T, seed: 0x4C03 &+ UInt64(pos))
            let ref = try QWAttnDecodeBatchedTests.runPerToken(
                pos: pos, T: T, qgate: q, knew: k, vnew: v, splits: splits
            )
            let got = try QWAttnDecodeBatchedTests.runBatched(
                pos: pos, T: T, qgate: q, knew: k, vnew: v, splits: splits, sharedPrefix: true
            )
            var worstULP = 0
            for i in 0..<min(got.count, ref.count) {
                worstULP = max(worstULP, abs(Self.orderedF16Bits(got[i]) - Self.orderedF16Bits(ref[i])))
            }
            XCTAssertEqual(worstULP, 0, "stride-mismatch sub-batching must stay 0-ULP at pos=\(pos) T=\(T) splits=\(splits)")
        }
    }

    func testKVCacheUploadSlotDeltaZeroingOnShrink() throws {
        let geom = QWModelGeometry.qwen38_27b
        let pageBytes = QWKVCache.pageBytes(mode: .f16, geometry: geom)
        let poolBytes = pageBytes * 8 * 2
        let tables = QWKVCache.tableSlotBytes * 2 * 1 * QWKVCache.maxSeqs
        let arena = try QWArena(hal: Self.hal, weights: 0, activations: 0, kv: poolBytes + tables, gdnStates: 0)
        let cache = try QWKVCache(hal: Self.hal, arena: arena, layers: [0], mode: .f16, geometry: geom)
        let handle = try cache.allocate(promptTokens: 768)
        cache.markWritten(handle, upTo: 768)
        let viewBefore = try cache.layerViews(handle, layer: 0)
        XCTAssertEqual(viewBefore.k.table.shape.elementCount, 3)

        let rawPtr = cache.tableBuffer.contents()
            .advanced(by: cache.slotBase(handle.seq, 0, .k))
            .assumingMemoryBound(to: Int32.self)
        let p0 = rawPtr[0], p1 = rawPtr[1], p2 = rawPtr[2]
        XCTAssertGreaterThanOrEqual(p0, 0)
        XCTAssertGreaterThanOrEqual(p1, 0)
        XCTAssertGreaterThanOrEqual(p2, 0)

        try cache.rollback(handle, by: 512)
        XCTAssertEqual(rawPtr[0], p0)
        XCTAssertEqual(rawPtr[1], 0, "shrunk page-table slot entry 1 must be zeroed")
        XCTAssertEqual(rawPtr[2], 0, "shrunk page-table slot entry 2 must be zeroed")
        cache.finish(handle)
        XCTAssertEqual(rawPtr[0], 0, "freed slot entry 0 must be zeroed")
    }

    func testSinkRelMMASparseRowIndexedTiled32MatchesDense() throws {
        let cfgDict: [String: Any] = [
            "model_type": "qwen3", "hidden_size": 12 * 128, "num_hidden_layers": 1,
            "num_attention_heads": 12, "num_key_value_heads": 4, "head_dim": 128,
            "intermediate_size": 512, "max_position_embeddings": 8192, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "eos_token_id": 2, "vocab_size": 128,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfgDict))
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires simdgroup MMA device")
        let attn = try QWAttnSinkRel(hal: hal)
        let nH = 12, nKV = 4, headDim = 128, T = 65, posOffset = 35, dRel = 16, relExtent = 48
        let kvLen = posOffset + T, totalBlocks = (kvLen + 3) / 4, listStride = 32
        let srCfg = QWSinkRelConfig(
            nH: nH, nKV: nKV, headDim: headDim, dRel: dRel, relExtent: relExtent,
            hasSink: true, hasRelBias: true, hasOutGate: true, kvMode: .f16
        )
        let qTV = Self.bf16Tensor(hal, Self.synthBF16(T * nH * headDim, seed: 0x5101, scale: 1.2), dims: [T, nH, headDim])
        let rTV = Self.bf16Tensor(hal, Self.synthBF16(T * nH * dRel, seed: 0x5102, scale: 1.0), dims: [T, nH, dRel])
        let rpTV = Self.bf16Tensor(hal, Self.synthBF16(dRel * relExtent, seed: 0x5103, scale: 0.25), dims: [dRel, relExtent])
        let sTV = Self.bf16Tensor(hal, Self.synthBF16(T * nH, seed: 0x5104, scale: 1.0), dims: [T, nH])
        let gTV = Self.bf16Tensor(hal, Self.synthBF16(T * nH * headDim, seed: 0x5105, scale: 1.2), dims: [T, nH, headDim])
        let kv = AttnTestFixtures.buildSinkRelKVCache(
            hal: hal, mode: .f16,
            kRaw: Self.synthBF16(kvLen * nKV * headDim, seed: 0x5106, scale: 1.2),
            vRaw: Self.synthBF16(kvLen * nKV * headDim, seed: 0x5107, scale: 0.8),
            totalTokens: kvLen, ringCap: kvLen, slidingWindow: 0, nKV: nKV, headDim: headDim
        ).kv
        // Populate ONLY tiled32 end rows (31, 63, T-1 = 64) to match live LSA tiled32 output.
        var list = [Int32](repeating: 0, count: T * listStride)
        var counts = [Int32](repeating: 0, count: T)
        for row in [31, 63, T - 1] {
            counts[row] = Int32(totalBlocks)
            for b in 0..<totalBlocks { list[row * listStride + b] = Int32(b) }
        }
        let listBuf = hal.device.makeBuffer(bytes: list, length: list.count * 4, options: .storageModeShared)!
        let cntBuf = hal.device.makeBuffer(bytes: counts, length: counts.count * 4, options: .storageModeShared)!
        let listTV = QWTensorValue(region: QWMRegion(buffer: listBuf, base: 0, length: listBuf.length), offset: 0, shape: QWTensorShape([T, listStride], .i32))
        let cntTV = QWTensorValue(region: QWMRegion(buffer: cntBuf, base: 0, length: cntBuf.length), offset: 0, shape: QWTensorShape([T], .i32))
        let denseOut = Self.bf16Tensor(hal, dims: [T, nH, headDim])
        let sparseOut = Self.bf16Tensor(hal, dims: [T, nH, headDim])
        let mma2SGOut = Self.bf16Tensor(hal, dims: [T, nH, headDim])
        let mma1SGOut = Self.bf16Tensor(hal, dims: [T, nH, headDim])
        let mmaPSO = try hal.pipeline("qwg_attn_prefill_sink_rel_sparse_mma_f16")
        let gqa = nH / nKV
        var params = attn.makeMetalParams(
            config: srCfg, T: T, posOffset: posOffset, kvLen: kvLen, ringCap: kv.ringCap, splits: 1
        )
        var spMeta: (UInt32, UInt32, UInt32, UInt32) = (UInt32(listStride), 1, 0, 0)
        func encodeDirectMMA(_ enc: any MTLComputeCommandEncoder, twoSG: Bool, out: QWTensorValue) {
            let tileRows = twoSG ? 16 : 8
            enc.setComputePipelineState(mmaPSO)
            qTV.bind(enc, index: 0); attn.bindOptionalTensor(rTV, active: true, enc: enc, index: 1)
            attn.bindOptionalTensor(rpTV, active: true, enc: enc, index: 2)
            attn.bindOptionalTensor(sTV, active: true, enc: enc, index: 3)
            attn.bindOptionalTensor(gTV, active: true, enc: enc, index: 4)
            enc.setBuffer(kv.kCache.buffer, offset: kv.kCache.base, index: 5)
            enc.setBuffer(kv.vCache.buffer, offset: kv.vCache.base, index: 6)
            attn.bindMetaRegion(kv.kMeta, enc: enc, index: 7); attn.bindMetaRegion(kv.vMeta, enc: enc, index: 8)
            out.bind(enc, index: 9); enc.setBytes(&params, length: MemoryLayout.stride(ofValue: params), index: 10)
            listTV.bind(enc, index: 11); cntTV.bind(enc, index: 12)
            enc.setBytes(&spMeta, length: MemoryLayout.stride(ofValue: spMeta), index: 13)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (T + tileRows - 1) / tileRows, height: nKV, depth: 1),
                threadsPerThreadgroup: MTLSize(width: (twoSG ? 64 : 32) * gqa, height: 1, depth: 1),
                pipeline: mmaPSO
            )
        }

        guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin failed"); return }
        try attn.encodePrefill(enc, config: srCfg, q: qTV, r: rTV, relProj: rpTV, sink: sTV, gate: gTV, kv: kv, out: denseOut, T: T, posOffset: posOffset)
        enc.memoryBarrier(scope: .buffers)
        try attn.encodePrefillSparse(
            enc, config: srCfg, q: qTV, r: rTV, relProj: rpTV, sink: sTV, gate: gTV, kv: kv, out: sparseOut,
            blockList: listTV, blockCount: cntTV, listStride: listStride, T: T, posOffset: posOffset,
            perTileBlockList: false
        )
        encodeDirectMMA(enc, twoSG: true, out: mma2SGOut)
        encodeDirectMMA(enc, twoSG: false, out: mma1SGOut)
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let ref = Self.readBF16(denseOut, count: T * nH * headDim)
        for (label, outTV) in [("dispatch", sparseOut), ("mma-2sg", mma2SGOut), ("mma-1sg", mma1SGOut)] {
            let got = Self.readBF16(outTV, count: T * nH * headDim)
            var worst: Float = 0
            for i in 0..<ref.count { worst = max(worst, abs(got[i] - ref[i])) }
            XCTAssertLessThanOrEqual(worst, 1.5e-2, "\(label) rowIndexed tiled32 sparse must match dense")
        }
    }
}
