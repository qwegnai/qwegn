// QWLSASparseDecodeGQA16Tests.swift — Parity tests for LSA sparse decode at GQA ratio 16.
import XCTest
import Metal
import Foundation
@testable import QWAttn
import QWCore
import QWHAL
import QWAlloc
import QWKV
import QWQuant

final class QWLSASparseDecodeGQA16Tests: XCTestCase {
    private func assertSparseDecodeGQA16MatchesDense(headDim: Int, kvMode: QWKVMode) throws {
        let cfg: [String: Any] = [
            "model_type": "llama",
            "hidden_size": 16 * headDim,
            "num_hidden_layers": 1,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": headDim,
            "intermediate_size": 512,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "eos_token_id": 2,
            "vocab_size": 64,
        ]
        let geometry = QWModelGeometry(descriptor: try QWModelDescriptor.decode(
            configJSON: try JSONSerialization.data(withJSONObject: cfg)))
        let hal = try QWHal(geometry: geometry)
        let C = 96
        let (cache, _, partials) = try AttnTestFixtures.makeDecodeEnv(
            hal: hal, geometry: geometry, layers: [0], mode: kvMode, tokensCeiling: C + 16)
        let seq = try cache.allocate(promptTokens: C + 1)

        let kvRow = geometry.kvChannels
        var kAll = [UInt16](repeating: 0, count: (C + 1) * kvRow)
        var vAll = [UInt16](repeating: 0, count: (C + 1) * kvRow)
        for t in 0..<(C + 1) {
            for d in 0..<kvRow {
                let s0 = Float(((t &* 17 &+ d &* 13) % 97) - 48) * 0.02
                let s1 = Float(((t &* 31 &+ d &* 7) % 89) - 44) * 0.02
                kAll[t * kvRow + d] = Float16(d == 0 ? 1.5 + Float(t) * 0.03 : s0).bitPattern
                vAll[t * kvRow + d] = Float16(s1).bitPattern
            }
        }
        var qgate = [UInt16](repeating: 0, count: geometry.qProjOut)
        for h in 0..<geometry.qHeads {
            for d in 0..<geometry.headDim {
                let v = Float(((h &* 23 &+ d &* 11) % 61) - 30) * 0.02
                qgate[h * geometry.headDim + d] = Float16(d == 0 ? 1.0 : v).bitPattern
            }
        }
        try cache.append(seq, positions: 0..<C, layer: 0, kind: .k, src: Array(kAll[0..<(C * kvRow)]))
        try cache.append(seq, positions: 0..<C, layer: 0, kind: .v, src: Array(vAll[0..<(C * kvRow)]))
        let views = try cache.layerViews(seq, layer: 0)

        let knew = Array(kAll[(C * kvRow)..<((C + 1) * kvRow)])
        let vnew = Array(vAll[(C * kvRow)..<((C + 1) * kvRow)])
        let qTV = QWAttnDecodeTests.tv(QWAttnPagedPrefillTests.buf(qgate), qgate.count)
        let knTV = QWAttnDecodeTests.tv(QWAttnPagedPrefillTests.buf(knew), knew.count)
        let vnTV = QWAttnDecodeTests.tv(QWAttnPagedPrefillTests.buf(vnew), vnew.count)

        let outDenseBuf = hal.device.makeBuffer(length: geometry.qChannels * 2, options: .storageModeShared)!
        let outSparseBuf = hal.device.makeBuffer(length: geometry.qChannels * 2, options: .storageModeShared)!
        let outDenseTV = QWAttnDecodeTests.tv(outDenseBuf, geometry.qChannels)
        let outSparseTV = QWAttnDecodeTests.tv(outSparseBuf, geometry.qChannels)

        let totalBlocks = (C + 1) / 4
        let blockListArr = (0..<totalBlocks).map { Int32($0) }
        var blockCountVal = UInt32(totalBlocks)
        let listBuf = hal.device.makeBuffer(bytes: blockListArr, length: max(16, blockListArr.count * 4), options: .storageModeShared)!
        let countBuf = hal.device.makeBuffer(bytes: &blockCountVal, length: 16, options: .storageModeShared)!
        let listTV = QWTensorValue(region: QWMRegion(buffer: listBuf, base: 0, length: listBuf.length),
                                   offset: 0, shape: QWTensorShape([totalBlocks], .i32))
        let countTV = QWTensorValue(region: QWMRegion(buffer: countBuf, base: 0, length: 4),
                                    offset: 0, shape: QWTensorShape([1], .i32))

        let dec = try QWAttnDecode(hal: hal, kvMode: kvMode, geometry: geometry)
        for splits in [1, 2] {
            guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
            try dec.encode(enc, qgate: qTV, kv: views, knew: knTV, vnew: vnTV,
                           partials: partials, out: outDenseTV, C: C, splits: splits)
            enc.memoryBarrier(scope: .buffers)
            try dec.encodeSparse(enc, qgate: qTV, kv: views, knew: knTV, vnew: vnTV,
                                 partials: partials, out: outSparseTV,
                                 blockList: listTV, blockCount: countTV,
                                 C: C, splits: splits, listStride: totalBlocks)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let denseF = QWAttnDecodeTests.readF(QWAttnDecodeTests.u16row(outDenseBuf, byteOffset: 0, geometry.qChannels))
            let sparseF = QWAttnDecodeTests.readF(QWAttnDecodeTests.u16row(outSparseBuf, byteOffset: 0, geometry.qChannels))
            var maxDiff: Float = 0
            for i in 0..<denseF.count {
                maxDiff = max(maxDiff, abs(denseF[i] - sparseF[i]))
            }
            let limit: Float = switch kvMode {
            case .f16: 1e-4
            case .q8: 5e-4
            case .q4: 2e-3
            }
            XCTAssertLessThan(maxDiff, limit, "GQA=16 sparse decode must match dense (hd=\(headDim), kv=\(kvMode), splits=\(splits))")
        }
    }

    func testSparseDecodeMatchesDenseAtGQA16AcrossModes() throws {
        try XCTSkipUnless(MTLCreateSystemDefaultDevice() != nil, "Requires Metal device")
        for hd in [128, 256] {
            for mode in [QWKVMode.f16, .q8, .q4] {
                try assertSparseDecodeGQA16MatchesDense(headDim: hd, kvMode: mode)
            }
        }
    }
}
