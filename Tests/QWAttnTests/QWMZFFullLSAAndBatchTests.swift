// QWMZFFullLSAAndBatchTests.swift — Tests for per-session QWLSAOperator.SessionState
// long-context B=2 batched sparse decode parity and MLA SessionState coarseCSR allocation.
import XCTest
import Metal
@testable import QWAttn
import QWAlloc
import QWCore
import QWHAL

final class QWMZFFullLSAAndBatchTests: XCTestCase {
    private func makeGQA2Geometry() throws -> QWModelGeometry {
        let json = """
        {
          "model_type": "qwen3",
          "vocab_size": 1024,
          "hidden_size": 512,
          "num_hidden_layers": 2,
          "num_attention_heads": 8,
          "num_key_value_heads": 2,
          "head_dim": 128,
          "intermediate_size": 1024,
          "max_position_embeddings": 16384,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "eos_token_id": 2
        }
        """
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: Data(json.utf8)))
    }

    private func fillDeterministicHalfs(_ tensor: QWTensorValue, seed: Int) {
        let ptr = tensor.region.pointer.advanced(by: tensor.offset).assumingMemoryBound(to: UInt16.self)
        let n = tensor.shape.elementCount
        withExtendedLifetime(tensor.region.buffer) {
            for i in 0..<n {
                let x = sin(Float(seed * 97 + i * 13) * 0.017) * 0.75
                ptr[i] = Float16(x).bitPattern
            }
        }
    }

    func testLSABatchSessionStateMatchesSoloSparseSelectionBeyondDenseBypass() throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              !dev.name.localizedCaseInsensitiveContains("paravirtual") else {
            throw XCTSkip("Requires Apple Silicon Metal device")
        }
        let geom = try makeGQA2Geometry()
        let hal = try QWHal(geometry: geom)
        let cfg = QWLSAConfig(mode: .auto, budget: 512, explicitBudget: true, mzfMode: .polarNAX)
        let weights = [
            QWLSAOperator.LayerWeights(physicalLayer: 0, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true),
            QWLSAOperator.LayerWeights(physicalLayer: 1, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true),
        ]
        let soloOp = try QWLSAOperator(
            hal: hal, geometry: geom, config: cfg, layerWeights: weights,
            maxContext: 4096, maxPrefillChunk: 128, mzfMode: .polarNAX
        )
        let batchOp = try QWLSAOperator(
            hal: hal, geometry: geom, config: cfg, layerWeights: weights,
            maxContext: 4096, maxPrefillChunk: 128, mzfMode: .polarNAX
        )
        XCTAssertTrue(soloOp.isMultiHeadDirect)
        XCTAssertTrue(soloOp.usesPolarMHKeys)

        // Prefill 1,280 tokens (> denseBypassThreshold=1028 for budget=512) identically on soloOp.
        let prefillRows = 1280
        let qStride = geom.qProjOut
        let kStride = geom.kvChannels
        guard let ioBuf = hal.device.makeBuffer(length: (128 * (qStride + kStride) * 2) + 4096, options: .storageModeShared) else {
            XCTFail("alloc failed"); return
        }
        let ioReg = QWMRegion(buffer: ioBuf, base: 0, length: ioBuf.length)
        let qChunk = QWTensorValue(region: ioReg, offset: 0, shape: QWTensorShape([128, qStride], .f16))
        let kChunk = QWTensorValue(region: ioReg, offset: ((128 * qStride * 2 + 255) & ~255), shape: QWTensorShape([128, kStride], .f16))
        for base in stride(from: 0, to: prefillRows, by: 128) {
            fillDeterministicHalfs(qChunk, seed: base + 1)
            fillDeterministicHalfs(kChunk, seed: base + 17)
            guard let (cb, enc) = hal.begin() else { XCTFail("cb"); return }
            soloOp.encodeIndexAndCluster(enc, qgate: qChunk, kIn: kChunk, fullAttnLayer: 0, pos0: base, rows: 128, qMode: .none)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }

        // Capture full state at pos = 1,280 and restore into two independent SessionStates (slot 0 and slot 1).
        let snap1280 = soloOp.captureIndexerState(position: prefillRows, forceFull: true)
        let sess0 = try batchOp.makeSessionState(maxContext: 4096)
        let sess1 = try batchOp.makeSessionState(maxContext: 4096)
        XCTAssertTrue(batchOp.restoreIndexerState(snap1280, into: sess0, position: prefillRows))
        XCTAssertTrue(batchOp.restoreIndexerState(snap1280, into: sess1, position: prefillRows))
        XCTAssertEqual(batchOp.captureIndexerState(from: sess0, position: prefillRows), snap1280)

        // Advance 4 sparse decode steps on soloOp and on batchOp(sess0, sess1) — block selections must match bit-exact.
        let qRow = QWTensorValue(region: ioReg, offset: 0, shape: QWTensorShape([1, qStride], .f16))
        let kRow = QWTensorValue(region: ioReg, offset: kChunk.offset, shape: QWTensorShape([1, kStride], .f16))
        for step in 0..<4 {
            let pos = prefillRows + step
            fillDeterministicHalfs(qRow, seed: 5000 + step)
            fillDeterministicHalfs(kRow, seed: 7000 + step)
            guard let (cb1, enc1) = hal.begin() else { XCTFail("cb1"); return }
            soloOp.encodeIndexAndCluster(enc1, qgate: qRow, kIn: kRow, fullAttnLayer: 0, pos0: pos, rows: 1, qMode: .allRows)
            soloOp.encodeSelectBlocks(enc1, fullAttnLayer: 0, pos0: pos, rows: 1)
            hal.end(cb1, enc1)
            cb1.waitUntilCompleted()
            XCTAssertNil(cb1.error)

            guard let (cb2, enc2) = hal.begin() else { XCTFail("cb2"); return }
            let sel0 = batchOp.encodeBatchSlotIndexAndSelect(
                enc2, qgate: qRow, kIn: kRow, sessionState: sess0,
                fullAttnLayer: 0, pos0: pos, slotIndex: 0, isSparse: true)
            enc2.memoryBarrier(scope: .buffers)
            let sel1 = batchOp.encodeBatchSlotIndexAndSelect(
                enc2, qgate: qRow, kIn: kRow, sessionState: sess1,
                fullAttnLayer: 0, pos0: pos, slotIndex: 1, isSparse: true)
            hal.end(cb2, enc2)
            cb2.waitUntilCompleted()
            XCTAssertNil(cb2.error)

            let soloCnt = soloOp.blockCountScratch.region.pointer.advanced(by: soloOp.blockCountScratch.offset)
                .load(as: Int32.self)
            let b0Cnt = sel0.count.region.pointer.advanced(by: sel0.count.offset).load(as: Int32.self)
            let b1Cnt = sel1.count.region.pointer.advanced(by: sel1.count.offset).load(as: Int32.self)
            XCTAssertGreaterThan(soloCnt, 0)
            XCTAssertEqual(b0Cnt, soloCnt, "slot 0 count mismatch at pos=\(pos)")
            XCTAssertEqual(b1Cnt, soloCnt, "slot 1 count mismatch at pos=\(pos)")
            let soloPtr = soloOp.blockListScratch.region.pointer.advanced(by: soloOp.blockListScratch.offset)
                .assumingMemoryBound(to: Int32.self)
            let b0Ptr = sel0.list.region.pointer.advanced(by: sel0.list.offset).assumingMemoryBound(to: Int32.self)
            let b1Ptr = sel1.list.region.pointer.advanced(by: sel1.list.offset).assumingMemoryBound(to: Int32.self)
            for k in 0..<Int(soloCnt) {
                XCTAssertEqual(b0Ptr[k], soloPtr[k], "slot 0 block[\(k)] mismatch at pos=\(pos)")
                XCTAssertEqual(b1Ptr[k], soloPtr[k], "slot 1 block[\(k)] mismatch at pos=\(pos)")
            }
        }
        // Round-trip reclaim from SessionState back into soloOp must match byte-for-byte.
        let endPos = prefillRows + 4
        let soloEnd = soloOp.captureIndexerState(position: endPos, forceFull: true)
        let batchEnd = batchOp.captureIndexerState(from: sess0, position: endPos)
        XCTAssertEqual(batchEnd, soloEnd)
    }
}
