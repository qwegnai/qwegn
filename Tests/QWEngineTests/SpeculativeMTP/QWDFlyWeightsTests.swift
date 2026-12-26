// QWDFlyWeightsTests.swift — Validates DFly2.1 session snapshot layout (320 KiB/session).
import Foundation
import Metal
import QWAlloc
import QWCore
import QWKV
import XCTest
@testable import QWEngine

final class QWDFlyWeightsTests: XCTestCase {
    func testDFlySessionSnapshotExact320KiBAndRoundTrip() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal GPU")
        }
        let cfg = QWDFlyConfig(
            numLayers: 5,
            intermediateSize: 9216,
            blockSize: 8,
            maskTokenId: 120009,
            targetKVLayers: [25, 29, 33, 37, 41],
            targetIndexLayers: [25, 29, 33, 37, 41],
            targetIndexTopK: 2048
        )
        XCTAssertEqual(QWDFlySessionSlot.snapshotByteCount(config: cfg), 327_680)
        let slot = try QWDFlySessionSlot(device: device, config: cfg)
        XCTAssertEqual(slot.snapshotBytes, 5 * 8 * 2048 * 4)

        let slice = slot.layerSnapshotSlice(layer: 3, slot: 5)
        let ptr = slice.region.pointer.advanced(by: slice.offset).assumingMemoryBound(to: Int32.self)
        ptr[0] = 42
        ptr[2047] = 1337
        let cntPtr = slot.indexCounts.region.pointer.advanced(by: slot.indexCounts.offset).assumingMemoryBound(to: Int32.self)
        cntPtr[3 * 8 + 5] = 2048

        let saved = slot.snapshotData()
        slot.reset()
        XCTAssertEqual(ptr[0], 0)
        XCTAssertEqual(cntPtr[3 * 8 + 5], 0)
        XCTAssertTrue(slot.restoreSnapshot(saved))
        XCTAssertEqual(ptr[0], 42)
        XCTAssertEqual(ptr[2047], 1337)
        XCTAssertEqual(cntPtr[3 * 8 + 5], 2048)

        XCTAssertFalse(slot.restoreSnapshot(Data([0x01, 0x02])))
        slot.reset()
        XCTAssertEqual(ptr[0], 0)
        XCTAssertEqual(cntPtr[3 * 8 + 5], 0)
    }

    func testDFly21OracleParityAndGreedyIdentityAcrossKVModesIfConfigured() throws {
        guard let dirPath = ProcessInfo.processInfo.environment["QW_DFLY_ORACLE_DIR"], !dirPath.isEmpty else {
            return
        }
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal GPU")
        struct Ref: Decodable {
            let pack_dir: String
            let tokens: [Int]
            let drafts: [Int]
            let confs: [Float]
            let anchor: Int
            let target_h: [Float]
        }
        let ref = try JSONDecoder().decode(
            Ref.self, from: Data(contentsOf: URL(fileURLWithPath: dirPath).appendingPathComponent("oracle_ref.json")))

        // 1. Greedy token-stream bit-exact parity (d=0 vs DFly2.1 d=4) across f16 / q8 / q4 KV.
        for kvMode in [QWKVMode.f16, .q8, .q4] {
            let base = try QWEngineDriver(
                packPath: ref.pack_dir, maxTokens: 256, ropeRows: 256, kvMode: kvMode,
                mtpDrafts: 0, prefillChunkSize: 32)
            let sBase = try base.makeSession(promptTokens: ref.tokens.count)
            var baseOut: [Int] = []
            var nextTok = try base.prefill(sBase, tokens: ref.tokens, mode: nil)
            baseOut.append(nextTok)
            for _ in 0..<8 {
                nextTok = try base.decodeStep(sBase, token: nextTok)
                baseOut.append(nextTok)
            }
            base.finishSession(sBase)

            let spec = try QWEngineDriver(
                packPath: ref.pack_dir, maxTokens: 256, ropeRows: 256, kvMode: kvMode,
                mtpDrafts: 4, mtpBackend: .dfly2, prefillChunkSize: 32)
            let sSpec = try spec.makeSession(promptTokens: ref.tokens.count)
            var specOut: [Int] = []
            let first = try spec.prefill(sSpec, tokens: ref.tokens, mode: nil)
            specOut.append(first)
            while specOut.count < baseOut.count {
                let round = try spec.prepareGreedyRound(sSpec, maxNew: baseOut.count - specOut.count, stopIDs: [])
                specOut.append(contentsOf: round.decision.tokens)
                try spec.commitPreparedVerification(sSpec, round: round, stochastic: false, permit: nil)
            }
            spec.finishSession(sSpec)
            XCTAssertEqual(specOut, baseOut, "DFly2.1 greedy parity mismatch on kvMode=\(kvMode)")
        }

        // 2. Direct QWDFlyDrafter draft/confidence oracle check on f16 KV.
        let drv = try QWEngineDriver(
            packPath: ref.pack_dir, maxTokens: 256, ropeRows: 256, kvMode: .f16,
            mtpDrafts: 7, mtpBackend: .dfly2, prefillChunkSize: 32)
        let dfly = try XCTUnwrap(drv.dflyDrafter)
        let sess = try drv.makeSession(promptTokens: ref.tokens.count)
        defer { drv.finishSession(sess) }
        _ = try drv.prefill(sess, tokens: ref.tokens, mode: nil)
        let hBuf = try XCTUnwrap(drv.hal.device.makeBuffer(length: ref.target_h.count * 2, options: .storageModeShared))
        let hPtr = hBuf.contents().bindMemory(to: Float16.self, capacity: ref.target_h.count)
        for i in 0..<ref.target_h.count { hPtr[i] = Float16(ref.target_h[i]) }
        let hVal = QWTensorValue(region: QWMRegion(buffer: hBuf, base: 0, length: hBuf.length),
                                 offset: 0, shape: QWTensorShape([ref.target_h.count], .f16))
        let slot = try XCTUnwrap(sess.dflySlot)
        let got = try dfly.encodePropose(
            driver: drv, session: sess, slot: slot,
            anchorToken: ref.anchor, targetHidden: hVal, pos0: ref.tokens.count, draftCount: 7)
        XCTAssertEqual(got.confidences.count, ref.confs.count)
        XCTAssertEqual(got.drafts, ref.drafts, "DFly2.1 draft mismatch (got=\(got.drafts), ref=\(ref.drafts))")
        let maxConfDiff = zip(got.confidences, ref.confs).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        XCTAssertLessThan(maxConfDiff, 5e-3, "DFly2.1 conf maxDiff=\(maxConfDiff) (got=\(got.drafts), ref=\(ref.drafts))")
    }
}
