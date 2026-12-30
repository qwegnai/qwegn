// QWDFlyWeightsTests.swift — Validates DFly2.1 session snapshot layout (320 KiB/session).
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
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

    func testDFlyBlockAttnPolarKPeParityAcrossRankPaths() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal GPU") }
        let minCfg: [String: Any] = [
            "model_type": "qwen2", "vocab_size": 512, "hidden_size": 256,
            "intermediate_size": 512, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0, "eos_token_id": 2,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: minCfg))
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let pso = try hal.pipeline("qwg_dfly_mla_block_attn_f16")
        let B = 4, qH = 4, rope = 64, ctx = 32
        for kvRank in [512, 576] {
            let halfRank = kvRank / 2
            func mkF16(_ vals: [Float]) throws -> any MTLBuffer {
                let b = try XCTUnwrap(device.makeBuffer(length: max(256, vals.count * 2), options: .storageModeShared))
                let p = b.contents().bindMemory(to: Float16.self, capacity: vals.count)
                for i in 0..<vals.count { p[i] = Float16(vals[i]) }
                return b
            }
            let qAbs = try mkF16((0..<(B * qH * kvRank)).map { sin(Float($0 + 1) * 0.013) * 0.25 })
            let qRope = try mkF16((0..<(B * qH * rope)).map { cos(Float($0 + 2) * 0.037) * 0.4 })
            let kPool = try mkF16((0..<(256 * halfRank)).map { sin(Float($0 + 3) * 0.019) * 0.3 })
            let vPool = try mkF16((0..<(256 * halfRank)).map { cos(Float($0 + 5) * 0.021) * 0.3 })
            let tab = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
            tab.contents().bindMemory(to: Int32.self, capacity: 1)[0] = 0
            let kPeVals = (0..<(ctx * rope)).map { sin(Float($0 + 7) * 0.043) * 0.8 }
            let kPeFP16 = try mkF16(kPeVals)
            let scaleOff = ((ctx * 64 + 255) & ~255)
            let kPePolar = try XCTUnwrap(device.makeBuffer(length: scaleOff + 256, options: .storageModeShared))
            let i8Ptr = kPePolar.contents().assumingMemoryBound(to: Int8.self)
            let scPtr = kPePolar.contents().advanced(by: scaleOff).assumingMemoryBound(to: Float16.self)
            for row in 0..<ctx {
                var mx: Float = 0
                for r in 0..<rope { mx = max(mx, abs(kPeVals[row * rope + r])) }
                let sc = Float16(max(mx / 127.0, 6.103515625e-5))
                scPtr[row] = sc
                let inv = 1.0 / Float(sc)
                for r in 0..<rope {
                    let q = max(-127, min(127, Int((kPeVals[row * rope + r] * inv).rounded())))
                    i8Ptr[row * 64 + r] = Int8(q)
                }
            }
            let snap = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
            let cnt = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
            let sinks = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
            let dCKV = try mkF16((0..<(B * kvRank)).map { sin(Float($0 + 11) * 0.017) * 0.25 })
            let dKPe = try mkF16((0..<(B * rope)).map { cos(Float($0 + 13) * 0.029) * 0.35 })
            let outFP16 = try XCTUnwrap(device.makeBuffer(length: B * qH * kvRank * 2, options: .storageModeShared))
            let outPolar = try XCTUnwrap(device.makeBuffer(length: B * qH * kvRank * 2, options: .storageModeShared))

            func run(_ kPeBuf: any MTLBuffer, scaleByteOff: UInt32, dst: any MTLBuffer) throws {
                var ap = QWDFlyDrafter.BlockAttnParams(
                    B: UInt32(B), qHeads: UInt32(qH), kvLoraRank: UInt32(kvRank), ropeDim: UInt32(rope),
                    indexTopK: 2048, kPeRingMask: 0, hasSink: 0, denseCtxLen: UInt32(ctx),
                    scale: 1.0 / Float(192 + rope).squareRoot(), kPePolarScaleByteOff: scaleByteOff
                )
                let cb: any MTLCommandBuffer = try XCTUnwrap(hal.queue.makeCommandBuffer())
                let enc: any MTLComputeCommandEncoder = try XCTUnwrap(cb.makeComputeCommandEncoder())
                enc.setComputePipelineState(pso)
                enc.setBuffer(qAbs, offset: 0, index: 0); enc.setBuffer(qRope, offset: 0, index: 1)
                enc.setBuffer(kPool, offset: 0, index: 2); enc.setBuffer(vPool, offset: 0, index: 3)
                enc.setBuffer(tab, offset: 0, index: 4); enc.setBuffer(tab, offset: 0, index: 5)
                enc.setBuffer(kPeBuf, offset: 0, index: 6); enc.setBuffer(snap, offset: 0, index: 7)
                enc.setBuffer(cnt, offset: 0, index: 8); enc.setBuffer(sinks, offset: 0, index: 9)
                enc.setBuffer(dCKV, offset: 0, index: 10); enc.setBuffer(dKPe, offset: 0, index: 11)
                enc.setBuffer(dst, offset: 0, index: 12)
                enc.setBytes(&ap, length: MemoryLayout<QWDFlyDrafter.BlockAttnParams>.stride, index: 13)
                enc.dispatchThreadgroups(
                    MTLSize(width: qH, height: kvRank <= 512 ? ((B + 3) / 4) : B, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
            }
            try run(kPeFP16, scaleByteOff: 0, dst: outFP16)
            try run(kPePolar, scaleByteOff: UInt32(scaleOff), dst: outPolar)

            let p0 = outFP16.contents().bindMemory(to: Float16.self, capacity: B * qH * kvRank)
            let p1 = outPolar.contents().bindMemory(to: Float16.self, capacity: B * qH * kvRank)
            var maxDiff: Float = 0
            for i in 0..<(B * qH * kvRank) { maxDiff = max(maxDiff, abs(Float(p0[i]) - Float(p1[i]))) }
            XCTAssertLessThan(maxDiff, 5e-3, "DFly2.1 Polar kPe maxDiff=\(maxDiff) at kvRank=\(kvRank)")
        }
    }

    private func makeSplitKDFlyKVPool(
        device: any MTLDevice, mode: Int, pages: Int, halfRank: Int, seed: Int
    ) throws -> any MTLBuffer {
        let pageBytes: Int = (mode == 0) ? (256 * halfRank * 2)
            : (mode == 1 ? (256 * halfRank + 512) : (256 * (halfRank / 2) + 256 * max(1, halfRank / 128) * 4))
        let buf = try XCTUnwrap(device.makeBuffer(length: max(256, pages * pageBytes), options: .storageModeShared))
        let raw = buf.contents()
        memset(raw, 0, pages * pageBytes)
        for pg in 0..<pages {
            let pb = raw.advanced(by: pg * pageBytes)
            if mode == 0 {
                let p = pb.assumingMemoryBound(to: Float16.self)
                for i in 0..<(256 * halfRank) { p[i] = Float16(sin(Float((pg * 997 + i + seed) % 4096) * 0.017) * 0.35) }
            } else if mode == 1 {
                let q = pb.assumingMemoryBound(to: Int8.self)
                let sc = pb.advanced(by: 256 * halfRank).assumingMemoryBound(to: Float16.self)
                for r in 0..<256 {
                    sc[r] = Float16(0.008 + Float((pg + r + seed) % 7) * 0.002)
                    for c in 0..<halfRank { q[r * halfRank + c] = Int8(((pg * 13 + r * 7 + c * 3 + seed) % 181) - 90) }
                }
            } else {
                let nGroups = max(1, halfRank / 128)
                let pk = pb.assumingMemoryBound(to: UInt8.self)
                let sm = pb.advanced(by: 256 * (halfRank / 2)).assumingMemoryBound(to: Float16.self)
                for r in 0..<256 {
                    for g in 0..<nGroups {
                        sm[(r * nGroups + g) * 2] = Float16(0.05)
                        sm[(r * nGroups + g) * 2 + 1] = Float16(-0.375)
                    }
                    for c in 0..<(halfRank / 2) { pk[r * (halfRank / 2) + c] = UInt8(((pg * 17 + r * 5 + c * 3 + seed) & 0xFF)) }
                }
            }
        }
        return buf
    }

    private func runDFlySplitKParityCase(
        hal: QWHal, refPSO: any MTLComputePipelineState, splPSO: any MTLComputePipelineState,
        combPSO: any MTLComputePipelineState, kPool: any MTLBuffer, vPool: any MTLBuffer,
        tab: any MTLBuffer, kPeBuf: any MTLBuffer, snap: any MTLBuffer, cnt: any MTLBuffer,
        sinks: any MTLBuffer, B: Int, splits: Int, denseCtx: UInt32, scaleOff: UInt32,
        hasSink: UInt32, suffix: String
    ) throws {
        let dev = hal.device, qH = 4, kvRank = 512, rope = 64, snapCount = 512
        func mkF16(_ vals: [Float]) throws -> any MTLBuffer {
            let b = try XCTUnwrap(dev.makeBuffer(length: max(256, vals.count * 2), options: .storageModeShared))
            let p = b.contents().bindMemory(to: Float16.self, capacity: vals.count)
            for i in 0..<vals.count { p[i] = Float16(vals[i]) }
            return b
        }
        let qAbs = try mkF16((0..<(B * qH * kvRank)).map { sin(Float($0 + B) * 0.013) * 0.25 })
        let qRope = try mkF16((0..<(B * qH * rope)).map { cos(Float($0 + splits) * 0.029) * 0.35 })
        let dCKV = try mkF16((0..<(B * kvRank)).map { sin(Float($0 + 19) * 0.017) * 0.25 })
        let dKPe = try mkF16((0..<(B * rope)).map { cos(Float($0 + 23) * 0.023) * 0.30 })
        let partO = try XCTUnwrap(dev.makeBuffer(length: splits * B * qH * kvRank * 4, options: .storageModeShared))
        let partML = try XCTUnwrap(dev.makeBuffer(length: splits * B * qH * 8, options: .storageModeShared))
        let outRef = try XCTUnwrap(dev.makeBuffer(length: B * qH * kvRank * 2, options: .storageModeShared))
        let outSpl = try XCTUnwrap(dev.makeBuffer(length: B * qH * kvRank * 2, options: .storageModeShared))
        let scVal = 1.0 / Float(192 + rope).squareRoot()
        var ap = QWDFlyDrafter.BlockAttnParams(
            B: UInt32(B), qHeads: UInt32(qH), kvLoraRank: UInt32(kvRank), ropeDim: UInt32(rope),
            indexTopK: UInt32(snapCount), kPeRingMask: 0, hasSink: hasSink, denseCtxLen: denseCtx,
            scale: scVal, kPePolarScaleByteOff: scaleOff)
        var splP = QWDFlyDrafter.SplitAttnParams(
            B: UInt32(B), qHeads: UInt32(qH), kvLoraRank: UInt32(kvRank), ropeDim: UInt32(rope),
            indexTopK: UInt32(snapCount), kPeRingMask: 0, hasSink: hasSink, denseCtxLen: denseCtx,
            scale: scVal, kPePolarScaleByteOff: scaleOff, splits: UInt32(splits))
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(refPSO)
        enc.setBuffer(qAbs, offset: 0, index: 0); enc.setBuffer(qRope, offset: 0, index: 1)
        enc.setBuffer(kPool, offset: 0, index: 2); enc.setBuffer(vPool, offset: 0, index: 3)
        enc.setBuffer(tab, offset: 0, index: 4); enc.setBuffer(tab, offset: 0, index: 5)
        enc.setBuffer(kPeBuf, offset: 0, index: 6); enc.setBuffer(snap, offset: 0, index: 7)
        enc.setBuffer(cnt, offset: 0, index: 8); enc.setBuffer(sinks, offset: 0, index: 9)
        enc.setBuffer(dCKV, offset: 0, index: 10); enc.setBuffer(dKPe, offset: 0, index: 11)
        enc.setBuffer(outRef, offset: 0, index: 12)
        enc.setBytes(&ap, length: MemoryLayout<QWDFlyDrafter.BlockAttnParams>.stride, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: qH, height: (B + 3) / 4, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(splPSO)
        enc.setBuffer(qAbs, offset: 0, index: 0); enc.setBuffer(qRope, offset: 0, index: 1)
        enc.setBuffer(kPool, offset: 0, index: 2); enc.setBuffer(vPool, offset: 0, index: 3)
        enc.setBuffer(tab, offset: 0, index: 4); enc.setBuffer(tab, offset: 0, index: 5)
        enc.setBuffer(kPeBuf, offset: 0, index: 6); enc.setBuffer(snap, offset: 0, index: 7)
        enc.setBuffer(cnt, offset: 0, index: 8); enc.setBuffer(partO, offset: 0, index: 9)
        enc.setBuffer(partML, offset: 0, index: 10)
        enc.setBytes(&splP, length: MemoryLayout<QWDFlyDrafter.SplitAttnParams>.stride, index: 11)
        enc.dispatchThreadgroups(MTLSize(width: qH, height: splits, depth: (B + 4) / 5),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(combPSO)
        enc.setBuffer(qAbs, offset: 0, index: 0); enc.setBuffer(qRope, offset: 0, index: 1)
        enc.setBuffer(sinks, offset: 0, index: 2); enc.setBuffer(dCKV, offset: 0, index: 3)
        enc.setBuffer(dKPe, offset: 0, index: 4); enc.setBuffer(partO, offset: 0, index: 5)
        enc.setBuffer(partML, offset: 0, index: 6); enc.setBuffer(outSpl, offset: 0, index: 7)
        enc.setBytes(&splP, length: MemoryLayout<QWDFlyDrafter.SplitAttnParams>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: qH, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let p0 = outRef.contents().bindMemory(to: Float16.self, capacity: B * qH * kvRank)
        let p1 = outSpl.contents().bindMemory(to: Float16.self, capacity: B * qH * kvRank)
        var maxDiff: Float = 0
        for i in 0..<(B * qH * kvRank) { maxDiff = max(maxDiff, abs(Float(p0[i]) - Float(p1[i]))) }
        XCTAssertLessThan(maxDiff, 2e-3, "DFly2.1 Split-K parity mismatch mode=\(suffix) B=\(B) maxDiff=\(maxDiff)")
    }

    func testDFlyBlockAttnSplitKParityAcrossKVModesAndDraftCounts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal GPU") }
        let minCfg: [String: Any] = [
            "model_type": "qwen2", "vocab_size": 512, "hidden_size": 256,
            "intermediate_size": 512, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0, "eos_token_id": 2,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: minCfg))
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let combPSO = try hal.pipeline("qwg_dfly_mla_block_attn_combine")
        let qH = 4, rope = 64, pages = 4, totalCtx = 900, snapCount = 512
        let tab = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
        let tp = tab.contents().bindMemory(to: Int32.self, capacity: pages)
        for pg in 0..<pages { tp[pg] = Int32(pg) }
        let kPeFP16 = try XCTUnwrap(device.makeBuffer(length: totalCtx * rope * 2, options: .storageModeShared))
        let kpP = kPeFP16.contents().bindMemory(to: Float16.self, capacity: totalCtx * rope)
        for i in 0..<(totalCtx * rope) { kpP[i] = Float16(sin(Float(i + 7) * 0.031) * 0.6) }
        let scaleOff = (totalCtx * 64 + 255) & ~255
        let kPePolar = try XCTUnwrap(device.makeBuffer(length: scaleOff + totalCtx * 2 + 256, options: .storageModeShared))
        let i8P = kPePolar.contents().assumingMemoryBound(to: Int8.self)
        let scP = kPePolar.contents().advanced(by: scaleOff).assumingMemoryBound(to: Float16.self)
        for r in 0..<totalCtx {
            scP[r] = Float16(0.01)
            for c in 0..<rope { i8P[r * 64 + c] = Int8(((r * 11 + c * 7) % 161) - 80) }
        }
        let snap = try XCTUnwrap(device.makeBuffer(length: snapCount * 4, options: .storageModeShared))
        let sp = snap.contents().bindMemory(to: Int32.self, capacity: snapCount)
        for i in 0..<snapCount { sp[i] = (i % 29 == 0) ? -1 : Int32((i * 7) % totalCtx) }
        let cnt = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
        cnt.contents().bindMemory(to: Int32.self, capacity: 1)[0] = Int32(snapCount)
        let sinks = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
        let skP = sinks.contents().bindMemory(to: Float.self, capacity: qH)
        for h in 0..<qH { skP[h] = -0.5 + Float(h) * 0.3 }
        for (modeIdx, suffix) in ["f16", "q8", "q4"].enumerated() {
            let refPSO = try hal.pipeline("qwg_dfly_mla_block_attn_\(suffix)")
            let splPSO = try hal.pipeline("qwg_dfly_mla_block_attn_split_\(suffix)")
            let kPool = try makeSplitKDFlyKVPool(device: device, mode: modeIdx, pages: pages, halfRank: 256, seed: 11)
            let vPool = try makeSplitKDFlyKVPool(device: device, mode: modeIdx, pages: pages, halfRank: 256, seed: 37)
            try runDFlySplitKParityCase(hal: hal, refPSO: refPSO, splPSO: splPSO, combPSO: combPSO,
                                        kPool: kPool, vPool: vPool, tab: tab, kPeBuf: kPePolar, snap: snap,
                                        cnt: cnt, sinks: sinks, B: 5, splits: 8, denseCtx: 0,
                                        scaleOff: UInt32(scaleOff), hasSink: 1, suffix: suffix)
            try runDFlySplitKParityCase(hal: hal, refPSO: refPSO, splPSO: splPSO, combPSO: combPSO,
                                        kPool: kPool, vPool: vPool, tab: tab, kPeBuf: kPeFP16, snap: snap,
                                        cnt: cnt, sinks: sinks, B: 7, splits: 4, denseCtx: 417,
                                        scaleOff: 0, hasSink: 0, suffix: suffix)
        }
    }
}
