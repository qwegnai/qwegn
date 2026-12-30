// QWSparseMQAMZFTests.swift — GPU parity, non-identity page-table, admission, and prefix-cache tests
// for WideResidual NoPE sMQA Page-Local Split-SoA Polar-LM4 + Apple10 NAX & universal fallback.
import Foundation
import Metal
import XCTest
import QWCore
import QWHAL
@testable import QWEngine

final class QWSparseMQAMZFTests: XCTestCase {
    private struct KNormParams {
        var T, pos0, idxDim, idxHeads, kStride, wStride: UInt32
        var eps, weightsScale: Float
    }

    private struct ScoreParams {
        var T, pos0, idxDim, idxHeads, topK, scoreStride, listStride: UInt32
    }

    private static func makeDescriptor(idxHeads: Int = 4) throws -> QWModelDescriptor {
        let cfg: [String: Any] = [
            "model_type": "mistral_large5", "hidden_size": 512, "vocab_size": 1024,
            "num_hidden_layers": 5,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention"],
            "ffn_layer_types": ["dense", "dense", "none", "moe", "moe"],
            "intermediate_size": 1024, "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 256,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "eos_token_id": 2,
            "max_position_embeddings": 1_048_576, "num_residual_streams": 3,
            "linear_num_key_heads": 8, "linear_num_value_heads": 8,
            "linear_key_head_dim": 128, "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
            "index_topk": 2048, "index_n_heads": idxHeads, "index_head_dim": 128,
            "num_experts": 8, "num_experts_per_tok": 2,
            "moe_intermediate_size": 256, "shared_expert_intermediate_size": 256, "moe_latent_size": 256,
        ]
        return try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg))
    }

    private static func prng(_ seed: Int) -> Float {
        var x = UInt64(bitPattern: Int64(seed &* 6364136223846793005 &+ 1442695040888963407))
        x ^= x >> 33; x &*= 0xff51afd7ed558ccd; x ^= x >> 33; x &*= 0xc4ceb9fe1a85ec53; x ^= x >> 33
        return Float(Int64(bitPattern: x & 0x7FFF_FFFF)) / Float(0x3FFF_FFFF) - 1.0
    }

    private static func bf16Bits(_ f: Float) -> UInt16 {
        let u = f.bitPattern
        return UInt16((u &+ 0x7FFF &+ ((u >> 16) & 1)) >> 16)
    }

    private func makeBF16Buf(_ dev: any MTLDevice, _ vals: [Float]) throws -> any MTLBuffer {
        let b = try XCTUnwrap(dev.makeBuffer(length: max(256, vals.count * 2), options: .storageModeShared))
        let p = b.contents().bindMemory(to: UInt16.self, capacity: vals.count)
        for i in 0..<vals.count { p[i] = Self.bf16Bits(vals[i]) }
        return b
    }

    func testAdmissionAndPoolShrinksIndexerBy74Percent() throws {
        let desc = try Self.makeDescriptor(idxHeads: 4)
        let off = try QWWideResidualRuntime.computeAdmissionSizing(
            descriptor: desc, baseModelBytes: 1 << 30, rawKVMode: "q4",
            requestedTokens: 65_536, prefillChunkSize: 512,
            hasMTP: true, mtpDrafts: 3, availableBytes: 64 << 30, mzfMode: .off
        )
        let polar = try QWWideResidualRuntime.computeAdmissionSizing(
            descriptor: desc, baseModelBytes: 1 << 30, rawKVMode: "q4",
            requestedTokens: 65_536, prefillChunkSize: 512,
            hasMTP: true, mtpDrafts: 3, availableBytes: 64 << 30, mzfMode: .polarNAX
        )
        // 2 sMQA pools (1 trunk + 1 MTP): 2 * (272 + 256) = 1056 vs 2 * (272 + 66) = 676 (-36.0%).
        XCTAssertEqual(off.perTokBytes, 1056)
        XCTAssertEqual(polar.perTokBytes, 676)
        XCTAssertEqual(WRKVPool.polarIdxPageBytes, 16_896)

        guard let dev = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal GPU") }
        let slotOff = try QWWideResidualSession.allocateSlot(
            device: dev, slotIndex: 0, capacity: 1024, descriptor: desc,
            gdpCount: 4, smqaCount: 1, gdpConfig: desc.gdpConfig, smqaConfig: desc.sparseMQAConfig,
            kvModeRaw: 2, mzfMode: .off, hasMTP: true, includeVerifySnaps: false
        )
        let slotPol = try QWWideResidualSession.allocateSlot(
            device: dev, slotIndex: 0, capacity: 1024, descriptor: desc,
            gdpCount: 4, smqaCount: 1, gdpConfig: desc.gdpConfig, smqaConfig: desc.sparseMQAConfig,
            kvModeRaw: 2, mzfMode: .polarNAX, hasMTP: true, includeVerifySnaps: false
        )
        XCTAssertEqual(slotOff.smqaPools[0].idxPageBytes, 65_536)
        XCTAssertEqual(slotPol.smqaPools[0].idxPageBytes, 16_896)

        // PrefixCache capture/restore matches Polar layout and rejects mismatched FP16 layout.
        let tokIds = Array(0..<300)
        slotPol.smqaPools[0].idxKPool.contents().assumingMemoryBound(to: UInt8.self)[17] = 0xAB
        let snap = QWWideResidualPrefixCache.capture(
            slot: slotPol, tokens: tokIds, salt: nil, finalNormBF16: nil, finalNormRotF16: nil
        )
        XCTAssertFalse(QWWideResidualPrefixCache.restore(entry: snap, into: slotOff))
        slotPol.smqaPools[0].idxKPool.contents().assumingMemoryBound(to: UInt8.self)[17] = 0
        XCTAssertTrue(QWWideResidualPrefixCache.restore(entry: snap, into: slotPol))
        XCTAssertEqual(slotPol.smqaPools[0].idxKPool.contents().assumingMemoryBound(to: UInt8.self)[17], 0xAB)
    }

    func testPolarLM4PackAndNAXScoreParityAcrossDecodeVerifyAndPrefillTails() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal GPU") }
        let desc = try Self.makeDescriptor(idxHeads: 4)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let pPack = try hal.pipeline("qwg_smqa_mzf_indexer_knorm_pack")
        let pScoreLM4 = try hal.pipeline("qwg_smqa_mzf_indexer_score_lm4")
        let pScoreNAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_smqa_mzf_indexer_score_nax_lm4") : nil
        let pRefK = try hal.pipeline("qwg_smqa_indexer_knorm_cache")
        let pRefScore = try hal.pipeline("qwg_smqa_indexer_score")

        let idxH = 4, idxD = 128, nKeys = 2120, nPages = (nKeys + 255) / 256
        // Permuted non-identity pageTable to catch any linear-addressing bug.
        let perm: [Int32] = (0..<nPages).map { Int32((nPages - 1) - $0) }
        let ptBuf = try XCTUnwrap(dev.makeBuffer(length: max(256, nPages * 4), options: .storageModeShared))
        let ptPtr = ptBuf.contents().bindMemory(to: Int32.self, capacity: nPages)
        for i in 0..<nPages { ptPtr[i] = perm[i] }

        let rawK = (0..<(nKeys * idxD)).map { Self.prng($0 + 17) * 0.7 }
        let kNormW = (0..<idxD).map { 0.85 + 0.25 * Self.prng($0 + 503) }
        let kNormB = (0..<idxD).map { 0.05 * Self.prng($0 + 709) }
        let rawKBuf = try makeBF16Buf(dev, rawK)
        let rawWBuf = try makeBF16Buf(dev, (0..<(nKeys * idxH)).map { 0.2 + 0.4 * Self.prng($0 + 997) })
        let kNWBuf = try makeBF16Buf(dev, kNormW)
        let kNBBuf = try makeBF16Buf(dev, kNormB)
        let wOutBuf = try XCTUnwrap(dev.makeBuffer(length: nKeys * idxH * 4, options: .storageModeShared))
        let poolFP16 = try XCTUnwrap(dev.makeBuffer(length: nPages * 65_536, options: .storageModeShared))
        let poolPolar = try XCTUnwrap(dev.makeBuffer(length: nPages * 16_896, options: .storageModeShared))

        var kp = KNormParams(
            T: UInt32(nKeys), pos0: 0, idxDim: UInt32(idxD), idxHeads: UInt32(idxH),
            kStride: UInt32(idxD), wStride: UInt32(idxH), eps: 1e-6,
            weightsScale: Float(1.0 / Double(idxD * idxH).squareRoot())
        )
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pRefK)
            enc.setBuffer(rawKBuf, offset: 0, index: 0); enc.setBuffer(rawWBuf, offset: 0, index: 1)
            enc.setBuffer(kNWBuf, offset: 0, index: 2); enc.setBuffer(kNBBuf, offset: 0, index: 3)
            enc.setBuffer(poolFP16, offset: 0, index: 4); enc.setBuffer(ptBuf, offset: 0, index: 5)
            enc.setBuffer(wOutBuf, offset: 0, index: 6)
            enc.setBytes(&kp, length: MemoryLayout<KNormParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: nKeys, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pPack)
            enc.setBuffer(poolPolar, offset: 0, index: 4)
            enc.setBuffer(rawKBuf, offset: 0, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: nKeys, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        // Verify T=1 (decode), T=4 (MTP-3 verify), and T=13 (multi-tile prefill with tail).
        for rows in [1, 4, 13] {
            let pos0 = nKeys - rows
            let endValid = pos0 + rows
            let qVals = (0..<(rows * idxH * idxD)).map { Self.prng(rows * 9973 + $0 + 3) * 0.6 }
            let qBuf = try makeBF16Buf(dev, qVals)
            let wSliceOff = pos0 * idxH * 4
            let scRef = try XCTUnwrap(dev.makeBuffer(length: rows * endValid * 4, options: .storageModeShared))
            let scLM4 = try XCTUnwrap(dev.makeBuffer(length: rows * endValid * 4, options: .storageModeShared))
            let scNAX = try XCTUnwrap(dev.makeBuffer(length: rows * endValid * 4, options: .storageModeShared))
            memset(scRef.contents(), 0, scRef.length)
            memset(scLM4.contents(), 0, scLM4.length)
            memset(scNAX.contents(), 0, scNAX.length)

            var sp = ScoreParams(
                T: UInt32(rows), pos0: UInt32(pos0), idxDim: UInt32(idxD), idxHeads: UInt32(idxH),
                topK: 2048, scoreStride: UInt32(endValid), listStride: 2048
            )
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pRefScore)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(wOutBuf, offset: wSliceOff, index: 1)
            enc.setBuffer(poolFP16, offset: 0, index: 2); enc.setBuffer(ptBuf, offset: 0, index: 3)
            enc.setBuffer(scRef, offset: 0, index: 4)
            enc.setBytes(&sp, length: MemoryLayout<ScoreParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (endValid + 7) / 8, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pScoreLM4)
            enc.setBuffer(poolPolar, offset: 0, index: 2); enc.setBuffer(scLM4, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (endValid + 31) / 32, height: (rows + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            if let pScoreNAX {
                enc.setComputePipelineState(pScoreNAX)
                enc.setBuffer(poolPolar, offset: 0, index: 2); enc.setBuffer(scNAX, offset: 0, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (endValid + 63) / 64, height: (rows + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let rPtr = scRef.contents().bindMemory(to: Float.self, capacity: rows * endValid)
            let lPtr = scLM4.contents().bindMemory(to: Float.self, capacity: rows * endValid)
            let nPtr = scNAX.contents().bindMemory(to: Float.self, capacity: rows * endValid)
            var dotL: Float = 0, aL: Float = 0, bL: Float = 0, maxNaxDiff: Float = 0
            for r in 0..<rows {
                let lim = pos0 + r + 1
                for k in 0..<lim {
                    let idx = r * endValid + k
                    dotL += lPtr[idx] * rPtr[idx]; aL += lPtr[idx] * lPtr[idx]; bL += rPtr[idx] * rPtr[idx]
                    if pScoreNAX != nil { maxNaxDiff = max(maxNaxDiff, abs(nPtr[idx] - lPtr[idx])) }
                }
            }
            let cosSim = dotL / max(1e-9, (aL * bL).squareRoot())
            XCTAssertGreaterThan(cosSim, 0.99, "sMQA Polar-LM4 cosine=\(cosSim) for T=\(rows)")
            if pScoreNAX != nil {
                XCTAssertLessThan(maxNaxDiff, 2e-3, "sMQA NAX vs LM4 maxDiff=\(maxNaxDiff) for T=\(rows)")
            }

            // Verify bit-31 in-place Q pre-rotation is 0-ULP identical to per-tile Q FWHT in both LM4 and NAX scorers.
            let qPreBuf = try makeBF16Buf(dev, qVals)
            let scLM4Pre = try XCTUnwrap(dev.makeBuffer(length: rows * endValid * 4, options: .storageModeShared))
            let scNAXPre = try XCTUnwrap(dev.makeBuffer(length: rows * endValid * 4, options: .storageModeShared))
            memset(scLM4Pre.contents(), 0, scLM4Pre.length)
            memset(scNAXPre.contents(), 0, scNAXPre.length)
            var kpPre = KNormParams(
                T: UInt32(rows), pos0: UInt32(pos0), idxDim: UInt32(idxD),
                idxHeads: UInt32(idxH) | 0x8000_0000, kStride: UInt32(idxD), wStride: 0,
                eps: 1e-6, weightsScale: 1.0
            )
            var spPre = sp
            spPre.idxHeads |= 0x8000_0000
            let cb2 = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc2 = try XCTUnwrap(cb2.makeComputeCommandEncoder())
            enc2.setComputePipelineState(pPack)
            enc2.setBuffer(rawKBuf, offset: pos0 * idxD * 2, index: 0)
            enc2.setBuffer(rawWBuf, offset: 0, index: 1)
            enc2.setBuffer(kNWBuf, offset: 0, index: 2)
            enc2.setBuffer(kNBBuf, offset: 0, index: 3)
            enc2.setBuffer(poolPolar, offset: 0, index: 4)
            enc2.setBuffer(ptBuf, offset: 0, index: 5)
            enc2.setBuffer(wOutBuf, offset: 0, index: 6)
            enc2.setBytes(&kpPre, length: MemoryLayout<KNormParams>.stride, index: 7)
            enc2.setBuffer(qPreBuf, offset: 0, index: 8)
            enc2.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc2.memoryBarrier(scope: .buffers)
            enc2.setComputePipelineState(pScoreLM4)
            enc2.setBuffer(qPreBuf, offset: 0, index: 0); enc2.setBuffer(wOutBuf, offset: wSliceOff, index: 1)
            enc2.setBuffer(poolPolar, offset: 0, index: 2); enc2.setBuffer(ptBuf, offset: 0, index: 3)
            enc2.setBuffer(scLM4Pre, offset: 0, index: 4)
            enc2.setBytes(&spPre, length: MemoryLayout<ScoreParams>.stride, index: 5)
            enc2.dispatchThreadgroups(MTLSize(width: (endValid + 31) / 32, height: (rows + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            if let pScoreNAX {
                enc2.setComputePipelineState(pScoreNAX)
                enc2.setBuffer(scNAXPre, offset: 0, index: 4)
                enc2.dispatchThreadgroups(MTLSize(width: (endValid + 63) / 64, height: (rows + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            enc2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
            XCTAssertEqual(cb2.status, .completed)
            let lpPre = scLM4Pre.contents().bindMemory(to: UInt32.self, capacity: rows * endValid)
            let lpRef = scLM4.contents().bindMemory(to: UInt32.self, capacity: rows * endValid)
            let npPre = scNAXPre.contents().bindMemory(to: UInt32.self, capacity: rows * endValid)
            let npRef = scNAX.contents().bindMemory(to: UInt32.self, capacity: rows * endValid)
            for r in 0..<rows {
                for k in 0..<(pos0 + r + 1) {
                    let idx = r * endValid + k
                    XCTAssertEqual(lpPre[idx], lpRef[idx], "Pre-rotated Q LM4 0-ULP mismatch at T=\(rows) r=\(r) k=\(k)")
                    if pScoreNAX != nil {
                        XCTAssertEqual(npPre[idx], npRef[idx], "Pre-rotated Q NAX 0-ULP mismatch at T=\(rows) r=\(r) k=\(k)")
                    }
                }
            }
        }
    }

    func testWideResidualStandaloneQWCacheRoundTripAndFailClosedMZFPolarGuard() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal GPU") }
        let desc = try Self.makeDescriptor(idxHeads: 4)
        let slotPol = try QWWideResidualSession.allocateSlot(
            device: dev, slotIndex: 0, capacity: 1024, descriptor: desc,
            gdpCount: 4, smqaCount: 1, gdpConfig: desc.gdpConfig, smqaConfig: desc.sparseMQAConfig,
            kvModeRaw: 2, mzfMode: .polarNAX, hasMTP: true, includeVerifySnaps: false
        )
        let slotPolRestore = try QWWideResidualSession.allocateSlot(
            device: dev, slotIndex: 0, capacity: 1024, descriptor: desc,
            gdpCount: 4, smqaCount: 1, gdpConfig: desc.gdpConfig, smqaConfig: desc.sparseMQAConfig,
            kvModeRaw: 2, mzfMode: .polarNAX, hasMTP: true, includeVerifySnaps: false
        )
        let tokIds = Array(1..<305)
        slotPol.gdpStates[0].contents().assumingMemoryBound(to: UInt8.self)[3] = 0x5A
        slotPol.convStates[1].contents().assumingMemoryBound(to: UInt8.self)[7] = 0x7C
        slotPol.smqaPools[0].idxKPool.contents().assumingMemoryBound(to: UInt8.self)[19] = 0xE3
        slotPol.mtpPool?.idxKPool.contents().assumingMemoryBound(to: UInt8.self)[11] = 0x91
        let normBF = Data(repeating: 0x12, count: desc.hidden * 2)
        let normF16 = Data(repeating: 0x34, count: desc.hidden * 2)
        let snap = QWWideResidualPrefixCache.capture(
            slot: slotPol, tokens: tokIds, salt: nil,
            kvModeRaw: 2, mzfPolar: true,
            finalNormBF16: normBF, finalNormRotF16: normF16, includeMTP: true
        )

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("wr-qwcache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let cacheURL = tmpDir.appendingPathComponent("cortex.qwcache")
        let written = try QWWideResidualPrefixCache.writeStandaloneFile(
            entry: snap, to: cacheURL, geometryDigest: desc.geometryDigestV3Hex,
            hidden: desc.hidden, vocab: desc.vocab
        )
        XCTAssertGreaterThan(written, snap.byteCount)
        XCTAssertTrue(FileManager.default.fileExists(atPath: cacheURL.path))

        // Fail-closed when live MZF layout mismatches cache header (e.g. Polar .qwcache mounted on .off engine).
        XCTAssertThrowsError(
            try QWWideResidualPrefixCache.readStandaloneFile(
                from: cacheURL, expectedGeometryDigest: desc.geometryDigestV3Hex,
                expectedKVModeRaw: 2, expectedMZFPolar: false,
                expectedHidden: desc.hidden, expectedVocab: desc.vocab, slot: slotPolRestore
            )
        )

        let loaded = try QWWideResidualPrefixCache.readStandaloneFile(
            from: cacheURL, expectedGeometryDigest: desc.geometryDigestV3Hex,
            expectedKVModeRaw: 2, expectedMZFPolar: true,
            expectedHidden: desc.hidden, expectedVocab: desc.vocab, slot: slotPolRestore
        )
        XCTAssertEqual(loaded.key.tokens, tokIds)
        XCTAssertEqual(loaded.key.kvModeRaw, 2)
        XCTAssertTrue(loaded.key.mzfPolar)
        XCTAssertTrue(QWWideResidualPrefixCache.restore(entry: loaded, into: slotPolRestore))
        XCTAssertEqual(slotPolRestore.gdpStates[0].contents().assumingMemoryBound(to: UInt8.self)[3], 0x5A)
        XCTAssertEqual(slotPolRestore.convStates[1].contents().assumingMemoryBound(to: UInt8.self)[7], 0x7C)
        XCTAssertEqual(slotPolRestore.smqaPools[0].idxKPool.contents().assumingMemoryBound(to: UInt8.self)[19], 0xE3)
        XCTAssertEqual(slotPolRestore.mtpPool?.idxKPool.contents().assumingMemoryBound(to: UInt8.self)[11], 0x91)

        // Warm-cache Key isolates (kvModeRaw, mzfPolar) so mismatched modes never collide.
        let cache = QWWideResidualPrefixCache(warmByteLimit: 64 << 20, maxEntries: 8, maxSlots: 2)
        cache.storeSharedBase(entry: loaded)
        XCTAssertNotNil(cache.matchLongestPrefix(tokens: tokIds, salt: nil, kvModeRaw: 2, mzfPolar: true, limit: tokIds.count, allowExact: true))
        XCTAssertNil(cache.matchLongestPrefix(tokens: tokIds, salt: nil, kvModeRaw: 2, mzfPolar: false, limit: tokIds.count, allowExact: true))
        XCTAssertNil(cache.matchLongestPrefix(tokens: tokIds, salt: nil, kvModeRaw: 1, mzfPolar: true, limit: tokIds.count, allowExact: true))
    }
}
