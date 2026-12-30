// QWLSAMZFPolarTests.swift — Parity, Split-SoA layout, SWA exclusion, and snapshot tests
// for QWLSAOperator Polar-LM4 (Muse-Glimmer & causal GQA families).

import XCTest
import Metal
import Foundation
@testable import QWAttn
import QWCore
import QWHAL
import QWAlloc
import QWQuant

final class QWLSAMZFPolarTests: XCTestCase {
    private static func makeGlimmerLikeGeometry() throws -> QWModelGeometry {
        let layerTypes = (0..<16).map { ($0 % 4 == 3) ? "\"full_attention\"" : "\"sliding_attention\"" }.joined(separator: ", ")
        let layerThetas = (0..<16).map { ($0 % 4 == 3) ? "0" : "500000.0" }.joined(separator: ", ")
        let json = """
        {
          "model_type": "muse_glimmer",
          "text_config": {
            "model_type": "muse_glimmer_text",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 4096,
            "max_position_embeddings": 1048576,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "output_multiplier": 0.196116135,
            "qk_scale_factor": 3.87,
            "final_logit_softcapping": 20.0,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "layer_rope_theta": [\(layerThetas)],
            "layer_types": [\(layerTypes)]
          }
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: json))
    }

    private static func synthInputs(geometry: QWModelGeometry, rows: Int, needlePool: Int) -> (q: [UInt16], k: [UInt16]) {
        var state: UInt64 = 0x51A7_C0DE_9911
        func nextSmall() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
            return u * 0.15
        }
        var q = [UInt16](repeating: 0, count: rows * geometry.qProjOut)
        var k = [UInt16](repeating: 0, count: rows * geometry.kvChannels)
        let qStride = geometry.hasPackedAttnOutputGate ? 2 : 1
        var needleDir = [Float](repeating: 0, count: geometry.lsaHeadSliceDim)
        for d in 0..<geometry.lsaHeadSliceDim {
            needleDir[d] = ((d & 1) == 0 ? 1.0 : -0.75) * Float(1 + (d % 5)) * 0.4
        }
        for t in 0..<rows {
            let isNeedle = (t / 4) == needlePool
            let isLast = (t == rows - 1)
            for kv in 0..<geometry.kvHeads {
                for d in 0..<geometry.headDim {
                    var val = nextSmall()
                    if isNeedle && d >= geometry.lsaHeadSliceStart && d < geometry.lsaHeadSliceStart + geometry.lsaHeadSliceDim {
                        val = needleDir[d - geometry.lsaHeadSliceStart] * 4.0
                    }
                    k[t * geometry.kvChannels + kv * geometry.headDim + d] = Float16(val).bitPattern
                }
            }
            for h in 0..<geometry.qHeads {
                for d in 0..<geometry.headDim {
                    var val = nextSmall()
                    if isLast && d >= geometry.lsaHeadSliceStart && d < geometry.lsaHeadSliceStart + geometry.lsaHeadSliceDim {
                        val = needleDir[d - geometry.lsaHeadSliceStart] * 4.0
                    }
                    q[t * geometry.qProjOut + h * qStride * geometry.headDim + d] = Float16(val).bitPattern
                }
            }
        }
        return (q, k)
    }

    func testGlimmerSWAExclusionAndPolarLM4RegionSavings() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device required")
        let geo = try Self.makeGlimmerLikeGeometry()
        let hal = try QWHal(geometry: geo)
        let attnLayers = Array(0..<geo.numVirtualLayers)
        XCTAssertEqual(attnLayers.count, 16)
        // Only the 4 global layers (3, 7, 11, 15) must receive LSA projection specs.
        let activeSpecs = (0..<geo.numLayers).compactMap { geo.descriptor.lsaKeyProjectionSpec(layer: $0) }
        XCTAssertEqual(activeSpecs.count, 4)

        // 1. Default `.auto` routes 32-aligned KV=2 slice=128 Glimmer to Polar-LM4 MH-LSA with SWA exclusion.
        let swList = attnLayers.map { geo.virtualLayerSlidingWindow($0) }
        let cfgAutoPolar = QWLSAConfig(mode: .auto, mzfMode: .polarNAX)
        let opAutoMH = try XCTUnwrap(QWLSAOperator.makeIfEnabled(
            hal: hal, geometry: geo, lsaConfig: cfgAutoPolar, packPath: "", pack: nil,
            attnLayers: attnLayers, maxContext: 131_072, maxPrefillChunk: 512,
            layerSlidingWindows: swList))
        XCTAssertTrue(opAutoMH.isMultiHeadDirect)
        XCTAssertTrue(opAutoMH.usesPolarMHKeys)
        XCTAssertEqual(opAutoMH.pooledRowBytes, 144)
        XCTAssertEqual(opAutoMH.layers[0].pooledKeys.bytes, 2)
        let estAutoMH = QWLSAOperator.estimateRegionBytes(
            geometry: geo, lsaConfig: cfgAutoPolar, attnLayers: attnLayers,
            maxContext: 131_072, maxPrefillChunk: 512, layerSlidingWindows: swList, mzfMode: .polarNAX)
        XCTAssertEqual(opAutoMH.region.length, estAutoMH)

        // 2. Explicit `.svd` exercises Rank-64 SVD + e-means-4096 region savings (128 B/pool -> 34 B/pool).
        let cfgOff = QWLSAConfig(mode: .svd, mzfMode: .off)
        let cfgPolar = QWLSAConfig(mode: .svd, mzfMode: .polarNAX)
        let opOff = try XCTUnwrap(QWLSAOperator.makeIfEnabled(
            hal: hal, geometry: geo, lsaConfig: cfgOff, packPath: "", pack: nil,
            attnLayers: attnLayers, maxContext: 131_072, maxPrefillChunk: 512,
            layerSlidingWindows: swList))
        let opPolar = try XCTUnwrap(QWLSAOperator.makeIfEnabled(
            hal: hal, geometry: geo, lsaConfig: cfgPolar, packPath: "", pack: nil,
            attnLayers: attnLayers, maxContext: 131_072, maxPrefillChunk: 512,
            layerSlidingWindows: swList))

        XCTAssertFalse(opPolar.isMultiHeadDirect)
        XCTAssertEqual(opPolar.mzfMode, .polarNAX)
        XCTAssertTrue(opPolar.isEmeansCoarse)
        XCTAssertEqual(opPolar.pooledRowBytes, 34)
        XCTAssertEqual(opPolar.isLayerSlidingWindow.filter { !$0 }.count, 4)
        // Global layer pooledKeys shrinks 128 B/pool -> 34 B/pool (-73.4%).
        let fp16PoolBytes = opOff.layers[3].pooledKeys.bytes
        let polarPoolBytes = opPolar.layers[3].pooledKeys.bytes
        XCTAssertLessThan(Double(polarPoolBytes) / Double(fp16PoolBytes), 0.27)
        // SWA layers use 1x1 stub tensors and zero snapshot bytes.
        XCTAssertEqual(opPolar.layers[0].pooledKeys.bytes, 2)

        let estOff = QWLSAOperator.estimateRegionBytes(
            geometry: geo, lsaConfig: cfgOff, attnLayers: attnLayers,
            maxContext: 131_072, maxPrefillChunk: 512, layerSlidingWindows: swList, mzfMode: .off)
        let estPolar = QWLSAOperator.estimateRegionBytes(
            geometry: geo, lsaConfig: cfgPolar, attnLayers: attnLayers,
            maxContext: 131_072, maxPrefillChunk: 512, layerSlidingWindows: swList, mzfMode: .polarNAX)
        let coarseHostBytes = opPolar.maxSuperblocks * 4 * attnLayers.count
        XCTAssertEqual(opOff.region.length + coarseHostBytes, estOff)
        XCTAssertEqual(opPolar.region.length + coarseHostBytes, estPolar)
        XCTAssertLessThan(estPolar, estOff)

        // Pure-SWA geometry with zero global attention layers returns nil / 0 bytes.
        let allSW = Array(repeating: 2048, count: attnLayers.count)
        XCTAssertEqual(QWLSAOperator.estimateRegionBytes(
            geometry: geo, lsaConfig: cfgPolar, attnLayers: attnLayers,
            maxContext: 65_536, maxPrefillChunk: 512, layerSlidingWindows: allSW), 0)
    }

    func testPolarLM4RecallAcrossWard512Emeans4096And128dPlusBF16() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device required")
        let geo = try Self.makeGlimmerLikeGeometry()
        let hal = try QWHal(geometry: geo)
        let totalRows = 4608
        let needlePool = 140
        let (qArr, kArr) = Self.synthInputs(geometry: geo, rows: totalRows, needlePool: needlePool)
        let qBF16Arr: [UInt16] = qArr.map { bits in
            let f = Float(Float16(bitPattern: bits))
            return UInt16(truncatingIfNeeded: (f.bitPattern &+ 0x7FFF) >> 16)
        }
        let qBuf = hal.device.makeBuffer(bytes: qArr, length: qArr.count * 2, options: .storageModeShared)!
        let qBF16Buf = hal.device.makeBuffer(bytes: qBF16Arr, length: qBF16Arr.count * 2, options: .storageModeShared)!
        let kBuf = hal.device.makeBuffer(bytes: kArr, length: kArr.count * 2, options: .storageModeShared)!
        let qTVF16 = QWTensorValue(region: QWMRegion(buffer: qBuf, base: 0, length: qBuf.length),
                                   offset: 0, shape: QWTensorShape([totalRows * geo.qProjOut], .f16))
        let qTVBF16 = QWTensorValue(region: QWMRegion(buffer: qBF16Buf, base: 0, length: qBF16Buf.length),
                                    offset: 0, shape: QWTensorShape([totalRows * geo.qProjOut], .bf16))
        let kTV = QWTensorValue(region: QWMRegion(buffer: kBuf, base: 0, length: kBuf.length),
                                offset: 0, shape: QWTensorShape([totalRows * geo.kvChannels], .f16))

        for (dim, clusterBlk, useBF16) in [(64, 512, false), (64, 4096, false), (128, 512, false), (64, 512, true)] {
            let qTV = useBF16 ? qTVBF16 : qTVF16
            if clusterBlk == 4096 && !hal.caps.isMetal4TensorCapable { continue }
            let basis = QWLSASidecar.synthesizeDeterministicOrthogonalBasis(
                inDim: geo.lsaInputDim, indexDim: dim, seed: 0x4242)
            let lw = QWLSAOperator.LayerWeights(physicalLayer: 3, wqIdxF16: basis, wkIdxF16: basis)
            let cfgOff = QWLSAConfig(mode: .svd, budget: 512, clusterBlock: clusterBlk, mzfMode: .off)
            let cfgPol = QWLSAConfig(mode: .svd, budget: 512, clusterBlock: clusterBlk, mzfMode: .polarNAX)
            let opOff = try QWLSAOperator(
                hal: hal, geometry: geo, config: cfgOff, indexDim: dim,
                layerWeights: [lw], maxContext: 8192, maxPrefillChunk: 512, mzfMode: .off)
            let opPol = try QWLSAOperator(
                hal: hal, geometry: geo, config: cfgPol, indexDim: dim,
                layerWeights: [lw], maxContext: 8192, maxPrefillChunk: 512, mzfMode: .polarNAX)
            // Poison unused tail of opPol pooledKeys to catch OOB reads.
            memset(opPol.region.pointer.advanced(by: opPol.layers[0].pooledKeys.offset), 0x7B,
                   opPol.layers[0].pooledKeys.bytes)

            for chunkStart in stride(from: 0, to: totalRows, by: 512) {
                let rows = min(512, totalRows - chunkStart)
                let qSub = qTV.slice(byteOffset: chunkStart * geo.qProjOut * 2, count: rows * geo.qProjOut)
                let kSub = kTV.slice(byteOffset: chunkStart * geo.kvChannels * 2, count: rows * geo.kvChannels)
                guard let (c1, e1) = hal.begin(), let (c2, e2) = hal.begin() else { XCTFail("hal.begin"); return }
                opOff.encodeIndexAndCluster(e1, qgate: qSub, kIn: kSub, fullAttnLayer: 0, pos0: chunkStart, rows: rows)
                opPol.encodeIndexAndCluster(e2, qgate: qSub, kIn: kSub, fullAttnLayer: 0, pos0: chunkStart, rows: rows)
                if chunkStart + rows == totalRows {
                    e1.memoryBarrier(scope: .buffers); e2.memoryBarrier(scope: .buffers)
                    opOff.encodeSelectBlocks(e1, fullAttnLayer: 0, pos0: chunkStart, rows: rows)
                    opPol.encodeSelectBlocks(e2, fullAttnLayer: 0, pos0: chunkStart, rows: rows)
                }
                hal.end(c1, e1); hal.end(c2, e2); c1.waitUntilCompleted(); c2.waitUntilCompleted()
                XCTAssertNil(c1.error); XCTAssertNil(c2.error)
            }
            let lastRow = (totalRows - 1) % 512
            let cntPol = Int(opPol.region.pointer.advanced(by: opPol.blockCountScratch.offset)
                .assumingMemoryBound(to: UInt32.self)[lastRow])
            let lstPol = Array(UnsafeBufferPointer(
                start: opPol.region.pointer.advanced(by: opPol.blockListScratch.offset + lastRow * opPol.listStride * 4)
                    .assumingMemoryBound(to: Int32.self), count: cntPol))
            XCTAssertEqual(lstPol, lstPol.sorted())
            XCTAssertTrue(lstPol.contains(Int32(needlePool)),
                          "Polar-LM4 missed planted needle \(needlePool) at dim=\(dim), cluster=\(clusterBlk)")
        }
    }

    func testSplitSoASnapshotFullAndPinnedDeltaRoundTripPlusFailClosedRejection() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device required")
        let geo = try Self.makeGlimmerLikeGeometry()
        let hal = try QWHal(geometry: geo)
        let basis = QWLSASidecar.synthesizeDeterministicOrthogonalBasis(
            inDim: geo.lsaInputDim, indexDim: 64, seed: 0x7777)
        let lw = QWLSAOperator.LayerWeights(physicalLayer: 3, wqIdxF16: basis, wkIdxF16: basis)
        let cfgPol = QWLSAConfig(mode: .svd, budget: 512, clusterBlock: 512, mzfMode: .polarNAX)
        let cfgOff = QWLSAConfig(mode: .svd, budget: 512, clusterBlock: 512, mzfMode: .off)

        let opLive = try QWLSAOperator(
            hal: hal, geometry: geo, config: cfgPol, indexDim: 64,
            layerWeights: [lw], maxContext: 8192, maxPrefillChunk: 512, mzfMode: .polarNAX)
        let opRestored = try QWLSAOperator(
            hal: hal, geometry: geo, config: cfgPol, indexDim: 64,
            layerWeights: [lw], maxContext: 8192, maxPrefillChunk: 512, mzfMode: .polarNAX)
        let opOff = try QWLSAOperator(
            hal: hal, geometry: geo, config: cfgOff, indexDim: 64,
            layerWeights: [lw], maxContext: 8192, maxPrefillChunk: 512, mzfMode: .off)

        let totalRows = 3102 // non-4-aligned and non-512-aligned to exercise plane0+plane1+kPending+tail!
        let (qArr, kArr) = Self.synthInputs(geometry: geo, rows: totalRows, needlePool: 95)
        let qBuf = hal.device.makeBuffer(bytes: qArr, length: qArr.count * 2, options: .storageModeShared)!
        let kBuf = hal.device.makeBuffer(bytes: kArr, length: kArr.count * 2, options: .storageModeShared)!
        let qTV = QWTensorValue(region: QWMRegion(buffer: qBuf, base: 0, length: qBuf.length),
                                offset: 0, shape: QWTensorShape([totalRows * geo.qProjOut], .f16))
        let kTV = QWTensorValue(region: QWMRegion(buffer: kBuf, base: 0, length: kBuf.length),
                                offset: 0, shape: QWTensorShape([totalRows * geo.kvChannels], .f16))

        func stream(_ op: QWLSAOperator, from p0: Int, to p1: Int) {
            var cur = p0
            while cur < p1 {
                let n = min(512, p1 - cur)
                let qSub = qTV.slice(byteOffset: cur * geo.qProjOut * 2, count: n * geo.qProjOut)
                let kSub = kTV.slice(byteOffset: cur * geo.kvChannels * 2, count: n * geo.kvChannels)
                guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
                op.encodeIndexAndCluster(enc, qgate: qSub, kIn: kSub, fullAttnLayer: 0, pos0: cur, rows: n)
                hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
                cur += n
            }
        }

        // 1. Capture non-512-aligned base at pos = 1038 (basePos512 = 1024, 3 extra pools + 2 pending rows).
        let basePos = 1038
        stream(opLive, from: 0, to: basePos)
        stream(opOff, from: 0, to: basePos)
        let baseSnapPol = opLive.captureIndexerState(position: basePos, forceFull: true)
        let baseSnapOff = opOff.captureIndexerState(position: basePos, forceFull: true)
        XCTAssertLessThan(baseSnapPol.count, baseSnapOff.count)
        XCTAssertFalse(opOff.isValidIndexerState(baseSnapPol, position: basePos))
        XCTAssertFalse(opLive.isValidIndexerState(baseSnapOff, position: basePos))

        opLive.setPinnedBaseState(baseSnapPol, position: basePos)
        opRestored.setPinnedBaseState(baseSnapPol, position: basePos)
        opOff.setPinnedBaseState(baseSnapOff, position: basePos)

        // 2. Extend to totalRows = 3102 and capture QLSADLT2 delta.
        stream(opLive, from: basePos, to: totalRows)
        stream(opOff, from: basePos, to: totalRows)
        let deltaPol = opLive.captureIndexerState(position: totalRows)
        let deltaOff = opOff.captureIndexerState(position: totalRows)
        XCTAssertTrue(opRestored.isValidIndexerState(deltaPol, position: totalRows))
        XCTAssertFalse(opOff.isValidIndexerState(deltaPol, position: totalRows))
        XCTAssertFalse(opRestored.isValidIndexerState(deltaOff, position: totalRows))
        XCTAssertFalse(opOff.restoreIndexerState(deltaPol, position: totalRows))

        // 3. Restore delta into fresh opRestored (exercising restorePinnedBasePrefix + delta Split-SoA restore).
        XCTAssertTrue(opRestored.restoreIndexerState(deltaPol, position: totalRows))

        // 4. Select at pos = totalRows - 1 on both opLive and opRestored -> must be bit-identical!
        let lastQ = qTV.slice(byteOffset: (totalRows - 1) * geo.qProjOut * 2, count: geo.qProjOut)
        let lastK = kTV.slice(byteOffset: (totalRows - 1) * geo.kvChannels * 2, count: geo.kvChannels)
        for op in [opLive, opRestored] {
            guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
            op.encodeIndexAndCluster(enc, qgate: lastQ, kIn: lastK, fullAttnLayer: 0, pos0: totalRows - 1, rows: 1)
            enc.memoryBarrier(scope: .buffers)
            op.encodeSelectBlocks(enc, fullAttnLayer: 0, pos0: totalRows - 1, rows: 1)
            hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
        }
        let cntLive = Int(opLive.region.pointer.advanced(by: opLive.blockCountScratch.offset).assumingMemoryBound(to: UInt32.self)[0])
        let cntRest = Int(opRestored.region.pointer.advanced(by: opRestored.blockCountScratch.offset).assumingMemoryBound(to: UInt32.self)[0])
        XCTAssertEqual(cntRest, cntLive)
        let lstLive = Array(UnsafeBufferPointer(
            start: opLive.region.pointer.advanced(by: opLive.blockListScratch.offset).assumingMemoryBound(to: Int32.self), count: cntLive))
        let lstRest = Array(UnsafeBufferPointer(
            start: opRestored.region.pointer.advanced(by: opRestored.blockListScratch.offset).assumingMemoryBound(to: Int32.self), count: cntRest))
        XCTAssertEqual(lstRest, lstLive)
        XCTAssertTrue(lstRest.contains(95))

        // 5. Also exercise pinned-base tail fast-path restore back to basePos (residentPos512 >= pinnedBasePos512).
        XCTAssertTrue(opRestored.restoreIndexerState(baseSnapPol, position: basePos))
        let reCapturedBase = opRestored.captureIndexerState(position: basePos, forceFull: true)
        XCTAssertEqual(reCapturedBase, baseSnapPol)
    }
}
