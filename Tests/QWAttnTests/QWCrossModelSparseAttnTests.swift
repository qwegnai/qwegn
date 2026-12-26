// QWCrossModelSparseAttnTests.swift — Tests sparse-attention tail-slot/masked-tile
// guards (HCA, DSA, SparseMQA), NoPE mtpDenseOnly stash symmetry, and LSA watermarks.

import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant

final class QWCrossModelSparseAttnTests: XCTestCase {
    override func setUpWithError() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Sparse attention GPU tests require bare-metal Apple Silicon GPU"
        )
    }

    func testNoPEMLAMtpDenseOnlySnapshotAndLiveStashSymmetry() throws {
        let hal = try QWHal(geometry: .qwen38_27b)
        let geo = try QWMLAAttnOperatorTests.mlaGeometry()
        let op = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 128,
            maxPrefillChunk: 8, mtpDenseOnly: true
        )
        XCTAssertFalse(op.isDecoupledDSA)
        XCTAssertTrue(op.layers[0].hasIndexer)
        XCTAssertFalse(op.layers[1].hasIndexer)

        let pos = 11 // non-multiple of 4
        let snapBytes = op.indexerStateBytes(position: pos)
        let snap = op.captureIndexerState(position: pos)
        XCTAssertEqual(snap.count, snapBytes)
        XCTAssertTrue(op.restoreIndexerState(snap, position: pos))

        let stashBytes = op.liveSessionStashBytes(trunkPosition: pos, mtpLayerIndex: 1, mtpPosition: 7)
        let stash = op.captureLiveSessionStash(trunkPosition: pos, mtpLayerIndex: 1, mtpPosition: 7)
        XCTAssertEqual(stash.count, stashBytes)
        XCTAssertTrue(op.restoreLiveSessionStash(stash, trunkPosition: pos, mtpLayerIndex: 1, mtpPosition: 7))
    }

    func testLSACoarseWatermarkRestoreAndTruncateSymmetry() throws {
        let hal = QWLSATests.hal
        let geo = QWLSATests.geometry
        let cfg = QWLSAConfig(mode: .svd, budget: 256, clusterBlock: QWLSAConfig.emeansClusterBlock)
        let basis = QWLSASidecar.synthesizeDeterministicOrthogonalBasis(inDim: geo.lsaInputDim, indexDim: 64, seed: 77)
        let lw = QWLSAOperator.LayerWeights(physicalLayer: 3, wqIdxF16: basis, wkIdxF16: basis)
        let op = try QWLSAOperator(
            hal: hal, geometry: geo, config: cfg, indexDim: 64,
            layerWeights: [lw], maxContext: 16_384, maxPrefillChunk: 64
        )
        guard let coarse = op.coarsePipeline else {
            throw XCTSkip("e-means coarse pipeline not enabled for synthetic geometry")
        }
        let ownerA = NSObject()
        let ownerB = NSObject()
        op.stateOwner = ownerA
        coarse.setWatermarks(3)
        XCTAssertEqual(coarse.watermarks, [3])

        // Changing owner resets watermarks; restoring at 2 macro chunks restores watermark to 2.
        op.stateOwner = ownerB
        XCTAssertEqual(coarse.watermarks, [0])
        let pos = 2 * QWCoarsePoolIndex.macroChunkTokens + 13
        let snap = op.captureIndexerState(position: pos)
        XCTAssertTrue(op.restoreIndexerState(snap, position: pos))
        XCTAssertEqual(coarse.watermarks, [2])

        // Truncating below 1 macro chunk rewinds watermark to 0.
        op.truncatePosition(QWCoarsePoolIndex.macroChunkTokens - 1)
        XCTAssertEqual(coarse.watermarks, [0])
    }

    func testHCASparseHandlesNegativeCountAndTailSentinelWithoutNaN() throws {
        let hal = try QWHal(geometry: .qwen38_27b)
        let psoMMA = try hal.pipeline("qwg_hca_attn_mma")
        let T = 1, pos0 = 67, qHeads = 16, headDim = 512, compressRatio = 4
        let slidingWindow = 16, ringCap = 64, compBudget = 8, maxComp = 32
        let qUpStride = qHeads * headDim
        let listStride = 16
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let ar = arena.activationsRegion()
        let qUp = try ar.allocate(QWTensorShape([T * qUpStride], .f16))
        let compKV = try ar.allocate(QWTensorShape([maxComp * headDim], .f16))
        let swaKV = try ar.allocate(QWTensorShape([ringCap * headDim], .f16))
        let bList = try ar.allocate(QWTensorShape([T * listStride], .i32))
        let bCount = try ar.allocate(QWTensorShape([T], .i32))
        let sink = try ar.allocate(QWTensorShape([qHeads], .f32))
        let outMMA = try ar.allocate(QWTensorShape([T * qHeads * headDim], .f16))
        let partML = try ar.allocate(QWTensorShape([T * qHeads * 2], .f32))

        arena.write(qUp, from: [Float16](repeating: 0.25, count: T * qUpStride))
        arena.write(compKV, from: [Float16](repeating: 0.125, count: maxComp * headDim))
        arena.write(swaKV, from: [Float16](repeating: 0.125, count: ringCap * headDim))
        arena.write(sink, from: [Float](repeating: -1e30, count: qHeads))

        // Case 1: seqLen > budget, seqLen % compressRatio != 0, -1 tail slots in blockList.
        var list = [Int32](repeating: -1, count: listStride)
        list[0] = 0; list[1] = 3; list[2] = 7
        arena.write(bList, from: list)
        arena.write(bCount, from: [Int32(8)])

        var params = QWHCAAttnOperator.AttnParams(
            T: UInt32(T), pos0: UInt32(pos0), qHeads: UInt32(qHeads), headDim: UInt32(headDim),
            qUpStride: UInt32(qUpStride), compressRatio: UInt32(compressRatio),
            slidingWindow: UInt32(slidingWindow), ringMask: UInt32(ringCap - 1),
            compBudget: UInt32(compBudget), listStride: UInt32(listStride),
            useBlockList: 1, hasSink: 0
        )
        guard let (cb1, enc1) = hal.begin() else { XCTFail("hal.begin"); return }
        enc1.setComputePipelineState(psoMMA)
        qUp.bind(enc1, index: 0); compKV.bind(enc1, index: 1); swaKV.bind(enc1, index: 2)
        bList.bind(enc1, index: 3); bCount.bind(enc1, index: 4); sink.bind(enc1, index: 5)
        outMMA.bind(enc1, index: 6); partML.bind(enc1, index: 7)
        enc1.setBytes(&params, length: MemoryLayout<QWHCAAttnOperator.AttnParams>.stride, index: 8)
        enc1.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)
        let p1 = outMMA.region.pointer.advanced(by: outMMA.offset).assumingMemoryBound(to: UInt16.self)
        XCTAssertTrue((0..<(qHeads * headDim)).allSatisfy { Float(Float16(bitPattern: p1[$0])).isFinite })

        // Case 2: negative blockCount[t] must clamp to 0 compressed slots without OOB.
        arena.write(bCount, from: [Int32(-5)])
        guard let (cb2, enc2) = hal.begin() else { XCTFail("hal.begin"); return }
        enc2.setComputePipelineState(psoMMA)
        qUp.bind(enc2, index: 0); compKV.bind(enc2, index: 1); swaKV.bind(enc2, index: 2)
        bList.bind(enc2, index: 3); bCount.bind(enc2, index: 4); sink.bind(enc2, index: 5)
        outMMA.bind(enc2, index: 6); partML.bind(enc2, index: 7)
        enc2.setBytes(&params, length: MemoryLayout<QWHCAAttnOperator.AttnParams>.stride, index: 8)
        enc2.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        let p2 = outMMA.region.pointer.advanced(by: outMMA.offset).assumingMemoryBound(to: UInt16.self)
        XCTAssertTrue((0..<(qHeads * headDim)).allSatisfy { Float(Float16(bitPattern: p2[$0])).isFinite })
    }
}
