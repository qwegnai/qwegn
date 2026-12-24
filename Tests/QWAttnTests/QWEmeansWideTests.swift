// QWEmeansWideTests.swift — Tests for 256-dim and arbitrary indexer-head e-means clustering & QSA selection.

import XCTest
import Metal
import Foundation
@testable import QWAttn
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

final class QWEmeansWideTests: XCTestCase {
    private static func wideHal(heads: Int, dim: Int) throws -> QWHal {
        let base = QWLSATests.hal.geometry.descriptor
        let desc = QWModelDescriptor(
            family: base.family, modelType: base.modelType, capabilities: base.capabilities,
            hidden: base.hidden, vocab: base.vocab, denseIntermediate: base.denseIntermediate,
            numLayers: base.numLayers, layerTypes: base.layerTypes, fullAttentionInterval: base.fullAttentionInterval,
            rmsEps: base.rmsEps, maxPositionEmbeddings: base.maxPositionEmbeddings,
            qHeads: base.qHeads, kvHeads: base.kvHeads, headDim: base.headDim,
            attnOutputGate: base.attnOutputGate, partialRotaryFactor: base.partialRotaryFactor, ropeTheta: base.ropeTheta,
            indexerHeads: heads, indexerKvHeads: 1, indexerHeadDim: dim, indexerBudget: 256, indexerCompressRatio: 4,
            numExperts: base.numExperts, expertsPerTok: base.expertsPerTok,
            moeIntermediate: base.moeIntermediate, sharedExpertIntermediate: base.sharedExpertIntermediate,
            expertGateType: base.expertGateType, hcCount: base.hcCount, hcLowrank: base.hcLowrank,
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

    private func verifyWideQSA(heads: Int, dim: Int) throws {
        let hal = try Self.wideHal(heads: heads, dim: dim)
        let pipes = try QWCoarsePoolIndex.Pipelines(hal: hal)
        let numMacros = 2
        let numPools = numMacros * QWCoarsePoolIndex.macroChunkPools
        let numClusters = numMacros * QWCoarsePoolIndex.clustersPerMacro
        let rows = 8
        let budgetBlocks = 32
        let candCap = 4096

        let bufLen = 16 << 20
        guard let buf = hal.device.makeBuffer(length: bufLen, options: .storageModeShared) else {
            return XCTFail("failed to allocate buffer")
        }
        memset(buf.contents(), 0, bufLen)
        let reg = QWMRegion(buffer: buf, base: 0, length: bufLen)
        var cursor = 0
        func alloc(_ shape: [Int], _ dtype: QWDType) -> QWTensorValue {
            let s = QWTensorShape(shape, dtype)
            let tv = QWTensorValue(region: reg, offset: cursor, shape: s)
            cursor = (cursor + max(256, tv.bytes) + 255) & ~255
            return tv
        }

        let pooled = alloc([numPools, dim], .f16)
        let idxQ = alloc([rows, heads * dim], .f32)
        let centroids = alloc([numClusters, dim], .f16)
        let members = alloc([numMacros * QWCoarsePoolIndex.macroChunkPools / 2], .i32)
        let spans = alloc([numClusters], .i32)
        let cScore = alloc([rows, numClusters], .i32)
        let uHist = alloc([rows, 512], .i32)
        let candState = alloc([rows * 2], .i32)
        let candPools = alloc([rows, candCap], .i32)
        let candU = alloc([rows, candCap], .i32)
        let listA = alloc([rows, budgetBlocks], .i32)
        let listB = alloc([rows, budgetBlocks], .i32)
        let listFlat = alloc([rows, budgetBlocks], .i32)

        let pPtr = reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self)
        var rng: UInt64 = UInt64(0x9E37_79B9) ^ UInt64(heads * 257 + dim)
        func nextF() -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: rng) >> 40) / Float(1 << 23)
        }
        for p in 0..<numPools {
            let group = p / 32
            for d in 0..<dim {
                let signal: Float = (d % 16 == group % 16) ? 1.5 : 0.1
                pPtr[p * dim + d] = Float16(signal + 0.15 * nextF()).bitPattern
            }
        }
        let qPtr = reg.pointer.advanced(by: idxQ.offset).assumingMemoryBound(to: Float.self)
        for r in 0..<rows {
            for h in 0..<heads {
                for d in 0..<dim {
                    qPtr[(r * heads + h) * dim + d] = ((d % 16 == (r + h) % 16) ? 1.0 : -0.2) + 0.1 * nextF()
                }
            }
        }

        guard let (cb1, enc1) = hal.begin() else { return XCTFail("begin cluster cb failed") }
        let csr = QWCoarsePoolIndex.LayerCSR(
            centroids: centroids, memberPools: members, clusterSpans: spans, maxMacros: numMacros)
        QWCoarsePoolIndex.encodeClusterMacros(
            enc1, pso: pipes.cluster1024, widePso: pipes.cluster1024Wide,
            pooledKeys: pooled, csr: csr, startMacro: 0, numMacros: numMacros, indexDim: dim)
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)

        let spanPtr = reg.pointer.advanced(by: spans.offset).assumingMemoryBound(to: UInt16.self)
        for m in 0..<numMacros {
            var seen = Set<Int>()
            var total = 0
            let mPtr = reg.pointer.advanced(by: members.offset + m * 2048).assumingMemoryBound(to: UInt16.self)
            for c in 0..<QWCoarsePoolIndex.clustersPerMacro {
                let cGlobal = m * QWCoarsePoolIndex.clustersPerMacro + c
                let off = Int(spanPtr[cGlobal * 2])
                let cnt = Int(spanPtr[cGlobal * 2 + 1])
                XCTAssertEqual(off, total)
                total += cnt
                for i in 0..<cnt { seen.insert(Int(mPtr[off + i])) }
            }
            XCTAssertEqual(total, QWCoarsePoolIndex.macroChunkPools)
            XCTAssertEqual(seen.count, QWCoarsePoolIndex.macroChunkPools)
        }

        let psoCoarse = try hal.pipeline("qwg_emeans_qsa_score_coarse")
        let psoCoarseTiled = try hal.pipeline("qwg_emeans_qsa_score_coarse_tiled")
        let psoCands = try hal.pipeline("qwg_emeans_qsa_score_cands")
        let psoFallback = try hal.pipeline("qwg_emeans_qsa_flat_fallback")
        let pos0 = numPools * 4 - rows
        let scratch = QWCoarsePoolIndex.Scratch(
            cScore: cScore, uHist: uHist, candState: candState, candPools: candPools,
            candU: candU, maxBatchRows: rows, clusterStride: numClusters, candCap: candCap)

        func runSelect(tiled: Bool, probe: Int, outList: QWTensorValue) throws {
            guard let (cb, enc) = hal.begin() else { return XCTFail("begin select cb failed") }
            var prm = QWCoarsePoolIndex.SelectParams(
                T: rows, pos0: pos0, indexDim: dim, budgetBlocks: budgetBlocks,
                windowBlocks: 0, hasSink: false, writeCount: false, listStride: budgetBlocks,
                rowStep: 1, maxRow: rows, clusterStride: numClusters,
                probeClusters: probe, candCap: candCap, idxHeads: heads)
            let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
            let tpg = MTLSize(width: 256, height: 1, depth: 1)
            if probe > 0 {
                enc.setComputePipelineState(tiled ? psoCoarseTiled : psoCoarse)
                idxQ.bind(enc, index: 0)
                centroids.bind(enc, index: 1)
                spans.bind(enc, index: 2)
                cScore.bind(enc, index: 3)
                uHist.bind(enc, index: 4)
                enc.setBytes(&prm, length: plen, index: 5)
                let grid = tiled
                    ? MTLSize(width: (numClusters + 31) / 32, height: (rows + 7) / 8, depth: 1)
                    : MTLSize(width: (numClusters + 255) / 256, height: rows, depth: 1)
                enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tpg)
            }
            QWCoarsePoolIndex.encodeHistCollectScoreFinalize(
                enc, pipelines: pipes, csr: csr, scratch: scratch,
                blockList: outList, blockCount: outList, params: &prm,
                numClusters: numClusters, maxMiddlePools: numPools,
                encodeScoreCands: { e, maxCand, p in
                    e.setComputePipelineState(psoCands)
                    idxQ.bind(e, index: 0)
                    pooled.bind(e, index: 1)
                    candState.bind(e, index: 2)
                    candPools.bind(e, index: 3)
                    candU.bind(e, index: 4)
                    e.setBytes(&p, length: plen, index: 5)
                    e.dispatchThreadgroups(MTLSize(width: (maxCand + 255) / 256, height: rows, depth: 1),
                                           threadsPerThreadgroup: tpg)
                },
                encodeFlatFallback: { e, p in
                    e.setComputePipelineState(psoFallback)
                    idxQ.bind(e, index: 0)
                    pooled.bind(e, index: 1)
                    candState.bind(e, index: 2)
                    outList.bind(e, index: 3)
                    outList.bind(e, index: 4)
                    e.setBytes(&p, length: plen, index: 5)
                    e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                           threadsPerThreadgroup: tpg)
                })
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }

        try runSelect(tiled: false, probe: 64, outList: listA)
        try runSelect(tiled: true, probe: 64, outList: listB)
        try runSelect(tiled: false, probe: 0, outList: listFlat)

        func readRow(_ t: QWTensorValue, row: Int) -> [Int32] {
            let p = reg.pointer.advanced(by: t.offset + row * budgetBlocks * 4).assumingMemoryBound(to: Int32.self)
            return (0..<budgetBlocks).map { p[$0] }
        }
        for r in 0..<rows {
            let a = readRow(listA, row: r)
            let b = readRow(listB, row: r)
            let flat = readRow(listFlat, row: r)
            XCTAssertEqual(a, a.sorted(), "row \(r) coarse must be sorted")
            XCTAssertEqual(b, b.sorted(), "row \(r) coarse-tiled must be sorted")
            XCTAssertEqual(flat, flat.sorted(), "row \(r) flat must be sorted")
            XCTAssertEqual(Set(a).count, budgetBlocks)
            XCTAssertEqual(Set(flat).count, budgetBlocks)
            // Scalar vs tiled coarse scores should produce near-identical selected clusters.
            XCTAssertGreaterThanOrEqual(Set(a).intersection(b).count, budgetBlocks - 2,
                                        "coarse scalar vs tiled diverged at row \(r)")
        }
    }

    func testWideEmeansClusterAndQSA4Heads256Dim() throws {
        try verifyWideQSA(heads: 4, dim: 256)
    }

    func testWideEmeansClusterAndQSA8Heads256Dim() throws {
        try verifyWideQSA(heads: 8, dim: 256)
    }

    func testWideEmeansHardCapacityCapOnSkewedMacro() throws {
        let dim = 256
        let hal = try Self.wideHal(heads: 4, dim: dim)
        let pipes = try QWCoarsePoolIndex.Pipelines(hal: hal)
        let bufLen = 4 << 20
        guard let buf = hal.device.makeBuffer(length: bufLen, options: .storageModeShared) else {
            return XCTFail("failed to allocate buffer")
        }
        memset(buf.contents(), 0, bufLen)
        let reg = QWMRegion(buffer: buf, base: 0, length: bufLen)
        let pooled = QWTensorValue(region: reg, offset: 0, shape: QWTensorShape([1024, dim], .f16))
        let centroids = QWTensorValue(region: reg, offset: 1 << 20, shape: QWTensorShape([64, dim], .f16))
        let members = QWTensorValue(region: reg, offset: 2 << 20, shape: QWTensorShape([512], .i32))
        let spans = QWTensorValue(region: reg, offset: (2 << 20) + 4096, shape: QWTensorShape([64], .i32))
        let pPtr = reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self)
        for p in 0..<1024 {
            if p == 999 {
                pPtr[p * dim + 200] = Float16(1.0).bitPattern
            } else {
                pPtr[p * dim] = Float16(1.0).bitPattern
            }
        }
        let csr = QWCoarsePoolIndex.LayerCSR(centroids: centroids, memberPools: members, clusterSpans: spans, maxMacros: 1)
        guard let (cb, enc) = hal.begin() else { return XCTFail("begin cb failed") }
        QWCoarsePoolIndex.encodeClusterMacros(
            enc, pso: pipes.cluster1024, widePso: pipes.cluster1024Wide,
            pooledKeys: pooled, csr: csr, startMacro: 0, numMacros: 1, indexDim: dim)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let sPtr = reg.pointer.advanced(by: spans.offset).assumingMemoryBound(to: UInt16.self)
        let mPtr = reg.pointer.advanced(by: members.offset).assumingMemoryBound(to: UInt16.self)
        var seen = Set<Int>()
        var expectedOff = 0
        for j in 0..<64 {
            let off = Int(sPtr[j * 2])
            let cnt = Int(sPtr[j * 2 + 1])
            XCTAssertEqual(off, expectedOff)
            XCTAssertLessThanOrEqual(cnt, QWCoarsePoolIndex.maxClusterCapacity)
            expectedOff += cnt
            for k in 0..<cnt { XCTAssertTrue(seen.insert(Int(mPtr[off + k])).inserted) }
        }
        XCTAssertEqual(expectedOff, 1024)
        XCTAssertEqual(seen.count, 1024)
    }
}
