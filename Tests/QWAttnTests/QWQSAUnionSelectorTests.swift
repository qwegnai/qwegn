// QWQSAUnionSelectorTests.swift — 0-ULP parity tests for tiled flat QSA scoring and
// M-row (2..8) e-means tiled coarse scoring + macro-boundary per-row cluster counts.

import XCTest
import Metal
import Foundation
@testable import QWAttn
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

final class QWQSAUnionSelectorTests: XCTestCase {
    private static func makeHal(idxHeads: Int, idxDim: Int) throws -> QWHal {
        let base = QWLSATests.hal.geometry.descriptor
        let desc = QWModelDescriptor(
            family: base.family, modelType: base.modelType, capabilities: base.capabilities,
            hidden: base.hidden, vocab: base.vocab, denseIntermediate: base.denseIntermediate,
            numLayers: base.numLayers, layerTypes: base.layerTypes, fullAttentionInterval: base.fullAttentionInterval,
            rmsEps: base.rmsEps, maxPositionEmbeddings: base.maxPositionEmbeddings,
            qHeads: base.qHeads, kvHeads: base.kvHeads, headDim: base.headDim,
            attnOutputGate: base.attnOutputGate, partialRotaryFactor: base.partialRotaryFactor, ropeTheta: base.ropeTheta,
            indexerHeads: idxHeads, indexerKvHeads: 1, indexerHeadDim: idxDim, indexerBudget: 2048, indexerCompressRatio: 4,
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

    private static func fillSynthetic(
        pooledPtr: UnsafeMutablePointer<UInt16>,
        qPtr: UnsafeMutablePointer<Float>,
        numPools: Int, rows: Int, heads: Int, dim: Int, seed: UInt64
    ) {
        var rng = seed
        func nextF() -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: rng) >> 40) / Float(1 << 23)
        }
        for p in 0..<numPools {
            let group = p / 32
            for d in 0..<dim {
                let sig: Float = (d % 16 == group % 16) ? 1.4 : 0.08
                pooledPtr[p * dim + d] = Float16(sig + 0.12 * nextF()).bitPattern
            }
        }
        for r in 0..<rows {
            for h in 0..<heads {
                for d in 0..<dim {
                    let base: Float = (d % 16 == (h + (r / 4)) % 16) ? 1.0 : -0.15
                    qPtr[(r * heads + h) * dim + d] = base + 0.08 * nextF()
                }
            }
        }
    }

    func testFlatTiledScoresZeroULPParityAcrossHeadsAndRows() throws {
        for (heads, rows) in [(4, 8), (8, 5), (4, 2)] {
            let dim = 128
            let hal = try Self.makeHal(idxHeads: heads, idxDim: dim)
            let numBlocks = 1024
            let pos0 = numBlocks * 4 - rows
            let bufLen = 8 << 20
            guard let buf = hal.device.makeBuffer(length: bufLen, options: .storageModeShared) else {
                return XCTFail("buffer allocation failed")
            }
            memset(buf.contents(), 0, bufLen)
            let reg = QWMRegion(buffer: buf, base: 0, length: bufLen)
            var cursor = 0
            func alloc(_ shape: [Int], _ dtype: QWDType) -> QWTensorValue {
                let tv = QWTensorValue(region: reg, offset: cursor, shape: QWTensorShape(shape, dtype))
                cursor = (cursor + max(256, tv.bytes) + 255) & ~255
                return tv
            }
            let pooled = alloc([numBlocks, dim], .f16)
            let idxQ = alloc([rows, heads * dim], .f32)
            let scoresRef = alloc([rows, numBlocks], .i32)
            let scoresTiled = alloc([rows, numBlocks], .i32)
            Self.fillSynthetic(
                pooledPtr: reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self),
                qPtr: reg.pointer.advanced(by: idxQ.offset).assumingMemoryBound(to: Float.self),
                numPools: numBlocks, rows: rows, heads: heads, dim: dim,
                seed: 0xA11CE ^ UInt64(heads * 31 + rows)
            )
            let rawPso = try hal.pipeline("qwg_qsa_scores")
            let tiledPso = try hal.pipeline("qwg_qsa_scores_tiled")
            guard let (cb, enc) = hal.begin() else { return XCTFail("begin failed") }
            let chunks = (numBlocks + 255) / 256
            enc.setComputePipelineState(rawPso)
            enc.bindTensors(idxQ, pooled, scoresRef, startIndex: 0)
            enc.setUInt32s(rows, 512, pos0, numBlocks, startIndex: 3)
            enc.setThreadgroupMemoryLength(max(16, heads * dim * 4), index: 0)
            enc.dispatchThreadgroups(MTLSize(width: chunks, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(tiledPso)
            enc.bindTensors(idxQ, pooled, scoresTiled, startIndex: 0)
            enc.setUInt32s(rows, 512, pos0, numBlocks, startIndex: 3)
            enc.dispatchThreadgroups(MTLSize(width: chunks, height: (rows + 7) / 8, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let refPtr = reg.pointer.advanced(by: scoresRef.offset).assumingMemoryBound(to: UInt32.self)
            let tilPtr = reg.pointer.advanced(by: scoresTiled.offset).assumingMemoryBound(to: UInt32.self)
            for r in 0..<rows {
                let n = (pos0 + r + 1) / 4
                for b in 0..<n {
                    let idx = r * numBlocks + b
                    XCTAssertEqual(tilPtr[idx], refPtr[idx],
                                   "0-ULP mismatch heads=\(heads) rows=\(rows) r=\(r) b=\(b)")
                }
            }
        }
    }

    private func verifyEmeansUnionParity(rows: Int, posOffsetFromMacroEnd: Int) throws {
        let heads = 4, dim = 128, blockTopK = 512
        let hal = try Self.makeHal(idxHeads: heads, idxDim: dim)
        let numMacros = 18
        let totalPools = numMacros * QWCoarsePoolIndex.macroChunkPools + 16
        let numClusters = numMacros * QWCoarsePoolIndex.clustersPerMacro
        let maxBatchRows = 32
        let candCap = 14_336
        let pos0 = numMacros * 4096 + posOffsetFromMacroEnd
        let bufLen = 48 << 20
        guard let buf = hal.device.makeBuffer(length: bufLen, options: .storageModeShared) else {
            return XCTFail("buffer allocation failed")
        }
        memset(buf.contents(), 0, bufLen)
        let reg = QWMRegion(buffer: buf, base: 0, length: bufLen)
        var cursor = 0
        func alloc(_ shape: [Int], _ dtype: QWDType) -> QWTensorValue {
            let tv = QWTensorValue(region: reg, offset: cursor, shape: QWTensorShape(shape, dtype))
            cursor = (cursor + max(256, tv.bytes) + 255) & ~255
            return tv
        }
        let pooled = alloc([totalPools, dim], .f16)
        let idxQ = alloc([rows, heads * dim], .f32)
        let centroids = alloc([numClusters, dim], .f16)
        let members = alloc([numMacros * 512], .i32)
        let spans = alloc([numClusters], .i32)
        let cScore = alloc([maxBatchRows, numClusters], .i32)
        let uHist = alloc([maxBatchRows, 512], .i32)
        let candState = alloc([maxBatchRows * 2], .i32)
        let candPools = alloc([maxBatchRows, candCap], .i32)
        let candU = alloc([maxBatchRows, candCap], .i32)
        let listSerial = alloc([rows, blockTopK], .i32)
        let listUnion = alloc([rows, blockTopK], .i32)
        let dummyScores = alloc([1], .i32)

        Self.fillSynthetic(
            pooledPtr: reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self),
            qPtr: reg.pointer.advanced(by: idxQ.offset).assumingMemoryBound(to: Float.self),
            numPools: totalPools, rows: rows, heads: heads, dim: dim,
            seed: 0x5EED ^ UInt64(rows * 17 + abs(posOffsetFromMacroEnd))
        )

        let pipes = try QWCoarsePoolIndex.Pipelines(hal: hal)
        let csr = QWCoarsePoolIndex.LayerCSR(
            centroids: centroids, memberPools: members, clusterSpans: spans, maxMacros: numMacros)
        guard let (cbC, encC) = hal.begin() else { return XCTFail("cluster begin failed") }
        QWCoarsePoolIndex.encodeClusterMacros(
            encC, pso: pipes.cluster1024, widePso: pipes.cluster1024Wide,
            pooledKeys: pooled, csr: csr, startMacro: 0, numMacros: numMacros, indexDim: dim)
        hal.end(cbC, encC)
        cbC.waitUntilCompleted()
        XCTAssertNil(cbC.error)

        let scratch = QWCoarsePoolIndex.Scratch(
            cScore: cScore, uHist: uHist, candState: candState, candPools: candPools,
            candU: candU, maxBatchRows: maxBatchRows, clusterStride: numClusters, candCap: candCap)
        let clusters = QWQSACacheState.LSAClusterState(
            centroids: centroids, bucketMembers: members, bucketSizes: spans,
            emeansScratch: scratch, maxUnits: numMacros)

        // Serial M=1 reference per row.
        for r in 0..<rows {
            guard let (cb, enc) = hal.begin() else { return XCTFail("serial begin failed") }
            let qRow = idxQ.slice(byteOffset: r * heads * dim * 4, count: heads * dim, dtype: .f32)
            let lRow = listSerial.slice(byteOffset: r * blockTopK * 4, count: blockTopK, dtype: .i32)
            try QWQSAEncoders.encodeQSASelect(
                enc, hal: hal, idxQ: qRow, pooled: pooled, list: lRow,
                rows: 1, blockTopK: blockTopK, pos0: pos0 + r,
                scores: dummyScores, lsaClusters: clusters)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }

        // Batched M-row tiled coarse scoring path (native per-row cluster count across macro boundaries).
        guard let (cbU, encU) = hal.begin() else { return XCTFail("union begin failed") }
        try QWQSAEncoders.encodeQSASelect(
            encU, hal: hal, idxQ: idxQ, pooled: pooled, list: listUnion,
            rows: rows, blockTopK: blockTopK, pos0: pos0,
            scores: dummyScores, lsaClusters: clusters)
        hal.end(cbU, encU)
        cbU.waitUntilCompleted()
        XCTAssertNil(cbU.error)

        let sPtr = reg.pointer.advanced(by: listSerial.offset).assumingMemoryBound(to: Int32.self)
        let uPtr = reg.pointer.advanced(by: listUnion.offset).assumingMemoryBound(to: Int32.self)
        for r in 0..<rows {
            for k in 0..<blockTopK {
                XCTAssertEqual(uPtr[r * blockTopK + k], sPtr[r * blockTopK + k],
                               "0-ULP list mismatch rows=\(rows) off=\(posOffsetFromMacroEnd) r=\(r) k=\(k)")
            }
        }
        // Verify uHist zero-at-rest invariant after batched union selection.
        let hPtr = reg.pointer.advanced(by: uHist.offset).assumingMemoryBound(to: UInt32.self)
        for i in 0..<(rows * 512) {
            XCTAssertEqual(hPtr[i], 0, "uHist not restored to zero at index \(i)")
        }
    }

    func testEmeansUnionZeroULPParityAcrossBatchSizesAndMacroBoundary() throws {
        try verifyEmeansUnionParity(rows: 2, posOffsetFromMacroEnd: 20)
        try verifyEmeansUnionParity(rows: 5, posOffsetFromMacroEnd: 20)
        try verifyEmeansUnionParity(rows: 8, posOffsetFromMacroEnd: 20)
        // Crosses 4096-token macro boundary across rows -> native per-row cluster count with zero duplicates.
        try verifyEmeansUnionParity(rows: 8, posOffsetFromMacroEnd: -4)
    }

    func testLegacyWardSub68KUsesExactMultiTGFlatSelector() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try Self.makeHal(idxHeads: 4, idxDim: 128)
        let rows = 8, heads = 4, dim = 128, blockTopK = 512, pos0 = 49_152
        let totalPools = (pos0 + rows + 4) / 4
        let numSuper = (pos0 + rows) / 512 + 1
        let maxBuckets = numSuper * 64
        let bufLen = 32 << 20
        guard let buf = hal.device.makeBuffer(length: bufLen, options: .storageModeShared) else {
            return XCTFail("buffer allocation failed")
        }
        memset(buf.contents(), 0, bufLen)
        let reg = QWMRegion(buffer: buf, base: 0, length: bufLen)
        var cursor = 0
        func alloc(_ shape: [Int], _ dtype: QWDType) -> QWTensorValue {
            let tv = QWTensorValue(region: reg, offset: cursor, shape: QWTensorShape(shape, dtype))
            cursor = (cursor + max(256, tv.bytes) + 255) & ~255
            return tv
        }
        let pooled = alloc([totalPools, dim], .f16)
        let idxQ = alloc([rows, heads, dim], .f32)
        let scores = alloc([rows * totalPools], .i32)
        let partS = alloc([rows * 4096], .i32)
        let partI = alloc([rows * 4096], .i32)
        let centroids = alloc([maxBuckets * dim], .f16)
        let members = alloc([maxBuckets], .i32)
        let sizes = alloc([max(1, maxBuckets / 4)], .i32)
        let listExact = alloc([rows, blockTopK], .i32)
        let listWard = alloc([rows, blockTopK], .i32)

        Self.fillSynthetic(
            pooledPtr: reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self),
            qPtr: reg.pointer.advanced(by: idxQ.offset).assumingMemoryBound(to: Float.self),
            numPools: totalPools, rows: rows, heads: heads, dim: dim, seed: 0x46A0_C0DE
        )
        let wardClusters = QWQSACacheState.LSAClusterState(
            centroids: centroids, bucketMembers: members, bucketSizes: sizes, emeansScratch: nil, maxUnits: numSuper
        )
        guard let (cb, enc) = hal.begin() else { return XCTFail("begin failed") }
        _ = try QWQSAEncoders.encodeLSAClusterRange(
            enc, hal: hal, pooled: pooled, clusters: wardClusters, pos0: 0, count: pos0, indexDim: dim
        )
        enc.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listExact,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: nil, partScores: partS, partIdx: partI
        )
        enc.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listWard,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: wardClusters, partScores: partS, partIdx: partI
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let ePtr = reg.pointer.advanced(by: listExact.offset).assumingMemoryBound(to: Int32.self)
        let wPtr = reg.pointer.advanced(by: listWard.offset).assumingMemoryBound(to: Int32.self)
        for i in 0..<(rows * blockTopK) {
            XCTAssertEqual(wPtr[i], ePtr[i], "sub-68K Ward verify must match exact multi-TG flat 0-ULP at index \(i)")
        }
    }
}
