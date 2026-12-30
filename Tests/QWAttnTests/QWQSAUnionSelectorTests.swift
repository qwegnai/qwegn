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

    func testPrefillMultiSlice8TGPartRadixMatchesSerialBitExact() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try Self.makeHal(idxHeads: 4, idxDim: 128)
        let rows = 16, heads = 4, dim = 128, blockTopK = 512, pos0 = 49_152
        let totalPools = (pos0 + rows + 4) / 4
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
        let partS8 = alloc([8 * 4096], .i32), partI8 = alloc([8 * 4096], .i32)
        let partS16 = alloc([rows * 4096], .i32), partI16 = alloc([rows * 4096], .i32)
        let listSerial = alloc([rows, blockTopK], .i32)
        let listTiled8 = alloc([rows, blockTopK], .i32)
        let listFull16 = alloc([rows, blockTopK], .i32)
        Self.fillSynthetic(
            pooledPtr: reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self),
            qPtr: reg.pointer.advanced(by: idxQ.offset).assumingMemoryBound(to: Float.self),
            numPools: totalPools, rows: rows, heads: heads, dim: dim, seed: 0x51A7_E024
        )
        let pPtr = reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self)
        for dup in [100, 2100, 4100, 6100, 8100, 10100] where dup < totalPools {
            for d in 0..<dim { pPtr[dup * dim + d] = pPtr[100 * dim + d] }
        }
        guard let (cb, enc) = hal.begin() else { return XCTFail("begin failed") }
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listSerial,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: nil, partScores: nil, partIdx: nil)
        enc.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listTiled8,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: nil, partScores: partS8, partIdx: partI8)
        enc.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listFull16,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: nil, partScores: partS16, partIdx: partI16)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let sPtr = reg.pointer.advanced(by: listSerial.offset).assumingMemoryBound(to: Int32.self)
        let tPtr = reg.pointer.advanced(by: listTiled8.offset).assumingMemoryBound(to: Int32.self)
        let fPtr = reg.pointer.advanced(by: listFull16.offset).assumingMemoryBound(to: Int32.self)
        for i in 0..<(rows * blockTopK) {
            XCTAssertEqual(tPtr[i], sPtr[i], "tiled-8 8-TG radix mismatch vs serial at \(i)")
            XCTAssertEqual(fPtr[i], sPtr[i], "full-16 8-TG radix mismatch vs serial at \(i)")
        }
    }

    func testUnboundedRadixTopKBitExactAcrossFastSRAMAndTieFallbacks() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try Self.makeHal(idxHeads: 4, idxDim: 128)
        let rows = 5, blockTopK = 512, pos0 = 49_152
        // Odd scoreStride exercises both aligned16 == true (even rows) and aligned16 == false (odd rows).
        let stride = (pos0 + rows + 1) / 4 + 3
        let bufLen = 4 << 20
        guard let buf = hal.device.makeBuffer(length: bufLen, options: .storageModeShared) else {
            return XCTFail("buffer allocation failed")
        }
        memset(buf.contents(), 0, bufLen)
        let reg = QWMRegion(buffer: buf, base: 0, length: bufLen)
        let scores = QWTensorValue(region: reg, offset: 0, shape: QWTensorShape([rows * stride], .i32))
        let listOff = (scores.bytes + 255) & ~255
        let list = QWTensorValue(region: reg, offset: listOff, shape: QWTensorShape([rows, blockTopK], .i32))
        let sPtr = reg.pointer.advanced(by: scores.offset).assumingMemoryBound(to: UInt32.self)

        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func nextU32() -> UInt32 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return UInt32(truncatingIfNeeded: state >> 32)
        }
        for r in 0..<rows {
            let n = (r + pos0 + 1) / 4
            for b in 0..<n {
                let u: UInt32
                switch r {
                case 0: // Fast 2-pass path (totalTop11 <= 1024) with heavy zeros and varied exponent/mantissa
                    u = (b % 3 == 0) ? 0 : Float(Float(nextU32() & 0xFFFF) / 256.0 + 0.01).bitPattern
                case 1: // Unaligned fast 2-pass path with exact threshold ties
                    u = (b < 200) ? Float(9.0).bitPattern : ((b < 900) ? Float(4.0).bitPattern : Float(0.5).bitPattern)
                case 2: // Clustered bin (totalTop11 > 1024, binCount <= 2048) -> hist2048 SRAM refine path
                    u = (b < 1500) ? (Float(2.0).bitPattern + UInt32(b % 1300)) : Float(0.1).bitPattern
                case 3: // Huge tie plateau (binCount > 2048) -> device refine + highest-index tie-break
                    u = (b < 3000) ? Float(3.0).bitPattern : Float(1.0).bitPattern
                default: // All-zero scores -> keeps highest 512 indices [n-512 ..< n]
                    u = 0
                }
                sPtr[r * stride + b] = u
            }
        }
        let pso = try hal.pipeline("qwg_qsa_topk_radix")
        guard let (cb, enc) = hal.begin() else { return XCTFail("begin failed") }
        enc.setComputePipelineState(pso)
        enc.bindTensors(scores, list, startIndex: 0)
        enc.setUInt32s(rows, blockTopK, pos0, stride, startIndex: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let lPtr = reg.pointer.advanced(by: list.offset).assumingMemoryBound(to: Int32.self)
        for r in 0..<rows {
            let n = (r + pos0 + 1) / 4
            var pairs: [(UInt32, Int)] = []
            pairs.reserveCapacity(n)
            for b in 0..<n { pairs.append((sPtr[r * stride + b], b)) }
            pairs.sort { ($0.0 != $1.0) ? ($0.0 > $1.0) : ($0.1 > $1.1) }
            let expected = pairs.prefix(blockTopK).map { Int32($0.1) }.sorted()
            for k in 0..<blockTopK {
                XCTAssertEqual(lPtr[r * blockTopK + k], expected[k],
                               "qwg_qsa_topk_radix mismatch row=\(r) k=\(k)")
            }
        }
    }

    func testSubSLCFlatScanWatermarkMatchesExactOracleWithEmeansClusters() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try Self.makeHal(idxHeads: 4, idxDim: 128)
        let flatCapPolar = QWQSAEncoders.slcFlatScanMaxPools(hal: hal, idxD: 128, usesPolarSidecars: true)
        let flatCapFP16 = QWQSAEncoders.slcFlatScanMaxPools(hal: hal, idxD: 128, usesPolarSidecars: false)
        XCTAssertGreaterThanOrEqual(flatCapPolar, 16_384)
        XCTAssertLessThanOrEqual(flatCapPolar, 32_768)
        XCTAssertGreaterThanOrEqual(flatCapPolar, flatCapFP16)

        let rows = 4, heads = 4, dim = 128, blockTopK = 512, pos0 = 49_152
        let totalPools = (pos0 + rows + 4) / 4
        let numMacros = totalPools / 1024
        let numClusters = numMacros * 64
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
        let pooled = alloc([totalPools, dim], .f16), idxQ = alloc([rows, heads, dim], .f32)
        let scores = alloc([rows * totalPools], .i32)
        let partS = alloc([rows * 4096], .i32), partI = alloc([rows * 4096], .i32)
        let listExact = alloc([rows, blockTopK], .i32), listWithEmeans = alloc([rows, blockTopK], .i32)
        let scratch = QWCoarsePoolIndex.Scratch(
            cScore: alloc([rows * numClusters], .f32), uHist: alloc([rows * 512], .i32),
            candState: alloc([rows * 16], .i32), candPools: alloc([rows * 4096], .i32),
            candU: alloc([rows * 4096], .i32), maxBatchRows: rows, clusterStride: numClusters, candCap: 4096)
        let clusters = QWQSACacheState.LSAClusterState(
            centroids: alloc([numClusters, dim], .f16), bucketMembers: alloc([numMacros * 512], .i32),
            bucketSizes: alloc([numClusters], .i32), emeansScratch: scratch, maxUnits: numMacros)
        Self.fillSynthetic(
            pooledPtr: reg.pointer.advanced(by: pooled.offset).assumingMemoryBound(to: UInt16.self),
            qPtr: reg.pointer.advanced(by: idxQ.offset).assumingMemoryBound(to: Float.self),
            numPools: totalPools, rows: rows, heads: heads, dim: dim, seed: 0x51C0_4800
        )
        guard let (cb, enc) = hal.begin() else { return XCTFail("begin failed") }
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listExact,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: nil, partScores: partS, partIdx: partI)
        enc.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listWithEmeans,
            rows: rows, blockTopK: blockTopK, pos0: pos0, scores: scores,
            lsaClusters: clusters, partScores: partS, partIdx: partI)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let ePtr = reg.pointer.advanced(by: listExact.offset).assumingMemoryBound(to: Int32.self)
        let cPtr = reg.pointer.advanced(by: listWithEmeans.offset).assumingMemoryBound(to: Int32.self)
        for i in 0..<(rows * blockTopK) {
            XCTAssertEqual(cPtr[i], ePtr[i], "sub-SLC rows<=8 with e-means clusters must match exact flat 0-ULP at \(i)")
        }
    }
}
