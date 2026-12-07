// QWHFPLENgramRowsTests.swift — Tests numeric PLE shard sorting, router constants, prewarm & search order.
import Foundation
import XCTest
@testable import QWCore
@testable import QWHyperPLE
@testable import QWQuant

final class QWHFPLENgramRowsTests: XCTestCase {
    private var rootDir: URL!

    override func setUpWithError() throws {
        rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("hf-ple-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: rootDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: rootDir)
    }

    private func writePLESnapshot(in dir: URL, shardCount: Int, rowsPerShard: Int, headDim: Int) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var weightMap: [String: String] = [:]
        // Write shards in reverse order and include shard_10 to verify numeric (not lexicographic) sorting.
        for s in (0..<shardCount).reversed() {
            let fileName = String(format: "ple-%05d.safetensors", s)
            let tName = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_\(s)"
            var specs = [QWSafeTensorsWriter.TensorSpec(name: tName, dtype: .bf16, shape: [rowsPerShard, headDim])]
            if s == 0 {
                specs.append(.init(name: "model.layers.1.ple.ple_embedding.layer_multipliers", dtype: .i64, shape: [3]))
                specs.append(.init(name: "model.layers.1.ple.ple_embedding.ngram_heads_offsets", dtype: .i32, shape: [2]))
                specs.append(.init(name: "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", dtype: .i64, shape: [2]))
            }
            let w = try QWSafeTensorsWriter(url: dir.appendingPathComponent(fileName), tensors: specs)
            var words = [UInt16](repeating: 0, count: rowsPerShard * headDim)
            for r in 0..<rowsPerShard {
                let globalRow = s * rowsPerShard + r
                let val = QWBF16.fromFloatRNE(Float(globalRow) + 0.5)
                for c in 0..<headDim { words[r * headDim + c] = val }
            }
            try w.append(tensor: tName, elements: words)
            if s == 0 {
                try w.append(tensor: "model.layers.1.ple.ple_embedding.layer_multipliers", elements: [Int64(11), 23, 37])
                try w.append(tensor: "model.layers.1.ple.ple_embedding.ngram_heads_offsets", elements: [Int32(0), 100])
                try w.append(tensor: "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", elements: [Int64(100), 101])
                weightMap["model.layers.1.ple.ple_embedding.layer_multipliers"] = fileName
                weightMap["model.layers.1.ple.ple_embedding.ngram_heads_offsets"] = fileName
                weightMap["model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = fileName
            }
            try w.finish()
            weightMap[tName] = fileName
        }
        // Include a missing non-PLE shard in index.json to verify onlyPLE ignores non-PLE shards.
        weightMap["model.layers.0.self_attn.q_proj.weight"] = "absent-main-shard.safetensors"
        let idx: [String: Any] = ["metadata": ["total_size": 0], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: idx, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
    }

    private func writeMinimalNgramBin(at url: URL, rows: Int, headDim: Int, fillValue: Float) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let rowBytes = headDim * 2
        let rps = QWNgramFormat.sectorSize / rowBytes
        let sectors = (rows + rps - 1) / rps
        let dataOffset = ((max(QWNgramFormat.headerBytes, QWNgramFormat.sectorSize) + QWNgramFormat.sectorSize - 1)
            / QWNgramFormat.sectorSize) * QWNgramFormat.sectorSize
        var header = Data(repeating: 0, count: dataOffset)
        func putU16(_ off: Int, _ val: UInt16) {
            var le = val.littleEndian
            withUnsafeBytes(of: &le) { (raw: UnsafeRawBufferPointer) in header.replaceSubrange(off..<(off + 2), with: raw) }
        }
        func putU32(_ off: Int, _ val: UInt32) {
            var le = val.littleEndian
            withUnsafeBytes(of: &le) { (raw: UnsafeRawBufferPointer) in header.replaceSubrange(off..<(off + 4), with: raw) }
        }
        func putU64(_ off: Int, _ val: UInt64) {
            var le = val.littleEndian
            withUnsafeBytes(of: &le) { (raw: UnsafeRawBufferPointer) in header.replaceSubrange(off..<(off + 8), with: raw) }
        }
        putU64(0, QWNgramFormat.magic)
        putU16(8, 1) // version 1 = BF16
        putU16(10, 0)
        putU32(12, 0) // dtype 0 = BF16
        putU64(16, UInt64(rows))
        putU16(24, UInt16(headDim))
        putU16(26, UInt16(rowBytes))
        putU32(28, 0)
        putU64(32, UInt64(dataOffset))
        var data = header
        var body = Data(repeating: 0, count: sectors * QWNgramFormat.sectorSize)
        let bf = QWBF16.fromFloatRNE(fillValue).littleEndian
        let b0 = UInt8(bf & 0xFF), b1 = UInt8(bf >> 8)
        for id in 0..<rows {
            let base = (id / rps) * QWNgramFormat.sectorSize + (id % rps) * rowBytes
            for c in 0..<headDim { body[base + c * 2] = b0; body[base + c * 2 + 1] = b1 }
        }
        data.append(body)
        try data.write(to: url)
    }

    private func makePLEDescriptor(companionQWP: String? = nil, pleSourceDir: String? = nil) -> QWModelDescriptor {
        QWModelDescriptor(
            family: .qwen3Dense, modelType: "qwen3", capabilities: [.ple],
            hidden: 64, vocab: 64, denseIntermediate: 64, numLayers: 2,
            layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 256,
            qHeads: 2, kvHeads: 2, headDim: 32, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 10000.0,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil,
            sharedExpertIntermediate: nil, expertGateType: nil,
            hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: [2], pleEmbedDim: 64, pleConvKernel: 4,
            ngramSize: 3, headsPerNgram: 1, ngramVocabSizeBase: 16,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            qwegnCompanionQWP: companionQWP, qwegnPLESourceDir: pleSourceDir
        )
    }

    func testNumericShardSortRouterConstantsAndCappedPrewarm() throws {
        let pleDir = rootDir.appendingPathComponent("ple-shards", isDirectory: true)
        try writePLESnapshot(in: pleDir, shardCount: 12, rowsPerShard: 4, headDim: 32)

        let rows = try QWHFPLENgramRows(directory: pleDir)
        XCTAssertEqual(rows.shardCount, 12)
        XCTAssertEqual(rows.headDim, 32)
        XCTAssertEqual(rows.rowCount, 48)
        XCTAssertEqual(rows.routerConstantsByLayer[1], PLERouterConstants(
            layerMultipliers: [11, 23, 37], ngramHeadsOffsets: [0, 100], ngramHeadsVocabSizes: [100, 101]))

        // Verify shard_10 rows (global IDs 40..43) sit after shard_9 (36..39), not after shard_1!
        XCTAssertEqual(rows.row(0)[0], 0.5, accuracy: 1e-3)
        XCTAssertEqual(rows.row(8)[0], 8.5, accuracy: 1e-3)
        XCTAssertEqual(rows.row(40)[0], 40.5, accuracy: 1e-3)
        XCTAssertEqual(rows.row(47)[0], 47.5, accuracy: 1e-3)

        // Cap prewarm to 3 rows (3 * 64 B = 192 B), with duplicates and out-of-range IDs ignored.
        let stats = try rows.prewarm(rowIDs: [40, 40, -1, 999, 12, 47, 0, 8], maxCacheBytes: 3 * 64)
        XCTAssertEqual(stats.rows, 3)
        XCTAssertEqual(stats.bytes, 3 * 64)
        XCTAssertEqual(rows.row(40)[0], 40.5, accuracy: 1e-3)
        XCTAssertEqual(rows.row(12)[0], 12.5, accuracy: 1e-3)
        XCTAssertEqual(rows.row(0)[0], 0.5, accuracy: 1e-3) // uncached fallback still works
    }

    func testResolvePLEBackingSearchOrder() throws {
        let modelDir = rootDir.appendingPathComponent("model", isDirectory: true)
        let compQWPDir = rootDir.appendingPathComponent("companion-qwp", isDirectory: true)
        let pleSrcDir = rootDir.appendingPathComponent("ple-src", isDirectory: true)
        let explicitBin = rootDir.appendingPathComponent("explicit-ngram.bin")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try writePLESnapshot(in: pleSrcDir, shardCount: 2, rowsPerShard: 4, headDim: 32)

        // 4. qwegn_ple_source_dir when no ngram.bin exists.
        let desc4 = makePLEDescriptor(companionQWP: compQWPDir.path, pleSourceDir: pleSrcDir.path)
        let r4 = try QWHFPLENgramRows.resolvePLEBacking(modelDir: modelDir, descriptor: desc4)
        XCTAssertTrue(r4 is QWHFPLENgramRows)
        XCTAssertEqual(r4.row(5)[0], 5.5, accuracy: 1e-3)

        // 3. qwegn_companion_qwp/assets/ngram.bin beats qwegn_ple_source_dir.
        try writeMinimalNgramBin(at: compQWPDir.appendingPathComponent("assets/ngram.bin"), rows: 8, headDim: 32, fillValue: 33.0)
        let r3 = try QWHFPLENgramRows.resolvePLEBacking(modelDir: modelDir, descriptor: desc4)
        XCTAssertTrue(r3 is FNNgramBinRows)
        XCTAssertEqual(r3.row(0)[0], 33.0, accuracy: 1e-3)

        // 2. <modelDir>/assets/ngram.bin beats companion QWP.
        try writeMinimalNgramBin(at: modelDir.appendingPathComponent("assets/ngram.bin"), rows: 8, headDim: 32, fillValue: 22.0)
        let r2 = try QWHFPLENgramRows.resolvePLEBacking(modelDir: modelDir, descriptor: desc4)
        XCTAssertEqual(r2.row(0)[0], 22.0, accuracy: 1e-3)

        // 1. Explicit --companion-ngram beats everything.
        try writeMinimalNgramBin(at: explicitBin, rows: 8, headDim: 32, fillValue: 11.0)
        let r1 = try QWHFPLENgramRows.resolvePLEBacking(modelDir: modelDir, descriptor: desc4, companionNgramPath: explicitBin)
        XCTAssertEqual(r1.row(0)[0], 11.0, accuracy: 1e-3)
    }
}
