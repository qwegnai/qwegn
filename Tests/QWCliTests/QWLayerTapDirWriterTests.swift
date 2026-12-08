// QWLayerTapDirWriterTests.swift — Tests for two-tier tap staging, CSR teacher writer, tokenizer-compat, and layer-tap dir writer.

import CryptoKit
import Foundation
import Testing
@testable import QWCli
import QWQuant

private func makeTempDir(_ prefix: String) throws -> URL {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
}

private func sha256Hex(of url: URL) throws -> String {
    let data = try Data(contentsOf: url)
    return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func writeShard(
    dir: URL,
    name: String = "shard_00000.safetensors",
    rows: Int,
    seqLen: Int,
    inputIds: [Int32],
    lossMask: [UInt8],
    docIds: [Int32]?
) throws {
    var specs: [QWSafeTensorsWriter.TensorSpec] = [
        .init(name: "input_ids", dtype: .i32, shape: [rows, seqLen]),
        .init(name: "loss_mask", dtype: .u8, shape: [rows, seqLen]),
    ]
    if docIds != nil {
        specs.append(.init(name: "doc_id", dtype: .i32, shape: [rows, seqLen]))
    }
    let w = try QWSafeTensorsWriter(url: dir.appendingPathComponent(name), tensors: specs)
    try w.append(tensor: "input_ids", elements: inputIds)
    try w.append(tensor: "loss_mask", elements: lossMask)
    if let docIds { try w.append(tensor: "doc_id", elements: docIds) }
    try w.finish()
}

private func writeShardManifest(dir: URL, tokSHA: String = "sha_test", padId: Int = 0) throws {
    let obj: [String: Any] = [
        "tokenizer_sha256": tokSHA,
        "pad_token_id": padId,
        "hygiene_passed": true,
        "contaminated_rows_kept": 0,
    ]
    let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
    try data.write(to: dir.appendingPathComponent("manifest.json"))
}

@Test("QWLayerMajorTapStaging Host-RAM and NVMe tiers match direct QWTapExportStreamWriter SHA-256 byte-for-byte")
func stagingTwoTierByteExactParityAndCleanup() throws {
    let dir = try makeTempDir("qwstage-parity")
    defer { try? FileManager.default.removeItem(at: dir) }

    // 600 tokens x 3 taps x 64 hidden x 2 bytes = 230,400 bytes (> 64 KiB -> forces multi-refill NVMe reads).
    let rows = 6
    let seqLen = 100
    let totalTokens = rows * seqLen
    let kTaps = 3
    let hidden = 64
    let topK = 2
    let targetLayers = [2, 9, 15]

    let inputIds: [Int32] = (0..<totalTokens).map { Int32(10 + ($0 % 97)) }
    let lossMask: [UInt8] = (0..<totalTokens).map { ($0 % seqLen) > 0 ? 1 : 0 }
    try writeShardManifest(dir: dir, tokSHA: "sha_stage", padId: 0)
    try writeShard(dir: dir, rows: rows, seqLen: seqLen, inputIds: inputIds, lossMask: lossMask, docIds: nil)
    let ds = try QWTapExportShardDataset.load(shardsDir: dir)
    #expect(ds.totalTokens == totalTokens)

    // Deterministic synthetic taps per (slot, token, col).
    let slotData: [[UInt16]] = (0..<kTaps).map { s in
        var arr = [UInt16](repeating: 0, count: totalTokens * hidden)
        for tok in 0..<totalTokens {
            for h in 0..<hidden {
                arr[tok * hidden + h] = UInt16((s * 13_107 + tok * 37 + h * 5) & 0xFFFF)
            }
        }
        return arr
    }
    var tokenMajorRef = [UInt16](repeating: 0, count: totalTokens * kTaps * hidden)
    for tok in 0..<totalTokens {
        for s in 0..<kTaps {
            for h in 0..<hidden {
                tokenMajorRef[(tok * kTaps + s) * hidden + h] = slotData[s][tok * hidden + h]
            }
        }
    }
    let topkIds: [Int32] = (0..<(totalTokens * topK)).map { Int32($0 % 512) }
    let topkLps: [UInt16] = (0..<(totalTokens * topK)).map { Float16(-Float($0 % 17) * 0.125).bitPattern }

    // 1. Direct token-major reference file.
    let refURL = dir.appendingPathComponent("ref.safetensors")
    let refWriter = try QWTapExportStreamWriter(
        outputURL: refURL, dataset: ds, targetLayerIds: targetLayers,
        virtualLayerCapture: false, numVirtualLayers: 24,
        hiddenSize: hidden, vocabSize: 512, topK: topK, tokenizerSHA256: "sha_stage"
    )
    try tokenMajorRef.withUnsafeBufferPointer { t in
        try topkIds.withUnsafeBufferPointer { ids in
            try topkLps.withUnsafeBufferPointer { lps in
                try refWriter.appendChunk(tokenCount: totalTokens, tapsBF16U16: t, topKIndices: ids, topKLogprobsF16Bits: lps)
            }
        }
    }
    try refWriter.finish()
    let refSHA = try sha256Hex(of: refURL)

    // 2. Host-RAM tier + NVMe tier (low threshold = 64 B + 32 KiB read window forcing multiple 16 KiB refills).
    let ramScratch = dir.appendingPathComponent("scratch_ram", isDirectory: true)
    let nvmeScratch = dir.appendingPathComponent("scratch_nvme", isDirectory: true)
    let configs: [(name: String, scratch: URL, threshold: Int, readBuf: Int, expectedTier: QWLayerMajorTapStaging.Tier)] = [
        ("ram", ramScratch, 10_000_000, 4 * 1024 * 1024, .hostRAM),
        ("nvme", nvmeScratch, 64, 32_768, .nvme),
    ]

    for cfg in configs {
        let staging = try QWLayerMajorTapStaging(
            totalTokens: totalTokens, kTaps: kTaps, hiddenSize: hidden,
            scratchDir: cfg.scratch, memoryThresholdBytes: cfg.threshold, slotReadBufferBytes: cfg.readBuf
        )
        #expect(staging.tier == cfg.expectedTier)
        if cfg.expectedTier == .hostRAM {
            #expect(staging.stageDirectoryPath == nil)
            #expect(!FileManager.default.fileExists(atPath: cfg.scratch.path))
        } else {
            let stagePath = try #require(staging.stageDirectoryPath)
            #expect(FileManager.default.fileExists(atPath: stagePath))
        }

        // Write layer-by-layer in uneven token slices.
        let writeChunks = [73, 149, 211, 167]
        for s in 0..<kTaps {
            var start = 0
            for count in writeChunks {
                let slice = Array(slotData[s][(start * hidden)..<((start + count) * hidden)])
                try slice.withUnsafeBufferPointer { ptr in
                    try staging.appendSlotSlice(slot: s, tokenStart: start, tokenCount: count, bf16U16: ptr)
                }
                start += count
            }
            #expect(start == totalTokens)
        }

        // Read token-major in uneven chunks and stream to QWTapExportStreamWriter(noCache: true).
        let outURL = dir.appendingPathComponent("\(cfg.name).safetensors")
        let streamWriter = try QWTapExportStreamWriter(
            outputURL: outURL, dataset: ds, targetLayerIds: targetLayers,
            virtualLayerCapture: false, numVirtualLayers: 24,
            hiddenSize: hidden, vocabSize: 512, topK: topK, tokenizerSHA256: "sha_stage", noCache: true
        )
        let readChunks = [31, 128, 193, 97, 151]
        var cursor = 0
        for count in readChunks {
            var tapBuf = [UInt16](repeating: 0, count: count * kTaps * hidden)
            try tapBuf.withUnsafeMutableBufferPointer { dst in
                try staging.readTokenSlice(tokenStart: cursor, tokenCount: count, into: dst)
            }
            let idsSlice = Array(topkIds[(cursor * topK)..<((cursor + count) * topK)])
            let lpsSlice = Array(topkLps[(cursor * topK)..<((cursor + count) * topK)])
            try tapBuf.withUnsafeBufferPointer { t in
                try idsSlice.withUnsafeBufferPointer { ids in
                    try lpsSlice.withUnsafeBufferPointer { lps in
                        try streamWriter.appendChunk(tokenCount: count, tapsBF16U16: t, topKIndices: ids, topKLogprobsF16Bits: lps)
                    }
                }
            }
            cursor += count
        }
        #expect(cursor == totalTokens)
        try streamWriter.finish()
        let stagePathBeforeFinish = staging.stageDirectoryPath
        staging.finish()

        #expect(try sha256Hex(of: outURL) == refSHA)
        if let sp = stagePathBeforeFinish {
            #expect(!FileManager.default.fileExists(atPath: sp))
            let leftover = try FileManager.default.contentsOfDirectory(atPath: cfg.scratch.path)
            #expect(leftover.isEmpty)
        }
    }

    // Verify NVMe tier cleans up automatically on deinit even without calling finish().
    let abandonScratch = dir.appendingPathComponent("scratch_abandon", isDirectory: true)
    var abandonedPath: String?
    do {
        let staging = try QWLayerMajorTapStaging(
            totalTokens: 8, kTaps: 2, hiddenSize: 8,
            scratchDir: abandonScratch, memoryThresholdBytes: 16
        )
        abandonedPath = staging.stageDirectoryPath
        #expect(abandonedPath != nil)
        #expect(FileManager.default.fileExists(atPath: abandonedPath!))
    }
    #expect(!FileManager.default.fileExists(atPath: abandonedPath!))
    let abandonLeftover = try FileManager.default.contentsOfDirectory(atPath: abandonScratch.path)
    #expect(abandonLeftover.isEmpty)
}

@Test("numTaps=0 omits taps_bf16_u16 and QWCSRTeacherStreamWriter matches teacher_cache.py schema")
func zeroTapsAndCSRTeacherWriter() throws {
    let dir = try makeTempDir("qwcsr")
    defer { try? FileManager.default.removeItem(at: dir) }

    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 48, numTaps: 0) == [])
    #expect(throws: QWTapExportIOError.self) {
        _ = try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 48, numTaps: -2)
    }

    // Row 0: activeLen=4, loss_mask=[1, 0, 1, 1] -> next-token sup pos: t=1 (mask[2]=1), t=2 (mask[3]=1) -> flat [1, 2]
    // Row 1: activeLen=1, loss_mask=[1, 0, 0, 0] -> next-token sup pos: none (t+1 < 1 impossible)
    // Row 2: activeLen=3, loss_mask=[0, 1, 0, 0] -> next-token sup pos: t=0 (mask[1]=1) -> flat [5] (r0=5)
    try writeShardManifest(dir: dir, tokSHA: "tok_csr", padId: 99)
    try writeShard(
        dir: dir, rows: 3, seqLen: 4,
        inputIds: [10, 11, 12, 13, 20, 99, 99, 99, 30, 31, 32, 99],
        lossMask: [1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0],
        docIds: [7, 7, 7, 7, 9, -1, -1, -1, 12, 12, 12, -1]
    )
    var ds = try QWTapExportShardDataset.load(shardsDir: dir)
    #expect(ds.activeInputIds == [10, 11, 12, 13, 20, 30, 31, 32])
    #expect(Array(ds.rowTokens(0)) == [10, 11, 12, 13])
    #expect(Array(ds.rowTokens(1)) == [20])
    #expect(Array(ds.rowTokens(2)) == [30, 31, 32])
    #expect(ds.docIds == [7, 9, 12])
    #expect(ds.activePositionIds() == [0, 1, 2, 3, 0, 0, 1, 2])
    #expect(ds.activeDocIds() == [7, 7, 7, 7, 9, 12, 12, 12])

    // 1. Test --num-taps 0 in QWTapExportStreamWriter (omits taps_bf16_u16).
    let noTapURL = dir.appendingPathComponent("no_taps.safetensors")
    let topK = 2
    let noTapWriter = try QWTapExportStreamWriter(
        outputURL: noTapURL, dataset: ds, targetLayerIds: [],
        virtualLayerCapture: false, numVirtualLayers: 4,
        hiddenSize: 16, vocabSize: 64, topK: topK, tokenizerSHA256: "tok_csr", noCache: true
    )
    // Release padded tensors right after writer init (matching Wave-2 low-RAM path).
    ds.releasePaddedTensors()
    #expect(ds.paddedInputIds.isEmpty)
    #expect(ds.paddedLossMask.isEmpty)

    let emptyTaps: [UInt16] = []
    let allIds: [Int32] = (0..<(ds.totalTokens * topK)).map { Int32($0) }
    let allLps: [UInt16] = (0..<(ds.totalTokens * topK)).map { Float16(-Float($0) * 0.1).bitPattern }
    try emptyTaps.withUnsafeBufferPointer { t in
        try allIds.withUnsafeBufferPointer { ids in
            try allLps.withUnsafeBufferPointer { lps in
                try noTapWriter.appendChunk(tokenCount: ds.totalTokens, tapsBF16U16: t, topKIndices: ids, topKLogprobsF16Bits: lps)
            }
        }
    }
    try noTapWriter.finish()

    let noTapST = try QWSafeTensorsContainer(url: noTapURL)
    #expect(noTapST.tensor("taps_bf16_u16") == nil)
    #expect(noTapST.tensor("topk_indices")?.shape == [8, 2])
    #expect(noTapST.tensor("topk_logprobs")?.shape == [8, 2])

    // 2. supervisedNextTokenIndices still works after releasePaddedTensors()!
    let (flatPos, rowSupOffsets) = ds.supervisedNextTokenIndices()
    #expect(flatPos == [1, 2, 5])
    #expect(rowSupOffsets == [0, 2, 2, 3])

    // 3. QWCSRTeacherStreamWriter round-trip matching teacher_cache.py:246-252.
    let csrURL = dir.appendingPathComponent("teacher_csr.safetensors")
    let csrWriter = try QWCSRTeacherStreamWriter(
        outputURL: csrURL, rowSupOffsets: rowSupOffsets,
        topK: topK, vocabSize: 64, tokenizerSHA256: "tok_csr"
    )
    let supIds1: [Int32] = [100, 101, 200, 201]
    let supLps1: [UInt16] = [Float16(-0.1).bitPattern, Float16(-0.5).bitPattern, Float16(-0.2).bitPattern, Float16(-0.8).bitPattern]
    let supIds2: [Int32] = [300, 301]
    let supLps2: [UInt16] = [Float16(-0.3).bitPattern, Float16(-0.9).bitPattern]
    try supIds1.withUnsafeBufferPointer { ids in
        try supLps1.withUnsafeBufferPointer { lps in
            try csrWriter.appendChunk(supervisedTokenCount: 2, topKIndices: ids, topKLogprobsF16Bits: lps)
        }
    }
    try supIds2.withUnsafeBufferPointer { ids in
        try supLps2.withUnsafeBufferPointer { lps in
            try csrWriter.appendChunk(supervisedTokenCount: 1, topKIndices: ids, topKLogprobsF16Bits: lps)
        }
    }
    try csrWriter.finish()

    let csrST = try QWSafeTensorsContainer(url: csrURL)
    #expect(csrST.tensors.keys.sorted() == ["row_sup_offsets", "topk_indices", "topk_logprobs"])
    #expect(csrST.tensor("row_sup_offsets")?.dtype == .i64)
    #expect(csrST.tensor("row_sup_offsets")?.shape == [4])
    #expect(csrST.tensor("topk_indices")?.dtype == .i32)
    #expect(csrST.tensor("topk_indices")?.shape == [3, 2])
    #expect(csrST.tensor("topk_logprobs")?.dtype == .f16)
    #expect(csrST.tensor("topk_logprobs")?.shape == [3, 2])

    let readOffsets: [Int64] = try csrST.withBytes(of: "row_sup_offsets") { Array($0.bindMemory(to: Int64.self)) }
    let readIds: [Int32] = try csrST.withBytes(of: "topk_indices") { Array($0.bindMemory(to: Int32.self)) }
    let readLps: [UInt16] = try csrST.withBytes(of: "topk_logprobs") { Array($0.bindMemory(to: UInt16.self)) }
    #expect(readOffsets == [0, 2, 2, 3])
    #expect(readIds == supIds1 + supIds2)
    #expect(readLps == supLps1 + supLps2)

    let rawCSR = try Data(contentsOf: csrURL)
    let hdrLen = rawCSR.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        UInt64(littleEndian: raw.loadUnaligned(as: UInt64.self))
    }
    let hdrObj = try #require(
        try JSONSerialization.jsonObject(with: rawCSR.subdata(in: 8..<(8 + Int(hdrLen)))) as? [String: Any]
    )
    let meta = try #require(hdrObj["__metadata__"] as? [String: String])
    #expect(meta["tokenizer_sha256"] == "tok_csr")
    #expect(meta["num_rows"] == "3")
    #expect(meta["supervised_tokens"] == "3")
    #expect(meta["topk"] == "2")
    #expect(meta["backend"] == "qwg")

    // Verify default docIds when shard omits doc_id tensor.
    let noDocDir = dir.appendingPathComponent("nodoc", isDirectory: true)
    try FileManager.default.createDirectory(at: noDocDir, withIntermediateDirectories: true)
    try writeShardManifest(dir: noDocDir)
    try writeShard(
        dir: noDocDir, rows: 2, seqLen: 3,
        inputIds: [1, 2, 3, 4, 5, 6], lossMask: [0, 1, 1, 0, 1, 0], docIds: nil
    )
    let noDocDS = try QWTapExportShardDataset.load(shardsDir: noDocDir)
    #expect(noDocDS.docIds == [0, 1])
    #expect(noDocDS.activeDocIds() == [0, 0, 0, 1, 1, 1])
}

@Test("computeModelTokenizerSHA256 follows assets > tokenizer-compat > root and companionQWP/allowEmptyTemplate")
func tokenizerCompatPrecedenceAndFallbacks() throws {
    let dir = try makeTempDir("qwtokcompat")
    defer { try? FileManager.default.removeItem(at: dir) }

    func expectedSHA(_ tok: Data, _ tmpl: Data) -> String {
        var h = SHA256()
        h.update(data: tok)
        if !tmpl.isEmpty { h.update(data: tmpl) }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    let rootTok = Data("{\"src\":\"root\"}\n".utf8)
    let rootCfg = try JSONSerialization.data(withJSONObject: ["chat_template": "ROOT_TMPL"], options: [])
    try rootTok.write(to: dir.appendingPathComponent("tokenizer.json"))
    try rootCfg.write(to: dir.appendingPathComponent("tokenizer_config.json"))
    #expect(try QWCli.computeModelTokenizerSHA256(modelDir: dir) == expectedSHA(rootTok, Data("ROOT_TMPL".utf8)))

    // tokenizer-compat/ MUST beat root modelDir (matching qwegn_gym/data/compiler.py:44-50).
    let compatDir = dir.appendingPathComponent("tokenizer-compat", isDirectory: true)
    try FileManager.default.createDirectory(at: compatDir, withIntermediateDirectories: true)
    let compatTok = Data("{\"src\":\"compat\"}\n".utf8)
    let compatCfg = try JSONSerialization.data(withJSONObject: ["chat_template": "COMPAT_TMPL"], options: [])
    try compatTok.write(to: compatDir.appendingPathComponent("tokenizer.json"))
    try compatCfg.write(to: compatDir.appendingPathComponent("tokenizer_config.json"))
    #expect(try QWCli.computeModelTokenizerSHA256(modelDir: dir) == expectedSHA(compatTok, Data("COMPAT_TMPL".utf8)))

    // assets/ MUST beat tokenizer-compat/.
    let assetsDir = dir.appendingPathComponent("assets", isDirectory: true)
    try FileManager.default.createDirectory(at: assetsDir, withIntermediateDirectories: true)
    let assetsTok = Data("{\"src\":\"assets\"}\n".utf8)
    try assetsTok.write(to: assetsDir.appendingPathComponent("tokenizer.json"))
    try Data("ASSETS_TMPL\r\n".utf8).write(to: assetsDir.appendingPathComponent("chat_template.jinja"))
    #expect(try QWCli.computeModelTokenizerSHA256(modelDir: dir) == expectedSHA(assetsTok, Data("ASSETS_TMPL\n".utf8)))

    // Raw HF base checkpoint without chat_template: throws by default, checks companionQWP first, allows empty when flagged.
    let baseDir = dir.appendingPathComponent("raw_base", isDirectory: true)
    try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
    let baseTok = Data("{\"src\":\"raw_base\"}\n".utf8)
    try baseTok.write(to: baseDir.appendingPathComponent("tokenizer.json"))
    try JSONSerialization.data(withJSONObject: ["bos_token": "<s>"], options: [])
        .write(to: baseDir.appendingPathComponent("tokenizer_config.json"))

    #expect(throws: QWTapExportIOError.self) {
        _ = try QWCli.computeModelTokenizerSHA256(modelDir: baseDir)
    }

    let companionDir = dir.appendingPathComponent("companion_qwp", isDirectory: true)
    let companionAssets = companionDir.appendingPathComponent("assets", isDirectory: true)
    try FileManager.default.createDirectory(at: companionAssets, withIntermediateDirectories: true)
    try Data("COMP_JINJA\r\nLINE2".utf8).write(to: companionAssets.appendingPathComponent("chat_template.jinja"))
    #expect(
        try QWCli.computeModelTokenizerSHA256(modelDir: baseDir, companionQWP: companionDir)
            == expectedSHA(baseTok, Data("COMP_JINJA\nLINE2".utf8))
    )

    #expect(
        try QWCli.computeModelTokenizerSHA256(modelDir: baseDir, companionQWP: nil, allowEmptyTemplate: true)
            == expectedSHA(baseTok, Data())
    )
}

@Test("QWLayerTapDirWriter writes manifest + layer safetensors, propagates async errors, and cleans temp files")
func layerTapDirWriterSchemaErrorPropagationAndCleanup() throws {
    let dir = try makeTempDir("qwlayertap")
    defer { try? FileManager.default.removeItem(at: dir) }

    let outDir = dir.appendingPathComponent("taps_out", isDirectory: true)
    let manifest = QWLayerTapDirWriter.Manifest(
        modelId: "qwegnai/test-model",
        sourceRevision: "rev-0123abcd",
        tokenizerSHA256: "tok_sha_999",
        numRows: 2,
        numLayers: 16,
        executionPlan: [0, 1, 2, 3, 4, 5],
        hiddenSize: 4,
        streamCount: 4,
        residualWidth: 16,
        tapLayers: [0, 4, 12],
        rowOffsets: [0, 3, 5],
        rowLengths: [3, 2]
    )
    let posIds: [Int32] = [0, 1, 2, 0, 1]
    let docIds: [Int32] = [0, 0, 0, 1, 1]
    let totalTokens = 5
    let width = 16

    let writer = try QWLayerTapDirWriter(
        directoryURL: outDir, manifest: manifest, positionIds: posIds, docIds: docIds
    )
    let l0Vals: [UInt16] = (0..<(totalTokens * width)).map { UInt16(0x3F80 + $0) }
    let l4Vals: [UInt16] = (0..<(totalTokens * width)).map { UInt16(0x4000 + $0) }
    let l12Vals: [UInt16] = (0..<(totalTokens * width)).map { UInt16(0x4100 + $0) }
    let l0Data = l0Vals.withUnsafeBytes { Data($0) }
    let l4Data = l4Vals.withUnsafeBytes { Data($0) }
    let l12Data = l12Vals.withUnsafeBytes { Data($0) }

    writer.beginLayerWrite(layerIndex: 0)
    writer.enqueueLayerChunk(bf16Bytes: l0Data)
    writer.endLayerWrite()
    writer.beginLayerWrite(layerIndex: 4)
    writer.enqueueLayerChunk(bf16Bytes: l4Data)
    writer.endLayerWrite()
    writer.beginLayerWrite(layerIndex: 12)
    writer.enqueueLayerChunk(bf16Bytes: Data(l12Data.prefix(3 * width * 2)))
    writer.enqueueLayerChunk(bf16Bytes: Data(l12Data.dropFirst(3 * width * 2)))
    writer.endLayerWrite()
    try writer.finish()

    // Verify manifest.json schema and exact keys.
    let manifestData = try Data(contentsOf: outDir.appendingPathComponent("manifest.json"))
    let mObj = try #require(try JSONSerialization.jsonObject(with: manifestData) as? [String: Any])
    #expect(mObj["model_id"] as? String == "qwegnai/test-model")
    #expect(mObj["source_revision"] as? String == "rev-0123abcd")
    #expect(mObj["tokenizer_sha256"] as? String == "tok_sha_999")
    #expect(mObj["num_rows"] as? Int == 2)
    #expect(mObj["num_layers"] as? Int == 16)
    #expect(mObj["execution_plan"] as? [Int] == [0, 1, 2, 3, 4, 5])
    #expect(mObj["hidden_size"] as? Int == 4)
    #expect(mObj["stream_count"] as? Int == 4)
    #expect(mObj["residual_width"] as? Int == 16)
    #expect(mObj["dtype"] as? String == "BF16")
    #expect(mObj["tap_layers"] as? [Int] == [0, 4, 12])
    #expect(mObj["row_offsets"] as? [Int] == [0, 3, 5])
    #expect(mObj["row_lengths"] as? [Int] == [3, 2])

    // Verify all 3 layer_{l:03d}_in.safetensors files.
    for (layerIdx, expectedHidden) in [(0, l0Vals), (4, l4Vals), (12, l12Vals)] {
        let fName = String(format: "layer_%03d_in.safetensors", layerIdx)
        let st = try QWSafeTensorsContainer(url: outDir.appendingPathComponent(fName))
        let hidTensor = try #require(st.tensor("hidden_in"))
        let posTensor = try #require(st.tensor("position_ids"))
        let docTensor = try #require(st.tensor("doc_id"))
        #expect(hidTensor.dtype == .bf16 && hidTensor.shape == [5, 16])
        #expect(posTensor.dtype == .i32 && posTensor.shape == [5])
        #expect(docTensor.dtype == .i32 && docTensor.shape == [5])
        let gotHid: [UInt16] = try st.withBytes(of: "hidden_in") { Array($0.bindMemory(to: UInt16.self)) }
        let gotPos: [Int32] = try st.withBytes(of: "position_ids") { Array($0.bindMemory(to: Int32.self)) }
        let gotDoc: [Int32] = try st.withBytes(of: "doc_id") { Array($0.bindMemory(to: Int32.self)) }
        #expect(gotHid == expectedHidden)
        #expect(gotPos == posIds)
        #expect(gotDoc == docIds)
    }
    let outFiles = try FileManager.default.contentsOfDirectory(atPath: outDir.path)
    #expect(outFiles.filter { $0.contains(".tmp.") }.isEmpty)

    // Verify background queue error propagation + zero temp-file leakage on failure.
    let errDir = dir.appendingPathComponent("taps_err", isDirectory: true)
    let errWriter = try QWLayerTapDirWriter(
        directoryURL: errDir, manifest: manifest, positionIds: posIds, docIds: docIds
    )
    errWriter.beginLayerWrite(layerIndex: 0)
    errWriter.enqueueLayerChunk(bf16Bytes: l0Data)
    errWriter.endLayerWrite()
    errWriter.beginLayerWrite(layerIndex: 1)
    errWriter.enqueueLayerChunk(bf16Bytes: Data(repeating: 0, count: 8))
    errWriter.endLayerWrite()
    #expect(throws: (any Error).self) {
        try errWriter.waitAndCheckErrors()
    }
    #expect(throws: (any Error).self) {
        try errWriter.finish()
    }
    #expect(!FileManager.default.fileExists(atPath: errDir.appendingPathComponent("manifest.json").path))
    #expect(!FileManager.default.fileExists(atPath: errDir.appendingPathComponent("layer_001_in.safetensors").path))
    let errLeftovers = try FileManager.default.contentsOfDirectory(atPath: errDir.path)
    #expect(errLeftovers.filter { $0.contains(".tmp.") }.isEmpty)

    // Verify mid-write streaming failure and abandoned deinit both unlink temp safetensors cleanly.
    let streamErrDir = dir.appendingPathComponent("taps_stream_err", isDirectory: true)
    do {
        let sw = try QWLayerTapDirWriter(
            directoryURL: streamErrDir, manifest: manifest, positionIds: posIds, docIds: docIds
        )
        sw.beginLayerWrite(layerIndex: 2)
        sw.enqueueLayerChunk(bf16Bytes: Data(repeating: 0, count: 16))
        sw.endLayerWrite()
        #expect(throws: (any Error).self) {
            try sw.waitAndCheckErrors()
        }
    }
    let streamErrFiles = try FileManager.default.contentsOfDirectory(atPath: streamErrDir.path)
    #expect(streamErrFiles.isEmpty)

    let abandonDir = dir.appendingPathComponent("taps_abandon", isDirectory: true)
    do {
        let aw = try QWLayerTapDirWriter(
            directoryURL: abandonDir, manifest: manifest, positionIds: posIds, docIds: docIds
        )
        aw.beginLayerWrite(layerIndex: 3)
        aw.enqueueLayerChunk(bf16Bytes: Data(repeating: 1, count: 16))
        try aw.waitAndCheckErrors()
    }
    let abandonFiles = try FileManager.default.contentsOfDirectory(atPath: abandonDir.path)
    #expect(abandonFiles.isEmpty)
}

@Test("QWLayerMajorTapStaging NVMe tier supports interleaved post-norm chunk writes and reads")
func tapStagingNVMeInterleavedSlotReads() throws {
    let dir = try makeTempDir("qwstage_interleaved")
    defer { try? FileManager.default.removeItem(at: dir) }

    let totalTokens = 256
    let hidden = 128
    let staging = try QWLayerMajorTapStaging(
        totalTokens: totalTokens, kTaps: 2, hiddenSize: hidden,
        scratchDir: dir, memoryThresholdBytes: 0, slotReadBufferBytes: 65_536
    )
    defer { staging.finish() }
    #expect(staging.tier == .nvme)

    let slot0 = (0..<(totalTokens * hidden)).map { UInt16(($0 + 7) & 0xFFFF) }
    try slot0.withUnsafeBufferPointer { buf in
        try staging.appendSlotSlice(slot: 0, tokenStart: 0, tokenCount: totalTokens, bf16U16: buf)
    }
    var out = [UInt16](repeating: 0, count: 64 * 2 * hidden)
    for tokStart in stride(from: 0, to: totalTokens, by: 64) {
        let slot1Chunk = (0..<(64 * hidden)).map { UInt16((tokStart * hidden + $0 + 50_000) & 0xFFFF) }
        try slot1Chunk.withUnsafeBufferPointer { buf in
            try staging.appendSlotSlice(slot: 1, tokenStart: tokStart, tokenCount: 64, bf16U16: buf)
        }
        try out.withUnsafeMutableBufferPointer { dst in
            try staging.readTokenSlice(tokenStart: tokStart, tokenCount: 64, into: dst)
        }
        for r in 0..<64 {
            let gTok = tokStart + r
            let s0Off = gTok * hidden
            let s1Off = r * hidden
            #expect(Array(out[(r * 2 * hidden)..<((r * 2 + 1) * hidden)]) == Array(slot0[s0Off..<(s0Off + hidden)]))
            #expect(Array(out[((r * 2 + 1) * hidden)..<((r * 2 + 2) * hidden)]) == Array(slot1Chunk[s1Off..<(s1Off + hidden)]))
        }
    }
}
