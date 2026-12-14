// QWTapExportIOTests.swift — Unit tests for QWCli tap-export shard IO, hash parity, layer selection, and writer.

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

private func writeShardFile(
    url: URL,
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
    let w = try QWSafeTensorsWriter(url: url, tensors: specs)
    try w.append(tensor: "input_ids", elements: inputIds)
    try w.append(tensor: "loss_mask", elements: lossMask)
    if let docIds {
        try w.append(tensor: "doc_id", elements: docIds)
    }
    try w.finish()
}

private func writeManifest(
    dir: URL,
    tokenizerSHA: String = "abc123",
    padTokenId: Int = 99,
    hygienePassed: Bool = true,
    contaminatedRows: Int = 0
) throws {
    let obj: [String: Any] = [
        "tokenizer_sha256": tokenizerSHA,
        "pad_token_id": padTokenId,
        "hygiene_passed": hygienePassed,
        "contaminated_rows_kept": contaminatedRows,
    ]
    let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
    try data.write(to: dir.appendingPathComponent("manifest.json"))
}

@Test("selectDefaultTargetLayerIds matches Python round-half-to-even")
func defaultTargetLayerSelectionParity() throws {
    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 3, numTaps: 5) == [0, 1, 2])
    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 32, numTaps: 5) == [2, 9, 15, 21, 28])
    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 36, numTaps: 5) == [3, 10, 17, 24, 31])
    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 48, numTaps: 5) == [4, 13, 23, 33, 42])
    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 64, numTaps: 5) == [5, 18, 31, 44, 57])
    #expect(throws: QWTapExportIOError.self) {
        _ = try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 0, numTaps: 5)
    }
    #expect(try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 16, numTaps: 0) == [])
    #expect(throws: QWTapExportIOError.self) {
        _ = try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: 16, numTaps: -1)
    }
}

@Test("computeModelTokenizerSHA256 hashes tokenizer.json plus raw chat_template")
func tokenizerSHA256Computation() throws {
    let dir = try makeTempDir("qwtoksha")
    defer { try? FileManager.default.removeItem(at: dir) }
    let assets = dir.appendingPathComponent("assets", isDirectory: true)
    try FileManager.default.createDirectory(at: assets, withIntermediateDirectories: true)

    let tokBytes = Data("{\"version\":\"1.0\"}\n".utf8)
    let jinjaLF = "{{ bos_token }}\n{% for m in messages %}\n{{ m.content }}{% endfor %}\n"
    let jinjaCRLF = "{{ bos_token }}\r\n{% for m in messages %}\r\n{{ m.content }}{% endfor %}\r\n"
    try tokBytes.write(to: assets.appendingPathComponent("tokenizer.json"))
    try Data(jinjaCRLF.utf8).write(to: assets.appendingPathComponent("chat_template.jinja"))

    var hasher = SHA256()
    hasher.update(data: tokBytes)
    hasher.update(data: Data(jinjaLF.utf8))
    let expected = hasher.finalize().map { String(format: "%02x", $0) }.joined()
    #expect(try QWCli.computeModelTokenizerSHA256(modelDir: dir) == expected)

    // Remove .jinja and fall back to tokenizer_config.json["chat_template"]
    try FileManager.default.removeItem(at: assets.appendingPathComponent("chat_template.jinja"))
    let cfgData = try JSONSerialization.data(withJSONObject: ["chat_template": "ALT_TMPL"], options: [])
    try cfgData.write(to: assets.appendingPathComponent("tokenizer_config.json"))
    var h2 = SHA256()
    h2.update(data: tokBytes)
    h2.update(data: Data("ALT_TMPL".utf8))
    let expected2 = h2.finalize().map { String(format: "%02x", $0) }.joined()
    #expect(try QWCli.computeModelTokenizerSHA256(modelDir: assets) == expected2)
}

@Test("QWTapExportShardDataset handles heterogeneous shards, active_len, and rejects invalid rows")
func shardDatasetValidationAndRepadding() throws {
    let dir = try makeTempDir("qwshards")
    defer { try? FileManager.default.removeItem(at: dir) }

    try writeManifest(dir: dir, tokenizerSHA: "deadbeef", padTokenId: 777)
    try writeShardFile(
        url: dir.appendingPathComponent("shard_00000.safetensors"),
        rows: 1,
        seqLen: 4,
        inputIds: [10, 11, 777, 777],
        lossMask: [0, 1, 0, 0],
        docIds: [0, 0, -1, -1]
    )
    try writeShardFile(
        url: dir.appendingPathComponent("shard_00001.safetensors"),
        rows: 1,
        seqLen: 6,
        inputIds: [20, 21, 22, 23, 24, 777],
        lossMask: [0, 0, 1, 1, 1, 0],
        docIds: [0, 0, 0, 0, -1, -1]
    )

    let ds = try QWTapExportShardDataset.load(shardsDir: dir)
    #expect(ds.numRows == 2)
    #expect(ds.paddedSeqLen == 6)
    #expect(ds.sequences == [[10, 11], [20, 21, 22, 23, 24]])
    #expect(ds.rowLengths == [2, 5])
    #expect(ds.rowOffsets == [0, 2, 7])
    #expect(ds.totalTokens == 7)
    #expect(ds.paddedInputIds == [
        10, 11, 777, 777, 777, 777,
        20, 21, 22, 23, 24, 777,
    ])
    #expect(ds.paddedLossMask == [
        0, 1, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 0,
    ])

    let dsLimited = try QWTapExportShardDataset.load(shardsDir: dir, maxRows: 1)
    #expect(dsLimited.numRows == 1)
    #expect(dsLimited.paddedSeqLen == 4)

    // Contaminated manifest fails.
    try writeManifest(dir: dir, hygienePassed: false, contaminatedRows: 1)
    #expect(throws: QWTapExportIOError.self) {
        _ = try QWTapExportShardDataset.load(shardsDir: dir)
    }

    // Multi-document row fails.
    try writeManifest(dir: dir)
    try writeShardFile(
        url: dir.appendingPathComponent("shard_00000.safetensors"),
        rows: 1, seqLen: 4,
        inputIds: [1, 2, 3, 4], lossMask: [1, 1, 1, 1], docIds: [0, 0, 1, 1]
    )
    #expect(throws: QWTapExportIOError.self) {
        _ = try QWTapExportShardDataset.load(shardsDir: dir)
    }

    // Non-contiguous active gap fails.
    try writeShardFile(
        url: dir.appendingPathComponent("shard_00000.safetensors"),
        rows: 1, seqLen: 4,
        inputIds: [1, 2, 3, 4], lossMask: [1, 0, 1, 0], docIds: [0, -1, 0, -1]
    )
    #expect(throws: QWTapExportIOError.self) {
        _ = try QWTapExportShardDataset.load(shardsDir: dir)
    }
}

@Test("QWTapExportStreamWriter emits valid safetensors matching taps.py schema")
func tapExportStreamWriterRoundTrip() throws {
    let dir = try makeTempDir("qwstream")
    defer { try? FileManager.default.removeItem(at: dir) }
    try writeManifest(dir: dir, tokenizerSHA: "toksha_v1", padTokenId: 0)
    try writeShardFile(
        url: dir.appendingPathComponent("shard_00000.safetensors"),
        rows: 2, seqLen: 4,
        inputIds: [1, 2, 3, 0, 4, 5, 0, 0],
        lossMask: [0, 1, 1, 0, 0, 1, 0, 0],
        docIds: [0, 0, 0, -1, 0, 0, -1, -1]
    )
    let ds = try QWTapExportShardDataset.load(shardsDir: dir)
    let outURL = dir.appendingPathComponent("taps.safetensors")

    let writer = try QWTapExportStreamWriter(
        outputURL: outURL,
        dataset: ds,
        targetLayerIds: [1, 3],
        virtualLayerCapture: true,
        numVirtualLayers: 4,
        hiddenSize: 2,
        vocabSize: 16,
        topK: 2,
        tokenizerSHA256: "toksha_v1"
    )
    let tapsChunk1: [UInt16] = [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
    let topkIds1: [Int32] = [1, 2, 3, 4, 5, 6]
    let topkLps1: [UInt16] = [0x3C00, 0x3800, 0x3C00, 0x3800, 0x3C00, 0x3800]
    let tapsChunk2: [UInt16] = [40, 41, 42, 43, 50, 51, 52, 53]
    let topkIds2: [Int32] = [7, 8, 9, 10]
    let topkLps2: [UInt16] = [0xBC00, 0xB800, 0xBC00, 0xB800]

    try tapsChunk1.withUnsafeBufferPointer { t in
        try topkIds1.withUnsafeBufferPointer { ids in
            try topkLps1.withUnsafeBufferPointer { lps in
                try writer.appendChunk(tokenCount: 3, tapsBF16U16: t, topKIndices: ids, topKLogprobsF16Bits: lps)
            }
        }
    }
    try tapsChunk2.withUnsafeBufferPointer { t in
        try topkIds2.withUnsafeBufferPointer { ids in
            try topkLps2.withUnsafeBufferPointer { lps in
                try writer.appendChunk(tokenCount: 2, tapsBF16U16: t, topKIndices: ids, topKLogprobsF16Bits: lps)
            }
        }
    }
    try writer.finish()

    let st = try QWSafeTensorsContainer(url: outURL)
    let tapsTensor = try #require(st.tensor("taps_bf16_u16"))
    #expect(tapsTensor.dtype == .u16)
    #expect(tapsTensor.shape == [5, 4])
    let idxTensor = try #require(st.tensor("topk_indices"))
    #expect(idxTensor.dtype == .i32)
    #expect(idxTensor.shape == [5, 2])
    let lpTensor = try #require(st.tensor("topk_logprobs"))
    #expect(lpTensor.dtype == .f16)
    #expect(lpTensor.shape == [5, 2])

    let rawData = try Data(contentsOf: outURL)
    let hdrLen = rawData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
    let hdrObj = try #require(
        try JSONSerialization.jsonObject(with: rawData.subdata(in: 8..<(8 + Int(hdrLen)))) as? [String: Any]
    )
    let meta = try #require(hdrObj["__metadata__"] as? [String: String])
    #expect(meta["tokenizer_sha256"] == "toksha_v1")
    #expect(meta["target_layer_ids"] == "[1,3]")
    #expect(meta["virtual_layer_capture"] == "true")
    #expect(meta["num_virtual_layers"] == "4")
    #expect(meta["post_norm_tap_id"] == "4")
    #expect(meta["hidden_size"] == "2")
    #expect(meta["vocab_size"] == "16")
    #expect(meta["num_rows"] == "2")
    #expect(meta["topk"] == "2")
    #expect(meta["hc_tap_reduction"] == "stream_mean")

    var readTaps = [UInt16]()
    try st.withBytes(of: "taps_bf16_u16") { raw in
        readTaps = Array(raw.bindMemory(to: UInt16.self))
    }
    #expect(readTaps == tapsChunk1 + tapsChunk2)

    let outNextURL = dir.appendingPathComponent("taps_next.safetensors")
    let nextWriter = try QWTapExportStreamWriter(
        outputURL: outNextURL,
        dataset: ds,
        targetLayerIds: [1, 3],
        virtualLayerCapture: false,
        numVirtualLayers: 4,
        hiddenSize: 2,
        vocabSize: 16,
        topK: 0,
        tokenizerSHA256: "toksha_v1",
        hcTapReduction: "next_attn_hc"
    )
    try tapsChunk1.withUnsafeBufferPointer { t1 in
        try nextWriter.appendChunk(
            tokenCount: 3, tapsBF16U16: t1,
            topKIndices: UnsafeBufferPointer(start: nil, count: 0),
            topKLogprobsF16Bits: UnsafeBufferPointer(start: nil, count: 0))
    }
    try tapsChunk2.withUnsafeBufferPointer { t2 in
        try nextWriter.appendChunk(
            tokenCount: 2, tapsBF16U16: t2,
            topKIndices: UnsafeBufferPointer(start: nil, count: 0),
            topKLogprobsF16Bits: UnsafeBufferPointer(start: nil, count: 0))
    }
    try nextWriter.finish()
    let nextRaw = try Data(contentsOf: outNextURL)
    let nextLen = nextRaw.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
    let nextHdr = try #require(
        try JSONSerialization.jsonObject(with: nextRaw.subdata(in: 8..<(8 + Int(nextLen)))) as? [String: Any]
    )
    let nextMeta = try #require(nextHdr["__metadata__"] as? [String: String])
    #expect(nextMeta["hc_tap_reduction"] == "next_attn_hc")
}
