// QWTapExportIO.swift — Compiled shard dataset loading, tokenizer hash, and streaming safetensors export writer.

import CryptoKit
import Foundation
import QWCore
import QWQuant

public enum QWTapExportIOError: Error, CustomStringConvertible, Sendable {
    case missingManifest(String)
    case unattestedShards(String)
    case missingShards(String)
    case invalidShardTensor(String)
    case multiDocumentRow(shard: String, row: Int)
    case nonContiguousActiveMask(shard: String, row: Int)
    case emptySequence(shard: String, row: Int)
    case emptyDataset(String)
    case tokenizerAssetError(String)
    case tokenizerMismatch(model: String, shard: String)
    case invalidLayerSpec(String)
    case writeMismatch(String)

    public var description: String {
        switch self {
        case .missingManifest(let p): return "QWTapExportIO: missing shard manifest at '\(p)'"
        case .unattestedShards(let msg): return "QWTapExportIO: unattested or contaminated shards (\(msg))"
        case .missingShards(let p): return "QWTapExportIO: no shard_*.safetensors files found in '\(p)'"
        case .invalidShardTensor(let msg): return "QWTapExportIO: invalid shard tensor (\(msg))"
        case .multiDocumentRow(let s, let r): return "QWTapExportIO: multi-document packed row at \(s) row \(r)"
        case .nonContiguousActiveMask(let s, let r): return "QWTapExportIO: non-contiguous active mask at \(s) row \(r)"
        case .emptySequence(let s, let r): return "QWTapExportIO: empty active sequence at \(s) row \(r)"
        case .emptyDataset(let p): return "QWTapExportIO: dataset at '\(p)' contains zero rows"
        case .tokenizerAssetError(let msg): return "QWTapExportIO: \(msg)"
        case .tokenizerMismatch(let m, let s): return "QWTapExportIO: tokenizer_sha256 mismatch (model=\(m) vs shard=\(s))"
        case .invalidLayerSpec(let msg): return "QWTapExportIO: \(msg)"
        case .writeMismatch(let msg): return "QWTapExportIO: \(msg)"
        }
    }
}

public struct QWTapExportShardDataset: Sendable {
    public let activeInputIds: [Int32]
    public let activeLossMask: [UInt8]
    public let docIds: [Int32]
    public private(set) var paddedInputIds: [Int32]
    public private(set) var paddedLossMask: [UInt8]
    public let rowOffsets: [Int64]
    public let rowLengths: [Int32]
    public let numRows: Int
    public let paddedSeqLen: Int
    public let totalTokens: Int
    public let tokenizerSHA256: String
    public let padTokenId: Int

    public var sequences: [[Int]] {
        var out: [[Int]] = []
        out.reserveCapacity(numRows)
        for r in 0..<numRows {
            let s0 = Int(rowOffsets[r])
            let s1 = Int(rowOffsets[r + 1])
            var row: [Int] = []
            row.reserveCapacity(s1 - s0)
            for idx in s0..<s1 {
                row.append(Int(activeInputIds[idx]))
            }
            out.append(row)
        }
        return out
    }

    public func rowTokens(_ row: Int) -> ArraySlice<Int32> {
        let s0 = Int(rowOffsets[row])
        let s1 = Int(rowOffsets[row + 1])
        return activeInputIds[s0..<s1]
    }

    public mutating func releasePaddedTensors() {
        paddedInputIds = []
        paddedLossMask = []
    }

    public func supervisedNextTokenIndices() -> (flatPositions: [Int], rowSupOffsets: [Int64]) {
        var flatPositions: [Int] = []
        var rowSupOffsets: [Int64] = []
        rowSupOffsets.reserveCapacity(numRows + 1)
        rowSupOffsets.append(0)
        for r in 0..<numRows {
            let r0 = Int(rowOffsets[r])
            let rLen = Int(rowLengths[r])
            if rLen > 1 {
                for t in 0..<(rLen - 1) where activeLossMask[r0 + t + 1] > 0 {
                    flatPositions.append(r0 + t)
                }
            }
            rowSupOffsets.append(Int64(flatPositions.count))
        }
        return (flatPositions: flatPositions, rowSupOffsets: rowSupOffsets)
    }

    public func activePositionIds() -> [Int32] {
        var out = [Int32](repeating: 0, count: totalTokens)
        var cursor = 0
        for r in 0..<numRows {
            let rLen = Int(rowLengths[r])
            for t in 0..<rLen {
                out[cursor] = Int32(t)
                cursor += 1
            }
        }
        return out
    }

    public func activeDocIds() -> [Int32] {
        var out = [Int32](repeating: 0, count: totalTokens)
        var cursor = 0
        for r in 0..<numRows {
            let rLen = Int(rowLengths[r])
            let doc = docIds[r]
            for _ in 0..<rLen {
                out[cursor] = doc
                cursor += 1
            }
        }
        return out
    }

    public static func load(shardsDir: URL, maxRows: Int? = nil) throws -> QWTapExportShardDataset {
        let dir = shardsDir.standardizedFileURL
        let manifestURL = dir.appendingPathComponent("manifest.json", isDirectory: false)
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw QWTapExportIOError.missingManifest(manifestURL.path)
        }
        let manifestData = try Data(contentsOf: manifestURL)
        guard let meta = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any] else {
            throw QWTapExportIOError.unattestedShards("manifest.json is not a JSON object")
        }
        let hygienePassed = (meta["hygiene_passed"] as? Bool) ?? false
        let contaminated = (meta["contaminated_rows_kept"] as? Int) ?? 1
        guard hygienePassed && contaminated == 0 else {
            throw QWTapExportIOError.unattestedShards("hygiene_passed=\(hygienePassed), contaminated_rows_kept=\(contaminated)")
        }
        let tokenizerSHA256 = (meta["tokenizer_sha256"] as? String) ?? ""
        let padTokenId = (meta["pad_token_id"] as? Int) ?? 0

        let contents = try FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]
        )
        let shardURLs = contents
            .filter { $0.lastPathComponent.hasPrefix("shard_") && $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shardURLs.isEmpty else {
            throw QWTapExportIOError.missingShards(dir.path)
        }
        if let maxRows, maxRows <= 0 {
            throw QWTapExportIOError.emptyDataset(dir.path)
        }

        struct RawRow {
            let inputIds: [Int32]
            let lossMask: [UInt8]
            let activeLen: Int
            let docId: Int32?
        }
        var rawRows: [RawRow] = []
        var maxSeqLen = 0
        var totalActiveTokens = 0

        for shardURL in shardURLs {
            if let maxRows, rawRows.count >= maxRows { break }
            let shardName = shardURL.lastPathComponent
            let st = try QWSafeTensorsContainer(url: shardURL)
            guard let idInfo = st.tensor("input_ids"), idInfo.dtype == .i32, idInfo.shape.count == 2 else {
                throw QWTapExportIOError.invalidShardTensor("\(shardName) missing 2D I32 input_ids")
            }
            guard let maskInfo = st.tensor("loss_mask"), maskInfo.dtype == .u8, maskInfo.shape == idInfo.shape else {
                throw QWTapExportIOError.invalidShardTensor("\(shardName) missing U8 loss_mask matching input_ids")
            }
            let nRows = idInfo.shape[0]
            let seqLen = idInfo.shape[1]
            guard seqLen > 0 else {
                throw QWTapExportIOError.invalidShardTensor("\(shardName) has seq_len=0")
            }
            let docInfo = st.tensor("doc_id")
            if let dInfo = docInfo, (dInfo.dtype != .i32 || dInfo.shape != idInfo.shape) {
                throw QWTapExportIOError.invalidShardTensor("\(shardName) doc_id must be I32 with shape \(idInfo.shape)")
            }
            let takeRows = maxRows.map { min(nRows, $0 - rawRows.count) } ?? nRows
            if takeRows <= 0 { continue }

            try st.withBytes(of: "input_ids") { idRaw in
                try st.withBytes(of: "loss_mask") { maskRaw in
                    let idPtr = idRaw.bindMemory(to: Int32.self)
                    let maskPtr = maskRaw.bindMemory(to: UInt8.self)
                    let parseRows: (UnsafeBufferPointer<Int32>?) throws -> Void = { docPtr in
                        for r in 0..<takeRows {
                            let base = r * seqLen
                            var ids = [Int32](repeating: 0, count: seqLen)
                            var masks = [UInt8](repeating: 0, count: seqLen)
                            for c in 0..<seqLen {
                                ids[c] = idPtr[base + c]
                                masks[c] = maskPtr[base + c]
                            }
                            let activeLen: Int
                            let rowDocId: Int32?
                            if let dBuf = docPtr {
                                var lastActive = -1
                                var distinctDoc: Int32?
                                for c in 0..<seqLen {
                                    let d = dBuf[base + c]
                                    if d >= 0 {
                                        if let prev = distinctDoc, prev != d {
                                            throw QWTapExportIOError.multiDocumentRow(shard: shardName, row: r)
                                        }
                                        distinctDoc = d
                                    }
                                    if d >= 0 || masks[c] > 0 { lastActive = c }
                                }
                                activeLen = lastActive >= 0 ? (lastActive + 1) : seqLen
                                for c in 0..<activeLen {
                                    if !(dBuf[base + c] >= 0 || masks[c] > 0) {
                                        throw QWTapExportIOError.nonContiguousActiveMask(shard: shardName, row: r)
                                    }
                                }
                                rowDocId = distinctDoc
                            } else {
                                activeLen = seqLen
                                rowDocId = nil
                            }
                            guard activeLen > 0 else {
                                throw QWTapExportIOError.emptySequence(shard: shardName, row: r)
                            }
                            rawRows.append(RawRow(inputIds: ids, lossMask: masks, activeLen: activeLen, docId: rowDocId))
                            totalActiveTokens += activeLen
                            if seqLen > maxSeqLen { maxSeqLen = seqLen }
                        }
                    }
                    if docInfo != nil {
                        try st.withBytes(of: "doc_id") { docRaw in
                            try parseRows(docRaw.bindMemory(to: Int32.self))
                        }
                    } else {
                        try parseRows(nil)
                    }
                }
            }
        }

        guard !rawRows.isEmpty, maxSeqLen > 0 else {
            throw QWTapExportIOError.emptyDataset(dir.path)
        }

        let totalRows = rawRows.count
        var flatIds = [Int32](repeating: Int32(padTokenId), count: totalRows * maxSeqLen)
        var flatMasks = [UInt8](repeating: 0, count: totalRows * maxSeqLen)
        var activeInputIds: [Int32] = []
        activeInputIds.reserveCapacity(totalActiveTokens)
        var activeLossMask: [UInt8] = []
        activeLossMask.reserveCapacity(totalActiveTokens)
        var docIds: [Int32] = []
        docIds.reserveCapacity(totalRows)
        var rowOffsets: [Int64] = [0]
        rowOffsets.reserveCapacity(totalRows + 1)
        var rowLengths: [Int32] = []
        rowLengths.reserveCapacity(totalRows)
        var tokenCursor: Int64 = 0

        for (rIdx, row) in rawRows.enumerated() {
            let dstBase = rIdx * maxSeqLen
            for c in 0..<row.inputIds.count {
                flatIds[dstBase + c] = row.inputIds[c]
                flatMasks[dstBase + c] = row.lossMask[c]
            }
            activeInputIds.append(contentsOf: row.inputIds.prefix(row.activeLen))
            activeLossMask.append(contentsOf: row.lossMask.prefix(row.activeLen))
            docIds.append(row.docId ?? Int32(rIdx))
            rowLengths.append(Int32(row.activeLen))
            tokenCursor += Int64(row.activeLen)
            rowOffsets.append(tokenCursor)
        }

        return QWTapExportShardDataset(
            activeInputIds: activeInputIds,
            activeLossMask: activeLossMask,
            docIds: docIds,
            paddedInputIds: flatIds,
            paddedLossMask: flatMasks,
            rowOffsets: rowOffsets,
            rowLengths: rowLengths,
            numRows: totalRows,
            paddedSeqLen: maxSeqLen,
            totalTokens: Int(tokenCursor),
            tokenizerSHA256: tokenizerSHA256,
            padTokenId: padTokenId
        )
    }
}

extension QWCli {
    private static func isRegularFile(_ url: URL, fileManager fm: FileManager) -> Bool {
        var isDir: ObjCBool = false
        return fm.fileExists(atPath: url.path, isDirectory: &isDir) && !isDir.boolValue
    }

    private static func readNormalizedJinja(at url: URL) throws -> Data {
        let rawText = try String(contentsOf: url, encoding: .utf8)
        // Python `Path.read_text(encoding="utf-8")` applies universal-newline translation.
        let normalized = (rawText as NSString)
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        return Data(normalized.utf8)
    }

    private static func readTemplateBytes(in dir: URL, fileManager fm: FileManager) throws -> (bytes: Data, foundFile: Bool) {
        let jinjaURL = dir.appendingPathComponent("chat_template.jinja", isDirectory: false)
        if isRegularFile(jinjaURL, fileManager: fm) {
            return (try readNormalizedJinja(at: jinjaURL), true)
        }
        let cfgURL = dir.appendingPathComponent("tokenizer_config.json", isDirectory: false)
        if isRegularFile(cfgURL, fileManager: fm) {
            let cfgData = try Data(contentsOf: cfgURL)
            let cfgObj = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any]
            let rawTemplate = (cfgObj?["chat_template"] as? String) ?? ""
            return (Data(rawTemplate.utf8), true)
        }
        return (Data(), false)
    }

    public static func computeModelTokenizerSHA256(
        modelDir: URL,
        companionQWP: URL? = nil,
        allowEmptyTemplate: Bool = false
    ) throws -> String {
        let fm = FileManager.default
        let resolved = modelDir.standardizedFileURL
        let candidates = [
            resolved.appendingPathComponent("assets", isDirectory: true),
            resolved.appendingPathComponent("tokenizer-compat", isDirectory: true),
            resolved,
        ]
        var resolvedTok: (dir: URL, file: URL)?
        for dir in candidates {
            if let file = QWModelRoot.resolveTokenizerFile(in: dir, fileManager: fm) {
                resolvedTok = (dir, file)
                break
            }
        }
        guard let (assetsDir, tokenizerFile) = resolvedTok else {
            throw QWTapExportIOError.tokenizerAssetError(
                "missing tokenizer.json or tekken.json under '\(resolved.path)', assets/, or tokenizer-compat/"
            )
        }

        let tokData = try Data(contentsOf: tokenizerFile)
        var (templateBytes, foundTemplateSource) = try readTemplateBytes(in: assetsDir, fileManager: fm)

        if templateBytes.isEmpty, let companion = companionQWP?.standardizedFileURL {
            let compAssets = companion.appendingPathComponent("assets", isDirectory: true)
            let compCandidates = [compAssets, companion]
            for dir in compCandidates {
                let jinjaURL = dir.appendingPathComponent("chat_template.jinja", isDirectory: false)
                if isRegularFile(jinjaURL, fileManager: fm) {
                    let data = try readNormalizedJinja(at: jinjaURL)
                    if !data.isEmpty {
                        templateBytes = data
                        foundTemplateSource = true
                        break
                    }
                }
            }
            if templateBytes.isEmpty {
                for dir in compCandidates {
                    let (data, found) = try readTemplateBytes(in: dir, fileManager: fm)
                    if !data.isEmpty {
                        templateBytes = data
                        foundTemplateSource = found
                        break
                    }
                }
            }
        }

        if templateBytes.isEmpty && !allowEmptyTemplate {
            if !foundTemplateSource {
                throw QWTapExportIOError.tokenizerAssetError("missing chat_template.jinja and tokenizer_config.json")
            }
            throw QWTapExportIOError.tokenizerAssetError("empty chat_template under '\(assetsDir.path)'")
        }

        var hasher = SHA256()
        hasher.update(data: tokData)
        if !templateBytes.isEmpty {
            hasher.update(data: templateBytes)
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    public static func selectDefaultTargetLayerIds(numVirtualLayers: Int, numTaps: Int = 5) throws -> [Int] {
        guard numVirtualLayers > 0 else {
            throw QWTapExportIOError.invalidLayerSpec("numVirtualLayers must be positive (got \(numVirtualLayers))")
        }
        guard numTaps >= 0 else {
            throw QWTapExportIOError.invalidLayerSpec("numTaps must be non-negative (got \(numTaps))")
        }
        if numTaps == 0 {
            return []
        }
        if numTaps >= numVirtualLayers {
            return Array(0..<numVirtualLayers)
        }
        let step = Double(numVirtualLayers) / Double(numTaps)
        var dedup: [Int] = []
        dedup.reserveCapacity(numTaps)
        for i in 0..<numTaps {
            let rounded = Int(((Double(i) + 0.5) * step).rounded(.toNearestOrEven))
            let rawIdx = min(numVirtualLayers - 1, max(0, rounded - 1))
            let candidate = dedup.last.map { rawIdx > $0 ? rawIdx : min(numVirtualLayers - 1, $0 + 1) } ?? rawIdx
            dedup.append(candidate)
        }
        return dedup
    }
}

public final class QWTapExportStreamWriter {
    private let writer: QWSafeTensorsWriter
    private let expectedTokens: Int
    private let expectedTapElemsPerTok: Int
    private let topK: Int
    private var writtenTokens: Int = 0

    public init(
        outputURL: URL,
        dataset: QWTapExportShardDataset,
        targetLayerIds: [Int],
        virtualLayerCapture: Bool,
        numVirtualLayers: Int,
        hiddenSize: Int,
        vocabSize: Int,
        topK: Int,
        tokenizerSHA256: String,
        hcTapReduction: String = "stream_mean",
        noCache: Bool = false
    ) throws {
        if !targetLayerIds.isEmpty, hiddenSize <= 0 {
            throw QWTapExportIOError.writeMismatch("hiddenSize must be positive when targetLayerIds is non-empty")
        }
        guard topK >= 0 else {
            throw QWTapExportIOError.writeMismatch("topK must be non-negative (got \(topK))")
        }
        self.expectedTokens = dataset.totalTokens
        self.expectedTapElemsPerTok = targetLayerIds.count * hiddenSize
        self.topK = topK

        var specs: [QWSafeTensorsWriter.TensorSpec] = [
            .init(name: "input_ids", dtype: .i32, shape: [dataset.numRows, dataset.paddedSeqLen]),
            .init(name: "loss_mask", dtype: .u8, shape: [dataset.numRows, dataset.paddedSeqLen]),
            .init(name: "row_offsets", dtype: .i64, shape: [dataset.numRows + 1]),
            .init(name: "row_lengths", dtype: .i32, shape: [dataset.numRows]),
        ]
        if expectedTapElemsPerTok > 0 {
            specs.append(.init(name: "taps_bf16_u16", dtype: .u16, shape: [dataset.totalTokens, expectedTapElemsPerTok]))
        }
        if topK > 0 {
            specs.append(.init(name: "topk_indices", dtype: .i32, shape: [dataset.totalTokens, topK]))
            specs.append(.init(name: "topk_logprobs", dtype: .f16, shape: [dataset.totalTokens, topK]))
        }

        let layerData = try JSONSerialization.data(withJSONObject: targetLayerIds, options: [])
        let layerJSON = String(decoding: layerData, as: UTF8.self)
        let metadata: [String: String] = [
            "tokenizer_sha256": tokenizerSHA256,
            "target_layer_ids": layerJSON,
            "virtual_layer_capture": virtualLayerCapture ? "true" : "false",
            "num_virtual_layers": String(numVirtualLayers),
            "post_norm_tap_id": String(numVirtualLayers),
            "hidden_size": String(hiddenSize),
            "vocab_size": String(vocabSize),
            "num_rows": String(dataset.numRows),
            "topk": String(topK),
            "hc_tap_reduction": hcTapReduction,
        ]

        self.writer = try QWSafeTensorsWriter(
            url: outputURL,
            tensors: specs,
            metadata: metadata,
            noCache: noCache
        )
        try writer.append(tensor: "input_ids", elements: dataset.paddedInputIds)
        try writer.append(tensor: "loss_mask", elements: dataset.paddedLossMask)
        try writer.append(tensor: "row_offsets", elements: dataset.rowOffsets)
        try writer.append(tensor: "row_lengths", elements: dataset.rowLengths)
    }

    public func appendChunk(
        tokenCount: Int,
        tapsBF16U16: UnsafeBufferPointer<UInt16>,
        topKIndices: UnsafeBufferPointer<Int32>,
        topKLogprobsF16Bits: UnsafeBufferPointer<UInt16>
    ) throws {
        guard tokenCount >= 0 else {
            throw QWTapExportIOError.writeMismatch("negative tokenCount \(tokenCount)")
        }
        guard tapsBF16U16.count == tokenCount * expectedTapElemsPerTok else {
            throw QWTapExportIOError.writeMismatch("tap element count \(tapsBF16U16.count) != \(tokenCount * expectedTapElemsPerTok)")
        }
        if expectedTapElemsPerTok > 0 {
            try writer.append(tensor: "taps_bf16_u16", bytes: UnsafeRawBufferPointer(tapsBF16U16))
        }
        if topK > 0 {
            guard topKIndices.count == tokenCount * topK, topKLogprobsF16Bits.count == tokenCount * topK else {
                throw QWTapExportIOError.writeMismatch("topK buffer count mismatch at tokenCount \(tokenCount)")
            }
            try writer.append(tensor: "topk_indices", bytes: UnsafeRawBufferPointer(topKIndices))
            try writer.append(tensor: "topk_logprobs", bytes: UnsafeRawBufferPointer(topKLogprobsF16Bits))
        }
        writtenTokens += tokenCount
    }

    public func finish() throws {
        guard writtenTokens == expectedTokens else {
            throw QWTapExportIOError.writeMismatch("wrote \(writtenTokens) tokens, expected \(expectedTokens)")
        }
        try writer.finish()
    }
}

public final class QWCSRTeacherStreamWriter {
    private let writer: QWSafeTensorsWriter
    private let expectedSupervisedTokens: Int
    private let topK: Int
    private var writtenSupervisedTokens: Int = 0

    public init(
        outputURL: URL,
        rowSupOffsets: [Int64],
        topK: Int,
        vocabSize: Int,
        tokenizerSHA256: String,
        noCache: Bool = true
    ) throws {
        guard !rowSupOffsets.isEmpty, rowSupOffsets[0] == 0 else {
            throw QWTapExportIOError.writeMismatch("rowSupOffsets must start at 0")
        }
        for i in 1..<rowSupOffsets.count {
            guard rowSupOffsets[i] >= rowSupOffsets[i - 1] else {
                throw QWTapExportIOError.writeMismatch("rowSupOffsets must be non-decreasing at index \(i)")
            }
        }
        guard topK > 0 else {
            throw QWTapExportIOError.writeMismatch("CSR teacher writer requires topK > 0 (got \(topK))")
        }
        let numRows = rowSupOffsets.count - 1
        let totalSup = Int(rowSupOffsets[numRows])
        self.expectedSupervisedTokens = totalSup
        self.topK = topK

        let specs: [QWSafeTensorsWriter.TensorSpec] = [
            .init(name: "row_sup_offsets", dtype: .i64, shape: [rowSupOffsets.count]),
            .init(name: "topk_indices", dtype: .i32, shape: [totalSup, topK]),
            .init(name: "topk_logprobs", dtype: .f16, shape: [totalSup, topK]),
        ]
        let metadata: [String: String] = [
            "tokenizer_sha256": tokenizerSHA256,
            "num_rows": String(numRows),
            "supervised_tokens": String(totalSup),
            "topk": String(topK),
            "vocab_size": String(vocabSize),
            "backend": "qwg",
        ]
        self.writer = try QWSafeTensorsWriter(
            url: outputURL,
            tensors: specs,
            metadata: metadata,
            noCache: noCache
        )
        try writer.append(tensor: "row_sup_offsets", elements: rowSupOffsets)
    }

    public func appendChunk(
        supervisedTokenCount: Int,
        topKIndices: UnsafeBufferPointer<Int32>,
        topKLogprobsF16Bits: UnsafeBufferPointer<UInt16>
    ) throws {
        guard supervisedTokenCount >= 0 else {
            throw QWTapExportIOError.writeMismatch("negative supervisedTokenCount \(supervisedTokenCount)")
        }
        let expectedElems = supervisedTokenCount * topK
        guard topKIndices.count == expectedElems, topKLogprobsF16Bits.count == expectedElems else {
            throw QWTapExportIOError.writeMismatch("CSR topK buffer mismatch at count \(supervisedTokenCount)")
        }
        if supervisedTokenCount > 0 {
            try writer.append(tensor: "topk_indices", bytes: UnsafeRawBufferPointer(topKIndices))
            try writer.append(tensor: "topk_logprobs", bytes: UnsafeRawBufferPointer(topKLogprobsF16Bits))
        }
        writtenSupervisedTokens += supervisedTokenCount
    }

    public func finish() throws {
        guard writtenSupervisedTokens == expectedSupervisedTokens else {
            throw QWTapExportIOError.writeMismatch(
                "wrote \(writtenSupervisedTokens) supervised tokens, expected \(expectedSupervisedTokens)"
            )
        }
        try writer.finish()
    }
}
