// QWHFSafeTensorsIndex.swift — Zero-mmap pread SafeTensors index and coalesced F_NOCACHE reader.
// Validates relative shard paths while permitting HF Hub blobs/ symlinks and auto-discovers sidecars.
import Darwin
import Foundation
import QWAlloc
import QWCore
import QWQuant

/// Pre-scanned SafeTensors metadata index built exclusively via `F_NOCACHE` `pread` (zero `mmap`).
public final class QWHFSafeTensorsIndex: @unchecked Sendable {
    public struct TensorSlice: Sendable, Hashable {
        public let name: String
        public let shardIndex: Int
        public let dtype: QWSafeTensorsDType
        public let shape: [Int]
        public let fileOffset: Int
        public let byteLength: Int

        public var elementCount: Int? {
            shape.reduce(1) { acc, dim -> Int? in
                guard let acc, dim >= 0 else { return nil }
                let (m, ov) = acc.multipliedReportingOverflow(by: dim)
                return ov ? nil : m
            }
        }
    }

    public let directory: URL
    public let shardURLs: [URL]
    public let shardSizes: [Int]
    public let tensors: [String: TensorSlice]
    public let perLayerSlabBytes: [Int]
    public let maxLayerSlabBytes: Int
    public let epilogueSlabBytes: Int
    public let fp8BlockN: Int
    public let fp8BlockK: Int
    public let isMLXAffineCheckpoint: Bool
    public let hasVisionWeights: Bool
    public let hasFlashIndexerSidecar: Bool
    public let missingPLEShardCount: Int

    private let layerSlicesMap: [Int: [TensorSlice]]
    private static let maxHeaderBytes = 100_000_000

    public init(url: URL, numLayers: Int, includePLENgrams: Bool = false, onlyPLE: Bool = false) throws {
        let fm = FileManager.default
        let resolvedInput = QWModelRoot.resolveSnapshotDirectory(url, fileManager: fm)
        var isDirObj: ObjCBool = false
        guard fm.fileExists(atPath: resolvedInput.path, isDirectory: &isDirObj) else {
            throw QWSafeTensorsError.badHeader("path does not exist: \(resolvedInput.path)")
        }
        let isDir = isDirObj.boolValue
        let baseDir = isDir ? resolvedInput : resolvedInput.deletingLastPathComponent()
        self.directory = baseDir
        (self.fp8BlockN, self.fp8BlockK) = onlyPLE ? (128, 128) : Self.readFP8BlockSize(in: baseDir)

        var shardURLs: [URL] = [], shardSizes: [Int] = [], shardIndexByPath: [String: Int] = [:]
        var tensors: [String: TensorSlice] = [:]
        var sawVision = false, sawFlashIndexer = false, missingPLE = 0
        let shards = try Self.discoverShards(
            input: resolvedInput, isDir: isDir, baseDir: baseDir, numLayers: numLayers,
            includePLENgrams: includePLENgrams || onlyPLE, onlyPLE: onlyPLE,
            missingPLEShardCount: &missingPLE, fm: fm)

        for item in shards {
            let key = item.url.standardizedFileURL.path
            if shardIndexByPath[key] != nil { continue }
            let shardIdx = shardURLs.count
            let scanned = try Self.scanShardHeader(url: item.url)
            shardURLs.append(item.url); shardSizes.append(scanned.fileSize); shardIndexByPath[key] = shardIdx
            if item.isFlashIndexer { sawFlashIndexer = true }
            for e in scanned.entries {
                if onlyPLE {
                    guard Self.isPLENgramTensor(e.name) || Self.isPLERouterTensor(e.name) else { continue }
                } else {
                    if Self.isVisionTensor(e.name) { sawVision = true }
                    if Self.isSkippedAuxiliary(e.name, numLayers: numLayers) { continue }
                    if !includePLENgrams && Self.isPLENgramTensor(e.name) { continue }
                }
                if let expected = item.expectedNames, !expected.contains(e.name) { continue }
                tensors[e.name] = TensorSlice(name: e.name, shardIndex: shardIdx, dtype: e.dtype,
                                              shape: e.shape, fileOffset: scanned.dataOffset + e.start,
                                              byteLength: e.end - e.start)
            }
        }
        guard !tensors.isEmpty || includePLENgrams || onlyPLE else {
            throw QWSafeTensorsError.badHeader("no model tensors indexed in \(baseDir.path)")
        }
        let isMLX = onlyPLE ? false : Self.detectMLXAffine(tensors: tensors)
        let sizing = onlyPLE
            ? (perLayer: [Int](), maxLayer: 0, epilogue: 0, byLayer: [Int: [TensorSlice]]())
            : Self.computeSlabBudgets(tensors: tensors, numLayers: numLayers, isMLX: isMLX)
        self.shardURLs = shardURLs; self.shardSizes = shardSizes; self.tensors = tensors
        self.perLayerSlabBytes = sizing.perLayer; self.maxLayerSlabBytes = sizing.maxLayer
        self.epilogueSlabBytes = sizing.epilogue; self.layerSlicesMap = sizing.byLayer
        self.isMLXAffineCheckpoint = isMLX; self.hasVisionWeights = sawVision
        self.hasFlashIndexerSidecar = sawFlashIndexer; self.missingPLEShardCount = missingPLE
    }

    public func slice(_ name: String) -> TensorSlice? { tensors[name] }
    public func has(_ name: String) -> Bool { tensors[name] != nil }
    public func layerSlices(for layer: Int) -> [TensorSlice] { layerSlicesMap[layer] ?? [] }

    /// Validates a relative shard filename without forbidding HF Hub `snapshots/<rev>/* -> ../../blobs/*` symlinks.
    public static func validatedShardURL(base: URL, fileName: String) throws -> URL {
        guard !fileName.isEmpty, !fileName.hasPrefix("/"),
              !fileName.contains("\\"), !fileName.contains("\0") else {
            throw QWSafeTensorsError.badHeader("invalid shard path '\(fileName)' in index.json")
        }
        let parts = fileName.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty, !parts.contains("."), !parts.contains(".."), !parts.contains("") else {
            throw QWSafeTensorsError.badHeader("path traversal shard '\(fileName)' in index.json")
        }
        let stdBase = base.standardizedFileURL
        let basePrefix = stdBase.path.hasSuffix("/") ? stdBase.path : stdBase.path + "/"
        let shardURL = stdBase.appendingPathComponent(fileName).standardizedFileURL
        guard shardURL.path.hasPrefix(basePrefix) else {
            throw QWSafeTensorsError.badHeader("shard '\(fileName)' escapes checkpoint directory")
        }
        return shardURL
    }

    public static func isPLENgramTensor(_ name: String) -> Bool {
        name.contains(".ple.ple_embedding.ngram_embedding.")
            || name.hasSuffix(".ple.ple_embedding.ngram_embedding.weight")
    }

    public static func isPLERouterTensor(_ name: String) -> Bool {
        name.hasSuffix(".ple.ple_embedding.layer_multipliers")
            || name.hasSuffix(".ple.ple_embedding.ngram_heads_offsets")
            || name.hasSuffix(".ple.ple_embedding.ngram_heads_vocab_sizes")
    }

    public static func isVisionTensor(_ name: String) -> Bool {
        name.hasPrefix("visual.") || name.hasPrefix("vision_tower.") || name.hasPrefix("vision_model.")
            || name.hasPrefix("model.visual.") || name.hasPrefix("model.vision_tower.")
            || name.contains(".visual.") || name.contains(".vision_tower.")
    }

    public static func isSkippedAuxiliary(_ name: String, numLayers: Int) -> Bool {
        if isVisionTensor(name) { return true }
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") || name.contains(".mtp.")
            || name.hasPrefix("dspark.") || name.hasPrefix("draft_head") { return true }
        if numLayers > 0, let rawIdx = rawLayerIndex(of: name), rawIdx >= numLayers { return true }
        return false
    }

    public static func rawLayerIndex(of name: String) -> Int? {
        guard let r = name.range(of: "layers.") else { return nil }
        let tail = name[r.upperBound...]
        guard let dot = tail.firstIndex(of: "."), let idx = Int(tail[..<dot]), idx >= 0 else { return nil }
        return idx
    }

    public static func layerIndex(of name: String, numLayers: Int) -> Int? {
        guard !isSkippedAuxiliary(name, numLayers: numLayers),
              let idx = rawLayerIndex(of: name), idx < numLayers else { return nil }
        return idx
    }

    private struct ShardPlanItem { let url: URL; let expectedNames: Set<String>?; let isFlashIndexer: Bool }
    private struct RawHeaderEntry { let name: String; let dtype: QWSafeTensorsDType; let shape: [Int]; let start: Int; let end: Int }

    private static func discoverShards(
        input: URL, isDir: Bool, baseDir: URL, numLayers: Int,
        includePLENgrams: Bool, onlyPLE: Bool, missingPLEShardCount: inout Int, fm: FileManager
    ) throws -> [ShardPlanItem] {
        var items: [ShardPlanItem] = []
        let indexURL: URL?
        if !isDir {
            indexURL = input.lastPathComponent.hasSuffix(".index.json") ? input : nil
        } else {
            let primary = baseDir.appendingPathComponent("model.safetensors.index.json")
            if fm.fileExists(atPath: primary.path) { indexURL = primary }
            else {
                let entries = (try? fm.contentsOfDirectory(atPath: baseDir.path)) ?? []
                indexURL = entries.sorted().first(where: { $0.hasSuffix(".safetensors.index.json") })
                    .map { baseDir.appendingPathComponent($0) }
            }
        }
        if let indexURL {
            let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: indexURL)) as? [String: Any]
            guard let weightMap = obj?["weight_map"] as? [String: String] else {
                throw QWSafeTensorsError.badHeader("index.json has no weight_map")
            }
            var byFile: [String: Set<String>] = [:]
            for (tensorName, fileName) in weightMap { byFile[fileName, default: []].insert(tensorName) }
            for fileName in byFile.keys.sorted() {
                let shardURL = try validatedShardURL(base: baseDir, fileName: fileName)
                let names = byFile[fileName] ?? []
                if onlyPLE {
                    let pleNames = names.filter { isPLENgramTensor($0) || isPLERouterTensor($0) }
                    if pleNames.isEmpty { continue }
                    guard fm.fileExists(atPath: shardURL.path) else {
                        throw QWSafeTensorsError.badHeader("missing PLE shard '\(fileName)' referenced by \(indexURL.lastPathComponent)")
                    }
                    items.append(ShardPlanItem(url: shardURL, expectedNames: pleNames, isFlashIndexer: false))
                    continue
                }
                if !fm.fileExists(atPath: shardURL.path) {
                    let ignorable = !names.isEmpty && names.allSatisfy {
                        isPLENgramTensor($0) || isSkippedAuxiliary($0, numLayers: numLayers)
                    }
                    if ignorable && !includePLENgrams {
                        if names.contains(where: { isPLENgramTensor($0) }) { missingPLEShardCount += 1 }
                        continue
                    }
                    throw QWSafeTensorsError.badHeader("missing shard '\(fileName)' referenced by \(indexURL.lastPathComponent)")
                }
                let allSkipped = !names.isEmpty && names.allSatisfy {
                    isSkippedAuxiliary($0, numLayers: numLayers) || (!includePLENgrams && isPLENgramTensor($0))
                }
                if !allSkipped { items.append(ShardPlanItem(url: shardURL, expectedNames: names, isFlashIndexer: false)) }
            }
        } else if !isDir {
            items.append(ShardPlanItem(url: input.standardizedFileURL, expectedNames: nil, isFlashIndexer: false))
        } else {
            let entries = ((try? fm.contentsOfDirectory(atPath: baseDir.path)) ?? []).sorted()
            let stFiles = entries.filter { $0.hasSuffix(".safetensors") && $0 != "mtp.safetensors" && $0 != "flashindexer.safetensors" }
            guard !stFiles.isEmpty else { throw QWSafeTensorsError.badHeader("no *.safetensors files in \(baseDir.path)") }
            for fn in stFiles {
                items.append(ShardPlanItem(url: baseDir.appendingPathComponent(fn).standardizedFileURL,
                                           expectedNames: nil, isFlashIndexer: false))
            }
        }
        if !onlyPLE && (isDir || indexURL != nil) {
            for rel in ["flashindexer/flashindexer.safetensors", "flashindexer.safetensors"] {
                let cand = baseDir.appendingPathComponent(rel).standardizedFileURL
                if fm.fileExists(atPath: cand.path) {
                    if !items.contains(where: { $0.url == cand }) {
                        items.append(ShardPlanItem(url: cand, expectedNames: nil, isFlashIndexer: true))
                    }
                    break
                }
            }
        }
        return items
    }

    private static func scanShardHeader(url: URL) throws -> (fileSize: Int, dataOffset: Int, entries: [RawHeaderEntry]) {
        let fd = Darwin.open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: url.path])
        }
        defer { _ = Darwin.close(fd) }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)

        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: url.path])
        }
        guard (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 8, let fileSize = Int(exactly: st.st_size) else {
            throw QWSafeTensorsError.badHeader("invalid or short shard: \(url.lastPathComponent)")
        }
        var hdrLenLE: UInt64 = 0
        try withUnsafeMutableBytes(of: &hdrLenLE) { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress else { throw QWSafeTensorsError.badHeader("header len buffer") }
            try QWPOSIX.preadExact(fd: fd, into: base, count: 8, offset: 0)
        }
        let hdrLenU64 = UInt64(littleEndian: hdrLenLE)
        guard hdrLenU64 <= UInt64(maxHeaderBytes), let hdrLen = Int(exactly: hdrLenU64) else {
            throw QWSafeTensorsError.badHeader("header length out of range in \(url.lastPathComponent)")
        }
        let (dataOffset, ovHdr) = hdrLen.addingReportingOverflow(8)
        guard !ovHdr, dataOffset <= fileSize else {
            throw QWSafeTensorsError.badHeader("header extends past EOF in \(url.lastPathComponent)")
        }
        var hdrData = Data(count: hdrLen)
        if hdrLen > 0 {
            try hdrData.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let base = raw.baseAddress else { throw QWSafeTensorsError.badHeader("header data buffer") }
                try QWPOSIX.preadExact(fd: fd, into: base, count: hdrLen, offset: 8)
            }
        }
        guard let header = (try? JSONSerialization.jsonObject(with: hdrData)) as? [String: Any] else {
            throw QWSafeTensorsError.badHeader("invalid JSON header in \(url.lastPathComponent)")
        }
        let dataRegion = fileSize - dataOffset
        var entries: [RawHeaderEntry] = []
        entries.reserveCapacity(header.count)
        for (name, value) in header where name != "__metadata__" {
            guard let v = value as? [String: Any], let dtypeRaw = v["dtype"] as? String,
                  let dtype = QWSafeTensorsDType(rawValue: dtypeRaw), let shape = v["shape"] as? [Int],
                  let offsets = v["data_offsets"] as? [Int], offsets.count == 2 else {
                throw QWSafeTensorsError.badHeader("malformed tensor '\(name)' in \(url.lastPathComponent)")
            }
            let start = offsets[0], end = offsets[1]
            guard start >= 0, end >= start, end <= dataRegion else {
                throw QWSafeTensorsError.badHeader("out-of-bounds offsets for '\(name)'")
            }
            var elems = 1
            for dim in shape {
                guard dim >= 0 else { throw QWSafeTensorsError.badHeader("negative dim in '\(name)'") }
                let (m, ov) = elems.multipliedReportingOverflow(by: dim)
                guard !ov else { throw QWSafeTensorsError.badHeader("shape overflow in '\(name)'") }
                elems = m
            }
            let (bits, ovBits) = elems.multipliedReportingOverflow(by: dtype.bitSize)
            guard !ovBits, bits % 8 == 0, (end - start) == (bits / 8) else {
                throw QWSafeTensorsError.badHeader("byte length mismatch for '\(name)'")
            }
            entries.append(RawHeaderEntry(name: name, dtype: dtype, shape: shape, start: start, end: end))
        }
        return (fileSize, dataOffset, entries)
    }

    private static func readFP8BlockSize(in dir: URL) -> (Int, Int) {
        for rel in ["config.json", "assets/config.json"] {
            guard let data = try? Data(contentsOf: dir.appendingPathComponent(rel)),
                  let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
            let text = (root["text_config"] as? [String: Any]) ?? (root["llm_config"] as? [String: Any])
            let qcfg = (text?["quantization_config"] as? [String: Any]) ?? (root["quantization_config"] as? [String: Any])
            if let wbs = qcfg?["weight_block_size"] as? [Int], wbs.count == 2, wbs[0] > 0, wbs[1] > 0 {
                return (wbs[0], wbs[1])
            }
        }
        return (128, 128)
    }

    private static func detectMLXAffine(tensors: [String: TensorSlice]) -> Bool {
        tensors.values.contains { s in
            guard s.dtype == .u32, s.name.hasSuffix(".weight") else { return false }
            let stem = String(s.name.dropLast(".weight".count))
            return tensors[stem + ".scales"] != nil && tensors[stem + ".biases"] != nil
        }
    }

    private static func isRoutedExpertTensor(_ name: String) -> Bool {
        (name.contains(".experts.") || name.contains(".switch_mlp.")) && !name.contains("shared_expert")
    }

    private static func estimatedStagedBytes(slice: TensorSlice, tensors: [String: TensorSlice]) -> Int {
        let name = slice.name, b = slice.byteLength
        if isPLENgramTensor(name) { return 0 }
        if name.hasSuffix("_scale_inv") {
            let base = String(name.dropLast("_scale_inv".count))
            if tensors[base]?.dtype == .f8E4M3 && slice.dtype != .f8E8M0 { return 0 }
            return isRoutedExpertTensor(base) ? qwAlignUp(b, 256) : 0
        }
        if name.hasSuffix("_amax") || name.hasSuffix("_outer_scale_denominator") { return 256 }
        if name.hasSuffix("_scale") && !isRoutedExpertTensor(name) { return 0 }
        let est: Int
        switch slice.dtype {
        case .f8E4M3:
            let hasBlock = tensors[name + "_scale"] != nil || tensors[name + "_scale_inv"]?.dtype == .f8E8M0
            est = (isRoutedExpertTensor(name) && hasBlock) ? b : (b * 2)
        case .u8, .i8:
            let hasScale = tensors[name + "_scale_inv"] != nil || tensors[name + "_scale"] != nil
                || (name.hasSuffix(".weight") && tensors[String(name.dropLast(7)) + ".scales"] != nil)
            est = isRoutedExpertTensor(name) ? b : (hasScale ? b * 4 : b)
        case .bf16, .f16:
            let promote = slice.shape.count <= 1 || name.contains("gate.weight") || name.contains("mhc")
                || name.contains("hyper_connection") || name.contains("vha_postmix") || name.contains("weights_proj")
            est = promote ? (b * 2) : b
        default: est = b
        }
        return qwAlignUp(est, 256)
    }

    private static func computeSlabBudgets(
        tensors: [String: TensorSlice], numLayers: Int, isMLX: Bool
    ) -> (perLayer: [Int], maxLayer: Int, epilogue: Int, byLayer: [Int: [TensorSlice]]) {
        let count = max(1, numLayers)
        var layerBytes = [Int](repeating: 0, count: count)
        var byLayer: [Int: [TensorSlice]] = [:]
        var epiBytes = 0
        for slice in tensors.values {
            let est = estimatedStagedBytes(slice: slice, tensors: tensors)
            if let lIdx = layerIndex(of: slice.name, numLayers: count) {
                layerBytes[lIdx] += est
                byLayer[lIdx, default: []].append(slice)
            } else { epiBytes += est }
        }
        for key in byLayer.keys { byLayer[key]?.sort { ($0.shardIndex, $0.fileOffset) < ($1.shardIndex, $1.fileOffset) } }
        let padded = layerBytes.map { qwAlignUp($0 + min(8 << 20, max(64 << 10, $0 / 16)), 256) }
        let epi = qwAlignUp(epiBytes + min(8 << 20, max(64 << 10, epiBytes / 16)), 256)
        _ = isMLX
        return (padded, padded.max() ?? (64 << 10), epi, byLayer)
    }
}

/// Bounded-fd `F_NOCACHE` coalesced shard reader with an SLC-sized `16 KiB`-aligned 4-lane host ring.
public final class QWCoalescedShardReader: @unchecked Sendable {
    public struct ReadRequest: @unchecked Sendable {
        public let shardIndex: Int, fileOffset: Int, byteLength: Int
        public let dstPtr: UnsafeMutableRawPointer, dstOffset: Int
        public init(shardIndex: Int, fileOffset: Int, byteLength: Int, dstPtr: UnsafeMutableRawPointer, dstOffset: Int = 0) {
            self.shardIndex = shardIndex; self.fileOffset = fileOffset; self.byteLength = byteLength
            self.dstPtr = dstPtr; self.dstOffset = dstOffset
        }
        public init(slice: QWHFSafeTensorsIndex.TensorSlice, dstPtr: UnsafeMutableRawPointer, dstOffset: Int = 0) {
            self.init(shardIndex: slice.shardIndex, fileOffset: slice.fileOffset,
                      byteLength: slice.byteLength, dstPtr: dstPtr, dstOffset: dstOffset)
        }
    }

    public static let pageAlignment = 16_384
    public static let defaultGapThresholdBytes = 64 << 10
    public static let defaultMaxOpenFDs = 32
    public static let defaultLaneCount = 4

    public let ringBudgetBytes: Int, gapThresholdBytes: Int, laneCount: Int, maxOpenFDs: Int
    private let laneCapacity: Int
    private let ringLock = NSLock()
    private var ringBase: UnsafeMutableRawPointer?
    private let fdLock = NSLock()
    private var fdMap: [Int: Int32] = [:], fdLRU: [Int] = [], pinnedShards: Set<Int> = []

    public init(slcBudgetBytes: Int = 24 << 20, gapThresholdBytes: Int = defaultGapThresholdBytes,
                maxOpenFDs: Int = defaultMaxOpenFDs, laneCount: Int = defaultLaneCount) {
        let lanes = max(1, min(8, laneCount))
        let budget = min(48 << 20, max(lanes * Self.pageAlignment, slcBudgetBytes))
        let perLane = max(Self.pageAlignment, (budget / lanes) & ~(Self.pageAlignment - 1))
        self.laneCount = lanes; self.laneCapacity = perLane; self.ringBudgetBytes = perLane * lanes
        self.gapThresholdBytes = max(0, gapThresholdBytes); self.maxOpenFDs = max(1, min(32, maxOpenFDs))
    }

    deinit {
        for fd in fdMap.values where fd >= 0 { _ = Darwin.close(fd) }
        if let base = ringBase { Darwin.free(base) }
    }

    public func closeAll() {
        fdLock.withLock {
            for fd in fdMap.values where fd >= 0 { _ = Darwin.close(fd) }
            fdMap.removeAll(); fdLRU.removeAll(); pinnedShards.removeAll()
        }
    }

    public func coalesceSpans(_ requests: [ReadRequest]) -> [[ReadRequest]] {
        let sorted = requests.filter { $0.byteLength > 0 }.sorted { $0.fileOffset < $1.fileOffset }
        var spans: [[ReadRequest]] = []
        var cur: [ReadRequest] = [], curEnd = -1
        for req in sorted {
            if cur.isEmpty { cur = [req]; curEnd = req.fileOffset + req.byteLength }
            else if req.fileOffset <= curEnd + gapThresholdBytes {
                cur.append(req); curEnd = max(curEnd, req.fileOffset + req.byteLength)
            } else {
                spans.append(cur); cur = [req]; curEnd = req.fileOffset + req.byteLength
            }
        }
        if !cur.isEmpty { spans.append(cur) }
        return spans
    }

    public func readData(slice: QWHFSafeTensorsIndex.TensorSlice, shardURLs: [URL], shardSizes: [Int]) throws -> Data {
        guard slice.byteLength > 0 else { return Data() }
        var out = Data(count: slice.byteLength)
        try out.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress else { throw QWPOSIXError.invalidArgument("empty Data buffer") }
            try readBatch([ReadRequest(slice: slice, dstPtr: base, dstOffset: 0)], shardURLs: shardURLs, shardSizes: shardSizes)
        }
        return out
    }

    public func readBatch(_ requests: [ReadRequest], shardURLs: [URL], shardSizes: [Int]) throws {
        var byShard: [Int: [ReadRequest]] = [:]
        for req in requests where req.byteLength > 0 { byShard[req.shardIndex, default: []].append(req) }
        if byShard.isEmpty { return }
        let sortedShards = byShard.keys.sorted(), waveLimit = max(1, min(24, maxOpenFDs))
        var cursor = 0
        while cursor < sortedShards.count {
            let end = min(sortedShards.count, cursor + waveLimit)
            try executeWave(shards: Array(sortedShards[cursor..<end]), byShard: byShard, shardURLs: shardURLs, shardSizes: shardSizes)
            cursor = end
        }
    }

    private struct ScatterOp: @unchecked Sendable { let srcOff: Int; let dstPtr: UnsafeMutableRawPointer; let len: Int }
    private struct WindowTask: @unchecked Sendable { let fd: Int32; let off: Int64; let len: Int; let scatters: [ScatterOp] }
    private final class WaveBox: @unchecked Sendable {
        let lock = NSLock(), total: Int
        var nextIdx = 0, firstError: Error?
        init(total: Int) { self.total = total }
        func claim() -> Int? { lock.withLock { guard firstError == nil, nextIdx < total else { return nil }; let i = nextIdx; nextIdx += 1; return i } }
        func record(_ err: Error) { lock.withLock { if firstError == nil { firstError = err } } }
    }

    private func executeWave(shards: [Int], byShard: [Int: [ReadRequest]], shardURLs: [URL], shardSizes: [Int]) throws {
        let fds = try pinWaveFDs(shards: shards, shardURLs: shardURLs)
        defer { fdLock.withLock { for s in shards { pinnedShards.remove(s) } } }
        var tasks: [WindowTask] = []
        for sIdx in shards {
            guard let fd = fds[sIdx], let list = byShard[sIdx], sIdx < shardSizes.count else { continue }
            buildWindowTasks(fd: fd, fileSize: shardSizes[sIdx], requests: list, into: &tasks)
        }
        if tasks.isEmpty { return }
        let snap = tasks
        try ringLock.withLock {
            let base = try ensureRingAllocatedLocked()
            let activeLanes = min(laneCount, snap.count)
            if activeLanes == 1 {
                for t in snap { try Self.runWindow(t, scratch: base) }
                return
            }
            let box = WaveBox(total: snap.count), baseAddr = Int(bitPattern: base), laneCap = laneCapacity
            DispatchQueue.concurrentPerform(iterations: activeLanes) { lane in
                let lanePtr = UnsafeMutableRawPointer(bitPattern: baseAddr + lane * laneCap)!
                while let i = box.claim() {
                    do { try Self.runWindow(snap[i], scratch: lanePtr) }
                    catch { box.record(error); break }
                }
            }
            if let err = box.firstError { throw err }
        }
    }

    private func buildWindowTasks(fd: Int32, fileSize: Int, requests: [ReadRequest], into tasks: inout [WindowTask]) {
        for spanReqs in coalesceSpans(requests) {
            guard let first = spanReqs.first else { continue }
            let spanStart = first.fileOffset
            let spanEnd = spanReqs.reduce(spanStart) { max($0, $1.fileOffset + $1.byteLength) }
            let alignedStart = (spanStart / Self.pageAlignment) * Self.pageAlignment
            let alignedEnd = min(fileSize, qwAlignUp(spanEnd, Self.pageAlignment))
            var winStart = alignedStart
            while winStart < alignedEnd {
                let winEnd = min(alignedEnd, winStart + laneCapacity)
                var scatters: [ScatterOp] = []
                for req in spanReqs {
                    let ovStart = max(winStart, req.fileOffset), ovEnd = min(winEnd, req.fileOffset + req.byteLength)
                    if ovStart < ovEnd {
                        let dst = req.dstPtr.advanced(by: req.dstOffset + (ovStart - req.fileOffset))
                        scatters.append(ScatterOp(srcOff: ovStart - winStart, dstPtr: dst, len: ovEnd - ovStart))
                    }
                }
                if !scatters.isEmpty {
                    tasks.append(WindowTask(fd: fd, off: Int64(winStart), len: winEnd - winStart, scatters: scatters))
                }
                winStart = winEnd
            }
        }
    }

    private static func runWindow(_ task: WindowTask, scratch: UnsafeMutableRawPointer) throws {
        try QWPOSIX.preadExact(fd: task.fd, into: scratch, count: task.len, offset: task.off)
        for op in task.scatters { op.dstPtr.copyMemory(from: scratch.advanced(by: op.srcOff), byteCount: op.len) }
    }

    private func ensureRingAllocatedLocked() throws -> UnsafeMutableRawPointer {
        if let existing = ringBase { return existing }
        var ptr: UnsafeMutableRawPointer?
        let rc = Darwin.posix_memalign(&ptr, Self.pageAlignment, ringBudgetBytes)
        guard rc == 0, let allocated = ptr else { throw QWPOSIXError.ioFailed(offset: 0, length: ringBudgetBytes, errno: rc) }
        ringBase = allocated
        return allocated
    }

    private func pinWaveFDs(shards: [Int], shardURLs: [URL]) throws -> [Int: Int32] {
        try fdLock.withLock {
            var out: [Int: Int32] = [:]
            for sIdx in shards {
                guard sIdx >= 0 && sIdx < shardURLs.count else { throw QWPOSIXError.invalidArgument("shardIndex \(sIdx)") }
                if let existing = fdMap[sIdx] {
                    fdLRU.removeAll { $0 == sIdx }; fdLRU.append(sIdx); pinnedShards.insert(sIdx); out[sIdx] = existing; continue
                }
                while fdMap.count >= maxOpenFDs {
                    guard let pos = fdLRU.firstIndex(where: { !pinnedShards.contains($0) }) else { break }
                    let victim = fdLRU.remove(at: pos)
                    if let fd = fdMap.removeValue(forKey: victim), fd >= 0 { _ = Darwin.close(fd) }
                }
                let fd = Darwin.open(shardURLs[sIdx].path, O_RDONLY | O_CLOEXEC)
                guard fd >= 0 else { throw QWPOSIXError.ioFailed(offset: 0, length: 0, errno: errno) }
                _ = Darwin.fcntl(fd, F_NOCACHE, 1)
                fdMap[sIdx] = fd; fdLRU.append(sIdx); pinnedShards.insert(sIdx); out[sIdx] = fd
            }
            return out
        }
    }
}
