// QWHFPLENgramRows.swift — F_NOCACHE sharded HF PLE N-gram reader and backing resolver.
// Supports corpus-wide deduplicated LBA-sorted 16 KiB QD=32 prewarm capped at <= 512 MiB host RAM.
import Darwin
import Foundation
import QWAlloc
import QWCore
import QWLoad
import QWQuant

/// Router constants loaded from HF `I64`/`I32` `*.ple.ple_embedding.*` checkpoint tensors.
public struct PLERouterConstants: Sendable, Equatable {
    public let layerMultipliers: [Int64]
    public let ngramHeadsOffsets: [Int64]
    public let ngramHeadsVocabSizes: [Int64]
}

/// Zero-mmap `F_NOCACHE` sharded BF16 PLE N-gram reader over HF `.safetensors` snapshots.
public final class QWHFPLENgramRows: FNNgramRows, @unchecked Sendable {
    public static let defaultMaxPrewarmBytes = 512 << 20
    public static let pageAlignment = 16_384
    public static let prewarmQueueDepth = 32
    public static let maxOpenFDs = 32
    private static let prewarmWindowBytes = 64 << 10, prewarmGapBytes = 16 << 10

    private struct TableShard: Sendable {
        let shardIndex: Int, fileURL: URL, fileSize: Int, firstRow: Int, rowCount: Int, baseOffset: Int
    }

    public let headDim: Int, rowCount: Int, rowBytes: Int, shardCount: Int
    public let routerConstantsByLayer: [Int: PLERouterConstants]
    private let shards: [TableShard]
    private let fdLock = NSLock(), cacheLock = NSLock()
    private var fdByShard: [Int: Int32] = [:], fdLRU: [Int] = [], activeRefCount: [Int: Int] = [:]
    private var prewarmBF16: [UInt16] = [], prewarmSlots: [Int: Int] = [:]

    public init(directory: URL, physicalLayerIndex: Int? = nil) throws {
        let index = try QWHFSafeTensorsIndex(url: directory, numLayers: 0, includePLENgrams: true, onlyPLE: true)
        let reader = QWCoalescedShardReader(slcBudgetBytes: 2 << 20, maxOpenFDs: 8, laneCount: 2)
        defer { reader.closeAll() }
        self.routerConstantsByLayer = try Self.parseRouterConstants(index: index, reader: reader)
        let (built, hd, totalRows) = try Self.buildTableShards(index: index, physicalLayerIndex: physicalLayerIndex)
        self.shards = built; self.headDim = hd; self.rowBytes = hd * 2; self.rowCount = totalRows; self.shardCount = built.count
    }

    deinit { for fd in fdByShard.values where fd >= 0 { _ = Darwin.close(fd) } }

    public func copyRow(_ id: Int, to dst: UnsafeMutablePointer<Float>) throws {
        guard id >= 0 && id < rowCount else { throw FNNgramRowsError.rowOutOfBounds(id: id, count: rowCount) }
        let hd = headDim
        if copyPrewarmedRow(id: id, headDim: hd, to: dst) { return }
        let shardIdx = findShardIndex(forRow: id), s = shards[shardIdx]
        let fd = try acquireFD(forShard: shardIdx)
        defer { releaseFD(forShard: shardIdx) }
        let u16 = UnsafeMutableRawPointer(dst).assumingMemoryBound(to: UInt16.self).advanced(by: hd)
        try QWPOSIX.preadExact(fd: fd, into: UnsafeMutableRawPointer(u16), count: rowBytes,
                               offset: Int64(s.baseOffset + (id - s.firstRow) * rowBytes))
        for i in 0..<hd { dst[i] = Float(bitPattern: UInt32(u16[i].littleEndian) << 16) }
    }

    public func row(_ id: Int) -> [Float] {
        let n = headDim
        return [Float](unsafeUninitializedCapacity: n) { out, count in
            qwCopyNgramRowBestEffort(self, id: id, to: out.baseAddress!, headDim: n); count = n
        }
    }

    /// Deduplicates `rowIDs`, LBA-sorts across shards, and prewarms into pageable BF16 RAM (`<= maxCacheBytes`).
    @discardableResult
    public func prewarm(rowIDs: [Int], maxCacheBytes: Int = defaultMaxPrewarmBytes) throws -> (rows: Int, bytes: Int) {
        let capRows = max(0, maxCacheBytes) / max(1, rowBytes)
        guard capRows > 0 else {
            cacheLock.withLock { prewarmBF16.removeAll(); prewarmSlots.removeAll() }
            return (0, 0)
        }
        var seen = Set<Int>(), unique: [Int] = []
        unique.reserveCapacity(min(rowIDs.count, capRows))
        for id in rowIDs where id >= 0 && id < rowCount {
            if seen.insert(id).inserted { unique.append(id); if unique.count >= capRows { break } }
        }
        guard !unique.isEmpty else {
            cacheLock.withLock { prewarmBF16.removeAll(); prewarmSlots.removeAll() }
            return (0, 0)
        }
        var locs: [(shardIdx: Int, fileOff: Int, rowID: Int)] = unique.map { id in
            let sIdx = findShardIndex(forRow: id), s = shards[sIdx]
            return (sIdx, s.baseOffset + (id - s.firstRow) * rowBytes, id)
        }
        locs.sort { ($0.shardIdx, $0.fileOff) < ($1.shardIdx, $1.fileOff) }

        var slab = [UInt16](repeating: 0, count: locs.count * headDim)
        var slots: [Int: Int] = Dictionary(minimumCapacity: locs.count)
        var byShard: [Int: [(fileOff: Int, slot: Int)]] = [:]
        for (slot, loc) in locs.enumerated() {
            slots[loc.rowID] = slot
            byShard[loc.shardIdx, default: []].append((loc.fileOff, slot))
        }
        let sortedShards = byShard.keys.sorted(), waveLimit = max(1, min(Self.maxOpenFDs, 24))
        try slab.withUnsafeMutableBufferPointer { slabBuf in
            guard let slabBase = slabBuf.baseAddress else { return }
            let slabAddr = Int(bitPattern: slabBase)
            var cursor = 0
            while cursor < sortedShards.count {
                let end = min(sortedShards.count, cursor + waveLimit)
                try runPrewarmWave(wave: Array(sortedShards[cursor..<end]), byShard: byShard, slabAddr: slabAddr)
                cursor = end
            }
        }
        let bytes = slab.count * MemoryLayout<UInt16>.size
        cacheLock.withLock { prewarmBF16 = slab; prewarmSlots = slots }
        return (slots.count, bytes)
    }

    /// Resolves PLE N-gram backing: companion -> local ngram.bin -> companion QWP -> PLE dir -> local shards.
    public static func resolvePLEBacking(
        modelDir: URL, descriptor: QWModelDescriptor,
        companionNgramPath: URL? = nil, physicalLayerIndex: Int? = nil
    ) throws -> any FNNgramRows {
        let fm = FileManager.default
        if let comp = companionNgramPath {
            return try openExplicitCompanion(comp, physicalLayerIndex: physicalLayerIndex, fm: fm)
        }
        if let localBin = findNgramBin(in: modelDir, fm: fm) { return try FNNgramBinRows(url: localBin, mapped: false) }
        if let compQWP = resolveConfiguredPath(descriptor.qwegnCompanionQWP, relativeTo: modelDir),
           let compBin = findNgramBin(in: compQWP, fm: fm) {
            return try FNNgramBinRows(url: compBin, mapped: false)
        }
        let targetLayer = physicalLayerIndex ?? descriptor.pleModuleIndices.first
        if let pleDir = resolveConfiguredPath(descriptor.qwegnPLESourceDir, relativeTo: modelDir) {
            if let bin = findNgramBin(in: pleDir, fm: fm) { return try FNNgramBinRows(url: bin, mapped: false) }
            if let rows = try? QWHFPLENgramRows(directory: pleDir, physicalLayerIndex: targetLayer) { return rows }
        }
        if let rows = try? QWHFPLENgramRows(directory: modelDir, physicalLayerIndex: targetLayer) { return rows }
        for locRel in ["assets/ple_ngram_locations.json", "ple_ngram_locations.json"] {
            let locURL = modelDir.appendingPathComponent(locRel)
            if fm.fileExists(atPath: locURL.path) {
                let snap = resolveConfiguredPath(descriptor.qwegnPLESourceDir, relativeTo: modelDir) ?? modelDir
                return try FNNgramShardRows(locations: locURL, snapshot: snap)
            }
        }
        for mlxRel in ["assets/ngram_table.bin", "ngram_table.bin"] {
            let mlxURL = modelDir.appendingPathComponent(mlxRel)
            if fm.fileExists(atPath: mlxURL.path) { return try FNNgramMLXRows(url: mlxURL, mapped: false) }
        }
        throw QWSafeTensorsError.badHeader("Missing PLE N-gram backing (ngram.bin or BF16 shards) for \(modelDir.path)")
    }

    private struct PrewarmTask: Sendable {
        let fd: Int32; let off: Int64; let len: Int; let items: [(srcOff: Int, slot: Int)]
    }

    private final class PrewarmWaveBox: @unchecked Sendable {
        let lock = NSLock(), total: Int
        var nextIdx = 0, firstError: Error?
        init(total: Int) { self.total = total }
        func claim() -> Int? { lock.withLock { guard firstError == nil, nextIdx < total else { return nil }; let i = nextIdx; nextIdx += 1; return i } }
        func record(_ err: Error) { lock.withLock { if firstError == nil { firstError = err } } }
    }

    private func runPrewarmWave(
        wave: [Int], byShard: [Int: [(fileOff: Int, slot: Int)]], slabAddr: Int
    ) throws {
        var fds: [Int: Int32] = [:], acquired: [Int] = []
        defer { for s in acquired { releaseFD(forShard: s) } }
        for sIdx in wave { fds[sIdx] = try acquireFD(forShard: sIdx); acquired.append(sIdx) }
        var tasks: [PrewarmTask] = []
        for sIdx in wave {
            guard let fd = fds[sIdx], let entries = byShard[sIdx], !entries.isEmpty else { continue }
            buildPrewarmTasks(fd: fd, fileSize: shards[sIdx].fileSize, entries: entries, into: &tasks)
        }
        guard !tasks.isEmpty else { return }
        let snap = tasks, box = PrewarmWaveBox(total: snap.count), rBytes = rowBytes, hDim = headDim
        DispatchQueue.concurrentPerform(iterations: min(Self.prewarmQueueDepth, snap.count)) { _ in
            var rawPtr: UnsafeMutableRawPointer?
            let rc = Darwin.posix_memalign(&rawPtr, Self.pageAlignment, Self.prewarmWindowBytes)
            guard rc == 0, let scratch = rawPtr else {
                box.record(QWPOSIXError.ioFailed(offset: 0, length: Self.prewarmWindowBytes, errno: rc)); return
            }
            defer { Darwin.free(scratch) }
            let dstBase = UnsafeMutablePointer<UInt16>(bitPattern: slabAddr)!
            while let idx = box.claim() {
                let task = snap[idx]
                do {
                    try QWPOSIX.preadExact(fd: task.fd, into: scratch, count: task.len, offset: task.off)
                    for item in task.items {
                        UnsafeMutableRawPointer(dstBase.advanced(by: item.slot * hDim))
                            .copyMemory(from: scratch.advanced(by: item.srcOff), byteCount: rBytes)
                    }
                } catch { box.record(error); break }
            }
        }
        if let err = box.firstError { throw err }
    }

    private func buildPrewarmTasks(
        fd: Int32, fileSize: Int, entries: [(fileOff: Int, slot: Int)], into tasks: inout [PrewarmTask]
    ) {
        let rBytes = rowBytes
        var i = 0
        while i < entries.count {
            let winStart = (entries[i].fileOff / Self.pageAlignment) * Self.pageAlignment
            let maxWinEnd = min(fileSize, winStart + Self.prewarmWindowBytes)
            var items: [(srcOff: Int, slot: Int)] = [], lastEnd = entries[i].fileOff + rBytes, j = i
            while j < entries.count {
                let off = entries[j].fileOff, rowEnd = off + rBytes
                if (j > i && off > lastEnd + Self.prewarmGapBytes) || rowEnd > maxWinEnd { break }
                items.append((off - winStart, entries[j].slot))
                lastEnd = max(lastEnd, rowEnd); j += 1
            }
            let winEnd = min(fileSize, qwAlignUp(lastEnd, Self.pageAlignment))
            if !items.isEmpty && winEnd > winStart {
                tasks.append(PrewarmTask(fd: fd, off: Int64(winStart), len: winEnd - winStart, items: items))
            }
            i = max(i + 1, j)
        }
    }

    private func copyPrewarmedRow(id: Int, headDim: Int, to dst: UnsafeMutablePointer<Float>) -> Bool {
        cacheLock.withLock {
            guard let slot = prewarmSlots[id] else { return false }
            let base = slot * headDim
            for i in 0..<headDim { dst[i] = Float(bitPattern: UInt32(prewarmBF16[base + i].littleEndian) << 16) }
            return true
        }
    }

    private func findShardIndex(forRow id: Int) -> Int {
        var lo = 0, hi = shards.count - 1
        while lo < hi { let mid = (lo + hi + 1) / 2; if shards[mid].firstRow <= id { lo = mid } else { hi = mid - 1 } }
        return lo
    }

    private func acquireFD(forShard shardIdx: Int) throws -> Int32 {
        try fdLock.withLock {
            if let existing = fdByShard[shardIdx] {
                fdLRU.removeAll { $0 == shardIdx }; fdLRU.append(shardIdx)
                activeRefCount[shardIdx, default: 0] += 1; return existing
            }
            while fdByShard.count >= Self.maxOpenFDs {
                guard let pos = fdLRU.firstIndex(where: { (activeRefCount[$0] ?? 0) == 0 }) else { break }
                let victim = fdLRU.remove(at: pos)
                if let fd = fdByShard.removeValue(forKey: victim), fd >= 0 { _ = Darwin.close(fd) }
            }
            let fd = Darwin.open(shards[shardIdx].fileURL.path, O_RDONLY | O_CLOEXEC)
            guard fd >= 0 else { throw QWPOSIXError.ioFailed(offset: 0, length: 0, errno: errno) }
            _ = Darwin.fcntl(fd, F_NOCACHE, 1)
            fdByShard[shardIdx] = fd; fdLRU.append(shardIdx); activeRefCount[shardIdx] = 1
            return fd
        }
    }

    private func releaseFD(forShard shardIdx: Int) {
        fdLock.withLock {
            let cur = activeRefCount[shardIdx] ?? 0
            if cur <= 1 { activeRefCount.removeValue(forKey: shardIdx) } else { activeRefCount[shardIdx] = cur - 1 }
        }
    }

    private static func parseRouterConstants(
        index: QWHFSafeTensorsIndex, reader: QWCoalescedShardReader
    ) throws -> [Int: PLERouterConstants] {
        var partial: [Int: [String: [Int64]]] = [:]
        for (name, slice) in index.tensors where QWHFSafeTensorsIndex.isPLERouterTensor(name) {
            guard let layer = QWHFSafeTensorsIndex.rawLayerIndex(of: name),
                  slice.dtype == .i64 || slice.dtype == .i32 else { continue }
            let data = try reader.readData(slice: slice, shardURLs: index.shardURLs, shardSizes: index.shardSizes)
            let field = String(name.split(separator: ".").last ?? "")
            let vals: [Int64] = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if slice.dtype == .i64 {
                    return (0..<(raw.count / 8)).map { Int64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self)) }
                }
                return (0..<(raw.count / 4)).map { Int64(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self))) }
            }
            partial[layer, default: [:]][field] = vals
        }
        var result: [Int: PLERouterConstants] = [:]
        for (layer, map) in partial {
            if let m = map["layer_multipliers"], let o = map["ngram_heads_offsets"], let s = map["ngram_heads_vocab_sizes"] {
                result[layer] = PLERouterConstants(layerMultipliers: m, ngramHeadsOffsets: o, ngramHeadsVocabSizes: s)
            }
        }
        return result
    }

    private static func buildTableShards(
        index: QWHFSafeTensorsIndex, physicalLayerIndex: Int?
    ) throws -> ([TableShard], Int, Int) {
        let allNgram = index.tensors.values.filter { QWHFSafeTensorsIndex.isPLENgramTensor($0.name) }
        guard !allNgram.isEmpty else { throw QWSafeTensorsError.badHeader("no PLE ngram_embedding tensors in \(index.directory.path)") }
        let layersPresent = Set(allNgram.compactMap { QWHFSafeTensorsIndex.rawLayerIndex(of: $0.name) })
        let chosenLayer = physicalLayerIndex.flatMap { layersPresent.contains($0) ? $0 : nil } ?? layersPresent.min()
        let filtered = allNgram.filter { slice in
            guard let target = chosenLayer, let l = QWHFSafeTensorsIndex.rawLayerIndex(of: slice.name) else { return true }
            return l == target
        }
        var parsed: [(idx: Int, slice: QWHFSafeTensorsIndex.TensorSlice)] = [], seen = Set<Int>()
        for slice in filtered {
            guard slice.dtype == .bf16 else { throw QWSafeTensorsError.unsupportedDType("PLE shard \(slice.name) != BF16") }
            guard slice.shape.count == 2, slice.shape[0] > 0, slice.shape[1] > 0, slice.shape[1] % 32 == 0,
                  slice.byteLength == slice.shape[0] * slice.shape[1] * 2 else {
                throw QWSafeTensorsError.badHeader("PLE shard \(slice.name) invalid shape \(slice.shape)")
            }
            let shardIdx = parseNumericShardIndex(slice.name)
            guard seen.insert(shardIdx).inserted else { throw QWSafeTensorsError.badHeader("duplicate PLE shard_\(shardIdx)") }
            parsed.append((shardIdx, slice))
        }
        parsed.sort { $0.idx < $1.idx }
        guard parsed.enumerated().allSatisfy({ $0.offset == $0.element.idx }) else {
            throw QWSafeTensorsError.badHeader("PLE ngram shard indices not contiguous 0..<\(parsed.count)")
        }
        let headDim = parsed[0].slice.shape[1]
        var built: [TableShard] = [], firstRow = 0
        for (i, item) in parsed.enumerated() {
            guard item.slice.shape[1] == headDim else { throw QWSafeTensorsError.badHeader("PLE shard_\(i) headDim mismatch") }
            let sIdx = item.slice.shardIndex
            built.append(TableShard(shardIndex: i, fileURL: index.shardURLs[sIdx], fileSize: index.shardSizes[sIdx],
                                    firstRow: firstRow, rowCount: item.slice.shape[0], baseOffset: item.slice.fileOffset))
            firstRow += item.slice.shape[0]
        }
        return (built, headDim, firstRow)
    }

    private static func parseNumericShardIndex(_ name: String) -> Int {
        guard let r = name.range(of: "shard_") else { return 0 }
        return Int(name[r.upperBound...].prefix { $0.isNumber }) ?? 0
    }

    private static func openExplicitCompanion(_ url: URL, physicalLayerIndex: Int?, fm: FileManager) throws -> any FNNgramRows {
        var isDirObj: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDirObj) else {
            throw QWSafeTensorsError.badHeader("companion PLE path not found: \(url.path)")
        }
        if isDirObj.boolValue {
            if let bin = findNgramBin(in: url, fm: fm) { return try FNNgramBinRows(url: bin, mapped: false) }
            let mlx = url.appendingPathComponent("assets/ngram_table.bin")
            if fm.fileExists(atPath: mlx.path) { return try FNNgramMLXRows(url: mlx, mapped: false) }
            return try QWHFPLENgramRows(directory: url, physicalLayerIndex: physicalLayerIndex)
        }
        return url.lastPathComponent == "ngram_table.bin" ? try FNNgramMLXRows(url: url, mapped: false) : try FNNgramBinRows(url: url, mapped: false)
    }

    private static func findNgramBin(in dir: URL, fm: FileManager) -> URL? {
        ["assets/ngram.bin", "ngram.bin"].map { dir.appendingPathComponent($0) }.first { fm.fileExists(atPath: $0.path) }
    }

    private static func resolveConfiguredPath(_ raw: String?, relativeTo modelDir: URL) -> URL? {
        guard let raw, !raw.isEmpty else { return nil }
        let exp = (raw as NSString).expandingTildeInPath
        let u = exp.hasPrefix("/") ? URL(fileURLWithPath: exp) : modelDir.appendingPathComponent(exp).standardizedFileURL
        return FileManager.default.fileExists(atPath: u.path) ? u : nil
    }
}
