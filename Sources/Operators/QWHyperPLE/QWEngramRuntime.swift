// QWEngramRuntime.swift — Multi-layer compressed-vocab Engram hashing, FP8/BF16/QNGRAM streaming, and async CPU prefetch.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWLoad
import QWQuant

/// F_NOCACHE direct safetensors reader for paired F8_E4M3 + F8_E8M0 or raw BF16 Engram tables.
public final class QWEngramDirectRows: FNNgramRows, @unchecked Sendable {
    public let headDim: Int
    public let rowCount: Int
    private let blockSize: Int
    private let isFP8: Bool
    private let weightFD: Int32
    private let scaleFD: Int32
    private let weightOff: Int64
    private let scaleOff: Int64

    private static let fp8E4M3LUT: [Float] = {
        var lut = [Float](repeating: 0, count: 256)
        for b in 0..<256 {
            let sign = (b >> 7) & 1
            let exp = (b >> 3) & 0xF
            let man = b & 0x7
            if exp == 0xF && man == 0x7 {
                lut[b] = .nan
            } else if exp == 0 {
                let v = (Float(man) / 8.0) * ldexpf(1.0, -6)
                lut[b] = sign != 0 ? -v : v
            } else {
                let v = (1.0 + Float(man) / 8.0) * ldexpf(1.0, Int32(exp - 7))
                lut[b] = sign != 0 ? -v : v
            }
        }
        return lut
    }()

    private static let ue8m0LUT: [Float] = {
        var lut = [Float](repeating: 0, count: 256)
        for b in 0..<255 { lut[b] = ldexpf(1.0, Int32(b - 127)) }
        lut[255] = .nan
        return lut
    }()

    public init(
        weightURL: URL,
        weightOff: Int64,
        scaleURL: URL?,
        scaleOff: Int64,
        rowCount: Int,
        headDim: Int,
        blockSize: Int,
        isFP8: Bool,
        noCache: Bool = true
    ) throws {
        guard rowCount > 0, headDim > 0 else {
            throw QWSafeTensorsError.badHeader("invalid Engram table geometry rows=\(rowCount) dim=\(headDim)")
        }
        if isFP8 {
            guard scaleURL != nil, blockSize > 0, headDim % blockSize == 0 else {
                throw QWSafeTensorsError.badHeader("FP8 Engram table requires valid scale file and blockSize")
            }
        }
        let wfd = Darwin.open(weightURL.path, O_RDONLY | O_CLOEXEC)
        guard wfd >= 0 else {
            throw QWPOSIXError.ioFailed(offset: weightOff, length: 0, errno: errno)
        }
        if noCache { _ = Darwin.fcntl(wfd, F_NOCACHE, 1) }
        var sfd: Int32 = -1
        if isFP8, let sURL = scaleURL {
            if sURL.path == weightURL.path {
                sfd = wfd
            } else {
                sfd = Darwin.open(sURL.path, O_RDONLY | O_CLOEXEC)
                guard sfd >= 0 else {
                    _ = Darwin.close(wfd)
                    throw QWPOSIXError.ioFailed(offset: scaleOff, length: 0, errno: errno)
                }
                if noCache { _ = Darwin.fcntl(sfd, F_NOCACHE, 1) }
            }
        }
        self.weightFD = wfd
        self.scaleFD = sfd
        self.weightOff = weightOff
        self.scaleOff = scaleOff
        self.rowCount = rowCount
        self.headDim = headDim
        self.blockSize = max(1, blockSize)
        self.isFP8 = isFP8
    }

    deinit {
        if scaleFD >= 0 && scaleFD != weightFD { _ = Darwin.close(scaleFD) }
        if weightFD >= 0 { _ = Darwin.close(weightFD) }
    }

    public func copyRow(_ id: Int, to dst: UnsafeMutablePointer<Float>) throws {
        guard id >= 0 && id < rowCount else {
            throw FNNgramRowsError.rowOutOfBounds(id: id, count: rowCount)
        }
        let hd = headDim
        if !isFP8 {
            let u16 = UnsafeMutableRawPointer(dst).assumingMemoryBound(to: UInt16.self).advanced(by: hd)
            try QWPOSIX.preadExact(
                fd: weightFD, into: UnsafeMutableRawPointer(u16),
                count: hd * 2, offset: weightOff + Int64(id) * Int64(hd * 2)
            )
            for i in 0..<hd {
                dst[i] = Float(bitPattern: UInt32(u16[i].littleEndian) << 16)
            }
            return
        }
        let groups = hd / blockSize
        try withUnsafeTemporaryAllocation(of: UInt8.self, capacity: hd + groups) { buf in
            guard let base = buf.baseAddress else { throw FNNgramRowsError.emptyScratchBuffer }
            let wPtr = base
            let sPtr = base.advanced(by: hd)
            try QWPOSIX.preadExact(
                fd: weightFD, into: UnsafeMutableRawPointer(wPtr),
                count: hd, offset: weightOff + Int64(id) * Int64(hd)
            )
            try QWPOSIX.preadExact(
                fd: scaleFD, into: UnsafeMutableRawPointer(sPtr),
                count: groups, offset: scaleOff + Int64(id) * Int64(groups)
            )
            let fp8 = Self.fp8E4M3LUT
            let ue = Self.ue8m0LUT
            let bs = blockSize
            for g in 0..<groups {
                let sc = ue[Int(sPtr[g])]
                let off = g * bs
                for k in 0..<bs {
                    dst[off + k] = fp8[Int(wPtr[off + k])] * sc
                }
            }
        }
    }

    public func row(_ id: Int) -> [Float] {
        let n = headDim
        return [Float](unsafeUninitializedCapacity: n) { out, count in
            qwCopyNgramRowBestEffort(self, id: id, to: out.baseAddress!, headDim: n)
            count = n
        }
    }
}

/// Per-session compressed token history for Engram rolling n-gram hashing (DEAD = -1 across image spans).
public final class QWEngramSessionState: @unchecked Sendable {
    public static let deadToken: Int32 = -1
    public var compressedHistory: [Int32] = []

    public init() {}

    public func reset() {
        compressedHistory.removeAll(keepingCapacity: true)
    }

    public func truncate(to count: Int) {
        let clamped = max(0, count)
        if compressedHistory.count > clamped {
            compressedHistory.removeSubrange(clamped..<compressedHistory.count)
        }
    }

    public func snapshotData() -> Data {
        compressedHistory.withUnsafeBytes { Data($0) }
    }

    public func restoreSnapshot(_ data: Data) {
        let n = data.count / MemoryLayout<Int32>.stride
        guard n > 0 else { reset(); return }
        var restored = [Int32](repeating: 0, count: n)
        restored.withUnsafeMutableBytes { dst in
            if let dstBase = dst.baseAddress {
                data.withUnsafeBytes { src in
                    if let srcBase = src.baseAddress {
                        dstBase.copyMemory(from: srcBase, byteCount: n * 4)
                    }
                }
            }
        }
        compressedHistory = restored
    }
}

/// Multi-layer Engram runtime: loads `engram_router.json` + `engram_token_map.bin`, streams per-layer tables,
/// runs async CPU row prefetching with deduplication, and encodes `qwg_engram_gate_add_f32`.
public final class QWEngramRuntime: @unchecked Sendable {
    internal struct Manifest: Decodable {
        struct TableSpec: Decodable {
            let format: String
            let file: String?
            let source_dir: String?
            let weight_file: String?
            let weight_off: Int64?
            let weight_dtype: String?
            let rows: Int?
            let head_dim: Int?
            let scale_file: String?
            let scale_off: Int64?
            let block_size: Int?
        }
        let version: Int
        let compressed_vocab_size: Int
        let compressed_pad_id: Int
        let token_map_file: String
        let token_map_count: Int
        let layer_ids: [Int]
        let num_embeddings: [Int]
        let max_ngram_size: Int
        let n_heads: Int
        let head_dim: Int
        let primes: [[[Int64]]]
        let offsets: [[Int64]]
        let multipliers: [[Int64]]
        let tables: [String: TableSpec]
    }

    public final class PrefetchHandle: @unchecked Sendable {
        public let rows: Int
        private let groups: [DispatchGroup]
        private let buffers: [any MTLBuffer]
        private let embedWidth: Int
        private let lock = NSLock()
        private var errors: [Error?]

        fileprivate init(rows: Int, layerCount: Int, buffers: [any MTLBuffer], embedWidth: Int) {
            self.rows = rows
            self.groups = (0..<layerCount).map { _ in DispatchGroup() }
            self.buffers = buffers
            self.embedWidth = embedWidth
            self.errors = Array(repeating: nil, count: layerCount)
        }

        fileprivate func enter(_ idx: Int) { groups[idx].enter() }

        fileprivate func finish(_ idx: Int, error: Error?) {
            if let error {
                lock.withLock { if errors[idx] == nil { errors[idx] = error } }
            }
            groups[idx].leave()
        }

        /// Waits for `layerIdx` CPU gathering to complete and returns the `[rows, embedWidth]` f16 staging tensor.
        public func awaitLayer(_ layerIdx: Int) throws -> QWTensorValue {
            groups[layerIdx].wait()
            if let err = lock.withLock({ errors[layerIdx] }) { throw err }
            let buf = buffers[layerIdx]
            let count = rows * embedWidth
            return QWTensorValue(
                region: QWMRegion(buffer: buf, base: 0, length: max(256, count * 2)),
                offset: 0,
                shape: QWTensorShape([count], .f16)
            )
        }

        /// Ensures all background prefetch work has finished before tearing down or reusing staging buffers.
        public func waitAll() {
            for g in groups { g.wait() }
        }
    }

    public let layerIds: [Int]
    public let layerIndexByPhysical: [Int: Int]
    public let maxNgramSize: Int
    public let nHeads: Int
    public let headDim: Int
    public let nHashCols: Int
    public let embedWidth: Int
    public let compressedPadId: Int32
    public let compressedVocabSize: Int
    public let maxStagingRows: Int
    public let variant: QWModelDescriptor.EngramConfig.Variant
    public let fp8RoundTrip: Bool
    public let imageBreaksHistory: Bool
    public let rmsnormEps: Float
    public let kvScratch: QWTensorValue
    public let activeBuffers: [any MTLBuffer]
    public let psoGateAdd: any MTLComputePipelineState
    public let psoHyV4HeadNorm: (any MTLComputePipelineState)?
    public let psoHyV4GateAdd: (any MTLComputePipelineState)?

    private let tokenMap: [Int32]
    private let primes: [[[Int64]]]
    private let offsets: [[Int64]]
    private let multipliers: [[Int64]]
    private let tables: [any FNNgramRows]
    private let stagingBuffers: [any MTLBuffer]
    private let kvBuffer: any MTLBuffer
    private let zeroMaskBuffer: any MTLBuffer
    internal let zeroMaskTensor: QWTensorValue
    private let prefetchQueue = DispatchQueue(label: "qwegn.engram.prefetch", qos: .userInitiated, attributes: .concurrent)
    private let prefetchFirstQueue = DispatchQueue(label: "qwegn.engram.prefetch.first", qos: .userInteractive, attributes: .concurrent)

    public init(
        modelDir: URL,
        hal: QWHal,
        geometry: QWModelGeometry,
        maxRows: Int,
        streamNgrams: Bool = true,
        cacheBudgetBytes: Int = 128 << 20
    ) throws {
        guard let cfg = geometry.engramConfig, !cfg.layerIds.isEmpty else {
            throw QWSafeTensorsError.badHeader("QWEngramRuntime requires geometry.engramConfig")
        }
        let (assetsDir, routerURL) = try Self.findRouterManifest(in: modelDir)
        let manifest = try JSONDecoder().decode(Manifest.self, from: try Data(contentsOf: routerURL))
        let tmapURL = assetsDir.appendingPathComponent(manifest.token_map_file)
        let tmapData = try Data(contentsOf: tmapURL)
        guard tmapData.count == manifest.token_map_count * MemoryLayout<Int32>.stride else {
            throw QWSafeTensorsError.badHeader("engram_token_map.bin size mismatch")
        }
        var tmap = [Int32](repeating: 0, count: manifest.token_map_count)
        tmap.withUnsafeMutableBytes { dst in
            if let dstBase = dst.baseAddress {
                tmapData.withUnsafeBytes { src in
                    if let srcBase = src.baseAddress {
                        dstBase.copyMemory(from: srcBase, byteCount: tmapData.count)
                    }
                }
            }
        }
        let totalQngramBytes = manifest.layer_ids.reduce(0) { acc, lid in
            guard let spec = manifest.tables[String(lid)], spec.format == "qngram", let file = spec.file else { return acc }
            let url = assetsDir.appendingPathComponent(file)
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            return acc + ((attrs?[.size] as? NSNumber)?.intValue ?? 0)
        }
        let mapDecision = Self.shouldMapQngramTables(
            totalBytes: totalQngramBytes,
            streamNgrams: streamNgrams,
            snapshot: QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: nil).capture()
        )
        if let refuse = mapDecision.refuseReason {
            throw QWAllocError.outOfSpace(region: "engram-mmap (\(refuse))", asked: totalQngramBytes, free: mapDecision.freeBytes)
        }
        let perLayerCache = max(8 << 20, cacheBudgetBytes / max(1, manifest.layer_ids.count))
        var openedTables: [any FNNgramRows] = []
        openedTables.reserveCapacity(manifest.layer_ids.count)
        for lid in manifest.layer_ids {
            guard let spec = manifest.tables[String(lid)] else {
                throw QWSafeTensorsError.badHeader("missing engram table spec for layer \(lid)")
            }
            let rawTable = try Self.openTable(
                spec: spec, assetsDir: assetsDir, modelDir: modelDir,
                streamNgrams: streamNgrams, allowMap: mapDecision.map
            )
            openedTables.append(FNNgramCachedRows(backing: rawTable, capacityBytes: perLayerCache))
        }
        self.layerIds = manifest.layer_ids
        var idxMap: [Int: Int] = [:]
        for (i, lid) in manifest.layer_ids.enumerated() { idxMap[lid] = i }
        self.layerIndexByPhysical = idxMap
        self.maxNgramSize = manifest.max_ngram_size
        self.nHeads = manifest.n_heads
        self.headDim = manifest.head_dim
        self.nHashCols = (manifest.max_ngram_size - 1) * manifest.n_heads
        self.embedWidth = self.nHashCols * manifest.head_dim
        self.compressedPadId = Int32(manifest.compressed_pad_id)
        let maxMapped = tmap.max().map { Int($0) + 1 } ?? 0
        self.compressedVocabSize = max(manifest.compressed_vocab_size, maxMapped)
        self.variant = cfg.variant
        self.fp8RoundTrip = cfg.fp8RoundTrip
        self.imageBreaksHistory = cfg.imageBreaksHistory
        self.rmsnormEps = cfg.rmsnormEps
        self.tokenMap = tmap
        self.primes = manifest.primes
        self.offsets = manifest.offsets
        self.multipliers = manifest.multipliers
        self.tables = openedTables
        self.maxStagingRows = max(1, maxRows)

        let stageBytes = qwAlignUp(self.maxStagingRows * self.embedWidth * 2)
        var sBufs: [any MTLBuffer] = []
        sBufs.reserveCapacity(manifest.layer_ids.count)
        for lid in manifest.layer_ids {
            guard let b = hal.device.makeBuffer(length: max(256, stageBytes), options: .storageModeShared) else {
                throw QWAllocError.outOfSpace(region: "engram-stage-l\(lid)", asked: stageBytes, free: 0)
            }
            b.label = "engram-stage-l\(lid)"
            sBufs.append(b)
        }
        self.stagingBuffers = sBufs

        let hc = geometry.mhcConfig?.streams ?? 4
        let kvBytes = qwAlignUp(self.maxStagingRows * (hc + 1) * geometry.hidden * 2)
        guard let kBuf = hal.device.makeBuffer(length: max(256, kvBytes), options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "engram-kv", asked: kvBytes, free: 0)
        }
        kBuf.label = "engram-kv-scratch"
        self.kvBuffer = kBuf
        self.kvScratch = QWTensorValue(
            region: QWMRegion(buffer: kBuf, base: 0, length: kvBytes),
            offset: 0,
            shape: QWTensorShape([self.maxStagingRows * (hc + 1) * geometry.hidden], .f16)
        )

        guard let zmBuf = hal.device.makeBuffer(length: 256, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "engram-zero-mask", asked: 256, free: 0)
        }
        memset(zmBuf.contents(), 0, 256)
        self.zeroMaskBuffer = zmBuf
        self.zeroMaskTensor = QWTensorValue(
            region: QWMRegion(buffer: zmBuf, base: 0, length: 256),
            offset: 0,
            shape: QWTensorShape([64], .i32)
        )
        self.activeBuffers = sBufs + [kBuf, zmBuf]
        hal.makeResident(self.activeBuffers)
        self.psoGateAdd = try hal.pipeline("qwg_engram_gate_add_f32")
        self.psoHyV4HeadNorm = cfg.variant == .hyV4Flash ? try hal.pipeline("qwg_engram_hyv4_head_norm_f16") : nil
        self.psoHyV4GateAdd = cfg.variant == .hyV4Flash ? try hal.pipeline("qwg_engram_hyv4_gate_add_f32") : nil
    }

    public static func requiredPipelineSpecs() -> [QWHalPipelineSpec] {
        [
            QWHalPipelineSpec(name: "qwg_engram_gate_add_f32"),
            QWHalPipelineSpec(name: "qwg_engram_hyv4_head_norm_f16"),
            QWHalPipelineSpec(name: "qwg_engram_hyv4_gate_add_f32"),
        ]
    }

    public func layerIndex(forPhysicalLayer physicalLayer: Int) -> Int? {
        layerIndexByPhysical[physicalLayer]
    }

    /// Computes exact per-Engram-layer row IDs matching `inference/engram.py:NgramHashState.forward`.
    public func computeRowIds(
        tokens: [Int],
        startPos: Int,
        imageMask: [UInt8]?,
        state: QWEngramSessionState,
        commit: Bool
    ) -> [[Int]] {
        let count = tokens.count
        guard count > 0 else { return Array(repeating: [], count: layerIds.count) }
        var curCompressed = [Int32](repeating: compressedPadId, count: count)
        let tmapCount = tokenMap.count
        for i in 0..<count {
            if imageBreaksHistory, let im = imageMask, i < im.count, im[i] != 0 {
                curCompressed[i] = QWEngramSessionState.deadToken
            } else {
                let tok = tokens[i]
                curCompressed[i] = (tok >= 0 && tok < tmapCount) ? tokenMap[tok] : compressedPadId
            }
        }
        if commit {
            if state.compressedHistory.count < startPos {
                state.compressedHistory.append(
                    contentsOf: repeatElement(QWEngramSessionState.deadToken, count: startPos - state.compressedHistory.count)
                )
            } else if state.compressedHistory.count > startPos {
                state.compressedHistory.removeSubrange(startPos..<state.compressedHistory.count)
            }
            state.compressedHistory.append(contentsOf: curCompressed)
        }
        @inline(__always) func historyAt(_ absPos: Int) -> Int32 {
            if absPos >= startPos {
                let local = absPos - startPos
                return local < count ? curCompressed[local] : QWEngramSessionState.deadToken
            }
            return (absPos >= 0 && absPos < state.compressedHistory.count)
                ? state.compressedHistory[absPos] : QWEngramSessionState.deadToken
        }

        let maxN = maxNgramSize
        let nL = layerIds.count
        let nC = nHashCols
        let nH = nHeads
        let pad = Int64(compressedPadId)
        var out = Array(repeating: [Int](repeating: 0, count: count * nC), count: nL)
        var tokWindow = [Int64](repeating: pad, count: maxN)
        for t in 0..<count {
            let absPos = startPos + t
            var blocked = false
            for shift in 0..<maxN {
                if blocked || absPos < shift {
                    blocked = true
                    tokWindow[shift] = pad
                } else {
                    let src = historyAt(absPos - shift)
                    if src == QWEngramSessionState.deadToken {
                        blocked = true
                        tokWindow[shift] = pad
                    } else {
                        tokWindow[shift] = Int64(src)
                    }
                }
            }
            for li in 0..<nL {
                let mult = multipliers[li]
                let prm = primes[li]
                let offs = offsets[li]
                var rolling = tokWindow[0] &* mult[0]
                let rowBase = t * nC
                for nIdx in 1..<maxN {
                    rolling ^= tokWindow[nIdx] &* mult[nIdx]
                    let pRow = prm[nIdx - 1]
                    let colBase = (nIdx - 1) * nH
                    for h in 0..<nH {
                        let p = pRow[h]
                        var r = rolling % p
                        if r < 0 { r += p }
                        out[li][rowBase + colBase + h] = Int(r + offs[colBase + h])
                    }
                }
            }
        }
        return out
    }

    /// Commits accepted tokens to `state` after a speculative verification window resolves.
    public func commitTokens(_ tokens: [Int], startPos: Int, state: QWEngramSessionState) {
        if state.compressedHistory.count > startPos {
            state.compressedHistory.removeSubrange(startPos..<state.compressedHistory.count)
        } else if state.compressedHistory.count < startPos {
            state.compressedHistory.append(
                contentsOf: repeatElement(QWEngramSessionState.deadToken, count: startPos - state.compressedHistory.count)
            )
        }
        let tmapCount = tokenMap.count
        for tok in tokens {
            let mapped = (tok >= 0 && tok < tmapCount) ? tokenMap[tok] : compressedPadId
            state.compressedHistory.append(mapped)
        }
    }

    private struct SendableBuf: @unchecked Sendable {
        let buf: any MTLBuffer
    }

    private final class ErrorBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: Error?
        var hasError: Bool { lock.withLock { stored != nil } }
        var error: Error? { lock.withLock { stored } }
        func record(_ err: Error) { lock.withLock { if stored == nil { stored = err } } }
    }

    private func dispatchPrefetch(rows count: Int, rowIdsByLayer: [[Int]]) -> PrefetchHandle {
        let handle = PrefetchHandle(
            rows: count, layerCount: layerIds.count, buffers: stagingBuffers, embedWidth: embedWidth
        )
        let hd = headDim
        let nCols = nHashCols
        let doFP8 = fp8RoundTrip
        for li in 0..<layerIds.count {
            handle.enter(li)
            let ids = rowIdsByLayer[li]
            let table = tables[li]
            let dstBox = SendableBuf(buf: stagingBuffers[li])
            let q = (li == 0) ? prefetchFirstQueue : prefetchQueue
            q.async {
                do {
                    try Self.gatherRowsToF16(ids: ids, table: table, dstBuf: dstBox.buf, headDim: hd, nHashCols: nCols, fp8RoundTrip: doFP8)
                    handle.finish(li, error: nil)
                } catch {
                    handle.finish(li, error: error)
                }
            }
        }
        return handle
    }

    /// Starts asynchronous deduplicated CPU row gathering across all Engram layers into GPU-shared staging buffers.
    public func beginPrefetch(
        tokens: [Int],
        startPos: Int,
        imageMask: [UInt8]?,
        state: QWEngramSessionState,
        commit: Bool
    ) -> PrefetchHandle {
        let rowIdsByLayer = computeRowIds(
            tokens: tokens, startPos: startPos, imageMask: imageMask, state: state, commit: commit
        )
        return dispatchPrefetch(rows: tokens.count, rowIdsByLayer: rowIdsByLayer)
    }

    /// Starts asynchronous deduplicated CPU row gathering for a batch of sessions (one token each).
    public func beginBatchPrefetch(
        tokens: [Int],
        positions: [Int],
        states: [QWEngramSessionState],
        commit: Bool
    ) -> PrefetchHandle {
        let count = tokens.count
        guard count <= maxStagingRows else {
            let err = QWSafeTensorsError.badHeader(
                "engram batch prefetch rows \(count) exceed maxStagingRows \(maxStagingRows)"
            )
            let handle = PrefetchHandle(rows: count, layerCount: layerIds.count,
                                        buffers: stagingBuffers, embedWidth: embedWidth)
            for li in 0..<layerIds.count {
                handle.enter(li)
                handle.finish(li, error: err)
            }
            return handle
        }
        var rowIdsByLayer = Array(repeating: [Int](), count: layerIds.count)
        for li in 0..<layerIds.count { rowIdsByLayer[li].reserveCapacity(count * nHashCols) }
        for b in 0..<count {
            let perSlot = computeRowIds(
                tokens: [tokens[b]], startPos: positions[b], imageMask: nil, state: states[b], commit: commit
            )
            for li in 0..<layerIds.count { rowIdsByLayer[li].append(contentsOf: perSlot[li]) }
        }
        return dispatchPrefetch(rows: count, rowIdsByLayer: rowIdsByLayer)
    }

    private static func fp8E4M3RoundTrip(_ buf: UnsafeMutablePointer<Float>, count: Int) {
        var amax: Float = 1e-12
        for i in 0..<count { amax = max(amax, abs(buf[i])) }
        let scale = amax / 448.0
        let invScale = 1.0 / scale
        for i in 0..<count {
            var q = max(-448.0, min(448.0, buf[i] * invScale))
            if q != 0 {
                let ax = abs(q)
                let exp2 = floorf(log2f(ax))
                let step = exp2 < -6 ? ldexpf(1.0, -9) : ldexpf(1.0, Int32(exp2) - 3)
                q = rintf(q / step) * step
            }
            buf[i] = q * scale
        }
    }

    private static func gatherRowsToF16(
        ids: [Int],
        table: any FNNgramRows,
        dstBuf: any MTLBuffer,
        headDim: Int,
        nHashCols: Int,
        fp8RoundTrip: Bool = false
    ) throws {
        let total = ids.count
        guard total > 0 else { return }
        _ = nHashCols
        // Deduplicate and sort ascending by row ID so NVMe reads sweep monotonically by LBA.
        var slotOfId: [Int: Int] = Dictionary(minimumCapacity: min(total, 1024))
        var uniqueIds: [Int] = []
        uniqueIds.reserveCapacity(min(total, 1024))
        for i in 0..<total {
            let rid = ids[i]
            if slotOfId[rid] == nil { slotOfId[rid] = 0; uniqueIds.append(rid) }
        }
        uniqueIds.sort()
        for (s, rid) in uniqueIds.enumerated() { slotOfId[rid] = s }
        let mapSlot = ids.map { slotOfId[$0]! }
        let uCount = uniqueIds.count
        let uniqueSnapshot = uniqueIds
        var uniqueF16 = [UInt16](repeating: 0, count: uCount * headDim)
        let errBox = ErrorBox()
        uniqueF16.withUnsafeMutableBufferPointer { uBuf in
            guard let uBase = uBuf.baseAddress else { return }
            let uAddr = Int(bitPattern: uBase)
            let workers = min(uCount, 16)
            if workers <= 1 {
                var tmp = [Float](repeating: 0, count: headDim)
                for s in 0..<uCount {
                    do {
                        try tmp.withUnsafeMutableBufferPointer { tb in
                            try table.copyRow(uniqueSnapshot[s], to: tb.baseAddress!)
                            if fp8RoundTrip { Self.fp8E4M3RoundTrip(tb.baseAddress!, count: headDim) }
                            let dst = uBase.advanced(by: s * headDim)
                            for d in 0..<headDim { dst[d] = Float16(tb[d]).bitPattern }
                        }
                    } catch {
                        errBox.record(error)
                        break
                    }
                }
            } else {
                let perWorker = (uCount + workers - 1) / workers
                DispatchQueue.concurrentPerform(iterations: workers) { w in
                    let lo = w * perWorker
                    let hi = min(uCount, lo + perWorker)
                    guard lo < hi else { return }
                    guard let base = UnsafeMutablePointer<UInt16>(bitPattern: uAddr) else { return }
                    var tmp = [Float](repeating: 0, count: headDim)
                    for s in lo..<hi {
                        if errBox.hasError { return }
                        do {
                            try tmp.withUnsafeMutableBufferPointer { tb in
                                try table.copyRow(uniqueSnapshot[s], to: tb.baseAddress!)
                                if fp8RoundTrip { Self.fp8E4M3RoundTrip(tb.baseAddress!, count: headDim) }
                                let dst = base.advanced(by: s * headDim)
                                for d in 0..<headDim { dst[d] = Float16(tb[d]).bitPattern }
                            }
                        } catch {
                            errBox.record(error)
                            return
                        }
                    }
                }
            }
        }
        if let err = errBox.error { throw err }
        let dstPtr = dstBuf.contents().assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(dstBuf) {
            uniqueF16.withUnsafeBufferPointer { uBuf in
                guard let uBase = uBuf.baseAddress else { return }
                let rowBytes = headDim * 2
                for i in 0..<total {
                    let src = uBase.advanced(by: mapSlot[i] * headDim)
                    UnsafeMutableRawPointer(dstPtr.advanced(by: i * headDim))
                        .copyMemory(from: UnsafeRawPointer(src), byteCount: rowBytes)
                }
            }
        }
    }

    public func encodeGateAdd(
        _ enc: any MTLComputeCommandEncoder,
        mhcStream: QWTensorValue,
        kv: QWTensorValue,
        qkWeight: QWTensorValue,
        imageMask: QWTensorValue?,
        rows: Int,
        hidden: Int,
        streams: Int,
        eps: Float
    ) {
        var hU = UInt32(hidden)
        var cU = UInt32(streams)
        var epsF = eps
        var flags: UInt32 = (imageMask != nil) ? 1 : 0
        enc.setComputePipelineState(psoGateAdd)
        mhcStream.bind(enc, index: 0)
        kv.bind(enc, index: 1)
        qkWeight.bind(enc, index: 2)
        (imageMask ?? zeroMaskTensor).bind(enc, index: 3)
        enc.setBytes(&hU, length: 4, index: 4)
        enc.setBytes(&cU, length: 4, index: 5)
        enc.setBytes(&epsF, length: 4, index: 6)
        enc.setBytes(&flags, length: 4, index: 7)
        enc.dispatchThreadgroups(
            MTLSize(width: streams, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }
}
