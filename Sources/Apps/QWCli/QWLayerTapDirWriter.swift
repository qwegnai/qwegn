// QWLayerTapDirWriter.swift — Two-tier layer-major tap staging and async layer-tap directory writer.

import Darwin
import Foundation
import QWCore
import QWQuant

public enum QWLayerTapIOError: Error, CustomStringConvertible, Sendable, Equatable {
    case invalidArgument(String)
    case writeMismatch(String)
    case alreadyFinished
    case posixFailed(op: String, path: String, errno: Int32)
    case stagingError(String)

    public var description: String {
        switch self {
        case .invalidArgument(let m): return "QWLayerTapIO: invalid argument (\(m))"
        case .writeMismatch(let m): return "QWLayerTapIO: \(m)"
        case .alreadyFinished: return "QWLayerTapIO: writer or staging already finished"
        case .posixFailed(let op, let p, let e): return "QWLayerTapIO: \(op) failed for '\(p)': \(String(cString: strerror(e)))"
        case .stagingError(let m): return "QWLayerTapIO: staging error (\(m))"
        }
    }
}

public final class QWLayerMajorTapStaging {
    public enum Tier: String, Sendable, Equatable { case hostRAM, nvme }

    public static let defaultMemoryThresholdBytes: Int = 2_684_354_560
    public static let defaultSlotReadBufferBytes: Int = 4 * 1024 * 1024
    private static let pageAlign: Int = 16_384

    public let totalTokens: Int, kTaps: Int, hiddenSize: Int, totalTapBytes: Int
    public let tier: Tier, stageDirectoryPath: String?

    private let rowBytes: Int, totalSlotBytes: Int64, slotReadBufBytes: Int
    private var ramPtr: UnsafeMutablePointer<UInt16>?
    private var slotFDs: [Int32] = [], slotPaths: [String] = []
    private var slotBufs: [UnsafeMutableRawPointer] = [], slotBufOffset: [Int64] = [], slotBufValid: [Int] = []
    private var slotWrittenEnd: [Int64] = []
    private var activeStageDir: String?, finished: Bool = false

    public init(
        totalTokens: Int,
        kTaps: Int,
        hiddenSize: Int,
        scratchDir: URL,
        memoryThresholdBytes: Int = QWLayerMajorTapStaging.defaultMemoryThresholdBytes,
        slotReadBufferBytes: Int = QWLayerMajorTapStaging.defaultSlotReadBufferBytes
    ) throws {
        guard totalTokens >= 0, kTaps >= 0, hiddenSize >= 0, memoryThresholdBytes >= 0, slotReadBufferBytes > 0,
              kTaps == 0 || hiddenSize > 0 else {
            throw QWLayerTapIOError.invalidArgument("totalTokens=\(totalTokens) kTaps=\(kTaps) hiddenSize=\(hiddenSize)")
        }
        let (rowB, ov0) = hiddenSize.multipliedReportingOverflow(by: 2)
        let (tokB, ov1) = rowB.multipliedReportingOverflow(by: kTaps)
        let (totB, ov2) = tokB.multipliedReportingOverflow(by: totalTokens)
        guard !ov0, !ov1, !ov2 else { throw QWLayerTapIOError.invalidArgument("tap staging byte size overflow") }

        self.totalTokens = totalTokens; self.kTaps = kTaps; self.hiddenSize = hiddenSize
        self.rowBytes = rowB; self.totalTapBytes = totB
        self.totalSlotBytes = Int64(totalTokens) * Int64(rowB)

        let align = Self.pageAlign
        let minNeed = ((rowB + align + align - 1) / align) * align
        let req = ((max(slotReadBufferBytes, minNeed) + align - 1) / align) * align
        let fileBound = ((Int(min(Int64(req), self.totalSlotBytes)) + align - 1) / align) * align
        self.slotReadBufBytes = max(align, min(req, max(fileBound, minNeed)))

        if totB <= memoryThresholdBytes {
            self.tier = .hostRAM; self.stageDirectoryPath = nil
            if totB > 0 {
                let allocB = ((totB + align - 1) / align) * align
                var raw: UnsafeMutableRawPointer?
                let rc = Darwin.posix_memalign(&raw, align, allocB)
                guard rc == 0, let aligned = raw else {
                    throw QWLayerTapIOError.posixFailed(op: "posix_memalign", path: "host-ram", errno: rc)
                }
                Darwin.memset(aligned, 0, totB)
                self.ramPtr = aligned.assumingMemoryBound(to: UInt16.self)
            }
            return
        }

        self.tier = .nvme
        let parentURL = scratchDir.standardizedFileURL
        try FileManager.default.createDirectory(at: parentURL, withIntermediateDirectories: true)
        let dirPath = parentURL.appendingPathComponent(".qwg_tap_stage.\(getpid()).\(UUID().uuidString)", isDirectory: true).path
        guard Darwin.mkdir(dirPath, 0o700) == 0 else {
            throw QWLayerTapIOError.posixFailed(op: "mkdir", path: dirPath, errno: errno)
        }
        self.stageDirectoryPath = dirPath; self.activeStageDir = dirPath
        self.slotWrittenEnd = [Int64](repeating: 0, count: kTaps)
        self.slotFDs.reserveCapacity(kTaps); self.slotPaths.reserveCapacity(kTaps)
        for s in 0..<kTaps {
            let slotPath = "\(dirPath)/slot_\(String(format: "%03d", s)).bin"
            let fd = Darwin.open(slotPath, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard fd >= 0 else {
                let err = errno; cleanupResources()
                throw QWLayerTapIOError.posixFailed(op: "open", path: slotPath, errno: err)
            }
            _ = Darwin.fcntl(fd, F_NOCACHE, 1)
            self.slotFDs.append(fd); self.slotPaths.append(slotPath)
        }
    }

    public func appendSlotSlice(slot: Int, tokenStart: Int, tokenCount: Int, bf16U16: UnsafeBufferPointer<UInt16>) throws {
        guard !finished else { throw QWLayerTapIOError.alreadyFinished }
        guard slot >= 0, slot < kTaps else {
            throw QWLayerTapIOError.invalidArgument("slot \(slot) out of range 0..<\(kTaps)")
        }
        guard tokenStart >= 0, tokenCount >= 0, tokenStart + tokenCount <= totalTokens else {
            throw QWLayerTapIOError.invalidArgument("token range \(tokenStart)..<\(tokenStart + tokenCount) exceeds \(totalTokens)")
        }
        guard bf16U16.count == tokenCount * hiddenSize else {
            throw QWLayerTapIOError.writeMismatch("slot \(slot) element count \(bf16U16.count) != \(tokenCount * hiddenSize)")
        }
        if tokenCount == 0 { return }
        guard let srcBase = bf16U16.baseAddress else { return }

        switch tier {
        case .hostRAM:
            guard let dstBase = ramPtr else { throw QWLayerTapIOError.stagingError("host RAM buffer unavailable") }
            let srcRaw = UnsafeRawPointer(srcBase), dstRaw = UnsafeMutableRawPointer(dstBase)
            for r in 0..<tokenCount {
                let dstElem = ((tokenStart + r) * kTaps + slot) * hiddenSize
                dstRaw.advanced(by: dstElem * 2).copyMemory(from: srcRaw.advanced(by: r * rowBytes), byteCount: rowBytes)
            }
        case .nvme:
            let offset = Int64(tokenStart) * Int64(rowBytes)
            try QWPOSIX.pwriteExact(fd: slotFDs[slot], from: UnsafeRawPointer(srcBase), count: tokenCount * rowBytes, offset: offset)
            let writeEnd = offset + Int64(tokenCount) * Int64(rowBytes)
            if writeEnd > slotWrittenEnd[slot] { slotWrittenEnd[slot] = writeEnd }
            if slot < slotBufValid.count { slotBufValid[slot] = 0 }
        }
    }

    public func readTokenSlice(tokenStart: Int, tokenCount: Int, into dst: UnsafeMutableBufferPointer<UInt16>) throws {
        guard !finished else { throw QWLayerTapIOError.alreadyFinished }
        guard tokenStart >= 0, tokenCount >= 0, tokenStart + tokenCount <= totalTokens else {
            throw QWLayerTapIOError.invalidArgument("read range \(tokenStart)..<\(tokenStart + tokenCount) exceeds \(totalTokens)")
        }
        let expectedElems = tokenCount * kTaps * hiddenSize
        guard dst.count == expectedElems else {
            throw QWLayerTapIOError.writeMismatch("read buffer count \(dst.count) != \(expectedElems)")
        }
        if tokenCount == 0 || kTaps == 0 { return }
        guard let dstBase = dst.baseAddress else { return }
        let dstRaw = UnsafeMutableRawPointer(dstBase)

        switch tier {
        case .hostRAM:
            guard let srcBase = ramPtr else { throw QWLayerTapIOError.stagingError("host RAM buffer unavailable") }
            let srcElem = tokenStart * kTaps * hiddenSize
            dstRaw.copyMemory(from: UnsafeRawPointer(srcBase.advanced(by: srcElem)), byteCount: expectedElems * 2)
        case .nvme:
            try ensureReadBuffersAllocated()
            let align64 = Int64(Self.pageAlign)
            for s in 0..<kTaps {
                var tokIdx = 0
                while tokIdx < tokenCount {
                    let tokOff = Int64(tokenStart + tokIdx) * Int64(rowBytes)
                    let tokEnd = tokOff + Int64(rowBytes)
                    if tokOff < slotBufOffset[s] || tokEnd > slotBufOffset[s] + Int64(slotBufValid[s]) {
                        let alignedOff = (tokOff / align64) * align64
                        let readableEnd = min(totalSlotBytes, slotWrittenEnd[s])
                        let readLen = Int(min(Int64(slotReadBufBytes), readableEnd - alignedOff))
                        guard readLen >= Int(tokEnd - alignedOff) else {
                            throw QWLayerTapIOError.stagingError("NVMe slot \(s) short window at token \(tokenStart + tokIdx)")
                        }
                        try QWPOSIX.preadExact(fd: slotFDs[s], into: slotBufs[s], count: readLen, offset: alignedOff)
                        slotBufOffset[s] = alignedOff
                        slotBufValid[s] = readLen
                    }
                    let bufEnd = slotBufOffset[s] + Int64(slotBufValid[s])
                    let availTokens = min(tokenCount - tokIdx, Int(bufEnd - tokOff) / rowBytes)
                    let srcOff = Int(tokOff - slotBufOffset[s])
                    let bufRaw = UnsafeRawPointer(slotBufs[s])
                    for r in 0..<availTokens {
                        let dstElem = ((tokIdx + r) * kTaps + s) * hiddenSize
                        dstRaw.advanced(by: dstElem * 2).copyMemory(from: bufRaw.advanced(by: srcOff + r * rowBytes), byteCount: rowBytes)
                    }
                    tokIdx += availTokens
                }
            }
        }
    }

    public func finish() {
        guard !finished else { return }
        finished = true
        cleanupResources()
    }

    deinit { cleanupResources() }

    private func ensureReadBuffersAllocated() throws {
        guard slotBufs.isEmpty else { return }
        slotBufs.reserveCapacity(kTaps)
        slotBufOffset = [Int64](repeating: 0, count: kTaps)
        slotBufValid = [Int](repeating: 0, count: kTaps)
        for s in 0..<kTaps {
            var raw: UnsafeMutableRawPointer?
            let rc = Darwin.posix_memalign(&raw, Self.pageAlign, slotReadBufBytes)
            guard rc == 0, let aligned = raw else {
                for p in slotBufs { Darwin.free(p) }
                slotBufs.removeAll(); slotBufOffset.removeAll(); slotBufValid.removeAll()
                throw QWLayerTapIOError.posixFailed(op: "posix_memalign", path: "slot-\(s)", errno: rc)
            }
            slotBufs.append(aligned)
        }
    }

    private func cleanupResources() {
        if let ptr = ramPtr { Darwin.free(ptr); ramPtr = nil }
        for ptr in slotBufs { Darwin.free(ptr) }
        slotBufs.removeAll(); slotBufOffset.removeAll(); slotBufValid.removeAll()
        for i in 0..<slotFDs.count where slotFDs[i] >= 0 { _ = Darwin.close(slotFDs[i]); slotFDs[i] = -1 }
        slotFDs.removeAll()
        for path in slotPaths { _ = Darwin.unlink(path) }
        slotPaths.removeAll()
        if let dirPath = activeStageDir { _ = Darwin.rmdir(dirPath); activeStageDir = nil }
    }
}

public final class QWLayerTapDirWriter {
    public struct Manifest: Sendable, Equatable {
        public let modelId: String, sourceRevision: String, tokenizerSHA256: String
        public let numRows: Int, numLayers: Int, executionPlan: [Int]
        public let hiddenSize: Int, streamCount: Int, residualWidth: Int
        public let dtype: String, tapLayers: [Int]
        public let rowOffsets: [Int64], rowLengths: [Int32]

        public init(
            modelId: String, sourceRevision: String, tokenizerSHA256: String,
            numRows: Int, numLayers: Int, executionPlan: [Int],
            hiddenSize: Int, streamCount: Int, residualWidth: Int,
            dtype: String = "BF16", tapLayers: [Int], rowOffsets: [Int64], rowLengths: [Int32]
        ) {
            self.modelId = modelId; self.sourceRevision = sourceRevision
            self.tokenizerSHA256 = tokenizerSHA256; self.numRows = numRows
            self.numLayers = numLayers; self.executionPlan = executionPlan
            self.hiddenSize = hiddenSize; self.streamCount = streamCount
            self.residualWidth = residualWidth; self.dtype = dtype
            self.tapLayers = tapLayers; self.rowOffsets = rowOffsets; self.rowLengths = rowLengths
        }
    }

    private struct WriteContext: Sendable {
        let directoryURL: URL, manifest: Manifest, totalTokens: Int
        let positionIds: [Int32], docIds: [Int32]
    }

    private final class SharedState: @unchecked Sendable {
        private let lock = NSLock()
        private var error: (any Error)?
        private var cancelled: Bool = false

        func recordError(_ err: any Error) { lock.withLock { if error == nil { error = err } } }
        func currentError() -> (any Error)? { lock.withLock { error } }
        func shouldSkipWork() -> Bool { lock.withLock { cancelled || error != nil } }
        func markCancelled() { lock.withLock { cancelled = true } }
    }

    private final class QueueBox: @unchecked Sendable { var activeWriter: QWSafeTensorsWriter? }

    public let directoryURL: URL, manifest: Manifest, totalTokens: Int
    private let context: WriteContext, ioQueue: DispatchQueue, semaphore: DispatchSemaphore
    private let state = SharedState(), queueBox = QueueBox()
    private var manifestWritten: Bool = false

    public init(
        directoryURL: URL, manifest: Manifest,
        positionIds: [Int32], docIds: [Int32], maxInFlightWrites: Int = 2
    ) throws {
        guard manifest.numRows >= 0, manifest.numLayers > 0, manifest.hiddenSize > 0,
              manifest.streamCount > 0, manifest.residualWidth > 0, maxInFlightWrites > 0 else {
            throw QWLayerTapIOError.invalidArgument("invalid manifest dimensions or maxInFlightWrites")
        }
        guard manifest.rowOffsets.count == manifest.numRows + 1,
              manifest.rowLengths.count == manifest.numRows, manifest.rowOffsets.first == 0 else {
            throw QWLayerTapIOError.invalidArgument("rowOffsets/rowLengths mismatch with numRows")
        }
        for r in 0..<manifest.numRows {
            let delta = manifest.rowOffsets[r + 1] - manifest.rowOffsets[r]
            guard delta == Int64(manifest.rowLengths[r]), delta >= 0 else {
                throw QWLayerTapIOError.invalidArgument("inconsistent rowOffsets/rowLengths at row \(r)")
            }
        }
        let tot = Int(manifest.rowOffsets[manifest.numRows])
        guard tot >= 0, positionIds.count == tot, docIds.count == tot else {
            throw QWLayerTapIOError.invalidArgument("positionIds/docIds length mismatch with totalTokens=\(tot)")
        }
        let (elems, ov0) = tot.multipliedReportingOverflow(by: manifest.residualWidth)
        let (_, ov1) = elems.multipliedReportingOverflow(by: 2)
        guard !ov0, !ov1 else { throw QWLayerTapIOError.invalidArgument("hidden_in byte count overflow") }

        let dir = directoryURL.standardizedFileURL
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.directoryURL = dir
        self.manifest = manifest
        self.totalTokens = tot
        self.context = WriteContext(
            directoryURL: dir, manifest: manifest, totalTokens: tot,
            positionIds: positionIds, docIds: docIds
        )
        self.ioQueue = DispatchQueue(label: "ai.qwegn.layer-tap-dir-writer", qos: .utility)
        self.semaphore = DispatchSemaphore(value: maxInFlightWrites)
    }

    public func beginLayerWrite(layerIndex: Int) {
        let ctx = context; let st = state; let box = queueBox
        ioQueue.async {
            if st.shouldSkipWork() { return }
            do {
                guard box.activeWriter == nil else { throw QWLayerTapIOError.writeMismatch("previous streaming layer write not finished") }
                let writer = try Self.openLayerWriter(context: ctx, layerIndex: layerIndex)
                try writer.append(tensor: "position_ids", elements: ctx.positionIds)
                try writer.append(tensor: "doc_id", elements: ctx.docIds)
                box.activeWriter = writer
            } catch { box.activeWriter = nil; st.recordError(error) }
        }
    }

    public func enqueueLayerChunk(bf16Bytes: Data) {
        let st = state; let box = queueBox; let sem = semaphore
        sem.wait()
        ioQueue.async {
            defer { sem.signal() }
            if st.shouldSkipWork() { box.activeWriter = nil; return }
            do {
                guard let writer = box.activeWriter else { throw QWLayerTapIOError.writeMismatch("enqueueLayerChunk without beginLayerWrite") }
                try bf16Bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in try writer.append(tensor: "hidden_in", bytes: raw) }
            } catch { box.activeWriter = nil; st.recordError(error) }
        }
    }

    public func endLayerWrite() {
        let st = state; let box = queueBox
        ioQueue.async {
            if st.shouldSkipWork() { box.activeWriter = nil; return }
            do {
                guard let writer = box.activeWriter else { throw QWLayerTapIOError.writeMismatch("endLayerWrite without beginLayerWrite") }
                box.activeWriter = nil
                try writer.finish()
            } catch { box.activeWriter = nil; st.recordError(error) }
        }
    }

    public func waitAndCheckErrors() throws {
        ioQueue.sync {}
        if let err = state.currentError() { throw err }
    }

    public func writeManifest() throws {
        let m = context.manifest
        let obj: [String: Any] = [
            "model_id": m.modelId, "source_revision": m.sourceRevision,
            "tokenizer_sha256": m.tokenizerSHA256, "num_rows": m.numRows,
            "num_layers": m.numLayers, "execution_plan": m.executionPlan,
            "hidden_size": m.hiddenSize, "stream_count": m.streamCount,
            "residual_width": m.residualWidth, "dtype": m.dtype, "tap_layers": m.tapLayers,
            "row_offsets": m.rowOffsets.map(NSNumber.init(value:)),
            "row_lengths": m.rowLengths.map(NSNumber.init(value:)),
        ]
        var jsonData = try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        jsonData.append(0x0A)
        let finalURL = context.directoryURL.appendingPathComponent("manifest.json", isDirectory: false)
        let tmpURL = context.directoryURL.appendingPathComponent(".manifest.json.tmp.\(getpid()).\(UUID().uuidString)", isDirectory: false)
        let fd = Darwin.open(tmpURL.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard fd >= 0 else { throw QWLayerTapIOError.posixFailed(op: "open", path: tmpURL.path, errno: errno) }
        var openFD = fd
        do {
            try jsonData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let base = raw.baseAddress else { return }
                try QWPOSIX.pwriteExact(fd: fd, from: base, count: raw.count, offset: 0)
            }
            if Darwin.fsync(fd) != 0 { throw QWLayerTapIOError.posixFailed(op: "fsync", path: tmpURL.path, errno: errno) }
            if Darwin.close(fd) != 0 { openFD = -1; throw QWLayerTapIOError.posixFailed(op: "close", path: tmpURL.path, errno: errno) }
            openFD = -1
            if Darwin.rename(tmpURL.path, finalURL.path) != 0 {
                throw QWLayerTapIOError.posixFailed(op: "rename", path: finalURL.path, errno: errno)
            }
            manifestWritten = true
        } catch {
            if openFD >= 0 { _ = Darwin.close(openFD) }
            _ = Darwin.unlink(tmpURL.path)
            throw error
        }
    }

    public func finish() throws {
        try waitAndCheckErrors()
        let hasDangling = ioQueue.sync { () -> Bool in
            guard queueBox.activeWriter != nil else { return false }
            queueBox.activeWriter = nil; return true
        }
        if hasDangling { throw QWLayerTapIOError.writeMismatch("unfinished streaming layer write at finish") }
        if !manifestWritten { try writeManifest() }
    }

    deinit {
        state.markCancelled()
        let box = queueBox
        ioQueue.sync { box.activeWriter = nil }
    }

    private static func openLayerWriter(context: WriteContext, layerIndex: Int) throws -> QWSafeTensorsWriter {
        guard layerIndex >= 0 else { throw QWLayerTapIOError.invalidArgument("negative layerIndex \(layerIndex)") }
        let fileURL = context.directoryURL.appendingPathComponent(String(format: "layer_%03d_in.safetensors", layerIndex), isDirectory: false)
        let specs: [QWSafeTensorsWriter.TensorSpec] = [
            .init(name: "hidden_in", dtype: .bf16, shape: [context.totalTokens, context.manifest.residualWidth]),
            .init(name: "position_ids", dtype: .i32, shape: [context.totalTokens]),
            .init(name: "doc_id", dtype: .i32, shape: [context.totalTokens]),
        ]
        let meta: [String: String] = [
            "layer_index": String(layerIndex), "tokenizer_sha256": context.manifest.tokenizerSHA256,
            "hidden_size": String(context.manifest.hiddenSize), "stream_count": String(context.manifest.streamCount),
            "residual_width": String(context.manifest.residualWidth), "num_rows": String(context.manifest.numRows),
            "total_tokens": String(context.totalTokens),
        ]
        return try QWSafeTensorsWriter(url: fileURL, tensors: specs, metadata: meta, noCache: true)
    }
}
