// QWActivationPingPongStore.swift — Tier A (UMA) and Tier B (16 KiB F_NOCACHE) activation pager.
// Supports 1-stream/mHC/HyperStream ping-pong residuals and Inkling-2 AttnRes/bank state planes.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore

public enum QWActivationStoreTier: String, Sendable, Equatable {
    case tierA_UMA = "tier_a_uma"
    case tierB_Disk = "tier_b_disk"
}

public enum QWActivationStoreError: Error, Sendable, CustomStringConvertible {
    case allocationFailed(String)
    case insufficientDiskSpace(requiredBytes: UInt64, availableBytes: UInt64, path: String)
    case ioFailed(op: String, errnoCode: Int32, detail: String)
    case invalidState(String)

    public var description: String {
        switch self {
        case .allocationFailed(let m):
            return "QWActivationPingPongStore: allocation failed — \(m)"
        case .insufficientDiskSpace(let req, let avail, let p):
            return "QWActivationPingPongStore: insufficient disk at \(p) (need \(req) B, avail \(avail) B)"
        case .ioFailed(let op, let code, let d):
            return "QWActivationPingPongStore: \(op) failed (errno=\(code)): \(d)"
        case .invalidState(let m):
            return "QWActivationPingPongStore: \(m)"
        }
    }
}

/// Manages layer-major inter-layer residual buffers across Tier A (<= 4 GiB UMA) or Tier B (16 KiB F_NOCACHE NVMe).
public final class QWActivationPingPongStore: @unchecked Sendable {
    public static let pageAlignment = 16_384
    public static let defaultTierACapBytes = 4 << 30
    public static let defaultStageWindowBytes = 256 << 20
    private static let diskReserveBytes: UInt64 = 2 << 30

    public struct Layout: Sendable, Equatable {
        public let totalTokens: Int
        public let residualWidth: Int
        public let elemDtype: QWDType
        public let isInkling2: Bool
        public let hiddenSize: Int

        public var elemBytes: Int { elemDtype == .f32 ? 4 : 2 }
        public var rowBytes: Int { residualWidth * elemBytes }
        public var streamPlaneBytes: Int { totalTokens * rowBytes }
        public var inkPreludeBytes: Int { isInkling2 ? (totalTokens * hiddenSize * 2) : 0 }
        public var inkBlocksRingSlotBytes: Int { isInkling2 ? (totalTokens * hiddenSize * 2) : 0 }
        public var inkBankBytes: Int { isInkling2 ? (totalTokens * 6 * hiddenSize * 4) : 0 }

        public var totalUMABytes: Int {
            let main = 2 * QWActivationPingPongStore.alignPage(streamPlaneBytes)
            guard isInkling2 else { return main }
            let prelude = QWActivationPingPongStore.alignPage(inkPreludeBytes)
            let blocks = 8 * QWActivationPingPongStore.alignPage(inkBlocksRingSlotBytes)
            let bank = QWActivationPingPongStore.alignPage(inkBankBytes)
            return main + prelude + blocks + bank
        }

        public init(
            totalTokens: Int,
            residualWidth: Int,
            elemDtype: QWDType,
            isInkling2: Bool = false,
            hiddenSize: Int? = nil
        ) {
            self.totalTokens = max(1, totalTokens)
            self.residualWidth = max(1, residualWidth)
            self.elemDtype = elemDtype
            self.isInkling2 = isInkling2
            self.hiddenSize = hiddenSize ?? residualWidth
        }
    }

    public struct WindowSlice: @unchecked Sendable {
        public let windowIndex: Int
        public let tokenStart: Int
        public let tokenCount: Int
        public let readBuffer: any MTLBuffer
        public let readByteOffset: Int
        public let writeBuffer: any MTLBuffer
        public let writeByteOffset: Int
    }

    public let layout: Layout
    public let tier: QWActivationStoreTier
    public let windowTokenCap: Int
    public let wiredBytes: Int

    private struct SendableBufferBox: @unchecked Sendable {
        let buffer: any MTLBuffer
    }

    private var readSlot: Int = 0
    private var umaPingPong: [any MTLBuffer] = []
    private var umaInkPrelude: (any MTLBuffer)?
    private var umaInkBlocksRing: [any MTLBuffer] = []
    private var umaInkBank: (any MTLBuffer)?

    // Tier B POSIX FDs (immediately unlinked on open) + 2x256 MiB in/out staging ring.
    private var diskPingPongFDs: [Int32] = [-1, -1]
    private var diskInkPreludeFD: Int32 = -1
    private var diskInkBlocksFDs: [Int32] = []
    private var diskInkBankFD: Int32 = -1
    private var stageIn: [any MTLBuffer] = []
    private var stageOut: [any MTLBuffer] = []
    private let stageWindowBytes: Int
    private let ioQueue = DispatchQueue(label: "qwegn.layerstream.pingpong.io", qos: .userInitiated)
    private let ioLock = NSLock()
    private var pendingReadGroup: [DispatchGroup?] = [nil, nil]
    private var pendingWriteGroup: [DispatchGroup?] = [nil, nil]
    private var pendingIOError: Error?

    public init(
        device: any MTLDevice,
        layout: Layout,
        tierACapBytes: Int = QWActivationPingPongStore.defaultTierACapBytes,
        stageWindowBytes: Int = QWActivationPingPongStore.defaultStageWindowBytes,
        scratchDirectory: URL? = nil,
        forceTierB: Bool = false
    ) throws {
        self.layout = layout
        let needUMA = layout.totalUMABytes
        let useTierA = !forceTierB && needUMA <= tierACapBytes && needUMA <= Int(device.maxBufferLength)
        self.tier = useTierA ? .tierA_UMA : .tierB_Disk
        let alignedStage = Self.alignPage(max(Self.pageAlignment, max(layout.rowBytes, stageWindowBytes)))
        self.stageWindowBytes = alignedStage
        let rowB = max(1, layout.rowBytes)
        let maxTokByStage = max(1, alignedStage / rowB)
        self.windowTokenCap = useTierA ? layout.totalTokens : min(layout.totalTokens, maxTokByStage)

        if useTierA {
            let planeBytes = Self.alignPage(max(Self.pageAlignment, layout.streamPlaneBytes))
            let b0 = try Self.makeBuffer(device: device, bytes: planeBytes, label: "pingpong.A")
            let b1 = try Self.makeBuffer(device: device, bytes: planeBytes, label: "pingpong.B")
            self.umaPingPong = [b0, b1]
            var totalWired = b0.length + b1.length
            if layout.isInkling2 {
                let pBytes = Self.alignPage(max(Self.pageAlignment, layout.inkPreludeBytes))
                let pBuf = try Self.makeBuffer(device: device, bytes: pBytes, label: "ink2.prelude")
                self.umaInkPrelude = pBuf
                totalWired += pBuf.length
                let sBytes = Self.alignPage(max(Self.pageAlignment, layout.inkBlocksRingSlotBytes))
                var ring: [any MTLBuffer] = []
                ring.reserveCapacity(8)
                for i in 0..<8 {
                    let rb = try Self.makeBuffer(device: device, bytes: sBytes, label: "ink2.ring.\(i)")
                    ring.append(rb)
                    totalWired += rb.length
                }
                self.umaInkBlocksRing = ring
                let bkBytes = Self.alignPage(max(Self.pageAlignment, layout.inkBankBytes))
                let bkBuf = try Self.makeBuffer(device: device, bytes: bkBytes, label: "ink2.bank")
                self.umaInkBank = bkBuf
                totalWired += bkBuf.length
            }
            self.wiredBytes = totalWired
        } else {
            let dirURL = scratchDirectory ?? FileManager.default.temporaryDirectory
            let requiredDisk = UInt64(layout.totalUMABytes)
            try Self.checkFreeDiskSpace(at: dirURL, requiredBytes: requiredDisk)
            let s0 = try Self.makeBuffer(device: device, bytes: alignedStage, label: "pingpong.stageIn0")
            let s1 = try Self.makeBuffer(device: device, bytes: alignedStage, label: "pingpong.stageIn1")
            let o0 = try Self.makeBuffer(device: device, bytes: alignedStage, label: "pingpong.stageOut0")
            let o1 = try Self.makeBuffer(device: device, bytes: alignedStage, label: "pingpong.stageOut1")
            self.stageIn = [s0, s1]
            self.stageOut = [o0, o1]
            self.wiredBytes = s0.length + s1.length + o0.length + o1.length
            do {
                self.diskPingPongFDs = [
                    try Self.openTempFile(in: dirURL, tag: "pp0"),
                    try Self.openTempFile(in: dirURL, tag: "pp1")
                ]
                if layout.isInkling2 {
                    self.diskInkPreludeFD = try Self.openTempFile(in: dirURL, tag: "ink_pre")
                    var rFDs: [Int32] = []
                    rFDs.reserveCapacity(8)
                    for i in 0..<8 {
                        rFDs.append(try Self.openTempFile(in: dirURL, tag: "ink_blk\(i)"))
                    }
                    self.diskInkBlocksFDs = rFDs
                    self.diskInkBankFD = try Self.openTempFile(in: dirURL, tag: "ink_bank")
                }
            } catch {
                self.closeAllFDs()
                throw error
            }
        }
    }

    deinit {
        closeAllFDs()
    }

    /// Explicitly drains background disk I/O and closes POSIX descriptors.
    public func close() {
        for i in 0..<2 {
            pendingReadGroup[i]?.wait()
            pendingWriteGroup[i]?.wait()
            pendingReadGroup[i] = nil
            pendingWriteGroup[i] = nil
        }
        closeAllFDs()
    }

    /// Window count needed to cover `layout.totalTokens`.
    public var windowCount: Int {
        (layout.totalTokens + windowTokenCap - 1) / windowTokenCap
    }

    /// Begins processing window `w`, returning ready input and output Metal buffers.
    /// In Tier B, prefetches window `w + 1` concurrently on `ioQueue` while GPU processes window `w`.
    public func beginWindow(
        _ w: Int,
        readInput: Bool = true
    ) throws -> WindowSlice {
        let tokStart = w * windowTokenCap
        let tokCount = min(windowTokenCap, layout.totalTokens - tokStart)
        guard tokCount > 0 else {
            throw QWActivationStoreError.invalidState("window \(w) out of range for \(layout.totalTokens) tokens")
        }
        if tier == .tierA_UMA {
            let off = tokStart * layout.rowBytes
            return WindowSlice(
                windowIndex: w,
                tokenStart: tokStart,
                tokenCount: tokCount,
                readBuffer: umaPingPong[readSlot],
                readByteOffset: off,
                writeBuffer: umaPingPong[1 - readSlot],
                writeByteOffset: off
            )
        }
        let slot = w & 1
        if let g = pendingWriteGroup[slot] {
            g.wait()
            pendingWriteGroup[slot] = nil
        }
        if readInput {
            if let g = pendingReadGroup[slot] {
                g.wait()
                pendingReadGroup[slot] = nil
            } else {
                try readWindowSync(w, into: stageIn[slot])
            }
            try rethrowIOError()
            let nextW = w + 1
            if nextW < windowCount {
                let nextSlot = nextW & 1
                if let prevRead = pendingReadGroup[nextSlot] {
                    prevRead.wait()
                }
                let grp = DispatchGroup()
                pendingReadGroup[nextSlot] = grp
                let nextBox = SendableBufferBox(buffer: stageIn[nextSlot])
                grp.enter()
                ioQueue.async { [weak self] in
                    defer { grp.leave() }
                    guard let self else { return }
                    do { try self.readWindowSync(nextW, into: nextBox.buffer) }
                    catch { self.recordIOError(error) }
                }
            }
        }
        return WindowSlice(
            windowIndex: w,
            tokenStart: tokStart,
            tokenCount: tokCount,
            readBuffer: stageIn[slot],
            readByteOffset: 0,
            writeBuffer: stageOut[slot],
            writeByteOffset: 0
        )
    }

    /// Commits GPU-written output for window `w` (async `pwrite` in Tier B, no-op in Tier A).
    public func finishWindowWrite(_ slice: WindowSlice) throws {
        guard tier == .tierB_Disk else { return }
        try rethrowIOError()
        let slot = slice.windowIndex & 1
        if let g = pendingWriteGroup[slot] {
            g.wait()
            pendingWriteGroup[slot] = nil
        }
        let grp = DispatchGroup()
        pendingWriteGroup[slot] = grp
        let outBox = SendableBufferBox(buffer: stageOut[slot])
        let wIdx = slice.windowIndex
        let tokCount = slice.tokenCount
        grp.enter()
        ioQueue.async { [weak self] in
            defer { grp.leave() }
            guard let self else { return }
            do { try self.writeWindowSync(wIdx, tokenCount: tokCount, from: outBox.buffer) }
            catch { self.recordIOError(error) }
        }
    }

    /// Flushes all in-flight writes and flips the ping-pong read/write slots for the next layer.
    public func flipAfterLayer() throws {
        if tier == .tierB_Disk {
            for i in 0..<2 {
                pendingReadGroup[i]?.wait()
                pendingReadGroup[i] = nil
                pendingWriteGroup[i]?.wait()
                pendingWriteGroup[i] = nil
            }
            try rethrowIOError()
        }
        readSlot = 1 - readSlot
    }

    /// Copies a contiguous token range `[tokStart ..< tokStart + count]` from the active read stream
    /// into a destination Metal buffer (`dst` at `dstOffset`).
    public func copyFromReadStream(
        tokenStart: Int,
        tokenCount: Int,
        into dst: any MTLBuffer,
        dstOffset: Int = 0
    ) throws {
        let bytes = tokenCount * layout.rowBytes
        guard bytes > 0 else { return }
        if tier == .tierA_UMA {
            let src = umaPingPong[readSlot]
            let srcOff = tokenStart * layout.rowBytes
            let dstPtr = dst.contents().advanced(by: dstOffset)
            let srcPtr = src.contents().advanced(by: srcOff)
            withExtendedLifetime((src, dst)) {
                dstPtr.copyMemory(from: srcPtr, byteCount: bytes)
            }
            return
        }
        var doneTok = 0
        while doneTok < tokenCount {
            let curTok = tokenStart + doneTok
            let w = curTok / windowTokenCap
            let rem = curTok - w * windowTokenCap
            let take = min(tokenCount - doneTok, windowTokenCap - rem)
            let off = Int64(w) * Int64(stageWindowBytes) + Int64(rem * layout.rowBytes)
            try Self.preadRange(
                fd: diskPingPongFDs[readSlot],
                fileOffset: off,
                byteCount: take * layout.rowBytes,
                into: dst,
                dstOffset: dstOffset + doneTok * layout.rowBytes
            )
            doneTok += take
        }
    }

    /// Writes a contiguous token range into the active write stream (used by Prelude).
    public func copyToWriteStream(
        tokenStart: Int,
        tokenCount: Int,
        from src: any MTLBuffer,
        srcOffset: Int = 0
    ) throws {
        let bytes = tokenCount * layout.rowBytes
        guard bytes > 0 else { return }
        if tier == .tierA_UMA {
            let dst = umaPingPong[1 - readSlot]
            let dstOff = tokenStart * layout.rowBytes
            let dstPtr = dst.contents().advanced(by: dstOff)
            let srcPtr = src.contents().advanced(by: srcOffset)
            withExtendedLifetime((src, dst)) {
                dstPtr.copyMemory(from: srcPtr, byteCount: bytes)
            }
            return
        }
        var doneTok = 0
        while doneTok < tokenCount {
            let curTok = tokenStart + doneTok
            let w = curTok / windowTokenCap
            let rem = curTok - w * windowTokenCap
            let take = min(tokenCount - doneTok, windowTokenCap - rem)
            let off = Int64(w) * Int64(stageWindowBytes) + Int64(rem * layout.rowBytes)
            try Self.pwriteRange(
                fd: diskPingPongFDs[1 - readSlot],
                fileOffset: off,
                byteCount: take * layout.rowBytes,
                from: src,
                srcOffset: srcOffset + doneTok * layout.rowBytes
            )
            doneTok += take
        }
    }

    // MARK: - Inkling-2 Auxiliary State Planes (prelude, 8-slot blocksRing, 6-state bank)

    public enum Ink2Plane: Sendable {
        case prelude
        case blocksRing(Int)
        case bank(Int)
    }

    public func readInk2Plane(
        _ plane: Ink2Plane,
        tokenStart: Int,
        tokenCount: Int,
        into dst: any MTLBuffer,
        dstOffset: Int = 0
    ) throws {
        let rowB = ink2RowBytes(plane)
        let bytes = tokenCount * rowB
        guard bytes > 0 else { return }
        let baseOff = try ink2BaseOffset(plane, tokenStart: tokenStart)
        if tier == .tierA_UMA {
            let src = try umaInk2Buffer(plane)
            let srcPtr = src.contents().advanced(by: baseOff)
            let dstPtr = dst.contents().advanced(by: dstOffset)
            withExtendedLifetime((src, dst)) {
                dstPtr.copyMemory(from: srcPtr, byteCount: bytes)
            }
            return
        }
        let fd = try diskInk2FD(plane)
        try Self.preadRange(
            fd: fd, fileOffset: Int64(baseOff),
            byteCount: bytes, into: dst, dstOffset: dstOffset
        )
    }

    public func writeInk2Plane(
        _ plane: Ink2Plane,
        tokenStart: Int,
        tokenCount: Int,
        from src: any MTLBuffer,
        srcOffset: Int = 0
    ) throws {
        let rowB = ink2RowBytes(plane)
        let bytes = tokenCount * rowB
        guard bytes > 0 else { return }
        let baseOff = try ink2BaseOffset(plane, tokenStart: tokenStart)
        if tier == .tierA_UMA {
            let dst = try umaInk2Buffer(plane)
            let srcPtr = src.contents().advanced(by: srcOffset)
            let dstPtr = dst.contents().advanced(by: baseOff)
            withExtendedLifetime((src, dst)) {
                dstPtr.copyMemory(from: srcPtr, byteCount: bytes)
            }
            return
        }
        let fd = try diskInk2FD(plane)
        try Self.pwriteRange(
            fd: fd, fileOffset: Int64(baseOff),
            byteCount: bytes, from: src, srcOffset: srcOffset
        )
    }

    // MARK: - Helpers

    public static func alignPage(_ bytes: Int) -> Int {
        ((bytes + pageAlignment - 1) / pageAlignment) * pageAlignment
    }

    public static func availableDiskBytes(at dirURL: URL) -> UInt64? {
        var st = statfs()
        let ok = dirURL.path.withCString { statfs($0, &st) == 0 }
        guard ok else { return nil }
        return UInt64(st.f_bavail) &* UInt64(st.f_bsize)
    }

    public static func checkFreeDiskSpace(at dirURL: URL, requiredBytes: UInt64) throws {
        guard let avail = availableDiskBytes(at: dirURL) else { return }
        let needed = requiredBytes &+ diskReserveBytes
        guard avail >= needed else {
            throw QWActivationStoreError.insufficientDiskSpace(
                requiredBytes: needed, availableBytes: avail, path: dirURL.path
            )
        }
    }

    private func ink2RowBytes(_ plane: Ink2Plane) -> Int {
        switch plane {
        case .prelude, .blocksRing: return layout.hiddenSize * 2
        case .bank: return layout.hiddenSize * 4
        }
    }

    private func ink2BaseOffset(_ plane: Ink2Plane, tokenStart: Int) throws -> Int {
        let rowB = ink2RowBytes(plane)
        switch plane {
        case .prelude, .blocksRing:
            return tokenStart * rowB
        case .bank(let state):
            guard (0..<6).contains(state) else {
                throw QWActivationStoreError.invalidState("Ink2 bank state \(state) out of bounds")
            }
            let stateStride = layout.totalTokens * rowB
            return state * stateStride + tokenStart * rowB
        }
    }

    private func umaInk2Buffer(_ plane: Ink2Plane) throws -> any MTLBuffer {
        switch plane {
        case .prelude:
            guard let b = umaInkPrelude else { throw QWActivationStoreError.invalidState("no Ink2 prelude") }
            return b
        case .blocksRing(let slot):
            guard (0..<umaInkBlocksRing.count).contains(slot) else {
                throw QWActivationStoreError.invalidState("Ink2 ring slot \(slot) out of bounds")
            }
            return umaInkBlocksRing[slot]
        case .bank:
            guard let b = umaInkBank else { throw QWActivationStoreError.invalidState("no Ink2 bank") }
            return b
        }
    }

    private func diskInk2FD(_ plane: Ink2Plane) throws -> Int32 {
        switch plane {
        case .prelude:
            guard diskInkPreludeFD >= 0 else { throw QWActivationStoreError.invalidState("no Ink2 prelude fd") }
            return diskInkPreludeFD
        case .blocksRing(let slot):
            guard (0..<diskInkBlocksFDs.count).contains(slot), diskInkBlocksFDs[slot] >= 0 else {
                throw QWActivationStoreError.invalidState("Ink2 ring fd \(slot) invalid")
            }
            return diskInkBlocksFDs[slot]
        case .bank:
            guard diskInkBankFD >= 0 else { throw QWActivationStoreError.invalidState("no Ink2 bank fd") }
            return diskInkBankFD
        }
    }

    private func readWindowSync(_ w: Int, into buf: any MTLBuffer) throws {
        let tokStart = w * windowTokenCap
        let tokCount = min(windowTokenCap, layout.totalTokens - tokStart)
        let bytes = Self.alignPage(tokCount * layout.rowBytes)
        let fd = diskPingPongFDs[readSlot]
        let fileOff = Int64(w) * Int64(stageWindowBytes)
        try Self.preadRange(fd: fd, fileOffset: fileOff, byteCount: bytes, into: buf, dstOffset: 0)
    }

    private func writeWindowSync(_ w: Int, tokenCount: Int, from buf: any MTLBuffer) throws {
        let rawBytes = tokenCount * layout.rowBytes
        let aligned = Self.alignPage(rawBytes)
        if aligned > rawBytes {
            let ptr = buf.contents().advanced(by: rawBytes)
            withExtendedLifetime(buf) { _ = memset(ptr, 0, aligned - rawBytes) }
        }
        let fd = diskPingPongFDs[1 - readSlot]
        let fileOff = Int64(w) * Int64(stageWindowBytes)
        try Self.pwriteRange(fd: fd, fileOffset: fileOff, byteCount: aligned, from: buf, srcOffset: 0)
    }

    private func recordIOError(_ error: Error) {
        ioLock.withLock {
            if pendingIOError == nil { pendingIOError = error }
        }
    }

    private func rethrowIOError() throws {
        if let err = ioLock.withLock({ pendingIOError }) {
            throw err
        }
    }

    private func closeAllFDs() {
        for i in diskPingPongFDs.indices where diskPingPongFDs[i] >= 0 {
            _ = Darwin.close(diskPingPongFDs[i])
            diskPingPongFDs[i] = -1
        }
        if diskInkPreludeFD >= 0 {
            _ = Darwin.close(diskInkPreludeFD)
            diskInkPreludeFD = -1
        }
        for i in diskInkBlocksFDs.indices where diskInkBlocksFDs[i] >= 0 {
            _ = Darwin.close(diskInkBlocksFDs[i])
            diskInkBlocksFDs[i] = -1
        }
        if diskInkBankFD >= 0 {
            _ = Darwin.close(diskInkBankFD)
            diskInkBankFD = -1
        }
    }

    private static func makeBuffer(
        device: any MTLDevice, bytes: Int, label: String
    ) throws -> any MTLBuffer {
        guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw QWActivationStoreError.allocationFailed("\(label) \(bytes) B")
        }
        return buf
    }

    private static func openTempFile(in dirURL: URL, tag: String) throws -> Int32 {
        let pid = getpid()
        let nonce = UInt64.random(in: 0...UInt64.max)
        let path = dirURL.appendingPathComponent("qwg_act_\(tag)_\(pid)_\(String(nonce, radix: 16)).bin").path
        let flags = O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC
        let fd = path.withCString { Darwin.open($0, flags, mode_t(0o600)) }
        guard fd >= 0 else {
            throw QWActivationStoreError.ioFailed(op: "open", errnoCode: errno, detail: path)
        }
        _ = fcntl(fd, F_NOCACHE, 1)
        _ = path.withCString { Darwin.unlink($0) }
        return fd
    }

    private static func preadRange(
        fd: Int32, fileOffset: Int64, byteCount: Int,
        into buf: any MTLBuffer, dstOffset: Int
    ) throws {
        let basePtr = buf.contents().advanced(by: dstOffset)
        try withExtendedLifetime(buf) {
            var done = 0
            while done < byteCount {
                let n = Darwin.pread(fd, basePtr.advanced(by: done), byteCount - done, off_t(fileOffset) + off_t(done))
                if n > 0 {
                    done += n
                } else if n == 0 {
                    memset(basePtr.advanced(by: done), 0, byteCount - done)
                    return
                } else if errno == EINTR {
                    continue
                } else {
                    throw QWActivationStoreError.ioFailed(op: "pread", errnoCode: errno, detail: "off=\(fileOffset)")
                }
            }
        }
    }

    private static func pwriteRange(
        fd: Int32, fileOffset: Int64, byteCount: Int,
        from buf: any MTLBuffer, srcOffset: Int
    ) throws {
        let basePtr = buf.contents().advanced(by: srcOffset)
        try withExtendedLifetime(buf) {
            var done = 0
            while done < byteCount {
                let n = Darwin.pwrite(fd, basePtr.advanced(by: done), byteCount - done, off_t(fileOffset) + off_t(done))
                if n > 0 {
                    done += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    throw QWActivationStoreError.ioFailed(op: "pwrite", errnoCode: errno, detail: "off=\(fileOffset)")
                }
            }
        }
    }
}
