// QWQSACacheState+MZF.swift — Multipole-Zonotope-Field (MZF-QSA) ring-pending indexK,
// Split-SoA Polar-LM4 4-token pooled slab, Separate-K/V GQA-FMSA-2 multipole state,
// and partition/rollback/prefix-cache tail helpers for QWQSACacheState.

import Foundation
import QWAlloc
import QWCore
import QWHAL

extension QWQSACacheState {
    public static let mzfMaxRingRows = 16_384
    public static let mzfMaxPartitionSlots = 4
    public static let mzfHeadMultipoleBytes = 1_568

    public final class MultipoleState: @unchecked Sendable {
        public let fullBuffer: QWTensorValue
        public let fullMaxPages: Int
        public let kvHeads: Int
        public private(set) var activeBuffer: QWTensorValue
        public private(set) var activeMaxPages: Int
        public private(set) var activeSlot: Int = 0
        private var builtPagesBySlot: [Int] = [Int](repeating: 0, count: 16)

        public init(fullBuffer: QWTensorValue, fullMaxPages: Int, kvHeads: Int) {
            self.fullBuffer = fullBuffer
            self.fullMaxPages = max(1, fullMaxPages)
            self.kvHeads = max(1, kvHeads)
            self.activeBuffer = fullBuffer
            self.activeMaxPages = max(1, fullMaxPages)
        }

        public var builtPages: Int {
            get { builtPagesBySlot[activeSlot] }
            set { builtPagesBySlot[activeSlot] = max(0, min(activeMaxPages, newValue)) }
        }

        public var bytesPerPage: Int { kvHeads * QWQSACacheState.mzfHeadMultipoleBytes }

        public func selectFull() {
            activeSlot = 0
            activeBuffer = fullBuffer
            activeMaxPages = fullMaxPages
        }

        public func selectSlot(slot: Int, page0: Int, pages: Int) {
            let clampedSlot = max(0, min(builtPagesBySlot.count - 1, slot))
            let safePage0 = max(0, min(fullMaxPages - 1, page0))
            let safePages = max(1, min(pages, fullMaxPages - safePage0))
            activeSlot = clampedSlot
            activeMaxPages = safePages
            let byteOff = safePage0 * bytesPerPage
            let f16Count = (safePages * bytesPerPage) / 2
            activeBuffer = fullBuffer.slice(byteOffset: byteOff, count: max(1, f16Count), dtype: .f16)
        }

        public func clampRollback(pos0: Int) {
            let validPages = max(0, pos0) >> 8
            if builtPagesBySlot[activeSlot] > validPages {
                builtPagesBySlot[activeSlot] = validPages
            }
        }

        public func resetActiveSlot() {
            builtPagesBySlot[activeSlot] = 0
        }

        public func resetAllSlots() {
            for i in builtPagesBySlot.indices { builtPagesBySlot[i] = 0 }
        }
    }

    public static func supportsMZF(
        hasIndexCache: Bool,
        indexHeadDim: Int,
        compress: Int,
        headDim: Int,
        bankRows: Int,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false
    ) -> Bool {
        QWMZFPolicy.qsaCapabilities(
            hasIndexCache: hasIndexCache,
            indexHeadDim: indexHeadDim,
            compress: compress,
            headDim: headDim,
            bankRows: bankRows,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA
        ).supportsPolar
    }

    public static func supportsMZF(
        descriptor d: QWModelDescriptor,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false
    ) -> Bool {
        QWMZFPolicy.qsaCapabilities(
            descriptor: d,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA
        ).supportsPolar
    }

    public static func resolveMZFMode(
        supported: Bool,
        explicit: QWMZFMode? = nil,
        subSampledBudget: Bool = false,
        isMetal4TensorCapable: Bool = true,
        supportsSimdgroupMMA: Bool = true,
        indexHeadDim: Int = 128,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFMode {
        guard supported else { return .off }
        let caps = QWMZFPolicy.qsaCapabilities(
            hasIndexCache: true,
            indexHeadDim: indexHeadDim,
            compress: 4,
            headDim: 256,
            bankRows: 0,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            subSampledBudget: subSampledBudget,
            m1m4UMAPromote: m1m4UMAPromote
        )
        return QWMZFMode.resolved(requested: explicit ?? .auto, capabilities: caps)
    }

    public static func effectiveRuntimeMZFMode(
        descriptor d: QWModelDescriptor,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false,
        explicit: QWMZFMode? = nil,
        subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFMode {
        let caps = QWMZFPolicy.qsaCapabilities(
            descriptor: d,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            subSampledBudget: subSampledBudget,
            m1m4UMAPromote: m1m4UMAPromote
        )
        return QWMZFMode.resolved(requested: explicit ?? .auto, capabilities: caps)
    }

    /// Computes 256-byte-aligned Split-SoA `[nibbles ((indexHeadDim/2) B/block) | rms (2 B/block)]` layout for `blocks` pools.
    public static func polarPooledLayout(blocks: Int, indexHeadDim: Int = 128) -> (rmsByteOff: Int, totalBytes: Int) {
        let slab = QWPolarSlabLayout.alignedSlab(rows: blocks, dim: max(128, indexHeadDim), rowAlignment: 8, byteAlignment: 256)
        return (slab.scaleByteOff, slab.totalBytes)
    }

    /// Total `fullPooled` bytes covering both single-stream (`fullBlocks`) and up to 4 partitioned slots.
    public static func polarFullPooledAllocationBytes(fullBlocks: Int, indexHeadDim: Int = 128) -> Int {
        let single = polarPooledLayout(blocks: fullBlocks, indexHeadDim: indexHeadDim).totalBytes
        let slotBlocks = max(1, (fullBlocks + mzfMaxPartitionSlots - 1) / mzfMaxPartitionSlots)
        let multi = mzfMaxPartitionSlots * polarPooledLayout(blocks: slotBlocks, indexHeadDim: indexHeadDim).totalBytes
        return max(single, multi)
    }

    /// Encodes ring-wrapping parameters into `qwg_attn_prep_*` `ikOff` bitfield (bit 31 = `0` leaves full 31-bit linear `ikOff` intact).
    public func packedAttnPrepIkOff(rawIkOff: Int, pos0: Int) -> Int {
        guard rawIkOff > 0 else { return 0 }
        guard indexKRingMask != 0xFFFF_FFFF, indexKRingCap > 0,
              (rawIkOff & 7) == 0, (rawIkOff >> 3) <= 0x7FFF else {
            return rawIkOff
        }
        let ringShift: UInt32
        switch indexKRingCap {
        case 2_048:  ringShift = 0
        case 4_096:  ringShift = 1
        case 8_192:  ringShift = 2
        case 16_384: ringShift = 3
        default:     return rawIkOff
        }
        let basePos = UInt32(pos0 & Int(indexKRingMask))
        let packed: UInt32 = 0x8000_0000
            | (ringShift << 29)
            | ((basePos & 0x3FFF) << 15)
            | UInt32((rawIkOff >> 3) & 0x7FFF)
        return Int(packed)
    }

    /// Partition- and ring-safe index tail zeroing used by session wipe, MTP reset, and batch scheduler cleanup.
    public func zeroIndexCacheTail(arena: QWArena, from startPos: Int, to endPos: Int, blockStart: Int? = nil) {
        multipoleState?.clampRollback(pos0: startPos)
        lsaClusters?.clampWatermark(pos0: startPos)
        guard hasIndexCache else { return }
        let cap = max(1, capacity)
        let s = min(cap, max(0, startPos))
        let e = min(cap, max(s, endPos))
        let rowBytes = max(2, indexHeadDim * 2)
        if e > s {
            let idxBase = arena.cpuPointer(of: indexK)
            if indexKRingMask == 0xFFFF_FFFF {
                let maxRows = indexK.bytes / rowBytes
                let sClamped = min(maxRows, s)
                let eClamped = min(maxRows, e)
                if eClamped > sClamped {
                    memset(idxBase.advanced(by: sClamped * rowBytes), 0, (eClamped - sClamped) * rowBytes)
                }
            } else if (e - s) >= indexKRingCap {
                memset(idxBase, 0, min(indexK.bytes, indexKRingCap * rowBytes))
            } else {
                let mask = Int(indexKRingMask)
                for p in s..<e {
                    let r = p & mask
                    if (r + 1) * rowBytes <= indexK.bytes {
                        memset(idxBase.advanced(by: r * rowBytes), 0, rowBytes)
                    }
                }
            }
        }
        let maxBlocks = max(1, cap / 4)
        let bStart = min(maxBlocks, max(0, blockStart ?? (s / 4)))
        let bEnd = min(maxBlocks, (e + 3) / 4)
        guard bEnd > bStart else { return }
        let poolBase = arena.cpuPointer(of: pooled)
        if mzfMode.usesPolarSidecars && pooledPolarRmsByteOff > 0 {
            let nibBytes = max(64, indexHeadDim / 2)
            let nibStart = min(pooledPolarRmsByteOff, bStart * nibBytes)
            let nibEnd = min(pooledPolarRmsByteOff, bEnd * nibBytes)
            if nibEnd > nibStart {
                memset(poolBase.advanced(by: nibStart), 0, nibEnd - nibStart)
            }
            let rmsStart = min(pooled.bytes, pooledPolarRmsByteOff + bStart * 2)
            let rmsEnd = min(pooled.bytes, pooledPolarRmsByteOff + bEnd * 2)
            if rmsEnd > rmsStart {
                memset(poolBase.advanced(by: rmsStart), 0, rmsEnd - rmsStart)
            }
        } else {
            let blockStride = pooled.bytes / maxBlocks
            let startByte = min(pooled.bytes, bStart * blockStride)
            let endByte = min(pooled.bytes, bEnd * blockStride)
            if endByte > startByte {
                memset(poolBase.advanced(by: startByte), 0, endByte - startByte)
            }
        }
    }

    /// Captures the trailing `min(tokenCount, 4)` `indexK` rows (`<= 1 KiB`) for `.qwcache` serialization.
    public func captureTrailingIndexKRows(arena: QWArena, tokenCount N: Int) -> Data {
        guard hasIndexCache, N > 0, indexHeadDim > 0 else { return Data() }
        let count = min(N, 4)
        let rowBytes = indexHeadDim * 2
        var out = Data(count: count * rowBytes)
        let srcBase = UnsafeRawPointer(arena.cpuPointer(of: indexK))
        let mask = Int(indexKRingMask)
        let startP = N - count
        withExtendedLifetime(arena) {
            out.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let dst = raw.baseAddress else { return }
                for j in 0..<count {
                    let p = startP + j
                    let slot = (indexKRingMask == 0xFFFF_FFFF) ? p : (p & mask)
                    if (slot + 1) * rowBytes <= indexK.bytes {
                        dst.advanced(by: j * rowBytes).copyMemory(from: srcBase.advanced(by: slot * rowBytes), byteCount: rowBytes)
                    }
                }
            }
        }
        return out
    }

    /// Restores the trailing `min(tokenCount, 4)` `indexK` rows from `.qwcache` into the active `indexK` ring.
    public func restoreTrailingIndexKRows(arena: QWArena, from src: UnsafeRawPointer, tokenCount N: Int) -> Int {
        guard hasIndexCache, N > 0, indexHeadDim > 0 else { return 0 }
        let count = min(N, 4)
        let rowBytes = indexHeadDim * 2
        let dstBase = arena.cpuPointer(of: indexK)
        let mask = Int(indexKRingMask)
        let startP = N - count
        withExtendedLifetime(arena) {
            for j in 0..<count {
                let p = startP + j
                let slot = (indexKRingMask == 0xFFFF_FFFF) ? p : (p & mask)
                if (slot + 1) * rowBytes <= indexK.bytes {
                    dstBase.advanced(by: slot * rowBytes).copyMemory(from: src.advanced(by: j * rowBytes), byteCount: rowBytes)
                }
            }
        }
        return count * rowBytes
    }

    /// Relocates active single-stream Slot-0 Polar `rms` and trailing `indexK` ring rows into `totalSlots` partition 0
    /// while zeroing vacated single-slot `rms` and Slots `1..<totalSlots` sidecar bytes.
    public func relocateSlot0PolarToPartition(
        totalSlots: Int,
        usedTokens: Int,
        mixer a: any QWQSAMixerSpec,
        arena: QWArena
    ) {
        guard totalSlots > 1 else {
            selectPartition(slot: 0, totalSlots: 1, mixer: a)
            return
        }
        guard !isPartitioned, hasIndexCache, mzfMode.usesPolarSidecars else {
            selectPartition(slot: 0, totalSlots: totalSlots, mixer: a)
            return
        }
        let slotCap = max(a.compress, ((fullCapacity / totalSlots) / a.compress) * a.compress)
        let clampedTokens = max(0, min(usedTokens, slotCap))
        let usedBlocks = (clampedTokens + a.compress - 1) / a.compress
        let nibBytes = max(64, indexHeadDim / 2)
        let trailingIdx = captureTrailingIndexKRows(arena: arena, tokenCount: clampedTokens)
        let singleRmsOff = Self.polarPooledLayout(blocks: fullCapacity / a.compress, indexHeadDim: indexHeadDim).rmsByteOff
        let slot0RmsOff = Self.polarPooledLayout(blocks: slotCap / a.compress, indexHeadDim: indexHeadDim).rmsByteOff
        let poolBase = arena.cpuPointer(of: fullPooled)
        let idxBase = arena.cpuPointer(of: fullIndexK)
        var rmsCopy = Data(count: usedBlocks * 2)
        withExtendedLifetime(arena) {
            if usedBlocks > 0 && singleRmsOff + usedBlocks * 2 <= fullPooled.bytes {
                rmsCopy.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                    raw.baseAddress?.copyMemory(from: poolBase.advanced(by: singleRmsOff), byteCount: usedBlocks * 2)
                }
            }
            let zeroStart = min(fullPooled.bytes, usedBlocks * nibBytes)
            if zeroStart < fullPooled.bytes {
                _ = memset(poolBase.advanced(by: zeroStart), 0, fullPooled.bytes - zeroStart)
            }
            if usedBlocks > 0 && slot0RmsOff + usedBlocks * 2 <= fullPooled.bytes {
                rmsCopy.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let src = raw.baseAddress {
                        poolBase.advanced(by: slot0RmsOff).copyMemory(from: src, byteCount: usedBlocks * 2)
                    }
                }
            }
            _ = memset(idxBase, 0, fullIndexK.bytes)
        }
        let savedPages = min(clampedTokens >> 8, multipoleState?.builtPages ?? 0)
        multipoleState?.resetAllSlots()
        selectPartition(slot: 0, totalSlots: totalSlots, mixer: a)
        multipoleState?.builtPages = savedPages
        if !trailingIdx.isEmpty {
            trailingIdx.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress {
                    _ = restoreTrailingIndexKRows(arena: arena, from: src, tokenCount: clampedTokens)
                }
            }
        }
    }

    /// Migrates `0..<usedTokens` of KV, `pooled`, `indexK`, and `multipoleState` from partitioned `fromSlot`
    /// back into full-capacity single-stream Slot 0 (`0` KV bytes copied when `fromSlot == 0`).
    public func migratePartitionToFullSlot0(
        fromSlot: Int,
        totalSlots: Int,
        usedTokens: Int,
        mixer a: any QWQSAMixerSpec,
        arena: QWArena
    ) {
        guard isPartitioned, totalSlots > 1 else {
            selectPartition(slot: 0, totalSlots: 1, mixer: a)
            return
        }
        selectPartition(slot: fromSlot, totalSlots: totalSlots, mixer: a)
        let clampedTokens = max(0, min(usedTokens, capacity))
        let usedBlocks = (clampedTokens + a.compress - 1) / a.compress
        if fromSlot > 0 && clampedTokens > 0 {
            let kvRowBytes = fullK.bytes / max(1, fullCapacity)
            let metaRowBytes = (fullKMeta.bytes > 2) ? (fullKMeta.bytes / max(1, fullCapacity)) : 0
            let dstK = arena.cpuPointer(of: fullK), srcK = UnsafeRawPointer(arena.cpuPointer(of: k))
            let dstV = arena.cpuPointer(of: fullV), srcV = UnsafeRawPointer(arena.cpuPointer(of: v))
            let dstKM = arena.cpuPointer(of: fullKMeta), srcKM = UnsafeRawPointer(arena.cpuPointer(of: kMeta))
            let dstVM = arena.cpuPointer(of: fullVMeta), srcVM = UnsafeRawPointer(arena.cpuPointer(of: vMeta))
            withExtendedLifetime(arena) {
                _ = memmove(dstK, srcK, clampedTokens * kvRowBytes)
                _ = memmove(dstV, srcV, clampedTokens * kvRowBytes)
                if metaRowBytes > 0 {
                    _ = memmove(dstKM, srcKM, clampedTokens * metaRowBytes)
                    _ = memmove(dstVM, srcVM, clampedTokens * metaRowBytes)
                }
            }
        }
        var validPages = 0
        if mzfMode.usesFMSA2, let mp = multipoleState {
            validPages = min(clampedTokens >> 8, mp.builtPages)
            if fromSlot > 0 && validPages > 0 {
                let dstMP = arena.cpuPointer(of: mp.fullBuffer)
                let srcMP = UnsafeRawPointer(arena.cpuPointer(of: mp.activeBuffer))
                let copyBytes = min(mp.fullBuffer.bytes, validPages * mp.bytesPerPage)
                withExtendedLifetime(arena) { _ = memmove(dstMP, srcMP, copyBytes) }
            }
        }
        if hasIndexCache && mzfMode.usesPolarSidecars {
            let nibBytes = max(64, indexHeadDim / 2)
            let trailingIdx = captureTrailingIndexKRows(arena: arena, tokenCount: clampedTokens)
            let srcPool = UnsafeRawPointer(arena.cpuPointer(of: pooled))
            let srcRmsOff = pooledPolarRmsByteOff
            let dstPool = arena.cpuPointer(of: fullPooled)
            let dstIdx = arena.cpuPointer(of: fullIndexK)
            let singleRmsOff = Self.polarPooledLayout(blocks: fullCapacity / a.compress, indexHeadDim: indexHeadDim).rmsByteOff
            var rmsCopy = Data(count: usedBlocks * 2)
            withExtendedLifetime(arena) {
                if usedBlocks > 0 && srcRmsOff + usedBlocks * 2 <= pooled.bytes {
                    rmsCopy.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                        raw.baseAddress?.copyMemory(from: srcPool.advanced(by: srcRmsOff), byteCount: usedBlocks * 2)
                    }
                }
                if fromSlot > 0 && usedBlocks > 0 {
                    _ = memmove(dstPool, srcPool, usedBlocks * nibBytes)
                }
                let zeroStart = min(fullPooled.bytes, usedBlocks * nibBytes)
                if zeroStart < fullPooled.bytes {
                    _ = memset(dstPool.advanced(by: zeroStart), 0, fullPooled.bytes - zeroStart)
                }
                if usedBlocks > 0 && singleRmsOff + usedBlocks * 2 <= fullPooled.bytes {
                    rmsCopy.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                        if let src = raw.baseAddress {
                            dstPool.advanced(by: singleRmsOff).copyMemory(from: src, byteCount: usedBlocks * 2)
                        }
                    }
                }
                _ = memset(dstIdx, 0, fullIndexK.bytes)
            }
            multipoleState?.resetAllSlots()
            selectPartition(slot: 0, totalSlots: 1, mixer: a, preservePolarBuffers: true)
            if mzfMode.usesFMSA2 { multipoleState?.builtPages = validPages }
            if !trailingIdx.isEmpty {
                trailingIdx.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let src = raw.baseAddress {
                        _ = restoreTrailingIndexKRows(arena: arena, from: src, tokenCount: clampedTokens)
                    }
                }
            }
            return
        }
        if hasIndexCache && fromSlot > 0 {
            let idxRowBytes = max(2, indexHeadDim * 2)
            let dstIdx = arena.cpuPointer(of: fullIndexK), srcIdx = UnsafeRawPointer(arena.cpuPointer(of: indexK))
            let dstPool = arena.cpuPointer(of: fullPooled), srcPool = UnsafeRawPointer(arena.cpuPointer(of: pooled))
            withExtendedLifetime(arena) {
                if clampedTokens > 0 { _ = memmove(dstIdx, srcIdx, clampedTokens * idxRowBytes) }
                if usedBlocks > 0 { _ = memmove(dstPool, srcPool, usedBlocks * idxRowBytes) }
            }
        }
        multipoleState?.resetAllSlots()
        selectPartition(slot: 0, totalSlots: 1, mixer: a)
        if mzfMode.usesFMSA2 { multipoleState?.builtPages = validPages }
        if hasIndexCache {
            zeroIndexCacheTail(arena: arena, from: clampedTokens, to: fullCapacity, blockStart: usedBlocks)
        }
    }
}
