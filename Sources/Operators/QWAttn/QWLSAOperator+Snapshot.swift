// QWLSAOperator+Snapshot.swift — Full and pinned-base delta (`QLSADLT1`/`QLSADLT2`)
// snapshot capture and restoration for QWLSAOperator (FP16 & Split-SoA Polar-LM4).

import Foundation
import QWCore

extension QWLSAOperator {
    public static func mzfCapabilities(
        isMultiHeadDirect: Bool,
        indexDim: Int,
        sliceDim: Int = 128,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        QWMZFPolicy.lsaCapabilities(
            isMultiHeadDirect: isMultiHeadDirect,
            indexDim: indexDim,
            sliceDim: sliceDim,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromote
        )
    }

    private var serializesCoarseMHPool: Bool {
        isMultiHeadDirect && !usesPolarMHKeys
    }

    private var snapshotPooledBlockBytes: Int {
        isMultiHeadDirect ? pooledRowBytes : (usesPolarPooledKeys ? (indexDim / 2 + 2) : (indexDim * 2))
    }
    private var snapshotPendingRowBytes: Int { isMultiHeadDirect ? (pendingRowElems * 2) : (indexDim * 2) }

    private func appendPooledSlice(from ls: LayerState, startPool: Int, poolCount: Int, into out: inout Data) {
        guard poolCount > 0 else { return }
        let base = region.pointer
        if usesPolarPooledKeys {
            let p0Row = indexDim / 2
            out.append(
                base.advanced(by: ls.pooledKeys.offset + startPool * p0Row).assumingMemoryBound(to: UInt8.self),
                count: poolCount * p0Row)
            out.append(
                base.advanced(by: ls.pooledKeys.offset + pooledPolarRmsByteOff + startPool * 2).assumingMemoryBound(to: UInt8.self),
                count: poolCount * 2)
        } else {
            let rowBytes = snapshotPooledBlockBytes
            out.append(
                base.advanced(by: ls.pooledKeys.offset + startPool * rowBytes).assumingMemoryBound(to: UInt8.self),
                count: poolCount * rowBytes)
        }
    }

    private func restorePooledSlice(
        into ls: LayerState,
        from rawBase: UnsafeRawPointer,
        srcOffset: Int,
        serializedPools: Int,
        sliceStartPool: Int,
        dstStartPool: Int,
        poolCount: Int
    ) {
        guard poolCount > 0 else { return }
        let base = region.pointer
        if usesPolarPooledKeys {
            let p0Row = indexDim / 2
            base.advanced(by: ls.pooledKeys.offset + dstStartPool * p0Row)
                .copyMemory(from: rawBase.advanced(by: srcOffset + sliceStartPool * p0Row), byteCount: poolCount * p0Row)
            base.advanced(by: ls.pooledKeys.offset + pooledPolarRmsByteOff + dstStartPool * 2)
                .copyMemory(from: rawBase.advanced(by: srcOffset + serializedPools * p0Row + sliceStartPool * 2), byteCount: poolCount * 2)
        } else {
            let rowBytes = snapshotPooledBlockBytes
            base.advanced(by: ls.pooledKeys.offset + dstStartPool * rowBytes)
                .copyMemory(from: rawBase.advanced(by: srcOffset + sliceStartPool * rowBytes), byteCount: poolCount * rowBytes)
        }
    }

    /// Registers or clears a pinned `.qwcache` base LSA state so subsequent turn captures/restores only copy delta blocks.
    public func setPinnedBaseState(_ data: Data?, position: Int) {
        let unitTok = isMultiHeadDirect ? 16 : clusterUnitTokens
        let baseAligned = (position / unitTok) * unitTok
        if let data, baseAligned >= unitTok, data.count == fullIndexerStateBytes(position: position) {
            pinnedBaseData = data
            pinnedBaseFullPosition = position
            pinnedBasePos512 = baseAligned
            residentPos512 = 0
        } else {
            pinnedBaseData = nil
            pinnedBaseFullPosition = 0
            pinnedBasePos512 = 0
            residentPos512 = 0
        }
    }

    /// Full uncompressed bytes required to snapshot pooled keys, pending ring rows, and coarse clusters at `position`.
    public func fullIndexerStateBytes(position: Int) -> Int {
        let poolBlkBytes = snapshotPooledBlockBytes
        let pendRowBytes = snapshotPendingRowBytes
        let pooledBytes = (position / 4) * poolBlkBytes
        let coarsePooledBytes = serializesCoarseMHPool ? ((position / 16) * poolBlkBytes) : 0
        let pendingBytes = (position % 4) * pendRowBytes
        let numUnits = isMultiHeadDirect ? 0 : (position / clusterUnitTokens)
        let unitBytes = 64 * (indexDim * 2) + clusterMemBytesPerUnit + clusterSizeBytesPerUnit
        return activeSnapshotLeaderIndices.count * (pooledBytes + coarsePooledBytes + pendingBytes + numUnits * unitBytes)
    }

    /// Compact delta bytes required to snapshot `(basePos512 ..< position)` above a chunk-aligned pinned base.
    public func deltaIndexerStateBytes(basePos512: Int, position: Int) -> Int {
        let poolBlkBytes = snapshotPooledBlockBytes
        let pendRowBytes = snapshotPendingRowBytes
        let unitTok = clusterUnitTokens
        let deltaPooledBytes = max(0, (position / 4) - (basePos512 / 4)) * poolBlkBytes
        let deltaCoarseBytes = serializesCoarseMHPool ? (max(0, (position / 16) - (basePos512 / 16)) * poolBlkBytes) : 0
        let pendingBytes = (position % 4) * pendRowBytes
        let deltaUnits = isMultiHeadDirect ? 0 : max(0, (position / unitTok) - (basePos512 / unitTok))
        let unitBytes = 64 * (indexDim * 2) + clusterMemBytesPerUnit + clusterSizeBytesPerUnit
        return 16 + activeSnapshotLeaderIndices.count * (deltaPooledBytes + deltaCoarseBytes + pendingBytes + deltaUnits * unitBytes)
    }

    /// Bytes required to snapshot LSA state at `position` (uses delta encoding when extending a pinned base).
    public func indexerStateBytes(position: Int) -> Int {
        if pinnedBasePos512 > 0 && position > pinnedBasePos512 {
            return deltaIndexerStateBytes(basePos512: pinnedBasePos512, position: position)
        }
        return fullIndexerStateBytes(position: position)
    }

    /// Validates whether `data` is a well-formed full or delta LSA snapshot for `position`.
    public func isValidIndexerState(_ data: Data?, position: Int) -> Bool {
        guard position > 0 else { return true }
        guard let data else { return false }
        let isKnownDeltaMagic: Bool = data.count >= 16 && data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let m = raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self)
            return m == Self.deltaMagic || m == Self.polarDeltaMagic || m == Self.mhPolarDeltaMagic
        }
        if !isKnownDeltaMagic && data.count == fullIndexerStateBytes(position: position) { return true }
        guard data.count >= 16 else { return false }
        let (magic, baseAligned, hdrPos) = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> (UInt64, Int, Int) in
            let m = raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self)
            let b = Int(raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
            let p = Int(raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
            return (m, b, p)
        }
        return magic == activeDeltaMagic && baseAligned == pinnedBasePos512 && hdrPos == position
            && data.count == deltaIndexerStateBytes(basePos512: baseAligned, position: position)
    }

    /// Captures all layers' LSA indexer and coarse cluster state at `position` (caller must wait for GPU first).
    public func captureIndexerState(position: Int, forceFull: Bool = false) -> Data {
        let unitTok = clusterUnitTokens
        precondition(position >= 0 && position / 4 <= maxBlocks && (isMultiHeadDirect || (position / unitTok) <= maxSuperblocks))
        let poolBlkBytes = snapshotPooledBlockBytes
        let pendRowBytes = snapshotPendingRowBytes
        let centPerUnit = 64 * indexDim * 2
        let memPerUnit = clusterMemBytesPerUnit
        let sizePerUnit = clusterSizeBytesPerUnit
        let openStart = (position / 4) * 4
        let base = region.pointer
        let leaders = activeSnapshotLeaderIndices
        if !forceFull && pinnedBasePos512 > 0 && position > pinnedBasePos512 {
            let baseAligned = pinnedBasePos512
            let basePools = baseAligned / 4
            let deltaPools = (position / 4) - basePools
            let startCoarseOff = serializesCoarseMHPool ? ((baseAligned / 16) * poolBlkBytes) : 0
            let deltaCoarseBytes = serializesCoarseMHPool ? (((position / 16) - (baseAligned / 16)) * poolBlkBytes) : 0
            let startUnits = baseAligned / unitTok
            let deltaUnits = isMultiHeadDirect ? 0 : ((position / unitTok) - startUnits)
            var out = Data(capacity: deltaIndexerStateBytes(basePos512: baseAligned, position: position))
            var magic = activeDeltaMagic
            var baseU = UInt32(baseAligned)
            var posU = UInt32(position)
            withUnsafeBytes(of: &magic) { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
            withUnsafeBytes(of: &baseU) { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
            withUnsafeBytes(of: &posU) { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
            for idx in leaders {
                let ls = layers[idx]
                appendPooledSlice(from: ls, startPool: basePools, poolCount: deltaPools, into: &out)
                if deltaCoarseBytes > 0 {
                    out.append(base.advanced(by: ls.pooledCoarseKeys.offset + startCoarseOff).assumingMemoryBound(to: UInt8.self),
                               count: deltaCoarseBytes)
                }
                for p in openStart..<position {
                    let row = p & (ringCap - 1)
                    out.append(base.advanced(by: ls.kPending.offset + row * pendRowBytes).assumingMemoryBound(to: UInt8.self),
                               count: pendRowBytes)
                }
                if deltaUnits > 0 {
                    out.append(base.advanced(by: ls.centroids.offset + startUnits * centPerUnit).assumingMemoryBound(to: UInt8.self),
                               count: deltaUnits * centPerUnit)
                    out.append(base.advanced(by: ls.bucketMembers.offset + startUnits * memPerUnit).assumingMemoryBound(to: UInt8.self),
                               count: deltaUnits * memPerUnit)
                    out.append(base.advanced(by: ls.bucketSizes.offset + startUnits * sizePerUnit).assumingMemoryBound(to: UInt8.self),
                               count: deltaUnits * sizePerUnit)
                }
            }
            return out
        }
        let fullPools = position / 4
        let coarsePooledBytes = serializesCoarseMHPool ? ((position / 16) * poolBlkBytes) : 0
        let numUnits = isMultiHeadDirect ? 0 : (position / unitTok)
        var out = Data(capacity: fullIndexerStateBytes(position: position))
        for idx in leaders {
            let ls = layers[idx]
            appendPooledSlice(from: ls, startPool: 0, poolCount: fullPools, into: &out)
            if coarsePooledBytes > 0 {
                out.append(base.advanced(by: ls.pooledCoarseKeys.offset).assumingMemoryBound(to: UInt8.self),
                           count: coarsePooledBytes)
            }
            for p in openStart..<position {
                let row = p & (ringCap - 1)
                out.append(base.advanced(by: ls.kPending.offset + row * pendRowBytes).assumingMemoryBound(to: UInt8.self),
                           count: pendRowBytes)
            }
            if numUnits > 0 {
                out.append(base.advanced(by: ls.centroids.offset).assumingMemoryBound(to: UInt8.self),
                           count: numUnits * centPerUnit)
                out.append(base.advanced(by: ls.bucketMembers.offset).assumingMemoryBound(to: UInt8.self),
                           count: numUnits * memPerUnit)
                out.append(base.advanced(by: ls.bucketSizes.offset).assumingMemoryBound(to: UInt8.self),
                           count: numUnits * sizePerUnit)
            }
        }
        return out
    }

    private func restorePinnedBasePrefix(upTo baseAligned: Int) {
        guard let baseData = pinnedBaseData, baseAligned > 0, baseAligned <= pinnedBasePos512 else { return }
        let unitTok = clusterUnitTokens
        let poolBlkBytes = snapshotPooledBlockBytes
        let pendRowBytes = snapshotPendingRowBytes
        let centPerUnit = 64 * indexDim * 2
        let memPerUnit = clusterMemBytesPerUnit
        let sizePerUnit = clusterSizeBytesPerUnit
        let fullPos = pinnedBaseFullPosition
        let fullPools = fullPos / 4
        let copyPools = baseAligned / 4
        let fullPooledBytes = fullPools * poolBlkBytes
        let fullCoarseBytes = serializesCoarseMHPool ? ((fullPos / 16) * poolBlkBytes) : 0
        let copyCoarseBytes = serializesCoarseMHPool ? ((baseAligned / 16) * poolBlkBytes) : 0
        let fullPendingBytes = (fullPos % 4) * pendRowBytes
        let fullUnits = isMultiHeadDirect ? 0 : (fullPos / unitTok)
        let copyUnits = isMultiHeadDirect ? 0 : (baseAligned / unitTok)
        let base = region.pointer
        let leaders = activeSnapshotLeaderIndices
        withExtendedLifetime(region.buffer) {
            baseData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let rawBase = raw.baseAddress else { return }
                var src = 0
                for idx in leaders {
                    let ls = layers[idx]
                    restorePooledSlice(
                        into: ls, from: rawBase, srcOffset: src, serializedPools: fullPools,
                        sliceStartPool: 0, dstStartPool: 0, poolCount: copyPools)
                    src += fullPooledBytes
                    if copyCoarseBytes > 0 {
                        base.advanced(by: ls.pooledCoarseKeys.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: copyCoarseBytes)
                    }
                    src += fullCoarseBytes + fullPendingBytes
                    if copyUnits > 0 {
                        base.advanced(by: ls.centroids.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: copyUnits * centPerUnit)
                    }
                    src += fullUnits * centPerUnit
                    if copyUnits > 0 {
                        base.advanced(by: ls.bucketMembers.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: copyUnits * memPerUnit)
                    }
                    src += fullUnits * memPerUnit
                    if copyUnits > 0 {
                        base.advanced(by: ls.bucketSizes.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: copyUnits * sizePerUnit)
                    }
                    src += fullUnits * sizePerUnit
                }
            }
        }
        residentPos512 = baseAligned
    }

    private func syncCoarseWatermarks(for position: Int) {
        let macros = isEmeansCoarse ? (max(0, position) / clusterUnitTokens) : 0
        coarsePipeline?.setWatermarks(macros)
        if usesPolarMHKeys { resetMHCoarseWatermarks() }
    }

    /// Restores all layers' LSA indexer and coarse cluster state at `position`, or returns false on size mismatch.
    public func restoreIndexerState(_ data: Data, position: Int) -> Bool {
        let unitTok = clusterUnitTokens
        guard position >= 0, position / 4 <= maxBlocks, isMultiHeadDirect || (position / unitTok) <= maxSuperblocks else { return false }
        let poolBlkBytes = snapshotPooledBlockBytes
        let pendRowBytes = snapshotPendingRowBytes
        let centPerUnit = 64 * indexDim * 2
        let memPerUnit = clusterMemBytesPerUnit
        let sizePerUnit = clusterSizeBytesPerUnit
        let openStart = (position / 4) * 4
        let base = region.pointer
        let leaders = activeSnapshotLeaderIndices
        if data.count >= 16 {
            let (magic, baseAligned, hdrPos) = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> (UInt64, Int, Int) in
                (raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self),
                 Int(raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self)),
                 Int(raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self)))
            }
            if magic == Self.deltaMagic || magic == Self.polarDeltaMagic || magic == Self.mhPolarDeltaMagic {
                guard magic == activeDeltaMagic,
                      baseAligned == pinnedBasePos512, hdrPos == position, pinnedBaseData != nil,
                      data.count == deltaIndexerStateBytes(basePos512: baseAligned, position: position) else { return false }
                if residentPos512 < baseAligned {
                    restorePinnedBasePrefix(upTo: baseAligned)
                }
                let basePools = baseAligned / 4
                let deltaPools = (position / 4) - basePools
                let deltaPooledBytes = deltaPools * poolBlkBytes
                let startCoarseOff = serializesCoarseMHPool ? ((baseAligned / 16) * poolBlkBytes) : 0
                let deltaCoarseBytes = serializesCoarseMHPool ? (((position / 16) - (baseAligned / 16)) * poolBlkBytes) : 0
                let startUnits = baseAligned / unitTok
                let deltaUnits = isMultiHeadDirect ? 0 : ((position / unitTok) - startUnits)
                withExtendedLifetime(region.buffer) {
                    data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                        guard let rawBase = raw.baseAddress else { return }
                        var src = 16
                        for idx in leaders {
                            let ls = layers[idx]
                            restorePooledSlice(
                                into: ls, from: rawBase, srcOffset: src, serializedPools: deltaPools,
                                sliceStartPool: 0, dstStartPool: basePools, poolCount: deltaPools)
                            src += deltaPooledBytes
                            if deltaCoarseBytes > 0 {
                                base.advanced(by: ls.pooledCoarseKeys.offset + startCoarseOff)
                                    .copyMemory(from: rawBase.advanced(by: src), byteCount: deltaCoarseBytes)
                                src += deltaCoarseBytes
                            }
                            for p in openStart..<position {
                                let row = p & (ringCap - 1)
                                base.advanced(by: ls.kPending.offset + row * pendRowBytes)
                                    .copyMemory(from: rawBase.advanced(by: src), byteCount: pendRowBytes)
                                src += pendRowBytes
                            }
                            if deltaUnits > 0 {
                                base.advanced(by: ls.centroids.offset + startUnits * centPerUnit)
                                    .copyMemory(from: rawBase.advanced(by: src), byteCount: deltaUnits * centPerUnit)
                                src += deltaUnits * centPerUnit
                                base.advanced(by: ls.bucketMembers.offset + startUnits * memPerUnit)
                                    .copyMemory(from: rawBase.advanced(by: src), byteCount: deltaUnits * memPerUnit)
                                src += deltaUnits * memPerUnit
                                base.advanced(by: ls.bucketSizes.offset + startUnits * sizePerUnit)
                                    .copyMemory(from: rawBase.advanced(by: src), byteCount: deltaUnits * sizePerUnit)
                                src += deltaUnits * sizePerUnit
                            }
                        }
                    }
                }
                syncCoarseWatermarks(for: position)
                return true
            }
        }
        guard data.count == fullIndexerStateBytes(position: position) else { return false }
        if pinnedBasePos512 > 0 && position == pinnedBaseFullPosition && residentPos512 >= pinnedBasePos512 {
            let baseAligned = pinnedBasePos512
            let fullPools = position / 4
            let basePools = baseAligned / 4
            let tailPools = fullPools - basePools
            let fullPooledBytes = fullPools * poolBlkBytes
            let fullCoarseBytes = serializesCoarseMHPool ? ((position / 16) * poolBlkBytes) : 0
            let startCoarseOff = serializesCoarseMHPool ? ((baseAligned / 16) * poolBlkBytes) : 0
            let tailCoarseBytes = fullCoarseBytes - startCoarseOff
            let numUnits = isMultiHeadDirect ? 0 : (position / unitTok)
            let unitBytes = centPerUnit + memPerUnit + sizePerUnit
            let tailCopyNeeded = tailPools > 0 || tailCoarseBytes > 0 || openStart < position
            guard tailCopyNeeded else {
                syncCoarseWatermarks(for: position)
                return true
            }
            withExtendedLifetime(region.buffer) {
                data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    guard let rawBase = raw.baseAddress else { return }
                    var src = 0
                    for idx in leaders {
                        let ls = layers[idx]
                        restorePooledSlice(
                            into: ls, from: rawBase, srcOffset: src, serializedPools: fullPools,
                            sliceStartPool: basePools, dstStartPool: basePools, poolCount: tailPools)
                        src += fullPooledBytes
                        if tailCoarseBytes > 0 {
                            base.advanced(by: ls.pooledCoarseKeys.offset + startCoarseOff)
                                .copyMemory(from: rawBase.advanced(by: src + startCoarseOff), byteCount: tailCoarseBytes)
                        }
                        src += fullCoarseBytes
                        for p in openStart..<position {
                            let row = p & (ringCap - 1)
                            base.advanced(by: ls.kPending.offset + row * pendRowBytes)
                                .copyMemory(from: rawBase.advanced(by: src), byteCount: pendRowBytes)
                            src += pendRowBytes
                        }
                        src += numUnits * unitBytes
                    }
                }
            }
            syncCoarseWatermarks(for: position)
            return true
        }
        let fullPools = position / 4
        let pooledBytes = fullPools * poolBlkBytes
        let coarsePooledBytes = serializesCoarseMHPool ? ((position / 16) * poolBlkBytes) : 0
        let numUnits = isMultiHeadDirect ? 0 : (position / unitTok)
        withExtendedLifetime(region.buffer) {
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let rawBase = raw.baseAddress else { return }
                var src = 0
                for idx in leaders {
                    let ls = layers[idx]
                    restorePooledSlice(
                        into: ls, from: rawBase, srcOffset: src, serializedPools: fullPools,
                        sliceStartPool: 0, dstStartPool: 0, poolCount: fullPools)
                    src += pooledBytes
                    if coarsePooledBytes > 0 {
                        base.advanced(by: ls.pooledCoarseKeys.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: coarsePooledBytes)
                        src += coarsePooledBytes
                    }
                    for p in openStart..<position {
                        let row = p & (ringCap - 1)
                        base.advanced(by: ls.kPending.offset + row * pendRowBytes)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: pendRowBytes)
                        src += pendRowBytes
                    }
                    if numUnits > 0 {
                        base.advanced(by: ls.centroids.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: numUnits * centPerUnit)
                        src += numUnits * centPerUnit
                        base.advanced(by: ls.bucketMembers.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: numUnits * memPerUnit)
                        src += numUnits * memPerUnit
                        base.advanced(by: ls.bucketSizes.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: numUnits * sizePerUnit)
                        src += numUnits * sizePerUnit
                    }
                }
            }
        }
        if pinnedBasePos512 > 0 && position == pinnedBaseFullPosition {
            residentPos512 = pinnedBasePos512
        }
        syncCoarseWatermarks(for: position)
        return true
    }
}
