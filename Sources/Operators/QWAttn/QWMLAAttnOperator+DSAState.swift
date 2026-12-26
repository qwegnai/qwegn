// QWMLAAttnOperator+DSAState.swift — Snapshot/restore helpers for DSA indexer pools, KeyCompressor tail, and kPe rings.
import Foundation
import QWAlloc
import QWCore

extension QWMLAAttnOperator {
    internal func captureDSAIndexerState(position: Int) -> Data {
        let capLimit = max(maxBlocks, maxContext)
        precondition(position >= 0 && position <= capLimit)
        var out = Data(capacity: indexerStateBytes(position: position))
        let base = region.pointer
        for ls in layers {
            if ls.hasIndexer {
                let pRows = ls.hasKeyCompressor ? (position >> poolShift) : position
                if pRows > 0 {
                    out.append(base.advanced(by: ls.pooledKeys.offset).assumingMemoryBound(to: UInt8.self),
                               count: pRows * idxDim * 2)
                }
                if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                    let kp = 1 << poolShift
                    let open0 = (position / kp) * kp
                    for p in open0..<position {
                        let r = p & (ringCap - 1)
                        out.append(base.advanced(by: ls.kPending.offset + r * idxDim * 2).assumingMemoryBound(to: UInt8.self), count: idxDim * 2)
                        out.append(base.advanced(by: mp.offset + r * 12).assumingMemoryBound(to: UInt8.self), count: 12)
                    }
                }
            }
            if let kPe = ls.kPeCache {
                let peRows = ls.kPeRingCap > 0 ? min(position, ls.kPeRingCap) : position
                if peRows > 0 {
                    out.append(base.advanced(by: kPe.offset).assumingMemoryBound(to: UInt8.self),
                               count: peRows * ropeDim * 2)
                }
            }
        }
        return out
    }

    internal func restoreDSAIndexerState(_ data: Data, position: Int) -> Bool {
        let capLimit = max(maxBlocks, maxContext)
        guard position >= 0, position <= capLimit,
              data.count == indexerStateBytes(position: position) else { return false }
        let base = region.pointer
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let srcBase = raw.baseAddress else { return }
            var src = 0
            for ls in layers {
                if ls.hasIndexer {
                    let pRows = ls.hasKeyCompressor ? (position >> poolShift) : position
                    let pBytes = pRows * idxDim * 2
                    if pBytes > 0 {
                        base.advanced(by: ls.pooledKeys.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: pBytes)
                        src += pBytes
                    }
                    if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                        let kp = 1 << poolShift
                        let open0 = (position / kp) * kp
                        for p in open0..<position {
                            let r = p & (ringCap - 1)
                            base.advanced(by: ls.kPending.offset + r * idxDim * 2).copyMemory(from: srcBase.advanced(by: src), byteCount: idxDim * 2)
                            src += idxDim * 2
                            base.advanced(by: mp.offset + r * 12).copyMemory(from: srcBase.advanced(by: src), byteCount: 12)
                            src += 12
                        }
                    }
                }
                if let kPe = ls.kPeCache {
                    let peRows = ls.kPeRingCap > 0 ? min(position, ls.kPeRingCap) : position
                    let peBytes = peRows * ropeDim * 2
                    if peBytes > 0 {
                        base.advanced(by: kPe.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: peBytes)
                        src += peBytes
                    }
                }
            }
        }
        resetCoarseWatermarks()
        return true
    }

    internal func liveDSASessionStashBytes(trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Int {
        let idxStride = idxDim * 2
        let peStride = ropeDim * 2
        var total = 0
        for (i, ls) in layers.enumerated() {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            if ls.hasIndexer {
                let pRows = ls.hasKeyCompressor ? (pos >> poolShift) : pos
                total += pRows * idxStride
                if ls.hasKeyCompressor {
                    total += ringCap * (idxStride + 12)
                }
            }
            if ls.kPeCache != nil {
                let peRows = ls.kPeRingCap > 0 ? min(pos, ls.kPeRingCap) : pos
                total += peRows * peStride
            }
        }
        return total
    }

    internal func captureDSALiveSessionStash(trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Data {
        precondition(trunkPosition >= 0 && mtpPosition >= 0)
        let capLimit = max(maxBlocks, maxContext)
        var out = Data(capacity: liveDSASessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition))
        let base = region.pointer
        for (i, ls) in layers.enumerated() {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            precondition(pos <= capLimit)
            if ls.hasIndexer {
                let pRows = ls.hasKeyCompressor ? (pos >> poolShift) : pos
                if pRows > 0 {
                    out.append(base.advanced(by: ls.pooledKeys.offset).assumingMemoryBound(to: UInt8.self), count: pRows * idxDim * 2)
                }
                if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                    out.append(base.advanced(by: ls.kPending.offset).assumingMemoryBound(to: UInt8.self), count: ringCap * idxDim * 2)
                    out.append(base.advanced(by: mp.offset).assumingMemoryBound(to: UInt8.self), count: ringCap * 12)
                }
            }
            if let kPe = ls.kPeCache {
                let peRows = ls.kPeRingCap > 0 ? min(pos, ls.kPeRingCap) : pos
                if peRows > 0 {
                    out.append(base.advanced(by: kPe.offset).assumingMemoryBound(to: UInt8.self), count: peRows * ropeDim * 2)
                }
            }
        }
        return out
    }

    internal func restoreDSALiveSessionStash(_ data: Data, trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Bool {
        let capLimit = max(maxBlocks, maxContext)
        guard trunkPosition >= 0, mtpPosition >= 0,
              data.count == liveDSASessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition) else {
            return false
        }
        for (i, ls) in layers.enumerated() {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            let limit = ls.hasKeyCompressor ? capLimit : (ls.hasIndexer ? maxBlocks : capLimit)
            if pos > limit { return false }
        }
        let base = region.pointer
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let srcBase = raw.baseAddress else { return }
            var src = 0
            for (i, ls) in layers.enumerated() {
                let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
                if ls.hasIndexer {
                    let pRows = ls.hasKeyCompressor ? (pos >> poolShift) : pos
                    let pBytes = pRows * idxDim * 2
                    if pBytes > 0 {
                        base.advanced(by: ls.pooledKeys.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: pBytes)
                        src += pBytes
                    }
                    if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                        let kBytes = ringCap * idxDim * 2
                        base.advanced(by: ls.kPending.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: kBytes)
                        src += kBytes
                        base.advanced(by: mp.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: ringCap * 12)
                        src += ringCap * 12
                    }
                }
                if let kPe = ls.kPeCache {
                    let peRows = ls.kPeRingCap > 0 ? min(pos, ls.kPeRingCap) : pos
                    let peBytes = peRows * ropeDim * 2
                    if peBytes > 0 {
                        base.advanced(by: kPe.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: peBytes)
                        src += peBytes
                    }
                }
            }
        }
        resetCoarseWatermarks()
        return true
    }
}
