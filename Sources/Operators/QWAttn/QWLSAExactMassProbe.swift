// QWLSAExactMassProbe.swift — Opt-in exact-vs-ULSA softmax mass retention (1 - eps)
// and KL/JSD diagnostic probe (`QW_LSA_MASS_PROBE=1`) across GQA, QSA, MLA-DSA, and Sink-Rel.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWKV

/// Opt-in exact-vs-sparse attention softmax mass retention (`1 - eps`) and divergence probe.
public enum QWLSAExactMassProbe {
    public struct HeadMetrics: Sendable, Equatable {
        public let massRetention: Double
        public let reverseKL: Double
        public let jsd: Double
        public let top1Hit: Bool
        public let top10Recall: Double
        public let maxExactLogit: Float
        public let maxSelectedLogit: Float
        public let selectedCount: Int
        public let totalCount: Int
    }

    public struct LayerSummary: Sendable, Equatable {
        public let arch: String
        public let layerIndex: Int
        public let pos: Int
        public let nKeys: Int
        public let selectedKeys: Int
        public let heads: [HeadMetrics]
        public let meanMassRetention: Double
        public let minHeadMassRetention: Double
        public let meanReverseKL: Double
        public let meanJSD: Double
        public let top1HitRate: Double
        public let meanTop10Recall: Double
        public let meanLogitGap: Double
    }

    /// Streaming single-pass online softmax + top-10 accumulator (O(1) memory for 1M-4M+ keys).
    public struct OnlineHeadAccumulator: Sendable {
        var maxExact: Float = -.greatestFiniteMagnitude
        var maxSelected: Float = -.greatestFiniteMagnitude
        var lExact: Double = 0.0
        var lSelected: Double = 0.0
        var totalCount: Int = 0
        var selectedCount: Int = 0
        var top10: [(score: Float, selected: Bool)] = []

        public init() {
            top10.reserveCapacity(11)
        }

        public mutating func add(score: Float, selected: Bool) {
            guard score.isFinite else { return }
            totalCount += 1
            if selected {
                selectedCount += 1
                if score > maxSelected { maxSelected = score }
            }
            if score > maxExact {
                let scale = lExact > 0.0 ? Foundation.exp(Double(maxExact) - Double(score)) : 0.0
                lExact = lExact * scale + 1.0
                lSelected = lSelected * scale + (selected ? 1.0 : 0.0)
                maxExact = score
            } else {
                let w = Foundation.exp(Double(score) - Double(maxExact))
                lExact += w
                if selected { lSelected += w }
            }
            insertTop10(score: score, selected: selected)
        }

        mutating func merge(_ other: OnlineHeadAccumulator) {
            guard other.totalCount > 0 else { return }
            if totalCount == 0 {
                self = other
                return
            }
            let mNew = max(maxExact, other.maxExact)
            let cA = Foundation.exp(Double(maxExact) - Double(mNew))
            let cB = Foundation.exp(Double(other.maxExact) - Double(mNew))
            lExact = lExact * cA + other.lExact * cB
            lSelected = lSelected * cA + other.lSelected * cB
            maxExact = mNew
            maxSelected = max(maxSelected, other.maxSelected)
            totalCount += other.totalCount
            selectedCount += other.selectedCount
            for item in other.top10 {
                insertTop10(score: item.score, selected: item.selected)
            }
        }

        private mutating func insertTop10(score: Float, selected: Bool) {
            if top10.count < 10 {
                top10.append((score, selected))
                top10.sort { $0.score > $1.score }
            } else if score > top10[9].score {
                top10[9] = (score, selected)
                var idx = 9
                while idx > 0 && top10[idx].score > top10[idx - 1].score {
                    top10.swapAt(idx, idx - 1)
                    idx -= 1
                }
            }
        }

        public func finalize(sinkLogit: Float? = nil) -> HeadMetrics {
            var acc = self
            if let sk = sinkLogit, sk.isFinite {
                if sk > acc.maxExact {
                    let scale = acc.lExact > 0.0 ? Foundation.exp(Double(acc.maxExact - sk)) : 0.0
                    acc.lExact = acc.lExact * scale + 1.0
                    acc.lSelected = acc.lSelected * scale + 1.0
                    acc.maxExact = sk
                } else {
                    let w = Foundation.exp(Double(sk - acc.maxExact))
                    acc.lExact += w
                    acc.lSelected += w
                }
            }
            let r = acc.lExact > 0.0 ? min(1.0, max(0.0, acc.lSelected / acc.lExact)) : 0.0
            let revKL = -Foundation.log(max(r, 1e-30))
            let rLogR = r > 0.0 ? r * Foundation.log(r) : 0.0
            let jsd = max(0.0, Foundation.log(2.0) + 0.5 * (rLogR - (1.0 + r) * Foundation.log(1.0 + r)))
            let top1Hit = acc.top10.first?.selected ?? false
            let kTop = max(1, acc.top10.count)
            let top10Hits = acc.top10.reduce(0) { $0 + ($1.selected ? 1 : 0) }
            return HeadMetrics(
                massRetention: r,
                reverseKL: revKL,
                jsd: jsd,
                top1Hit: top1Hit,
                top10Recall: Double(top10Hits) / Double(kTop),
                maxExactLogit: acc.maxExact,
                maxSelectedLogit: acc.maxSelected,
                selectedCount: acc.selectedCount,
                totalCount: acc.totalCount
            )
        }
    }

    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["QW_LSA_MASS_PROBE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return raw == "1" || raw == "true"
    }()

    private static let explicitLayers: Set<Int>? = {
        guard let raw = ProcessInfo.processInfo.environment["QW_LSA_MASS_PROBE_LAYERS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        var out = Set<Int>()
        for part in raw.split(separator: ",") {
            if let v = Int(part.trimmingCharacters(in: .whitespaces)) { out.insert(v) }
        }
        return out.isEmpty ? nil : out
    }()

    struct UncheckedRawPtr: @unchecked Sendable {
        let raw: UnsafeRawPointer
    }

    final class MergedAccBox: @unchecked Sendable {
        private let lock = NSLock()
        private var accs: [OnlineHeadAccumulator]
        init(heads: Int) {
            self.accs = [OnlineHeadAccumulator](repeating: OnlineHeadAccumulator(), count: heads)
        }
        func merge(_ local: [OnlineHeadAccumulator]) {
            lock.withLock {
                for h in 0..<accs.count { accs[h].merge(local[h]) }
            }
        }
        func snapshot() -> [OnlineHeadAccumulator] {
            lock.withLock { accs }
        }
    }

    private final class ProbeGuard: @unchecked Sendable {
        let lock = NSLock()
        var seen: Set<String> = []
    }
    private static let probeGuard = ProbeGuard()

    /// Returns true once per `(arch, layerIndex, pos)` for selected probe layers when enabled.
    public static func shouldProbe(arch: String, layerIndex: Int, totalLayers: Int, pos: Int) -> Bool {
        guard isEnabled, pos >= 2048 else { return false }
        if let explicit = explicitLayers {
            guard explicit.contains(layerIndex) else { return false }
        } else {
            let mid = totalLayers / 2
            let last = max(0, totalLayers - 1)
            guard layerIndex == 0 || layerIndex == mid || layerIndex == last else { return false }
        }
        let key = "\(arch):\(layerIndex):\(pos)"
        return probeGuard.lock.withLock {
            probeGuard.seen.insert(key).inserted
        }
    }

    /// Pure reference evaluator over dense logits and boolean selection mask.
    public static func summarize(
        logits: [Float],
        selectedMask: [Bool],
        sinkLogit: Float? = nil
    ) -> HeadMetrics {
        precondition(logits.count == selectedMask.count)
        var acc = OnlineHeadAccumulator()
        for i in 0..<logits.count {
            acc.add(score: logits[i], selected: selectedMask[i])
        }
        return acc.finalize(sinkLogit: sinkLogit)
    }

    public static func aggregate(
        arch: String,
        layerIndex: Int,
        pos: Int,
        nKeys: Int,
        selectedKeys: Int,
        heads: [HeadMetrics]
    ) -> LayerSummary {
        let n = Double(max(1, heads.count))
        let meanR = heads.reduce(0.0) { $0 + $1.massRetention } / n
        let minR = heads.map(\.massRetention).min() ?? 0.0
        let meanKL = heads.reduce(0.0) { $0 + $1.reverseKL } / n
        let meanJSD = heads.reduce(0.0) { $0 + $1.jsd } / n
        let top1Rate = Double(heads.filter(\.top1Hit).count) / n
        let meanTop10 = heads.reduce(0.0) { $0 + $1.top10Recall } / n
        let meanGap = heads.reduce(0.0) { acc, h in
            let g = Double(max(Float(0), h.maxExactLogit - h.maxSelectedLogit))
            return acc + (g.isFinite ? g : 0.0)
        } / n
        return LayerSummary(
            arch: arch, layerIndex: layerIndex, pos: pos, nKeys: nKeys,
            selectedKeys: selectedKeys, heads: heads,
            meanMassRetention: meanR, minHeadMassRetention: minR,
            meanReverseKL: meanKL, meanJSD: meanJSD,
            top1HitRate: top1Rate, meanTop10Recall: meanTop10, meanLogitGap: meanGap
        )
    }

    public static func emit(_ s: LayerSummary) {
        let line = String(
            format: "[qw-lsa-mass] {\"arch\":\"%@\",\"layer\":%d,\"pos\":%d,\"n_keys\":%d,\"selected_keys\":%d,\"mean_mass_retention\":%.6f,\"min_head_mass_retention\":%.6f,\"mean_reverse_kl\":%.6f,\"mean_jsd\":%.6f,\"top1_hit_rate\":%.4f,\"mean_top10_recall\":%.4f,\"mean_logit_gap\":%.4f}\n",
            s.arch, s.layerIndex, s.pos, s.nKeys, s.selectedKeys,
            s.meanMassRetention, s.minHeadMassRetention,
            s.meanReverseKL, s.meanJSD,
            s.top1HitRate, s.meanTop10Recall, s.meanLogitGap
        )
        FileHandle.standardError.write(Data(line.utf8))
    }

    @inline(__always)
    static func bf16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    static func buildSelectedMaskFromBlocks(
        blockList: QWTensorValue,
        blockCount: Int,
        blockSize: Int,
        totalKeys: Int,
        includeTailStart: Int
    ) -> (mask: [UInt8], selectedKeys: Int) {
        var mask = [UInt8](repeating: 0, count: totalKeys)
        let bPtr = blockList.region.pointer.advanced(by: blockList.offset).assumingMemoryBound(to: Int32.self)
        var sel = 0
        withExtendedLifetime(blockList.region.buffer) {
            for i in 0..<blockCount {
                let blk = Int(bPtr[i])
                guard blk >= 0 else { continue }
                let lo = blk * blockSize
                let hi = min(totalKeys, lo + blockSize)
                if lo < hi {
                    for j in lo..<hi where mask[j] == 0 {
                        mask[j] = 1
                        sel += 1
                    }
                }
            }
        }
        if includeTailStart < totalKeys {
            for j in max(0, includeTailStart)..<totalKeys where mask[j] == 0 {
                mask[j] = 1
                sel += 1
            }
        }
        return (mask, sel)
    }

    private static func readPagedGQAKey(
        poolBase: UnsafeRawPointer,
        pageID: Int,
        rowInPage: Int,
        pageBytes: Int,
        kvh: Int,
        nKV: Int,
        headDim: Int,
        mode: QWKVMode,
        into dst: inout [Float]
    ) {
        let pBase = poolBase.advanced(by: pageID * pageBytes)
        switch mode {
        case .f16:
            let rowOff = (rowInPage * nKV + kvh) * headDim
            let ptr = pBase.assumingMemoryBound(to: Float16.self).advanced(by: rowOff)
            for d in 0..<headDim { dst[d] = Float(ptr[d]) }
        case .q8:
            let payBytes = 256 * nKV * headDim
            let scPtr = pBase.advanced(by: payBytes + (rowInPage * nKV + kvh) * 2)
                .assumingMemoryBound(to: Float16.self)
            let sc = Float(scPtr.pointee)
            let qPtr = pBase.advanced(by: (rowInPage * nKV + kvh) * headDim)
                .assumingMemoryBound(to: Int8.self)
            for d in 0..<headDim { dst[d] = Float(qPtr[d]) * sc }
        case .q4:
            let row4 = nKV * (headDim / 2)
            let payBytes = 256 * row4
            let grpsPerHead = (headDim + 127) / 128
            let growBytes = nKV * grpsPerHead * 4
            let hBase = pBase.advanced(by: payBytes + rowInPage * growBytes + kvh * grpsPerHead * 4)
                .assumingMemoryBound(to: Float16.self)
            let qPtr = pBase.advanced(by: rowInPage * row4 + kvh * (headDim / 2))
                .assumingMemoryBound(to: UInt8.self)
            for g in 0..<grpsPerHead {
                let sc = Float(hBase[g * 2])
                let mn = Float(hBase[g * 2 + 1])
                let d0 = g * 128
                let d1 = min(headDim, d0 + 128)
                var d = d0
                while d < d1 {
                    let b = qPtr[d >> 1]
                    dst[d] = Float(b & 0x0F) * sc + mn
                    if d + 1 < d1 { dst[d + 1] = Float(b >> 4) * sc + mn }
                    d += 2
                }
            }
        }
    }

    /// Probes exact vs ULSA softmax mass retention on GQA paged KV decode (`Qwen3.6`, `Qwen3.8`).
    public static func probeGQA(
        layerIndex: Int,
        pos: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        qStrideUnits: Int,
        qgate: QWTensorValue,
        kView: QWKVLayerView,
        knew: QWTensorValue,
        blockList: QWTensorValue,
        blockCount: QWTensorValue
    ) {
        let totalKeys = pos + 1
        let completeBlocks = totalKeys / 4
        let rawCount = blockCount.region.pointer.advanced(by: blockCount.offset)
            .assumingMemoryBound(to: UInt32.self).pointee
        let uCount = min(Int(rawCount), completeBlocks)
        let (mask, selKeys) = buildSelectedMaskFromBlocks(
            blockList: blockList, blockCount: uCount, blockSize: 4,
            totalKeys: totalKeys, includeTailStart: completeBlocks * 4
        )
        let scale = 1.0 / Float(headDim).squareRoot()
        let gqa = max(1, qHeads / max(1, kvHeads))
        var qHost = [Float](repeating: 0, count: qHeads * headDim)
        let qPtr = qgate.region.pointer.advanced(by: qgate.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(qgate.region.buffer) {
            for h in 0..<qHeads {
                let src = qPtr.advanced(by: h * qStrideUnits * headDim)
                let dstOff = h * headDim
                for d in 0..<headDim { qHost[dstOff + d] = Float(src[d]) * scale }
            }
        }
        var kNewHost = [Float](repeating: 0, count: kvHeads * headDim)
        let knPtr = knew.region.pointer.advanced(by: knew.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(knew.region.buffer) {
            for i in 0..<(kvHeads * headDim) { kNewHost[i] = Float(knPtr[i]) }
        }
        let nPages = (totalKeys + 255) / 256
        var kTabHost = [Int32](repeating: 0, count: nPages)
        let ktPtr = kView.table.region.pointer.advanced(by: kView.table.offset).assumingMemoryBound(to: Int32.self)
        withExtendedLifetime(kView.table.region.buffer) {
            for i in 0..<nPages { kTabHost[i] = ktPtr[i] }
        }
        let shards = min(16, max(1, totalKeys / 4096))
        let chunk = (totalKeys + shards - 1) / shards
        let mergedBox = MergedAccBox(heads: qHeads)
        let poolPtr = UncheckedRawPtr(raw: kView.pool.pointer)
        let qSnap = qHost
        let kNewSnap = kNewHost
        let kTabSnap = kTabHost
        let pageBytes = kView.pageBytes
        let mode = kView.mode
        withExtendedLifetime(kView.pool.buffer) {
            DispatchQueue.concurrentPerform(iterations: shards) { s in
                let lo = s * chunk
                let hi = min(totalKeys, lo + chunk)
                guard lo < hi else { return }
                var local = [OnlineHeadAccumulator](repeating: OnlineHeadAccumulator(), count: qHeads)
                var kVec = [Float](repeating: 0, count: headDim)
                for j in lo..<hi {
                    let isSel = mask[j] != 0
                    let pg = Int(kTabSnap[j >> 8])
                    let rip = j & 255
                    for kvh in 0..<kvHeads {
                        if j == pos {
                            let off = kvh * headDim
                            for d in 0..<headDim { kVec[d] = kNewSnap[off + d] }
                        } else {
                            readPagedGQAKey(
                                poolBase: poolPtr.raw, pageID: pg, rowInPage: rip, pageBytes: pageBytes,
                                kvh: kvh, nKV: kvHeads, headDim: headDim, mode: mode, into: &kVec
                            )
                        }
                        let h0 = kvh * gqa
                        for g in 0..<gqa {
                            let h = h0 + g
                            let qOff = h * headDim
                            var dot: Float = 0
                            for d in 0..<headDim { dot += qSnap[qOff + d] * kVec[d] }
                            local[h].add(score: dot, selected: isSel)
                        }
                    }
                }
                mergedBox.merge(local)
            }
        }
        let metrics = mergedBox.snapshot().map { $0.finalize() }
        emit(aggregate(arch: "gqa", layerIndex: layerIndex, pos: pos, nKeys: totalKeys, selectedKeys: selKeys, heads: metrics))
    }

    private static func readContiguousQSAKey(
        kBase: UnsafeRawPointer,
        kMetaBase: UnsafeRawPointer,
        seg: Int,
        headDim: Int,
        kvModeRaw: Int,
        into dst: inout [Float]
    ) {
        if kvModeRaw == 0 {
            let p = kBase.assumingMemoryBound(to: Float.self).advanced(by: seg * headDim)
            for d in 0..<headDim { dst[d] = p[d] }
        } else if kvModeRaw == 1 {
            let p = kBase.assumingMemoryBound(to: Float16.self).advanced(by: seg * headDim)
            for d in 0..<headDim { dst[d] = Float(p[d]) }
        } else if kvModeRaw == 2 {
            let sc = Float(kMetaBase.assumingMemoryBound(to: Float16.self)[seg])
            let p = kBase.assumingMemoryBound(to: Int8.self).advanced(by: seg * headDim)
            for d in 0..<headDim { dst[d] = Float(p[d]) * sc }
        } else {
            let mPtr = kMetaBase.assumingMemoryBound(to: Float16.self).advanced(by: seg * 4)
            let p = kBase.assumingMemoryBound(to: UInt8.self).advanced(by: seg * (headDim / 2))
            for g in 0..<2 {
                let sc = Float(mPtr[g * 2])
                let mn = Float(mPtr[g * 2 + 1])
                let d0 = g * 128
                let d1 = min(headDim, d0 + 128)
                var d = d0
                while d < d1 {
                    let b = p[d >> 1]
                    dst[d] = Float(b & 0x0F) * sc + mn
                    if d + 1 < d1 { dst[d + 1] = Float(b >> 4) * sc + mn }
                    d += 2
                }
            }
        }
    }

    /// Probes exact vs QSA+e-means softmax mass retention on contiguous QSA decode (`Qwen4`).
    public static func probeQSA(
        layerIndex: Int,
        pos: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        compress: Int,
        blockTopK: Int,
        kvModeRaw: Int,
        q: QWTensorValue,
        k: QWTensorValue,
        kMeta: QWTensorValue,
        list: QWTensorValue
    ) {
        let totalKeys = pos + 1
        let complete = totalKeys / compress
        let nsel = min(blockTopK, complete)
        let (mask, selKeys) = buildSelectedMaskFromBlocks(
            blockList: list, blockCount: nsel, blockSize: compress,
            totalKeys: totalKeys, includeTailStart: complete * compress
        )
        let scale = 1.0 / Float(headDim).squareRoot()
        let gqa = max(1, qHeads / max(1, kvHeads))
        var qHost = [Float](repeating: 0, count: qHeads * headDim)
        let qPtr = q.region.pointer.advanced(by: q.offset).assumingMemoryBound(to: Float.self)
        withExtendedLifetime(q.region.buffer) {
            for i in 0..<(qHeads * headDim) { qHost[i] = qPtr[i] * scale }
        }
        let shards = min(16, max(1, totalKeys / 4096))
        let chunk = (totalKeys + shards - 1) / shards
        let mergedBox = MergedAccBox(heads: qHeads)
        let qSnap = qHost
        let kPtr = UncheckedRawPtr(raw: k.region.pointer.advanced(by: k.offset))
        let mPtr = UncheckedRawPtr(raw: kMeta.region.pointer.advanced(by: kMeta.offset))
        withExtendedLifetime((k.region.buffer, kMeta.region.buffer)) {
            DispatchQueue.concurrentPerform(iterations: shards) { s in
                let lo = s * chunk
                let hi = min(totalKeys, lo + chunk)
                guard lo < hi else { return }
                var local = [OnlineHeadAccumulator](repeating: OnlineHeadAccumulator(), count: qHeads)
                var kVec = [Float](repeating: 0, count: headDim)
                for j in lo..<hi {
                    let isSel = mask[j] != 0
                    for kvh in 0..<kvHeads {
                        readContiguousQSAKey(
                            kBase: kPtr.raw, kMetaBase: mPtr.raw, seg: j * kvHeads + kvh,
                            headDim: headDim, kvModeRaw: kvModeRaw, into: &kVec
                        )
                        let h0 = kvh * gqa
                        for g in 0..<gqa {
                            let h = h0 + g
                            let qOff = h * headDim
                            var dot: Float = 0
                            for d in 0..<headDim { dot += qSnap[qOff + d] * kVec[d] }
                            local[h].add(score: dot, selected: isSel)
                        }
                    }
                }
                mergedBox.merge(local)
            }
        }
        let metrics = mergedBox.snapshot().map { $0.finalize() }
        emit(aggregate(arch: "qsa", layerIndex: layerIndex, pos: pos, nKeys: totalKeys, selectedKeys: selKeys, heads: metrics))
    }
}
