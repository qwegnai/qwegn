// FNPrefixWarmStore.swift — Thin adapter around QWSlotPinnedLRUStore for FlashNext prefix cache entries.
// Unifies the warm RAM tier with QWEngine's prefix cache store.

import Foundation
import QWCore
import QWAttn

public typealias FNPrefixCacheTier = QWPrefixCacheTier
public typealias FNPrefixCacheTiers = QWPrefixCacheTiers

/// The prefix cache's warm tier: backed by the unified `QWSlotPinnedLRUStore`.
public final class FNPrefixWarmStore: @unchecked Sendable {
    public static let defaultMaxSlots = QWSlotPinnedLRUStore<String, Data>.defaultMaxSlots
    public static var maxSlots: Int { defaultMaxSlots }
    public static let rootPrefixTokenCount = QWSlotPinnedLRUStore<String, Data>.defaultRootPrefixTokenCount

    let core: QWSlotPinnedLRUStore<String, Data>
    private let metaLock = NSLock()
    private var recurrentOnlyKeys: Set<String> = []
    private var noLogitsKeys: Set<String> = []
    private var knownDFlashMarkers: Set<String> = []
    public var onEvict: ((Int, Int) -> Void)?
    public var onEvictBlob: ((String, Data, Int) -> Void)?

    public init(
        byteLimit: Int,
        maxSlots: Int = FNPrefixWarmStore.defaultMaxSlots,
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        let store = QWSlotPinnedLRUStore<String, Data>(
            byteLimit: byteLimit,
            maxSlots: maxSlots,
            rootPrefixTokenCount: Self.rootPrefixTokenCount,
            nowProvider: nowProvider
        )
        self.core = store
        store.onRemove = { [weak self] key in
            self?.metaLock.withLock {
                _ = self?.recurrentOnlyKeys.remove(key)
                _ = self?.noLogitsKeys.remove(key)
            }
        }
        store.onEvict = { [weak self] key, entry in
            guard entry.charge > 0 else { return }
            self?.onEvictBlob?(key, entry.value, entry.tokenCount)
            self?.onEvict?(entry.tokenCount, entry.charge)
        }
    }

    public var maxSlots: Int { core.maxSlots }
    public var byteLimit: Int { core.byteLimit }
    public var isEnabled: Bool { core.isEnabled }
    public var state: (entries: Int, bytes: Int) { core.state }

    public func ensureByteLimit(atLeast minimumBytes: Int) {
        core.ensureByteLimit(atLeast: minimumBytes)
    }

    public func removeSharedBaseEntries() {
        core.removeSharedBaseEntries()
    }

    public var hasSharedBase: Bool { core.hasSharedBase }

    public func canHold(bytes: Int) -> Bool {
        core.canHoldIncludingShared(bytes: bytes)
    }

    public func isSharedBaseEntry(_ name: String) -> Bool {
        core.isSharedBaseKey(name)
    }

    /// Strips drafter-specific tags from `dflashMarker` while preserving structural KV mode suffixes (`mzf_polar`).
    public static func slotRootMarker(of dflashMarker: String?) -> String? {
        guard let marker = dflashMarker, !marker.isEmpty else { return nil }
        if marker == "mzf_polar" || marker.hasSuffix("+mzf_polar") {
            return "mzf_polar"
        }
        return nil
    }

    public static func rootHash(history: [Int64], kvMode: FNKVStorageMode, hasMTP: Bool,
                                dflashMarker: String? = nil) -> UInt64 {
        let n = min(rootPrefixTokenCount, history.count)
        return QWHyperStreamRuntime.fnPrefixHash(
            tokens: history.prefix(n), kvMode: kvMode,
            hasMTP: hasMTP, dflashMarker: slotRootMarker(of: dflashMarker)
        )
    }

    public func sharedBranchPrefixLength(for history: [Int64]) -> Int? {
        core.sharedBranchPrefixLength(for: history)
    }

    private static func matchesEntry(
        name: String, count: Int, history: [Int64], kvMode: FNKVStorageMode, hasMTP: Bool, dflashMarker: String?
    ) -> Bool {
        let expected = QWHyperStreamRuntime.fnPrefixHash(tokens: history.prefix(count), kvMode: kvMode,
                                                hasMTP: hasMTP, dflashMarker: dflashMarker)
        return Self.hash(in: name) == String(format: "%016llx", expected)
    }

    private func recordAndCompatibleSlotMarkers(for dflashMarker: String?) -> [String?] {
        let base = Self.slotRootMarker(of: dflashMarker)
        if let df = dflashMarker, df != base {
            _ = metaLock.withLock { knownDFlashMarkers.insert(df) }
            return [df, base]
        }
        let known = metaLock.withLock {
            knownDFlashMarkers.filter { Self.slotRootMarker(of: $0) == base }.sorted()
        }
        return [base] + known.map { Optional($0) }
    }

    public func resolveSlot(rootHash: UInt64, history: [Int64], kvMode: FNKVStorageMode,
                            hasMTP: Bool, dflashMarker: String? = nil) -> Int {
        let candidateMarkers = recordAndCompatibleSlotMarkers(for: dflashMarker)
        return core.resolveSlot(rootHash: rootHash, history: history) { name, count in
            candidateMarkers.contains { marker in
                Self.matchesEntry(name: name, count: count, history: history,
                                  kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker)
            }
        }
    }

    public func prepareSlotForStore(
        slot: Int,
        rootHash: UInt64,
        history: [Int64],
        incomingBytes: Int,
        kvMode: FNKVStorageMode,
        hasMTP: Bool,
        dflashMarker: String? = nil
    ) {
        let candidateMarkers = recordAndCompatibleSlotMarkers(for: dflashMarker)
        core.prepareSlotForStore(
            slot: slot, history: history, incomingBytes: incomingBytes, allowSameTurnTailBase: false
        ) { name, count in
            candidateMarkers.contains { marker in
                Self.matchesEntry(name: name, count: count, history: history,
                                  kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker)
            }
        }
    }

    @discardableResult
    public func evictIdleEntries(olderThan cutoff: Date) -> Int {
        core.evictIdleEntries(olderThan: cutoff)
    }

    public func forget(name: String) {
        core.forget(name)
    }

    public func makeRoom(for incomingBytes: Int, activeSlot: Int? = nil) {
        core.makeRoom(for: incomingBytes, activeSlot: activeSlot)
    }

    public static func isPrefixAncestor(
        name: String, history: [Int64], kvMode: FNKVStorageMode, hasMTP: Bool, dflashMarker: String?
    ) -> Bool {
        guard let count = tokenCount(in: name), count > 0, count < history.count else { return false }
        return matchesEntry(name: name, count: count, history: history, kvMode: kvMode,
                            hasMTP: hasMTP, dflashMarker: dflashMarker)
    }

    public func store(name: String, blob: Data, slot: Int? = nil, rootHash: UInt64? = nil,
                      history: [Int64]? = nil, isSharedBase: Bool = false,
                      isBranchCheckpoint: Bool = false,
                      protectingBranch: (String) -> Bool = { _ in false }) {
        guard core.isEnabled else { return }
        guard blob.count <= core.byteLimit else { return }
        let tokCount = Self.tokenCount(in: name) ?? (history?.count ?? 0)
        let stored = core.store(
            key: name,
            value: blob,
            charge: blob.count,
            tokenCount: tokCount,
            allowsSuffix: true,
            slot: slot,
            rootHash: rootHash,
            history: history,
            isSharedBase: isSharedBase,
            isBranchCheckpoint: isBranchCheckpoint,
            protectingBranch: protectingBranch
        )
        if stored { recordBlobKind(name: name, blob: blob) }
    }

    public func storeWithSlotPinning(
        name: String,
        blob: Data,
        history: [Int64],
        kvMode: FNKVStorageMode,
        hasMTP: Bool,
        dflashMarker: String? = nil,
        isSharedBase: Bool = false
    ) -> Bool {
        guard core.isEnabled, blob.count <= core.byteLimit else { return false }
        let rHash = Self.rootHash(history: history, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: dflashMarker)
        let candidateMarkers = recordAndCompatibleSlotMarkers(for: dflashMarker)
        let tokCount = Self.tokenCount(in: name) ?? history.count
        let stored = QWTwoTierPrefixCache.storeWithSlotPinning(
            in: core,
            key: name,
            value: blob,
            charge: blob.count,
            tokenCount: tokCount,
            allowsSuffix: true,
            rootHash: rHash,
            history: history,
            isSharedBase: isSharedBase,
            allowSameTurnTailBase: false
        ) { candName, candCount in
            candidateMarkers.contains { marker in
                Self.matchesEntry(
                    name: candName, count: candCount, history: history,
                    kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker
                )
            }
        }
        if stored { recordBlobKind(name: name, blob: blob) }
        return stored
    }

    public func blob(name: String, touchOnHit: Bool = true) -> Data? {
        core.value(for: name, touchOnHit: touchOnHit)?.value
    }

    public func contains(name: String) -> Bool {
        core.contains(name)
    }

    /// Returns all matching prefix candidates ordered longest-first so callers can fall back
    /// when a recurrent-only checkpoint lacks a surviving KV donor.
    public func orderedPrefixCandidates(
        history: [Int64],
        rawHistory: [Int64],
        kvMode: FNKVStorageMode,
        hasMTP: Bool,
        dflashMarker: String? = nil
    ) -> [(name: String, hit: QWTwoTierPrefixCache.WarmLookupHit<Data>)] {
        let snap = core.snapshotOrderedEntries()
        let queryRootHash: UInt64? = history.count >= Self.rootPrefixTokenCount
            ? Self.rootHash(history: history, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: dflashMarker)
            : nil
        let isSalted = rawHistory.first != history.first
        var matches: [(name: String, count: Int, isSharedFallback: Bool)] = []
        for (name, entry) in snap.entries {
            guard entry.allowsSuffix, entry.tokenCount > 0, entry.tokenCount < history.count else { continue }
            let rootMismatch = entry.tokenCount >= core.rootPrefixTokenCount
                && queryRootHash != nil && entry.rootHash != nil && queryRootHash != entry.rootHash
            if !rootMismatch && Self.matchesEntry(
                name: name, count: entry.tokenCount, history: history,
                kvMode: kvMode, hasMTP: hasMTP, dflashMarker: dflashMarker
            ) {
                matches.append((name, entry.tokenCount, false))
            } else if isSalted, snap.sharedBaseKeys.contains(name), Self.matchesEntry(
                name: name, count: entry.tokenCount, history: rawHistory,
                kvMode: kvMode, hasMTP: hasMTP, dflashMarker: dflashMarker
            ) {
                matches.append((name, entry.tokenCount, true))
            }
        }
        matches.sort { $0.count > $1.count }
        var out: [(name: String, hit: QWTwoTierPrefixCache.WarmLookupHit<Data>)] = []
        out.reserveCapacity(matches.count)
        for m in matches {
            if let entry = core.value(for: m.name, touchOnHit: false) {
                out.append((m.name, QWTwoTierPrefixCache.WarmLookupHit(
                    value: entry.value, matchedTokens: m.count, isUnsaltedSharedBase: m.isSharedFallback
                )))
            }
        }
        return out
    }

    public func touch(name: String) {
        _ = core.value(for: name, touchOnHit: true)
    }

    /// Returns stored non-recurrent `(name, blob)` entries with `tokenCount >= minTokens` ordered shortest-first for KV slicing.
    public func fullCandidates(minTokens: Int, rootHash: UInt64? = nil) -> [(name: String, blob: Data)] {
        let snap = core.snapshotOrderedEntries()
        let recurrentSet = metaLock.withLock { recurrentOnlyKeys }
        return snap.entries
            .filter { key, entry in
                guard entry.tokenCount >= minTokens, !recurrentSet.contains(key) else { return false }
                if let rootHash, entry.tokenCount >= core.rootPrefixTokenCount,
                   let entryRoot = entry.rootHash, entryRoot != rootHash {
                    return false
                }
                return true
            }
            .sorted { $0.value.tokenCount < $1.value.tokenCount }
            .map { (name: $0.key, blob: $0.value.value) }
    }

    public func isRecurrentOnly(name: String) -> Bool {
        metaLock.withLock { recurrentOnlyKeys.contains(name) }
    }

    public func isNoLogits(name: String) -> Bool {
        metaLock.withLock { noLogitsKeys.contains(name) }
    }

    private func recordBlobKind(name: String, blob: Data) {
        let flags: (recurrent: Bool, noLogits: Bool) = blob.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress,
                  let hdr = QWHyperStreamRuntime.FNPrefixHeader.read(from: base, count: raw.count),
                  hdr.magic == QWHyperStreamRuntime.FNPrefixHeader.magic else { return (false, false) }
            let isRec = (hdr.hasMTP & (QWHyperStreamRuntime.FNPrefixHeader.recurrentOnlyBit
                                      | QWHyperStreamRuntime.FNPrefixHeader.compactInPlaceBit)) != 0
            let isNoLog = (hdr.hasMTP & QWHyperStreamRuntime.FNPrefixHeader.noLogitsBit) != 0
            return (isRec, isNoLog)
        }
        metaLock.withLock {
            if flags.recurrent { recurrentOnlyKeys.insert(name) } else { recurrentOnlyKeys.remove(name) }
            if flags.noLogits { noLogitsKeys.insert(name) } else { noLogitsKeys.remove(name) }
        }
    }

    static func tokenCount(in name: String) -> Int? {
        let parts = entryParts(name)
        guard parts.count == 4 else { return nil }
        return Int(parts[3])
    }

    static func hash(in name: String) -> String? {
        let parts = entryParts(name)
        guard parts.count == 4 else { return nil }
        return String(parts[2])
    }

    private static func entryParts(_ name: String) -> [Substring] {
        var stem = Substring(name)
        if let dot = stem.lastIndex(of: ".") { stem = stem[stem.startIndex..<dot] }
        return stem.split(separator: "_")
    }
}
