// QWSlotPinnedLRUStore.swift — Unified Three-Tier Prefix Cache primitives (Tier-0 watermarks, Tier-1 slot-pinned LRU, Tier-2 cold helpers).
// Shared across QWEngine and QWFlashNext so all model families use one prefix cache architecture.

import Foundation

/// Tier-0 in-place GPU KV continuation tracker per partition slot (`0..<maxSlots`).
public struct QWResidentKVWatermarkTracker<Token: Equatable & Sendable>: Sendable {
    public var currentPartitionSlot: Int = 0
    public var currentPartitionTotalSlots: Int = 1
    public var residentPartitionTotalSlots: Int = 1
    public var historyBySlot: [Int: [Token]] = [:]
    public var hasMTPBySlot: [Int: Bool] = [:]

    public init() {}

    public var currentHistory: [Token] {
        get { historyBySlot[currentPartitionSlot, default: []] }
        set { historyBySlot[currentPartitionSlot] = newValue }
    }

    public var currentHasMTP: Bool {
        get { hasMTPBySlot[currentPartitionSlot, default: false] }
        set { hasMTPBySlot[currentPartitionSlot] = newValue }
    }

    /// Returns true if the GPU KV arena in `currentPartitionSlot` already holds `expectedTokens` in `0..<N`.
    public func canReuseInPlace(expectedTokens: ArraySlice<Token>, hasMTP: Bool) -> Bool {
        let N = expectedTokens.count
        let hist = currentHistory
        return currentPartitionTotalSlots == residentPartitionTotalSlots
            && currentHasMTP == hasMTP
            && hist.count >= N
            && hist.prefix(N) == expectedTokens
    }

    public mutating func recordRestored(expectedTokens: ArraySlice<Token>, hasMTP: Bool, inPlace: Bool) {
        let N = expectedTokens.count
        if inPlace {
            let curCount = currentHistory.count
            if curCount > N {
                historyBySlot[currentPartitionSlot]?.removeSubrange(N..<curCount)
            }
        } else {
            currentHistory = Array(expectedTokens)
            currentHasMTP = hasMTP
        }
    }
}

/// Shared cold SSD directory helpers for `.qwcache` files.
public enum QWPrefixColdStore {
    public static func diskState(
        in dir: URL,
        filePrefix: String = "fn_entry_",
        pathExtension: String = "qwcache",
        syncQueue: DispatchQueue? = nil
    ) -> (entries: Int, bytes: Int)? {
        syncQueue?.sync {}
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.fileSizeKey]) else { return nil }
        var entries = 0
        var bytes = 0
        for item in items where item.lastPathComponent.hasPrefix(filePrefix)
            && item.pathExtension == pathExtension {
            entries += 1
            bytes += (try? item.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        }
        return (entries, bytes)
    }

    /// Refreshes a cold `.qwcache` file's modification date so hits and sliced donors stay fresh in LRU order.
    public static func touch(_ url: URL, now: Date = Date()) {
        try? FileManager.default.setAttributes([.modificationDate: now], ofItemAtPath: url.path)
    }

    public static func makeRoom(
        in dir: URL,
        for bytes: Int,
        limit: Int,
        filePrefix: String = "fn_entry_",
        pathExtension: String = "qwcache"
    ) {
        guard limit > 0 else { return }
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey]) else { return }
        let files = items.filter { $0.lastPathComponent.hasPrefix(filePrefix)
            && $0.pathExtension == pathExtension }
        var total = files.reduce(0) { $0 + ((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
        guard total + bytes > limit else { return }
        let oldest = files.sorted { a, b in
            let dateA = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let dateB = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return dateA < dateB
        }
        for file in oldest {
            let size = (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            try? fm.removeItem(at: file)
            total -= size
            if total + bytes <= limit { break }
        }
    }
}

/// Unified Tier-1 slot-pinned warm RAM LRU store.
/// Protects the latest entry of each active request slot (`0..<maxSlots`) and shared base checkpoints
/// while evicting superseded intermediates and older unpinned entries in LRU order.
public final class QWSlotPinnedLRUStore<Key: Hashable & Sendable, Value: Sendable>: @unchecked Sendable {
    public struct StoredEntry: Sendable {
        public let value: Value
        public let charge: Int
        public let tokenCount: Int
        public let allowsSuffix: Bool
        public let rootHash: UInt64?
        public let lastTouchedAt: Date
    }

    public static var defaultMaxSlots: Int { 8 }
    public static var defaultRootPrefixTokenCount: Int { 128 }

    let lock = NSRecursiveLock()
    private var _maxSlots: Int
    private var _byteLimit: Int
    private var _entryLimit: Int
    public let rootPrefixTokenCount: Int
    private let nowProvider: @Sendable () -> Date

    private var _entries: [Key: StoredEntry] = [:]
    private var _order: [Key] = []
    private var _chargedBytes: Int = 0
    private var _evictions: Int = 0

    private var _keySlot: [Key: Int] = [:]
    private var _slotLastKey: [Int: Key] = [:]
    private var _slotBaseKey: [Int: Key] = [:]
    private var _slotLastTokens: [Int: [Int64]] = [:]
    private var _slotPriorTokenCount: [Int: Int] = [:]
    private var _slotRootHash: [Int: UInt64] = [:]
    private var _slotLastTouch: [Int: UInt64] = [:]
    private var _sharedBaseKeys: Set<Key> = []
    private var _sharedBranchKeys: Set<Key> = []
    private var touchCounter: UInt64 = 0
    private var _onEvict: ((Key, StoredEntry) -> Void)?
    private var _onRemove: ((Key) -> Void)?

    public var maxSlots: Int { lock.withLock { _maxSlots } }
    public var byteLimit: Int { lock.withLock { _byteLimit } }
    public var entryLimit: Int { lock.withLock { _entryLimit } }
    public var entries: [Key: StoredEntry] { lock.withLock { _entries } }
    public var order: [Key] { lock.withLock { _order } }
    public var chargedBytes: Int { lock.withLock { _chargedBytes } }
    public var evictions: Int { lock.withLock { _evictions } }
    public var sharedBaseKeys: Set<Key> { lock.withLock { _sharedBaseKeys } }
    public var onEvict: ((Key, StoredEntry) -> Void)? {
        get { lock.withLock { _onEvict } }
        set { lock.withLock { _onEvict = newValue } }
    }
    public var onRemove: ((Key) -> Void)? {
        get { lock.withLock { _onRemove } }
        set { lock.withLock { _onRemove = newValue } }
    }

    public init(byteLimit: Int, entryLimit: Int = Int.max,
                maxSlots: Int = 8, rootPrefixTokenCount: Int = 128,
                nowProvider: @escaping @Sendable () -> Date = { Date() }) {
        self._byteLimit = max(0, byteLimit)
        self._entryLimit = max(1, entryLimit)
        self._maxSlots = max(1, min(16, maxSlots))
        self.rootPrefixTokenCount = max(1, rootPrefixTokenCount)
        self.nowProvider = nowProvider
    }

    public func ensureByteLimit(atLeast minimumBytes: Int) {
        lock.withLock {
            if minimumBytes > _byteLimit { _byteLimit = minimumBytes }
        }
    }

    /// Updates byte/entry/slot budgets, purging everything on zero byte limit or evicting excess entries.
    public func reconfigure(byteLimit: Int, entryLimit: Int? = nil, maxSlots: Int? = nil) {
        let pending = lock.withLock { () -> ([(Key, StoredEntry)], [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            _byteLimit = max(0, byteLimit)
            if let entryLimit {
                _entryLimit = max(1, entryLimit)
            }
            if let maxSlots {
                _maxSlots = max(1, min(16, maxSlots))
                for s in Array(_slotLastKey.keys) where s >= _maxSlots {
                    _slotLastKey.removeValue(forKey: s)
                    _slotBaseKey.removeValue(forKey: s)
                    _slotRootHash.removeValue(forKey: s)
                    _slotLastTouch.removeValue(forKey: s)
                    _slotLastTokens.removeValue(forKey: s)
                    _slotPriorTokenCount.removeValue(forKey: s)
                }
                for (k, s) in Array(_keySlot) where s >= _maxSlots {
                    _keySlot.removeValue(forKey: k)
                }
            }
            var evicted: [(Key, StoredEntry)] = []
            var removed: [Key] = []
            if _byteLimit == 0 {
                for key in Array(_order) {
                    if let item = evictKeyLocked(key, removed: &removed) { evicted.append(item) }
                }
                clearMetadataLocked()
                return (evicted, removed, _onEvict, _onRemove)
            }
            evictToMeetLimitsLocked(
                targetBytes: _byteLimit,
                targetEntries: _entryLimit,
                activeSlot: nil,
                preferShortVictims: false,
                allowEvictingSharedBases: true,
                removed: &removed,
                evicted: &evicted
            )
            return (evicted, removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.1, callback: pending.3)
        notifyEvictions(pending.0, callback: pending.2)
    }

    public func removeAll() {
        let pending = lock.withLock { () -> ([Key], ((Key) -> Void)?) in
            let removedKeys = _onRemove != nil ? Array(_entries.keys) : []
            clearMetadataLocked()
            return (removedKeys, _onRemove)
        }
        notifyRemovals(pending.0, callback: pending.1)
    }

    private func clearMetadataLocked() {
        _entries.removeAll()
        _order.removeAll()
        _chargedBytes = 0
        _keySlot.removeAll()
        _slotLastKey.removeAll()
        _slotBaseKey.removeAll()
        _slotLastTokens.removeAll()
        _slotPriorTokenCount.removeAll()
        _slotRootHash.removeAll()
        _slotLastTouch.removeAll()
        _sharedBaseKeys.removeAll()
        _sharedBranchKeys.removeAll()
    }

    public func removeSharedBaseEntries() {
        let pending = lock.withLock { () -> ([Key], ((Key) -> Void)?) in
            var removed: [Key] = []
            for key in Array(_sharedBaseKeys) {
                if let k = forgetLocked(key) { removed.append(k) }
            }
            return (removed, _onRemove)
        }
        notifyRemovals(pending.0, callback: pending.1)
    }

    public var isEnabled: Bool { lock.withLock { _byteLimit > 0 } }
    public var count: Int { lock.withLock { _entries.count } }
    public var state: (entries: Int, bytes: Int) { lock.withLock { (_entries.count, _chargedBytes) } }

    public func canHold(bytes: Int) -> Bool { lock.withLock { _byteLimit > 0 && bytes <= _byteLimit } }
    public func canHoldIncludingShared(bytes: Int) -> Bool {
        lock.withLock {
            let shared = _sharedBaseKeys.reduce(0) { $0 + (_entries[$1]?.charge ?? 0) }
            return _byteLimit > 0 && (shared + bytes <= _byteLimit)
        }
    }
    public func contains(_ key: Key) -> Bool { lock.withLock { _entries[key] != nil } }

    public func snapshotOrderedEntries() -> (order: [Key], entries: [Key: StoredEntry], sharedBaseKeys: Set<Key>) {
        lock.withLock { (_order, _entries, _sharedBaseKeys) }
    }

    func isProtectedLastKeyLocked(_ key: Key, excludingSlot: Int? = nil) -> Bool {
        for (slot, lastKey) in _slotLastKey where slot != excludingSlot {
            if lastKey == key && _entries[lastKey] != nil { return true }
        }
        return false
    }

    public func isSharedBaseKey(_ key: Key) -> Bool { lock.withLock { isSharedBaseKeyLocked(key) } }
    private func isSharedBaseKeyLocked(_ key: Key) -> Bool { _sharedBaseKeys.contains(key) && _entries[key] != nil }

    private func isBranchCheckpointLocked(_ key: Key) -> Bool { _sharedBranchKeys.contains(key) && _entries[key] != nil }

    public var hasSharedBase: Bool { lock.withLock { _sharedBaseKeys.contains { _entries[$0] != nil } } }

    public var sharedBaseBytes: Int {
        lock.withLock { _sharedBaseKeys.reduce(0) { $0 + (_entries[$1]?.charge ?? 0) } }
    }

    /// Returns the longest common prefix length (`>= rootPrefixTokenCount` and `< history.count`)
    /// between `history` and any active slot's `slotLastTokens` when `history` branches off from that slot.
    public func sharedBranchPrefixLength(for history: [Int64]) -> Int? {
        lock.withLock {
            guard _byteLimit > 0, history.count > rootPrefixTokenCount else { return nil }
            var best = 0
            for (_, lastToks) in _slotLastTokens {
                let limit = min(history.count, lastToks.count)
                var common = 0
                while common < limit && history[common] == lastToks[common] { common += 1 }
                if common >= rootPrefixTokenCount && common < history.count && common < lastToks.count {
                    best = max(best, common)
                }
            }
            return best >= rootPrefixTokenCount ? best : nil
        }
    }

    /// Resolves the request slot (`0..<maxSlots`) for an incoming prompt history.
    public func resolveSlot(
        rootHash: UInt64,
        history: [Int64],
        isContinuationOf: (Key, Int) -> Bool
    ) -> Int {
        lock.withLock {
            var activeContinuations: [(slot: Int, key: Key, count: Int)] = []
            for s in 0..<_maxSlots {
                if let last = _slotLastKey[s], let entry = _entries[last],
                   entry.tokenCount > 0, entry.tokenCount <= history.count {
                    activeContinuations.append((s, last, entry.tokenCount))
                }
                if let base = _slotBaseKey[s], base != _slotLastKey[s], let entry = _entries[base],
                   entry.tokenCount > 0, entry.tokenCount <= history.count {
                    activeContinuations.append((s, base, entry.tokenCount))
                }
            }
            activeContinuations.sort { $0.count > $1.count }
            for cand in activeContinuations where isContinuationOf(cand.key, cand.count) { return cand.slot }

            if history.count >= rootPrefixTokenCount {
                let rollbackSlots = (0..<_maxSlots).filter { s in
                    guard let last = _slotLastKey[s], _entries[last] != nil,
                          let lastToks = _slotLastTokens[s],
                          history.count < lastToks.count,
                          lastToks.starts(with: history) else { return false }
                    return true
                }
                if rollbackSlots.count == 1 { return rollbackSlots[0] }
            }

            if let nearSlot = nearContinuationSlotLocked(rootHash: rootHash, history: history) {
                return nearSlot
            }

            for s in 0..<_maxSlots {
                if let last = _slotLastKey[s], _entries[last] != nil { continue }
                return s
            }

            let sameRootSlots = (0..<_maxSlots).filter { _slotRootHash[$0] == rootHash }
            if let victim = sameRootSlots.min(by: { (_slotLastTouch[$0] ?? 0) < (_slotLastTouch[$1] ?? 0) }) {
                return victim
            }

            let shortSlots = (0..<_maxSlots).filter { s in
                guard let last = _slotLastKey[s], let entry = _entries[last] else { return true }
                return entry.tokenCount < 1024
            }
            if let victim = shortSlots.min(by: { (_slotLastTouch[$0] ?? 0) < (_slotLastTouch[$1] ?? 0) }) {
                return victim
            }
            return (0..<_maxSlots).min(by: { (_slotLastTouch[$0] ?? 0) < (_slotLastTouch[$1] ?? 0) }) ?? 0
        }
    }

    private func nearContinuationSlotLocked(rootHash: UInt64, history: [Int64]) -> Int? {
        guard history.count >= rootPrefixTokenCount else { return nil }
        let maxTailDivergence = 64
        let sharedBaseLengths = Set(_sharedBaseKeys.compactMap { _entries[$0]?.tokenCount })
        var best: (slot: Int, common: Int, touch: UInt64)?
        for s in 0..<_maxSlots {
            guard _slotRootHash[s] == rootHash,
                  let last = _slotLastKey[s], _entries[last] != nil,
                  let lastToks = _slotLastTokens[s],
                  lastToks.count >= rootPrefixTokenCount else { continue }
            let limit = min(history.count, lastToks.count)
            var common = 0
            while common < limit && history[common] == lastToks[common] { common += 1 }
            guard common >= rootPrefixTokenCount, !sharedBaseLengths.contains(common) else { continue }
            let matchesLastTail = common <= lastToks.count && (lastToks.count - common) <= maxTailDivergence
            let matchesBaseTail: Bool = {
                guard let base = _slotBaseKey[s], let baseEntry = _entries[base],
                      baseEntry.tokenCount >= rootPrefixTokenCount else { return false }
                return common <= baseEntry.tokenCount && (baseEntry.tokenCount - common) <= maxTailDivergence
            }()
            let matchesPriorTail: Bool = {
                guard let prior = _slotPriorTokenCount[s], prior >= rootPrefixTokenCount else { return false }
                return common <= prior && (prior - common) <= maxTailDivergence
            }()
            guard matchesLastTail || matchesBaseTail || matchesPriorTail else { continue }
            let touch = _slotLastTouch[s] ?? 0
            if let cur = best {
                if common > cur.common || (common == cur.common && touch > cur.touch) {
                    best = (s, common, touch)
                }
            } else {
                best = (s, common, touch)
            }
        }
        return best?.slot
    }

    /// Pre-evicts superseded entries of `slot` while retaining the slot's longest valid prefix checkpoint when room allows.
    public func prepareSlotForStore(
        slot: Int,
        history: [Int64],
        incomingBytes: Int,
        allowSameTurnTailBase: Bool = true,
        isPrefixEntry: (Key, Int) -> Bool
    ) {
        let pending = lock.withLock { () -> ([(Key, StoredEntry)], [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            guard _byteLimit > 0, incomingBytes <= _byteLimit else { return ([], [], nil, nil) }
            let sharedBytes = _sharedBaseKeys.reduce(0) { $0 + (_entries[$1]?.charge ?? 0) }
            guard sharedBytes + incomingBytes <= _byteLimit, _sharedBaseKeys.count < _entryLimit else {
                return ([], [], nil, nil)
            }
            let clampedSlot = max(0, min(_maxSlots - 1, slot))
            if let prevToks = _slotLastTokens[clampedSlot],
               prevToks.count >= rootPrefixTokenCount,
               prevToks.count < history.count,
               history.starts(with: prevToks) {
                _slotPriorTokenCount[clampedSlot] = prevToks.count
            } else {
                _slotPriorTokenCount.removeValue(forKey: clampedSlot)
            }
            _slotLastTokens[clampedSlot] = history
            let compactCeiling = max(1, incomingBytes / 4)
            let maxUnpagedBaseBytes = 128 << 20
            func canRetainSlotBase(_ key: Key, _ entry: StoredEntry) -> Bool {
                if entry.charge <= compactCeiling || isBranchCheckpointLocked(key) { return true }
                return allowSameTurnTailBase && entry.charge <= maxUnpagedBaseBytes
                    && (history.count - entry.tokenCount) <= 12
            }
            var keepBaseKey: Key? = nil
            var keepBaseTokens = 0
            if let baseKey = _slotBaseKey[clampedSlot],
               let baseEntry = _entries[baseKey],
               baseEntry.tokenCount > 0, baseEntry.tokenCount < history.count,
               canRetainSlotBase(baseKey, baseEntry),
               isPrefixEntry(baseKey, baseEntry.tokenCount) {
                keepBaseKey = baseKey
                keepBaseTokens = baseEntry.tokenCount
            }
            for key in _order where _keySlot[key] == clampedSlot && !isSharedBaseKeyLocked(key) {
                guard let entry = _entries[key],
                      entry.tokenCount > keepBaseTokens,
                      entry.tokenCount < history.count,
                      canRetainSlotBase(key, entry),
                      isPrefixEntry(key, entry.tokenCount) else { continue }
                keepBaseKey = key
                keepBaseTokens = entry.tokenCount
            }
            if let keepBaseKey {
                _slotBaseKey[clampedSlot] = keepBaseKey
            } else {
                _slotBaseKey.removeValue(forKey: clampedSlot)
            }

            var removed: [Key] = []
            for key in Array(_order) {
                if key == keepBaseKey || isSharedBaseKeyLocked(key) { continue }
                if _keySlot[key] == clampedSlot {
                    if let k = forgetLocked(key) { removed.append(k) }
                    continue
                }
                guard !isProtectedLastKeyLocked(key, excludingSlot: clampedSlot),
                      !_sharedBranchKeys.contains(key),
                      _keySlot[key] == nil,
                      let entry = _entries[key],
                      entry.tokenCount > 0, entry.tokenCount < history.count,
                      isPrefixEntry(key, entry.tokenCount) else { continue }
                if let k = forgetLocked(key) { removed.append(k) }
            }

            let evicted = makeRoomLocked(
                for: incomingBytes,
                activeSlot: clampedSlot,
                protectingBranch: { key in
                    guard let entry = self._entries[key] else { return false }
                    return entry.tokenCount > 0 && entry.tokenCount < history.count
                        && isPrefixEntry(key, entry.tokenCount)
                },
                removed: &removed
            )
            if let baseKey = keepBaseKey, !isSharedBaseKeyLocked(baseKey), _chargedBytes + incomingBytes > _byteLimit {
                if let k = forgetLocked(baseKey) { removed.append(k) }
            }
            return (evicted, removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.1, callback: pending.3)
        notifyEvictions(pending.0, callback: pending.2)
    }

    /// Multi-pass eviction: unpinned non-branch entries first, then non-protected branch checkpoints incrementally,
    /// then active slots (short slots first), preserving shared bases unless `allowEvictingSharedBases` is set.
    public func makeRoom(for incomingBytes: Int, activeSlot: Int? = nil) {
        let pending = lock.withLock { () -> ([(Key, StoredEntry)], [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            var removed: [Key] = []
            let evicted = makeRoomLocked(for: incomingBytes, activeSlot: activeSlot, removed: &removed)
            return (evicted, removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.1, callback: pending.3)
        notifyEvictions(pending.0, callback: pending.2)
    }

    private func evictToMeetLimitsLocked(
        targetBytes: Int,
        targetEntries: Int,
        activeSlot: Int?,
        preferShortVictims: Bool,
        allowEvictingSharedBases: Bool,
        protectingBranch: (Key) -> Bool = { _ in false },
        removed: inout [Key],
        evicted: inout [(Key, StoredEntry)]
    ) {
        // Pass 1: unpinned, non-shared-base, non-branch entries (oldest first), protecting current lineage.
        while _entries.count > targetEntries || _chargedBytes > targetBytes {
            guard let victim = _order.first(where: {
                !isProtectedLastKeyLocked($0, excludingSlot: activeSlot)
                    && !isSharedBaseKeyLocked($0)
                    && !isBranchCheckpointLocked($0)
                    && !protectingBranch($0)
            }) else { break }
            if let item = evictKeyLocked(victim, removed: &removed) { evicted.append(item) }
        }
        // Pass 2: incrementally evict unrelated branch checkpoints before active slots, protecting current lineage.
        while _entries.count > targetEntries || _chargedBytes > targetBytes {
            guard let victim = _order.first(where: {
                isBranchCheckpointLocked($0)
                    && !isProtectedLastKeyLocked($0, excludingSlot: activeSlot)
                    && !isSharedBaseKeyLocked($0)
                    && !protectingBranch($0)
            }) else { break }
            if let item = evictKeyLocked(victim, removed: &removed) { evicted.append(item) }
        }
        // Pass 3: active slots (prefer short non-active slots first, then oldest unrelated non-shared-base).
        while _entries.count > targetEntries || _chargedBytes > targetBytes {
            let shortVictim = preferShortVictims ? _order.first { key in
                !isSharedBaseKeyLocked(key)
                    && !protectingBranch(key)
                    && (_keySlot[key] != activeSlot && (_entries[key]?.tokenCount ?? 0) < 1024)
            } : nil
            let otherVictim = shortVictim ?? _order.first(where: {
                !isSharedBaseKeyLocked($0) && !protectingBranch($0)
            })
            guard let victim = otherVictim ?? _order.first(where: { !isSharedBaseKeyLocked($0) }) else { break }
            if let item = evictKeyLocked(victim, removed: &removed) { evicted.append(item) }
        }
        if allowEvictingSharedBases {
            while _entries.count > targetEntries || _chargedBytes > targetBytes {
                guard let victim = _order.first else { break }
                if let item = evictKeyLocked(victim, removed: &removed) { evicted.append(item) }
            }
        }
    }

    private func makeRoomLocked(
        for incomingBytes: Int,
        activeSlot: Int?,
        protectingBranch: (Key) -> Bool = { _ in false },
        removed: inout [Key]
    ) -> [(Key, StoredEntry)] {
        guard _byteLimit > 0, incomingBytes <= _byteLimit else { return [] }
        var evicted: [(Key, StoredEntry)] = []
        evictToMeetLimitsLocked(
            targetBytes: _byteLimit - incomingBytes,
            targetEntries: max(0, _entryLimit - 1),
            activeSlot: activeSlot,
            preferShortVictims: true,
            allowEvictingSharedBases: false,
            protectingBranch: protectingBranch,
            removed: &removed,
            evicted: &evicted
        )
        return evicted
    }

    /// Evicts unpinned non-branch entries matching `predicate` (e.g., superseded ephemeral periodic checkpoints).
    public func evictEphemeralMatching(_ predicate: (Key) -> Bool) {
        let pending = lock.withLock { () -> ([(Key, StoredEntry)], [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            let victims = _order.filter { key in
                _keySlot[key] == nil
                    && !isSharedBaseKeyLocked(key)
                    && !isBranchCheckpointLocked(key)
                    && predicate(key)
            }
            guard !victims.isEmpty else { return ([], [], nil, nil) }
            var evicted: [(Key, StoredEntry)] = []
            var removed: [Key] = []
            for key in victims {
                if let item = evictKeyLocked(key, removed: &removed) {
                    evicted.append(item)
                }
            }
            return (evicted, removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.1, callback: pending.3)
        if let onEvict = pending.2 {
            for (k, entry) in pending.0 { onEvict(k, entry) }
        }
    }

    @discardableResult
    public func evictOldest(
        excludingSlot: Int? = nil,
        protecting: (Key) -> Bool = { _ in false }
    ) -> Bool {
        let pending = lock.withLock { () -> ((Key, StoredEntry)?, [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            let nonBranch = _order.first {
                !isProtectedLastKeyLocked($0, excludingSlot: excludingSlot)
                    && !isSharedBaseKeyLocked($0)
                    && !isBranchCheckpointLocked($0)
                    && !protecting($0)
            }
            let branch = nonBranch == nil ? _order.first {
                isBranchCheckpointLocked($0)
                    && !isProtectedLastKeyLocked($0, excludingSlot: excludingSlot)
                    && !isSharedBaseKeyLocked($0)
                    && !protecting($0)
            } : nil
            let other = (nonBranch == nil && branch == nil) ? _order.first {
                !isSharedBaseKeyLocked($0) && !protecting($0)
            } : nil
            guard let victim = nonBranch ?? branch ?? other ?? _order.first(where: { !isSharedBaseKeyLocked($0) }) else {
                return (nil, [], nil, nil)
            }
            var removed: [Key] = []
            return (evictKeyLocked(victim, removed: &removed), removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.1, callback: pending.3)
        guard let item = pending.0 else { return false }
        pending.2?(item.0, item.1)
        return true
    }

    @discardableResult
    public func store(
        key: Key,
        value: Value,
        charge: Int,
        tokenCount: Int,
        allowsSuffix: Bool = true,
        slot: Int? = nil,
        rootHash: UInt64? = nil,
        history: [Int64]? = nil,
        isSharedBase: Bool = false,
        isBranchCheckpoint: Bool = false,
        protectingBranch: (Key) -> Bool = { _ in false }
    ) -> Bool {
        let pending = lock.withLock { () -> (Bool, [(Key, StoredEntry)], [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            guard _byteLimit > 0, charge <= _byteLimit else { return (false, [], [], nil, nil) }
            if !isSharedBase {
                let sharedBytes = _sharedBaseKeys.reduce(0) { $0 + (_entries[$1]?.charge ?? 0) }
                let existingShared = isSharedBaseKeyLocked(key) ? (_entries[key]?.charge ?? 0) : 0
                let effectiveSharedCount = _sharedBaseKeys.count - (isSharedBaseKeyLocked(key) ? 1 : 0)
                guard (sharedBytes - existingShared) + charge <= _byteLimit,
                      effectiveSharedCount < _entryLimit else {
                    return (false, [], [], nil, nil)
                }
            }
            var removed: [Key] = []
            if let k = forgetLocked(key) { removed.append(k) }
            let evicted = makeRoomLocked(
                for: charge, activeSlot: slot, protectingBranch: protectingBranch, removed: &removed
            )
            guard _entries.count < _entryLimit, _chargedBytes + charge <= _byteLimit else {
                return (false, evicted, removed, _onEvict, _onRemove)
            }
            _entries[key] = StoredEntry(
                value: value, charge: charge, tokenCount: tokenCount,
                allowsSuffix: allowsSuffix, rootHash: rootHash, lastTouchedAt: nowProvider()
            )
            _order.append(key)
            _chargedBytes += charge
            if isSharedBase {
                _sharedBaseKeys.insert(key)
                return (true, evicted, removed, _onEvict, _onRemove)
            }
            if isBranchCheckpoint {
                _sharedBranchKeys.insert(key)
            }
            if let slot {
                let clampedSlot = max(0, min(_maxSlots - 1, slot))
                _keySlot[key] = clampedSlot
                _slotLastKey[clampedSlot] = key
                if let history { _slotLastTokens[clampedSlot] = history }
                if let base = _slotBaseKey[clampedSlot], let baseEntry = _entries[base] {
                    if tokenCount < baseEntry.tokenCount { _slotBaseKey[clampedSlot] = key }
                } else {
                    _slotBaseKey[clampedSlot] = key
                }
                if let rootHash { _slotRootHash[clampedSlot] = rootHash }
                touchCounter &+= 1
                _slotLastTouch[clampedSlot] = touchCounter
            }
            return (true, evicted, removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.2, callback: pending.4)
        notifyEvictions(pending.1, callback: pending.3)
        return pending.0
    }

    public func value(for key: Key, touchOnHit: Bool = true) -> StoredEntry? {
        lock.withLock {
            guard let entry = _entries[key] else { return nil }
            if touchOnHit { touchLocked(key) }
            return entry
        }
    }

    private func touchLocked(_ key: Key) {
        guard let existing = _entries[key] else { return }
        _entries[key] = StoredEntry(
            value: existing.value, charge: existing.charge, tokenCount: existing.tokenCount,
            allowsSuffix: existing.allowsSuffix, rootHash: existing.rootHash, lastTouchedAt: nowProvider()
        )
        _order.removeAll { $0 == key }
        _order.append(key)
        if let s = _keySlot[key] {
            touchCounter &+= 1
            _slotLastTouch[s] = touchCounter
        }
    }

    /// Evicts non-shared-base entries whose `lastTouchedAt` precedes `cutoff`, firing `onEvict` outside the lock.
    @discardableResult
    public func evictIdleEntries(olderThan cutoff: Date) -> Int {
        let pending = lock.withLock { () -> ([(Key, StoredEntry)], [Key], ((Key, StoredEntry) -> Void)?, ((Key) -> Void)?) in
            guard _byteLimit > 0, !_entries.isEmpty else { return ([], [], nil, nil) }
            var evicted: [(Key, StoredEntry)] = []
            var removed: [Key] = []
            for key in Array(_order) {
                guard !isSharedBaseKeyLocked(key),
                      let entry = _entries[key],
                      entry.lastTouchedAt < cutoff else { continue }
                if let item = evictKeyLocked(key, removed: &removed) { evicted.append(item) }
            }
            return (evicted, removed, _onEvict, _onRemove)
        }
        notifyRemovals(pending.1, callback: pending.3)
        notifyEvictions(pending.0, callback: pending.2)
        return pending.0.count
    }

    public func forget(_ key: Key) {
        let pending = lock.withLock { () -> (Key?, ((Key) -> Void)?) in
            (forgetLocked(key), _onRemove)
        }
        if let removedKey = pending.0 {
            pending.1?(removedKey)
        }
    }

    private func forgetLocked(_ key: Key) -> Key? {
        let removed = _entries.removeValue(forKey: key)
        if let entry = removed { _chargedBytes -= entry.charge }
        _order.removeAll { $0 == key }
        _sharedBaseKeys.remove(key)
        _sharedBranchKeys.remove(key)
        if let s = _keySlot.removeValue(forKey: key) {
            if _slotLastKey[s] == key { _slotLastKey.removeValue(forKey: s) }
            if _slotBaseKey[s] == key { _slotBaseKey.removeValue(forKey: s) }
        }
        return removed != nil ? key : nil
    }

    private func evictKeyLocked(_ key: Key, removed: inout [Key]) -> (Key, StoredEntry)? {
        guard let entry = _entries[key] else { return nil }
        let slot = _keySlot[key]
        if let k = forgetLocked(key) { removed.append(k) }
        if let slot, _slotLastKey[slot] == nil, _slotBaseKey[slot] == nil, !_keySlot.values.contains(slot) {
            _slotLastTokens.removeValue(forKey: slot)
            _slotPriorTokenCount.removeValue(forKey: slot)
            _slotRootHash.removeValue(forKey: slot)
            _slotLastTouch.removeValue(forKey: slot)
        }
        _evictions += 1
        return (key, entry)
    }

    private func notifyRemovals(_ keys: [Key], callback: ((Key) -> Void)?) {
        guard let callback, !keys.isEmpty else { return }
        for key in keys { callback(key) }
    }

    private func notifyEvictions(_ evicted: [(Key, StoredEntry)], callback: ((Key, StoredEntry) -> Void)?) {
        guard let callback, !evicted.isEmpty else { return }
        for (key, entry) in evicted { callback(key, entry) }
    }
}
