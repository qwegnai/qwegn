// QWWideResidualPrefixCache.swift — Warm RAM KV + GDP recurrent/conv state prefix cache for WideResidual.
import Foundation
import Metal
import QWCore

final class QWWideResidualPrefixCache: @unchecked Sendable {
    struct Key: Hashable, Sendable {
        let salt: String?
        let kvModeRaw: UInt32
        let mzfPolar: Bool
        let tokens: [Int]

        init(salt: String?, kvModeRaw: UInt32 = 0, mzfPolar: Bool = false, tokens: [Int]) {
            self.salt = salt
            self.kvModeRaw = kvModeRaw
            self.mzfPolar = mzfPolar
            self.tokens = tokens
        }
    }

    struct KVPageSlice: Sendable {
        let kPay: Data
        let vPay: Data
        let idxK: Data
    }

    final class Entry: Sendable {
        let key: Key
        let gdpData: [Data]
        let convData: [Data]
        let smqaSlices: [KVPageSlice]
        let mtpSlice: KVPageSlice?
        let finalNormRowBF16: Data?
        let finalNormRotRowF16: Data?
        let byteCount: Int

        init(
            key: Key, gdpData: [Data], convData: [Data],
            smqaSlices: [KVPageSlice], mtpSlice: KVPageSlice?,
            finalNormRowBF16: Data?, finalNormRotRowF16: Data?,
            byteCount: Int
        ) {
            self.key = key
            self.gdpData = gdpData
            self.convData = convData
            self.smqaSlices = smqaSlices
            self.mtpSlice = mtpSlice
            self.finalNormRowBF16 = finalNormRowBF16
            self.finalNormRotRowF16 = finalNormRotRowF16
            self.byteCount = byteCount
        }
    }

    let core: QWSlotPinnedLRUStore<Key, Entry>
    private let callbackLock = NSLock()
    private var _onEvict: ((Int, Int) -> Void)?
    private var _onRetain: ((Int, Int, Int, Int) -> Void)?
    private var _onSkipOversize: ((Int, Int, Int) -> Void)?

    var onEvict: ((Int, Int) -> Void)? {
        get { callbackLock.withLock { _onEvict } }
        set { callbackLock.withLock { _onEvict = newValue } }
    }
    var onRetain: ((Int, Int, Int, Int) -> Void)? {
        get { callbackLock.withLock { _onRetain } }
        set { callbackLock.withLock { _onRetain = newValue } }
    }
    var onSkipOversize: ((Int, Int, Int) -> Void)? {
        get { callbackLock.withLock { _onSkipOversize } }
        set { callbackLock.withLock { _onSkipOversize = newValue } }
    }

    init(warmByteLimit: Int = 0, maxEntries: Int = 32, maxSlots: Int? = nil) {
        let store = QWSlotPinnedLRUStore<Key, Entry>(
            byteLimit: warmByteLimit,
            entryLimit: maxEntries,
            maxSlots: max(1, min(16, maxSlots ?? maxEntries))
        )
        self.core = store
        store.onEvict = { [weak self] _, storedEntry in
            self?.onEvict?(storedEntry.tokenCount, storedEntry.charge)
        }
    }

    var isEnabled: Bool { core.isEnabled }

    var state: (entries: Int, bytes: Int, limit: Int)? {
        let limit = core.byteLimit
        guard limit > 0 else { return nil }
        let st = core.state
        return (st.entries, st.bytes, limit)
    }

    func reconfigure(warmByteLimit: Int, maxEntries: Int, maxSlots: Int? = nil) {
        core.reconfigure(byteLimit: warmByteLimit, entryLimit: maxEntries, maxSlots: maxSlots)
    }

    func clear() { core.removeAll() }

    func matchLongestPrefix(
        tokens: [Int], salt: String?, kvModeRaw: UInt32 = 0, mzfPolar: Bool = false,
        limit: Int, allowExact: Bool = false, touchOnHit: Bool = true
    ) -> Entry? {
        guard limit > 0, core.isEnabled else { return nil }
        if allowExact, limit >= tokens.count {
            let exactKey = Key(salt: salt, kvModeRaw: kvModeRaw, mzfPolar: mzfPolar, tokens: tokens)
            if let exactStored = core.value(for: exactKey, touchOnHit: false),
               exactStored.value.finalNormRotRowF16 != nil {
                if touchOnHit { _ = core.value(for: exactKey, touchOnHit: true) }
                return exactStored.value
            }
            if salt != nil {
                let sharedKey = Key(salt: nil, kvModeRaw: kvModeRaw, mzfPolar: mzfPolar, tokens: tokens)
                if core.isSharedBaseKey(sharedKey),
                   let sharedStored = core.value(for: sharedKey, touchOnHit: false),
                   sharedStored.value.finalNormRotRowF16 != nil {
                    if touchOnHit { _ = core.value(for: sharedKey, touchOnHit: true) }
                    return sharedStored.value
                }
            }
        }
        let prefixLimit = min(limit, max(0, tokens.count - 1))
        guard prefixLimit > 0 else { return nil }
        let snapshot = core.snapshotOrderedEntries()
        var bestKey: Key? = nil
        var bestEntry: Entry? = nil
        var bestLen = 0
        for (k, stored) in snapshot.entries where k.tokens.count <= prefixLimit {
            guard k.kvModeRaw == kvModeRaw && k.mzfPolar == mzfPolar else { continue }
            let matchesSalt = k.salt == salt || (salt != nil && k.salt == nil && snapshot.sharedBaseKeys.contains(k))
            guard matchesSalt else { continue }
            let n = k.tokens.count
            guard n > bestLen else { continue }
            if tokens[0..<n].elementsEqual(k.tokens) {
                bestKey = k
                bestEntry = stored.value
                bestLen = n
            }
        }
        if let bestKey {
            return touchOnHit ? (core.value(for: bestKey, touchOnHit: true)?.value ?? bestEntry) : bestEntry
        }
        return nil
    }

    static func estimateEntryBytes(slot: WRSlotState, tokenCount: Int, includeMTP: Bool) -> Int {
        let pages = max(0, (tokenCount + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
        var bytes = slot.gdpStates.reduce(0) { $0 + $1.length }
            + slot.convStates.reduce(0) { $0 + $1.length }
            + tokenCount * MemoryLayout<Int>.stride
        for pool in slot.smqaPools {
            bytes += pages * (2 * pool.kvPageBytes + pool.idxPageBytes)
        }
        if includeMTP, let mtpPool = slot.mtpPool {
            let mtpPages = max(0, (max(0, tokenCount - 1) + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
            bytes += mtpPages * (2 * mtpPool.kvPageBytes + mtpPool.idxPageBytes)
        }
        return bytes
    }

    static func captureLastFinalNormRows(session: QWWideResidualSession, lastChunkRows: Int, hidden: Int) -> (bf16: Data, f16: Data) {
        let rowBytes = hidden * 2
        let rowOff = max(0, lastChunkRows - 1) * rowBytes
        let bSrc = session.normRawABuf.contents().advanced(by: rowOff)
        let fSrc = session.headInRotBuf.contents().advanced(by: rowOff)
        let bData = withExtendedLifetime(session.normRawABuf) { Data(bytes: bSrc, count: rowBytes) }
        let fData = withExtendedLifetime(session.headInRotBuf) { Data(bytes: fSrc, count: rowBytes) }
        return (bData, fData)
    }

    static func capture(
        slot: WRSlotState, tokens: [Int], salt: String?,
        kvModeRaw: UInt32 = 0, mzfPolar: Bool = false,
        finalNormBF16: Data?, finalNormRotF16: Data?,
        includeMTP: Bool = true
    ) -> Entry {
        let pos = tokens.count
        let pagesNeeded = max(0, (pos + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
        let gdpData = slot.gdpStates.map { buf in
            withExtendedLifetime(buf) { Data(bytes: buf.contents(), count: buf.length) }
        }
        let convData = slot.convStates.map { buf in
            withExtendedLifetime(buf) { Data(bytes: buf.contents(), count: buf.length) }
        }
        func capturePool(_ pool: WRKVPool, pageCount: Int) -> KVPageSlice {
            let kvBytes = pageCount * pool.kvPageBytes
            let idxBytes = pageCount * pool.idxPageBytes
            let kp = withExtendedLifetime(pool.kPool) { Data(bytes: pool.kPool.contents(), count: kvBytes) }
            let vp = withExtendedLifetime(pool.vPool) { Data(bytes: pool.vPool.contents(), count: kvBytes) }
            let ip = withExtendedLifetime(pool.idxKPool) { Data(bytes: pool.idxKPool.contents(), count: idxBytes) }
            return KVPageSlice(kPay: kp, vPay: vp, idxK: ip)
        }
        let smqaSlices = slot.smqaPools.map { capturePool($0, pageCount: pagesNeeded) }
        let mtpPages = max(0, ((max(0, pos - 1)) + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
        let mtpSlice = includeMTP ? slot.mtpPool.map { capturePool($0, pageCount: mtpPages) } : nil
        let validNormBF16 = includeMTP ? finalNormBF16 : nil
        var totalBytes = gdpData.reduce(0) { $0 + $1.count } + convData.reduce(0) { $0 + $1.count }
        for s in smqaSlices { totalBytes += s.kPay.count + s.vPay.count + s.idxK.count }
        if let ms = mtpSlice { totalBytes += ms.kPay.count + ms.vPay.count + ms.idxK.count }
        totalBytes += (validNormBF16?.count ?? 0) + (finalNormRotF16?.count ?? 0)
        return Entry(
            key: Key(salt: salt, kvModeRaw: kvModeRaw, mzfPolar: mzfPolar, tokens: tokens),
            gdpData: gdpData, convData: convData,
            smqaSlices: smqaSlices, mtpSlice: mtpSlice,
            finalNormRowBF16: validNormBF16, finalNormRotRowF16: finalNormRotF16,
            byteCount: totalBytes
        )
    }

    static func restore(entry: Entry, into slot: WRSlotState) -> Bool {
        guard entry.gdpData.count == slot.gdpStates.count,
              entry.convData.count == slot.convStates.count,
              entry.smqaSlices.count == slot.smqaPools.count else { return false }
        let pos = entry.key.tokens.count
        guard pos <= slot.capacity else { return false }
        for (i, d) in entry.gdpData.enumerated() {
            let dst = slot.gdpStates[i].contents()
            withExtendedLifetime(slot.gdpStates[i]) {
                d.withUnsafeBytes { if let base = $0.baseAddress { dst.copyMemory(from: base, byteCount: d.count) } }
            }
        }
        for (i, d) in entry.convData.enumerated() {
            let dst = slot.convStates[i].contents()
            withExtendedLifetime(slot.convStates[i]) {
                d.withUnsafeBytes { if let base = $0.baseAddress { dst.copyMemory(from: base, byteCount: d.count) } }
            }
        }
        func copyPool(_ slice: KVPageSlice, into pool: WRKVPool, expectedPages: Int) -> Bool {
            guard slice.kPay.count == expectedPages * pool.kvPageBytes,
                  slice.vPay.count == expectedPages * pool.kvPageBytes,
                  slice.idxK.count == expectedPages * pool.idxPageBytes,
                  slice.kPay.count <= pool.kPool.length,
                  slice.vPay.count <= pool.vPool.length,
                  slice.idxK.count <= pool.idxKPool.length else { return false }
            let kp = pool.kPool.contents(), vp = pool.vPool.contents(), ip = pool.idxKPool.contents()
            withExtendedLifetime(pool.kPool) { slice.kPay.withUnsafeBytes { if let b = $0.baseAddress { kp.copyMemory(from: b, byteCount: $0.count) } } }
            withExtendedLifetime(pool.vPool) { slice.vPay.withUnsafeBytes { if let b = $0.baseAddress { vp.copyMemory(from: b, byteCount: $0.count) } } }
            withExtendedLifetime(pool.idxKPool) { slice.idxK.withUnsafeBytes { if let b = $0.baseAddress { ip.copyMemory(from: b, byteCount: $0.count) } } }
            return true
        }
        let pagesNeeded = max(0, (pos + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
        for (i, s) in entry.smqaSlices.enumerated() {
            if !copyPool(s, into: slot.smqaPools[i], expectedPages: pagesNeeded) { return false }
        }
        if let ms = entry.mtpSlice, let mp = slot.mtpPool {
            let mtpPages = max(0, ((max(0, pos - 1)) + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
            if !copyPool(ms, into: mp, expectedPages: mtpPages) { return false }
        }
        return true
    }

    func store(entry: Entry, isBranchCheckpoint: Bool = false, pinToSlot: Bool = true) {
        let limit = core.byteLimit
        guard limit > 0 else { return }
        let count = entry.key.tokens.count
        let charge = entry.byteCount
        if charge > limit {
            if !isBranchCheckpoint { onSkipOversize?(count, charge, limit) }
            return
        }
        let stored: Bool
        if !pinToSlot || isBranchCheckpoint || entry.finalNormRotRowF16 == nil {
            stored = core.store(
                key: entry.key, value: entry, charge: charge, tokenCount: count,
                isBranchCheckpoint: isBranchCheckpoint || entry.finalNormRotRowF16 == nil,
                protectingBranch: { cand in
                    cand.salt == entry.key.salt
                        && cand.kvModeRaw == entry.key.kvModeRaw
                        && cand.mzfPolar == entry.key.mzfPolar
                        && cand.tokens.count < count
                        && entry.key.tokens.starts(with: cand.tokens)
                }
            )
        } else {
            let hist64 = entry.key.tokens.map(Int64.init)
            let rootN = min(core.rootPrefixTokenCount, hist64.count)
            let modeTag = "\(entry.key.salt ?? "")|kv=\(entry.key.kvModeRaw)|mzf=\(entry.key.mzfPolar ? 1 : 0)"
            let rHash = QWPrefixHash.fnv1a64(tokens: hist64.prefix(rootN), modeTag: modeTag, hasMTP: false)
            stored = QWTwoTierPrefixCache.storeWithSlotPinning(
                in: core, key: entry.key, value: entry, charge: charge, tokenCount: count,
                allowsSuffix: true, rootHash: rHash, history: hist64, isSharedBase: false
            ) { candKey, candCount in
                candKey.salt == entry.key.salt
                    && candKey.kvModeRaw == entry.key.kvModeRaw
                    && candKey.mzfPolar == entry.key.mzfPolar
                    && candCount <= count
                    && entry.key.tokens.prefix(candCount).elementsEqual(candKey.tokens.prefix(candCount))
            }
        }
        if stored {
            onRetain?(count, charge, core.state.bytes, limit)
        } else if !isBranchCheckpoint && charge > core.byteLimit {
            onSkipOversize?(count, charge, core.byteLimit)
        }
    }

    func storeSharedBase(entry: Entry) {
        let count = entry.key.tokens.count
        let charge = entry.byteCount
        core.ensureByteLimit(atLeast: max(core.byteLimit, charge + (256 << 20)))
        if core.store(key: entry.key, value: entry, charge: charge, tokenCount: count, isSharedBase: true) {
            onRetain?(count, charge, core.state.bytes, core.byteLimit)
        } else {
            onSkipOversize?(count, charge, core.byteLimit)
        }
    }

    func sharedBranchPrefixLength(for tokens: [Int], salt: String?) -> Int? {
        guard salt == nil else { return nil }
        return core.sharedBranchPrefixLength(for: tokens.map(Int64.init))
    }

    func removeSharedBaseEntries() { core.removeSharedBaseEntries() }
}
