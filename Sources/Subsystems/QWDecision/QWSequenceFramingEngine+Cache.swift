// QWSequenceFramingEngine+Cache.swift — Weak-tokenizer LRU caches for verbalizer tokens, special matchers, and state BPE.
import Foundation
import os
import QWCore
import QWToken

extension QWSequenceFramingEngine {
    internal struct CompiledSpecialMatcher: Sendable {
        let patterns: [String]
        let firstBytes: [Bool]
        let patBytes: [[UInt8]]
        let containsNewline: Bool

        init(specials: [String]) {
            let filtered = specials.filter { $0.unicodeScalars.count > 1 && !$0.contains("\u{200B}") }
            var fb = [Bool](repeating: false, count: 256)
            var pb: [[UInt8]] = []
            pb.reserveCapacity(filtered.count)
            var hasNL = false
            for p in filtered {
                if p.utf8.contains(0x0A) { hasNL = true }
                let bytes = Array(p.utf8)
                if let b0 = bytes.first {
                    fb[Int(b0)] = true
                    pb.append(bytes)
                }
            }
            self.patterns = filtered
            self.firstBytes = fb
            self.patBytes = pb
            self.containsNewline = hasNL
        }

        func containsAny(in text: String) -> Bool {
            guard !patBytes.isEmpty, !text.isEmpty else { return false }
            var copy = text
            return copy.withUTF8 { buf in
                guard let base = buf.baseAddress, !buf.isEmpty else { return false }
                let n = buf.count
                for i in 0..<n where firstBytes[Int(base[i])] {
                    for pb in patBytes where i + pb.count <= n && memcmp(base.advanced(by: i), pb, pb.count) == 0 {
                        return true
                    }
                }
                return false
            }
        }
    }

    private struct ShortEncodeKey: Hashable {
        let text: String
        let recognizeAdded: Bool
    }

    private final class TokenizerFramingCache: @unchecked Sendable {
        weak var tokenizer: QWTokenizer?
        var singleTokens: [String: Int?] = [:]
        var noulGroups: [[Int]]?
        var specialMatcher: CompiledSpecialMatcher?
        var shortEncodes: [ShortEncodeKey: [Int]] = [:]
        var jsonStateOrder: [Data] = []
        var jsonStateIds: [Data: [Int]] = [:]

        init(tokenizer: QWTokenizer) {
            self.tokenizer = tokenizer
        }
    }

    private struct FramingCacheStore {
        var byTokenizer: [ObjectIdentifier: TokenizerFramingCache] = [:]

        mutating func bucket(for tokenizer: QWTokenizer) -> TokenizerFramingCache {
            let tid = ObjectIdentifier(tokenizer)
            if let existing = byTokenizer[tid], existing.tokenizer === tokenizer {
                return existing
            }
            byTokenizer = byTokenizer.filter { $0.value.tokenizer != nil }
            let created = TokenizerFramingCache(tokenizer: tokenizer)
            byTokenizer[tid] = created
            return created
        }
    }

    private static let framingCacheLock = OSAllocatedUnfairLock(initialState: FramingCacheStore())
    private static let maxSingleTokenCacheEntries = 512
    private static let maxShortEncodeEntries = 64
    private static let maxJsonStateCacheEntries = 4
    private static let maxJsonStateCacheBytes = 256 * 1024

    internal static func cachedSingleTokenId(forText text: String, tokenizer: QWTokenizer) -> Int? {
        if let hit = framingCacheLock.withLock({ store -> Int?? in
            let bucket = store.bucket(for: tokenizer)
            return bucket.singleTokens[text]
        }) {
            return hit
        }
        let resolved = tokenizer.singleTokenId(forText: text)
        framingCacheLock.withLock { store in
            let bucket = store.bucket(for: tokenizer)
            if bucket.singleTokens.count >= maxSingleTokenCacheEntries {
                bucket.singleTokens.removeAll(keepingCapacity: true)
            }
            bucket.singleTokens[text] = resolved
        }
        return resolved
    }

    internal static func cachedNoulReadoutGroups(tokenizer: QWTokenizer) -> [[Int]] {
        if let hit = framingCacheLock.withLock({ $0.bucket(for: tokenizer).noulGroups }) {
            return hit
        }
        let computed = computeNoulReadoutGroups(tokenizer: tokenizer)
        framingCacheLock.withLock { $0.bucket(for: tokenizer).noulGroups = computed }
        return computed
    }

    internal static func cachedSpecialMatcher(tokenizer: QWTokenizer) -> CompiledSpecialMatcher {
        if let hit = framingCacheLock.withLock({ $0.bucket(for: tokenizer).specialMatcher }) {
            return hit
        }
        let built = CompiledSpecialMatcher(specials: tokenizer.allSpecialTokenStrings())
        framingCacheLock.withLock { $0.bucket(for: tokenizer).specialMatcher = built }
        return built
    }

    internal static func cachedShortEncode(
        _ text: String,
        recognizeAddedTokens: Bool,
        tokenizer: QWTokenizer
    ) throws -> [Int] {
        guard text.utf8.count <= 1024 else {
            return try tokenizer.encode(text, addSpecialTokens: false, recognizeAddedTokens: recognizeAddedTokens)
        }
        let key = ShortEncodeKey(text: text, recognizeAdded: recognizeAddedTokens)
        if let hit = framingCacheLock.withLock({ $0.bucket(for: tokenizer).shortEncodes[key] }) {
            return hit
        }
        let ids = try tokenizer.encode(text, addSpecialTokens: false, recognizeAddedTokens: recognizeAddedTokens)
        framingCacheLock.withLock { store in
            let bucket = store.bucket(for: tokenizer)
            if bucket.shortEncodes.count >= maxShortEncodeEntries {
                bucket.shortEncodes.removeAll(keepingCapacity: true)
            }
            bucket.shortEncodes[key] = ids
        }
        return ids
    }

    internal static func cachedJsonStateBodyIds(
        forText text: String,
        tokenizer: QWTokenizer
    ) throws -> [Int] {
        let utf8Key = Data(text.utf8)
        let cacheable = utf8Key.count <= maxJsonStateCacheBytes
        if cacheable, let hit = framingCacheLock.withLock({ store -> [Int]? in
            let bucket = store.bucket(for: tokenizer)
            guard let ids = bucket.jsonStateIds[utf8Key] else { return nil }
            if let idx = bucket.jsonStateOrder.firstIndex(of: utf8Key) {
                bucket.jsonStateOrder.remove(at: idx)
                bucket.jsonStateOrder.append(utf8Key)
            }
            return ids
        }) {
            return hit
        }
        let fullObj = renderPythonJSON(.object([("state", .string(text))]))
        let openState = String(fullObj.dropLast())
        let ids = try tokenizer.encode(openState, addSpecialTokens: false, recognizeAddedTokens: false)
        if cacheable {
            framingCacheLock.withLock { store in
                let bucket = store.bucket(for: tokenizer)
                if bucket.jsonStateIds[utf8Key] != nil {
                    if let idx = bucket.jsonStateOrder.firstIndex(of: utf8Key) {
                        bucket.jsonStateOrder.remove(at: idx)
                    }
                } else if bucket.jsonStateOrder.count >= maxJsonStateCacheEntries {
                    let evicted = bucket.jsonStateOrder.removeFirst()
                    bucket.jsonStateIds.removeValue(forKey: evicted)
                }
                bucket.jsonStateIds[utf8Key] = ids
                bucket.jsonStateOrder.append(utf8Key)
            }
        }
        return ids
    }
}
