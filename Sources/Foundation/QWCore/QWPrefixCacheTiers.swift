// QWPrefixCacheTiers.swift — Prefix cache tier labels, byte budgets, and FNV-1a-64 prefix hashing.
import Foundation

/// The tier a prefix cache hit came from (`warm_ram` or `cold_ssd`).
public enum QWPrefixCacheTier: String, Sendable {
    case warmRAM = "warm_ram"
    case coldSSD = "cold_ssd"
}

/// Byte budgets for the warm RAM and cold SSD prefix cache tiers.
public struct QWPrefixCacheTiers: Sendable {
    public let warmByteLimit: Int
    public let ssdByteLimit: Int

    public init(warmByteLimit: Int, ssdByteLimit: Int) {
        self.warmByteLimit = warmByteLimit > 0 ? warmByteLimit : 0
        self.ssdByteLimit = ssdByteLimit > 0 ? ssdByteLimit : 0
    }

    public var hasWarmTier: Bool { warmByteLimit > 0 }
    public var hasColdTier: Bool { ssdByteLimit > 0 }
    public var isEnabled: Bool { warmByteLimit > 0 || ssdByteLimit > 0 }
}

/// Deterministic FNV-1a-64 prefix hashing shared across warm RAM and cold SSD cache tiers.
public enum QWPrefixHash {
    public static func fnv1a64(tokens: ArraySlice<Int64>, modeTag: String, hasMTP: Bool) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        let prime: UInt64 = 0x100000001b3
        for b in modeTag.utf8 {
            h ^= UInt64(b)
            h = h &* prime
        }
        h ^= UInt64(hasMTP ? 1 : 0)
        h = h &* prime
        h ^= UInt64(bitPattern: Int64(tokens.count))
        h = h &* prime
        tokens.withUnsafeBufferPointer { buf in
            for tok in buf {
                let v = UInt64(bitPattern: tok)
                h = (h ^ (v & 0xFF)) &* prime
                h = (h ^ ((v >> 8) & 0xFF)) &* prime
                h = (h ^ ((v >> 16) & 0xFF)) &* prime
                h = (h ^ ((v >> 24) & 0xFF)) &* prime
                h = (h ^ ((v >> 32) & 0xFF)) &* prime
                h = (h ^ ((v >> 40) & 0xFF)) &* prime
                h = (h ^ ((v >> 48) & 0xFF)) &* prime
                h = (h ^ ((v >> 56) & 0xFF)) &* prime
            }
        }
        return h
    }

    public static func fnv1a64(tokens: [Int], mode: String) -> UInt64 {
        var hash: UInt64 = 0xcbf29ce484222325
        let prime: UInt64 = 0x100000001b3
        for byte in mode.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* prime
        }
        hash ^= UInt64(bitPattern: Int64(tokens.count))
        hash = hash &* prime
        for t in tokens {
            let v = UInt64(bitPattern: Int64(t))
            hash ^= (v & 0xFF); hash = hash &* prime
            hash ^= ((v >> 8) & 0xFF); hash = hash &* prime
            hash ^= ((v >> 16) & 0xFF); hash = hash &* prime
            hash ^= ((v >> 24) & 0xFF); hash = hash &* prime
        }
        return hash
    }
}
