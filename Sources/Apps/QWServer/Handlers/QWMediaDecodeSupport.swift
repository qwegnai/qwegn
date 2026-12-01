// QWMediaDecodeSupport.swift — Shared bounded LRU cache and sync result box for media decoders.

import Foundation

/// Thread-safe bounded LRU cache keyed by `Hashable & Sendable` keys.
final class QWBoundedLRUCache<Key: Hashable & Sendable, Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private let maxEntries: Int
    private var order: [Key] = []
    private var entries: [Key: Value] = [:]

    init(maxEntries: Int) {
        self.maxEntries = max(1, maxEntries)
    }

    func get(_ key: Key) -> Value? {
        lock.withLock {
            guard let val = entries[key] else { return nil }
            if let idx = order.firstIndex(of: key) {
                order.remove(at: idx)
                order.append(key)
            }
            return val
        }
    }

    func put(_ key: Key, value: Value) {
        lock.withLock {
            if entries[key] != nil, let idx = order.firstIndex(of: key) {
                order.remove(at: idx)
            } else if order.count >= maxEntries, let oldest = order.first {
                order.removeFirst()
                entries.removeValue(forKey: oldest)
            }
            order.append(key)
            entries[key] = value
        }
    }

    func clear() {
        lock.withLock {
            order.removeAll()
            entries.removeAll()
        }
    }
}

/// Thread-safe single-slot result bridge between async Tasks and synchronous callers.
final class QWSyncResultBox<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Result<T, Error>?

    init() {}

    func store(_ value: Result<T, Error>) {
        lock.withLock { result = value }
    }

    func load() -> Result<T, Error>? {
        lock.withLock { result }
    }

    func take(missingError: @autoclosure () -> Error) throws -> T {
        try lock.withLock {
            guard let result else {
                throw missingError()
            }
            return try result.get()
        }
    }
}
