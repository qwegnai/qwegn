// QWEpisodicTranscriptStore.swift — 0o600 JSONL episodic archive and BM25-style turn recovery (G3).

import Darwin
import Foundation
import QWCore

public struct QWEpisodicTurn: Codable, Sendable, Equatable {
    public let index: Int
    public let role: String
    public let text: String
    public let timestampEpochMs: Int64

    enum CodingKeys: String, CodingKey {
        case index, role, text
        case timestampEpochMs = "timestamp_epoch_ms"
    }

    public init(index: Int, role: String, text: String, timestampEpochMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000)) {
        self.index = index
        self.role = role
        self.text = text
        self.timestampEpochMs = timestampEpochMs
    }
}

public struct QWEpisodicRecoveredTurn: Codable, Sendable, Equatable {
    public let index: Int
    public let role: String
    public let text: String
    public let timestampEpochMs: Int64
    public let score: Double

    enum CodingKeys: String, CodingKey {
        case index, role, text, score
        case timestampEpochMs = "timestamp_epoch_ms"
    }
}

public struct QWEpisodicRecoveryReport: Sendable, Equatable {
    public let turns: [QWEpisodicRecoveredTurn]
    public let corruptLineCount: Int

    public init(turns: [QWEpisodicRecoveredTurn], corruptLineCount: Int) {
        self.turns = turns
        self.corruptLineCount = corruptLineCount
    }
}

public enum QWEpisodicStoreError: Error, Sendable, CustomStringConvertible {
    case invalidSessionId(String)
    case ioFailed(String)

    public var description: String {
        switch self {
        case .invalidSessionId(let id):
            return "invalid episodic session_id '\(id)': only ASCII alphanumeric, '-', and '_' are permitted"
        case .ioFailed(let msg):
            return "episodic store I/O failed: \(msg)"
        }
    }
}

/// Thread-safe JSONL episodic transcript archive with strict `0o700`/`0o600` file permissions.
public final class QWEpisodicTranscriptStore: @unchecked Sendable {
    public static let maxArchiveBytes = 16 * 1024 * 1024
    public static let maxRecoverLimit = 100

    public let directoryURL: URL
    private let lock = NSLock()
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public init(directoryURL: URL = QWPaths.rootDirectoryURL.appendingPathComponent("episodic", isDirectory: true)) {
        self.directoryURL = directoryURL.standardizedFileURL
    }

    public static func validateSessionId(_ raw: String) throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 128 else {
            throw QWEpisodicStoreError.invalidSessionId(raw)
        }
        let ok = trimmed.unicodeScalars.allSatisfy { sc in
            (sc.value >= 48 && sc.value <= 57) ||
            (sc.value >= 65 && sc.value <= 90) ||
            (sc.value >= 97 && sc.value <= 122) ||
            sc.value == 45 || sc.value == 95
        }
        guard ok else { throw QWEpisodicStoreError.invalidSessionId(raw) }
        return trimmed
    }

    public func fileURL(for sessionId: String) throws -> URL {
        let safeId = try Self.validateSessionId(sessionId)
        return directoryURL.appendingPathComponent("\(safeId).jsonl", isDirectory: false)
    }

    @discardableResult
    public func archive(sessionId: String, turns: [QWEpisodicTurn]) throws -> Int {
        guard !turns.isEmpty else { return 0 }
        let target = try fileURL(for: sessionId)
        return try lock.withLock {
            let fm = FileManager.default
            if !fm.fileExists(atPath: directoryURL.path) {
                try fm.createDirectory(
                    at: directoryURL,
                    withIntermediateDirectories: true,
                    attributes: [.posixPermissions: NSNumber(value: Int16(0o700))]
                )
            }
            chmod(directoryURL.path, mode_t(0o700))

            var payload = Data()
            for turn in turns {
                payload.append(try encoder.encode(turn))
                payload.append(0x0A)
            }
            var st = Darwin.stat()
            if Darwin.lstat(target.path, &st) == 0 {
                guard (st.st_mode & S_IFMT) == S_IFREG else {
                    throw QWEpisodicStoreError.ioFailed("episodic archive path is not a regular file")
                }
                guard st.st_size >= 0,
                      Int64(st.st_size) + Int64(payload.count) <= Int64(Self.maxArchiveBytes) else {
                    throw QWEpisodicStoreError.ioFailed("episodic archive exceeds \(Self.maxArchiveBytes) bytes")
                }
                let fd = Darwin.open(target.path, O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW, mode_t(0o600))
                guard fd >= 0 else {
                    throw QWEpisodicStoreError.ioFailed("open failed with errno \(errno)")
                }
                defer { Darwin.close(fd) }
                var fdStat = Darwin.stat()
                guard Darwin.fstat(fd, &fdStat) == 0,
                      (fdStat.st_mode & S_IFMT) == S_IFREG,
                      fdStat.st_size >= 0,
                      Int64(fdStat.st_size) + Int64(payload.count) <= Int64(Self.maxArchiveBytes) else {
                    throw QWEpisodicStoreError.ioFailed("episodic archive exceeds \(Self.maxArchiveBytes) bytes")
                }
                _ = Darwin.fchmod(fd, mode_t(0o600))
                try Self.writeAll(fd: fd, data: payload)
                try Self.fsyncFile(fd: fd)
            } else {
                guard errno == ENOENT else {
                    throw QWEpisodicStoreError.ioFailed("lstat failed with errno \(errno)")
                }
                guard payload.count <= Self.maxArchiveBytes else {
                    throw QWEpisodicStoreError.ioFailed("episodic archive exceeds \(Self.maxArchiveBytes) bytes")
                }
                let fd = Darwin.open(target.path, O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC | O_NOFOLLOW, mode_t(0o600))
                guard fd >= 0 else {
                    throw QWEpisodicStoreError.ioFailed("open failed with errno \(errno)")
                }
                defer { Darwin.close(fd) }
                _ = Darwin.fchmod(fd, mode_t(0o600))
                try Self.writeAll(fd: fd, data: payload)
                try Self.fsyncFile(fd: fd)
            }
            return turns.count
        }
    }

    public func recoverWithDiagnostics(sessionId: String, query: String, limit: Int = 5) throws -> QWEpisodicRecoveryReport {
        let clampedLimit = max(1, min(Self.maxRecoverLimit, limit))
        let target = try fileURL(for: sessionId)
        let rawData: Data? = try lock.withLock {
            var st = Darwin.stat()
            if Darwin.lstat(target.path, &st) != 0 {
                if errno == ENOENT { return nil }
                throw QWEpisodicStoreError.ioFailed("lstat failed with errno \(errno)")
            }
            guard (st.st_mode & S_IFMT) == S_IFREG else {
                throw QWEpisodicStoreError.ioFailed("episodic archive path is not a regular file")
            }
            guard st.st_size >= 0 && st.st_size <= Int64(Self.maxArchiveBytes) else {
                throw QWEpisodicStoreError.ioFailed("episodic archive exceeds \(Self.maxArchiveBytes) bytes")
            }
            let fd = Darwin.open(target.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
            guard fd >= 0 else {
                throw QWEpisodicStoreError.ioFailed("open failed with errno \(errno)")
            }
            defer { Darwin.close(fd) }
            var fdStat = Darwin.stat()
            guard Darwin.fstat(fd, &fdStat) == 0,
                  (fdStat.st_mode & S_IFMT) == S_IFREG,
                  fdStat.st_size >= 0,
                  fdStat.st_size <= Int64(Self.maxArchiveBytes) else {
                throw QWEpisodicStoreError.ioFailed("episodic archive exceeds \(Self.maxArchiveBytes) bytes")
            }
            var data = Data()
            data.reserveCapacity(Int(fdStat.st_size))
            var buf = [UInt8](repeating: 0, count: 65_536)
            while true {
                let n = Darwin.read(fd, &buf, buf.count)
                if n > 0 {
                    guard data.count + n <= Self.maxArchiveBytes else {
                        throw QWEpisodicStoreError.ioFailed("episodic archive exceeds \(Self.maxArchiveBytes) bytes")
                    }
                    data.append(buf, count: n)
                } else if n == 0 {
                    break
                } else if errno == EINTR {
                    continue
                } else {
                    throw QWEpisodicStoreError.ioFailed("read failed with errno \(errno)")
                }
            }
            return data
        }
        guard let rawData, !rawData.isEmpty else {
            return QWEpisodicRecoveryReport(turns: [], corruptLineCount: 0)
        }
        let text = String(decoding: rawData, as: UTF8.self)
        var turns: [QWEpisodicTurn] = []
        var corruptLineCount = 0
        for line in text.split(whereSeparator: \.isNewline) {
            if line.trimmingCharacters(in: .whitespaces).isEmpty { continue }
            if let turn = try? decoder.decode(QWEpisodicTurn.self, from: Data(line.utf8)) {
                turns.append(turn)
            } else {
                corruptLineCount += 1
            }
        }
        guard !turns.isEmpty else {
            return QWEpisodicRecoveryReport(turns: [], corruptLineCount: corruptLineCount)
        }

        let qTrim = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let qTokens = Self.tokenize(qTrim)
        if qTokens.isEmpty && qTrim.isEmpty {
            let recent = Array(turns.suffix(clampedLimit).reversed().map {
                QWEpisodicRecoveredTurn(index: $0.index, role: $0.role, text: $0.text, timestampEpochMs: $0.timestampEpochMs, score: 1.0)
            })
            return QWEpisodicRecoveryReport(turns: recent, corruptLineCount: corruptLineCount)
        }

        // BM25-inspired TF-IDF scoring over archived turns + substring bonus.
        let docsTokens = turns.map { Self.tokenize($0.text) }
        let avgLen = max(1.0, Double(docsTokens.reduce(0) { $0 + $1.count }) / Double(docsTokens.count))
        var docFreq: [String: Int] = [:]
        for dt in docsTokens {
            for term in Set(dt) { docFreq[term, default: 0] += 1 }
        }
        let nDocs = Double(turns.count)
        let k1 = 1.2
        let b = 0.75

        var scored: [QWEpisodicRecoveredTurn] = []
        for (idx, turn) in turns.enumerated() {
            let dt = docsTokens[idx]
            var tf: [String: Int] = [:]
            for t in dt { tf[t, default: 0] += 1 }
            var bm25 = 0.0
            for qt in Set(qTokens) {
                let f = Double(tf[qt] ?? 0)
                guard f > 0 else { continue }
                let df = Double(docFreq[qt] ?? 0)
                let idf = log(1.0 + (nDocs - df + 0.5) / (df + 0.5))
                let denom = f + k1 * (1.0 - b + b * Double(dt.count) / avgLen)
                bm25 += idf * (f * (k1 + 1.0)) / max(1e-6, denom)
            }
            if !qTrim.isEmpty && turn.text.lowercased().contains(qTrim) {
                bm25 += 2.0
            }
            guard bm25 > 0 else { continue }
            scored.append(QWEpisodicRecoveredTurn(
                index: turn.index, role: turn.role, text: turn.text,
                timestampEpochMs: turn.timestampEpochMs, score: bm25
            ))
        }
        let top = Array(scored.sorted {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.index > $1.index
        }.prefix(clampedLimit))
        return QWEpisodicRecoveryReport(turns: top, corruptLineCount: corruptLineCount)
    }

    private static func fsyncFile(fd: Int32) throws {
        while true {
            if Darwin.fsync(fd) == 0 { return }
            if errno == EINTR { continue }
            throw QWEpisodicStoreError.ioFailed("fsync failed with errno \(errno)")
        }
    }

    private static func writeAll(fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            var written = 0
            while written < raw.count {
                let n = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                if n > 0 {
                    written += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    throw QWEpisodicStoreError.ioFailed("write failed with errno \(errno)")
                }
            }
        }
    }

    private static func tokenize(_ text: String) -> [String] {
        text.lowercased()
            .split { !$0.isLetter && !$0.isNumber }
            .filter { $0.count >= 2 }
            .map(String.init)
    }
}
