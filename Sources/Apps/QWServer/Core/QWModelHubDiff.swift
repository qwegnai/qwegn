// QWModelHubDiff.swift — Evaluates NEW and UPDATE status for Model Hub cards.

import Foundation
import QWCli

/// Computed freshness and local-vs-remote update state for one Model Hub item.
public struct QWModelHubFreshness: Equatable, Sendable {
    public let isNew: Bool
    public let isRecentlyUpdated: Bool
    public let updateAvailable: Bool
    public let updateBytes: Int64?
    public let updateFileCount: Int

    public init(
        isNew: Bool,
        isRecentlyUpdated: Bool = false,
        updateAvailable: Bool,
        updateBytes: Int64?,
        updateFileCount: Int
    ) {
        self.isNew = isNew
        self.isRecentlyUpdated = isRecentlyUpdated
        self.updateAvailable = updateAvailable
        self.updateBytes = updateBytes
        self.updateFileCount = updateFileCount
    }

    public static let none = QWModelHubFreshness(
        isNew: false,
        isRecentlyUpdated: false,
        updateAvailable: false,
        updateBytes: nil,
        updateFileCount: 0
    )
}

/// Pure evaluator computing NEW (recent uninstalled drops), UPDATED (recent uninstalled revisions),
/// and UPDATE (file fingerprint or commit SHA diffs for installed packs).
public enum QWModelHubDiff {
    public static let newModelWindowSeconds: TimeInterval = 14 * 24 * 3600

    /// Evaluates NEW, UPDATED, and UPDATE status for a hub entry given local state and current time.
    public static func evaluate(
        installed: Bool,
        packPath: String?,
        remote: QWHubRepoEntry?,
        now: Date = Date()
    ) -> QWModelHubFreshness {
        guard let remote else { return .none }
        if !installed {
            let isNew = isRecentDrop(createdAt: remote.createdAt, now: now)
            let isRecentlyUpdated = !isNew && isRecentDrop(createdAt: remote.lastModified, now: now)
            return QWModelHubFreshness(
                isNew: isNew,
                isRecentlyUpdated: isRecentlyUpdated,
                updateAvailable: false,
                updateBytes: nil,
                updateFileCount: 0
            )
        }
        guard let packPath, !packPath.isEmpty else { return .none }
        if let remoteFiles = remote.files, !remoteFiles.isEmpty {
            let summary = QWPullDiff.diff(remoteFiles: remoteFiles, localPackPath: packPath)
            return QWModelHubFreshness(
                isNew: false,
                isRecentlyUpdated: false,
                updateAvailable: summary.updateAvailable,
                updateBytes: summary.updateAvailable ? summary.updateBytes : nil,
                updateFileCount: summary.updateFileCount
            )
        }
        let dir = QWPullDiff.resolvePackDirectory(packPath)
        if let recSha = QWPullReceipt.load(from: dir)?.commitSha?.trimmingCharacters(in: .whitespacesAndNewlines),
           let remoteSha = remote.commitSha?.trimmingCharacters(in: .whitespacesAndNewlines),
           !recSha.isEmpty, !remoteSha.isEmpty,
           recSha.caseInsensitiveCompare(remoteSha) != .orderedSame {
            return QWModelHubFreshness(
                isNew: false,
                isRecentlyUpdated: false,
                updateAvailable: true,
                updateBytes: nil,
                updateFileCount: 0
            )
        }
        return .none
    }

    /// Returns true when an ISO-8601 `createdAt` timestamp falls within `newModelWindowSeconds` of `now`.
    public static func isRecentDrop(createdAt: String?, now: Date = Date()) -> Bool {
        guard let date = parseISO8601(createdAt) else { return false }
        let age = now.timeIntervalSince(date)
        return age <= newModelWindowSeconds && age >= -86400
    }

    /// Parses HF ISO-8601 timestamps with or without fractional seconds.
    public static func parseISO8601(_ raw: String?) -> Date? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else { return nil }
        let fractional = ISO8601DateFormatter()
        fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = fractional.date(from: trimmed) { return date }
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        return plain.date(from: trimmed)
    }
}
