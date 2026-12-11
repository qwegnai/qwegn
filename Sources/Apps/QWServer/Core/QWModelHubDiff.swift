// QWModelHubDiff.swift — Evaluates NEW and UPDATE status for Model Hub cards.

import Foundation
import QWCli

/// Computed freshness and local-vs-remote update state for one Model Hub item.
public struct QWModelHubFreshness: Equatable, Sendable {
    public let isNew: Bool
    public let updateAvailable: Bool
    public let updateBytes: Int64?
    public let updateFileCount: Int

    public static let none = QWModelHubFreshness(
        isNew: false,
        updateAvailable: false,
        updateBytes: nil,
        updateFileCount: 0
    )
}

/// Pure evaluator computing NEW (recent uninstalled drops) and UPDATE (file fingerprint diffs).
public enum QWModelHubDiff {
    public static let newModelWindowSeconds: TimeInterval = 14 * 24 * 3600

    /// Evaluates NEW and UPDATE status for a hub entry given local installation state and current time.
    public static func evaluate(
        installed: Bool,
        packPath: String?,
        remote: QWHubRepoEntry?,
        now: Date = Date()
    ) -> QWModelHubFreshness {
        guard let remote else { return .none }
        let isNew = !installed && isRecentDrop(createdAt: remote.createdAt, now: now)
        guard installed,
              let packPath, !packPath.isEmpty,
              let remoteFiles = remote.files, !remoteFiles.isEmpty else {
            return QWModelHubFreshness(
                isNew: isNew,
                updateAvailable: false,
                updateBytes: nil,
                updateFileCount: 0
            )
        }
        let summary = QWPullDiff.diff(remoteFiles: remoteFiles, localPackPath: packPath)
        return QWModelHubFreshness(
            isNew: false,
            updateAvailable: summary.updateAvailable,
            updateBytes: summary.updateAvailable ? summary.updateBytes : nil,
            updateFileCount: summary.updateFileCount
        )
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
