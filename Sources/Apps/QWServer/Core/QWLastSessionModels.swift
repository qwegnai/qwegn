// QWLastSessionModels.swift — Persists last actively loaded primary and decision models.

import Foundation
import QWCore

/// Snapshot of which models were actively loaded in the most recent server session.
public struct QWLastSessionModels: Codable, Sendable, Equatable {
    public var primaryPackPath: String?
    public var primaryModelName: String?
    public var decisionPackPath: String?
    public var decisionComputeUnit: String?
    public var decisionLoadVision: Bool?
    public var updatedAt: Date

    public init(
        primaryPackPath: String? = nil,
        primaryModelName: String? = nil,
        decisionPackPath: String? = nil,
        decisionComputeUnit: String? = nil,
        decisionLoadVision: Bool? = nil,
        updatedAt: Date = Date()
    ) {
        self.primaryPackPath = primaryPackPath
        self.primaryModelName = primaryModelName
        self.decisionPackPath = decisionPackPath
        self.decisionComputeUnit = decisionComputeUnit
        self.decisionLoadVision = decisionLoadVision
        self.updatedAt = updatedAt
    }
}

/// Atomic `0o600` persistence for `last-session.json` alongside `settings.json`.
public enum QWLastSessionModelsStore {
    private static let lock = NSLock()

    public static func fileURL(
        forSettingsURL settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) -> URL {
        settingsURL.standardizedFileURL
            .deletingLastPathComponent()
            .appendingPathComponent("last-session.json", isDirectory: false)
    }

    public static func load(
        forSettingsURL settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) -> QWLastSessionModels? {
        lock.withLock {
            loadUnlocked(forSettingsURL: settingsURL)
        }
    }

    public static func save(
        _ state: QWLastSessionModels,
        forSettingsURL settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) {
        lock.withLock {
            saveUnlocked(state, forSettingsURL: settingsURL)
        }
    }

    public static func recordPrimaryLoaded(
        packPath: String,
        modelName: String,
        settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) {
        let trimmedPack = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedPack.isEmpty else { return }
        lock.withLock {
            var current = loadUnlocked(forSettingsURL: settingsURL) ?? QWLastSessionModels()
            current.primaryPackPath = trimmedPack
            current.primaryModelName = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
            current.updatedAt = Date()
            saveUnlocked(current, forSettingsURL: settingsURL)
        }
    }

    public static func recordPrimaryUnloaded(
        settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) {
        lock.withLock {
            var current = loadUnlocked(forSettingsURL: settingsURL) ?? QWLastSessionModels()
            current.primaryPackPath = nil
            current.primaryModelName = nil
            current.updatedAt = Date()
            saveUnlocked(current, forSettingsURL: settingsURL)
        }
    }

    public static func recordDecisionLoaded(
        packPath: String,
        computeUnit: String,
        loadVision: Bool,
        settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) {
        let trimmedPack = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedPack.isEmpty else { return }
        lock.withLock {
            var current = loadUnlocked(forSettingsURL: settingsURL) ?? QWLastSessionModels()
            current.decisionPackPath = trimmedPack
            current.decisionComputeUnit = computeUnit.lowercased()
            current.decisionLoadVision = loadVision
            current.updatedAt = Date()
            saveUnlocked(current, forSettingsURL: settingsURL)
        }
    }

    public static func recordDecisionUnloaded(
        settingsURL: URL = QWSettingsManager.defaultSettingsFileURL
    ) {
        lock.withLock {
            var current = loadUnlocked(forSettingsURL: settingsURL) ?? QWLastSessionModels()
            current.decisionPackPath = nil
            current.decisionComputeUnit = nil
            current.decisionLoadVision = nil
            current.updatedAt = Date()
            saveUnlocked(current, forSettingsURL: settingsURL)
        }
    }

    private static func loadUnlocked(forSettingsURL settingsURL: URL) -> QWLastSessionModels? {
        let url = fileURL(forSettingsURL: settingsURL)
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(QWLastSessionModels.self, from: data)
    }

    private static func saveUnlocked(_ state: QWLastSessionModels, forSettingsURL settingsURL: URL) {
        let url = fileURL(forSettingsURL: settingsURL)
        do {
            try QWPaths.ensurePrivateDirectory(url.deletingLastPathComponent())
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.dateEncodingStrategy = .iso8601
            let data = try encoder.encode(state)
            try data.write(to: url, options: .atomic)
            QWPaths.setPrivateFilePermissions(atPath: url.path)
        } catch {
            QWServerLogger.shared.log(.warn, "Failed to save last-session state to \(url.path): \(error)")
        }
    }
}
