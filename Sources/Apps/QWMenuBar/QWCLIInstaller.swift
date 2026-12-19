// QWCLIInstaller.swift — Symlink-based qwg CLI status and installer for Qwegn.app.

import Foundation

public enum QWCLIInstallStatus: Equatable, Sendable {
    case linkedToCurrentApp(linkPath: String, targetPath: String)
    case linkedElsewhere(linkPath: String, existingTarget: String)
    case regularFileExists(linkPath: String)
    case notInstalled(linkPath: String)
    case unavailable

    public var isLinkedToCurrentApp: Bool {
        if case .linkedToCurrentApp = self { return true }
        return false
    }
}

public enum QWCLIInstallerError: LocalizedError, Equatable, Sendable {
    case userCancelled
    case commandFailed(String)

    public var errorDescription: String? {
        switch self {
        case .userCancelled:
            return "CLI installation was cancelled."
        case .commandFailed(let message):
            return message.isEmpty ? "Failed to link the qwg CLI tool." : message
        }
    }
}

public enum QWCLIInstaller {
    public static let defaultLinkPath = "/usr/local/bin/qwg"
    public static let homebrewLinkPath = "/opt/homebrew/bin/qwg"
    public static let defaultLinkPaths = [defaultLinkPath, homebrewLinkPath]
    public static let firstLaunchDefaultsKey = "ai.qwegn.hasCompletedFirstLaunch"

    public static func bundledCLIPath(
        bundle: Bundle = .main,
        fileManager: FileManager = .default
    ) -> String? {
        guard let execDir = bundle.executableURL?.deletingLastPathComponent() else { return nil }
        let candidate = execDir.appendingPathComponent("qwg").path
        guard fileManager.isExecutableFile(atPath: candidate) else { return nil }
        return URL(fileURLWithPath: candidate).resolvingSymlinksInPath().standardizedFileURL.path
    }

    public static func bundledAgentCLIPath(
        bundledCLIPath: String,
        fileManager: FileManager = .default
    ) -> String? {
        let dir = URL(fileURLWithPath: bundledCLIPath).deletingLastPathComponent()
        let candidate = dir.appendingPathComponent("qwg-agent").path
        guard fileManager.isExecutableFile(atPath: candidate) else { return nil }
        return URL(fileURLWithPath: candidate).resolvingSymlinksInPath().standardizedFileURL.path
    }

    public static func status(
        linkPaths: [String] = defaultLinkPaths,
        bundledCLIPath: String?,
        fileManager: FileManager = .default
    ) -> QWCLIInstallStatus {
        guard let bundledCLIPath, !bundledCLIPath.isEmpty else {
            return .unavailable
        }
        for path in linkPaths {
            let candidate = status(linkPath: path, bundledCLIPath: bundledCLIPath, fileManager: fileManager)
            if candidate.isLinkedToCurrentApp {
                return candidate
            }
        }
        return status(
            linkPath: linkPaths.first ?? defaultLinkPath,
            bundledCLIPath: bundledCLIPath,
            fileManager: fileManager
        )
    }

    public static func status(
        linkPath: String,
        bundledCLIPath: String?,
        fileManager: FileManager = .default
    ) -> QWCLIInstallStatus {
        guard let bundledCLIPath, !bundledCLIPath.isEmpty else {
            return .unavailable
        }
        let expectedTarget = URL(fileURLWithPath: bundledCLIPath)
            .resolvingSymlinksInPath().standardizedFileURL.path
        guard let attrs = try? fileManager.attributesOfItem(atPath: linkPath) else {
            return .notInstalled(linkPath: linkPath)
        }
        let fileType = attrs[.type] as? FileAttributeType
        guard fileType == .typeSymbolicLink else {
            return .regularFileExists(linkPath: linkPath)
        }
        let resolvedLink = URL(fileURLWithPath: linkPath)
            .resolvingSymlinksInPath().standardizedFileURL.path
        if resolvedLink == expectedTarget {
            return .linkedToCurrentApp(linkPath: linkPath, targetPath: expectedTarget)
        }
        let rawTarget = (try? fileManager.destinationOfSymbolicLink(atPath: linkPath)) ?? resolvedLink
        return .linkedElsewhere(linkPath: linkPath, existingTarget: rawTarget)
    }

    public static func shellSingleQuoted(_ value: String) -> String {
        "'\(value.replacingOccurrences(of: "'", with: "'\\''"))'"
    }

    public static func shouldPromptOnFirstLaunch(
        defaults: UserDefaults,
        bundlePath: String,
        cliStatus: QWCLIInstallStatus,
        environment: [String: String]
    ) -> Bool {
        if environment["XCTestConfigurationFilePath"] != nil { return false }
        if environment["QWG_SKIP_FIRST_LAUNCH"] == "1" { return false }
        guard bundlePath.hasSuffix(".app") else { return false }
        guard !defaults.bool(forKey: firstLaunchDefaultsKey) else { return false }
        switch cliStatus {
        case .linkedToCurrentApp, .unavailable:
            return false
        case .linkedElsewhere, .regularFileExists, .notInstalled:
            return true
        }
    }

    public static func installSymlink(
        linkPath: String = defaultLinkPath,
        bundledCLIPath: String,
        fileManager: FileManager = .default,
        privilegedShellRunner: ((String) throws -> Void)? = nil
    ) throws {
        let linkURL = URL(fileURLWithPath: linkPath)
        let parentURL = linkURL.deletingLastPathComponent()
        let canonicalCLI = URL(fileURLWithPath: bundledCLIPath)
            .resolvingSymlinksInPath().standardizedFileURL.path

        if canWriteDirectly(parentDir: parentURL.path, linkPath: linkPath, fileManager: fileManager) {
            if !fileManager.fileExists(atPath: parentURL.path) {
                try fileManager.createDirectory(at: parentURL, withIntermediateDirectories: true)
            }
            if (try? fileManager.attributesOfItem(atPath: linkPath)) != nil {
                try fileManager.removeItem(atPath: linkPath)
            }
            try fileManager.createSymbolicLink(atPath: linkPath, withDestinationPath: canonicalCLI)
            if let agentBin = bundledAgentCLIPath(bundledCLIPath: canonicalCLI, fileManager: fileManager) {
                let agentLink = parentURL.appendingPathComponent("qwg-agent").path
                if (try? fileManager.attributesOfItem(atPath: agentLink)) != nil {
                    try? fileManager.removeItem(atPath: agentLink)
                }
                try? fileManager.createSymbolicLink(atPath: agentLink, withDestinationPath: agentBin)
            }
            return
        }

        var shellCmd = "mkdir -p \(shellSingleQuoted(parentURL.path)) && ln -sfn \(shellSingleQuoted(canonicalCLI)) \(shellSingleQuoted(linkPath))"
        if let agentBin = bundledAgentCLIPath(bundledCLIPath: canonicalCLI, fileManager: fileManager) {
            let agentLink = parentURL.appendingPathComponent("qwg-agent").path
            shellCmd += " && ln -sfn \(shellSingleQuoted(agentBin)) \(shellSingleQuoted(agentLink))"
        }
        let runner = privilegedShellRunner ?? defaultPrivilegedShellRunner
        try runner(shellCmd)
    }

    private static func canWriteDirectly(
        parentDir: String,
        linkPath: String,
        fileManager: FileManager
    ) -> Bool {
        if !fileManager.fileExists(atPath: parentDir) {
            let grandParent = URL(fileURLWithPath: parentDir).deletingLastPathComponent().path
            return fileManager.isWritableFile(atPath: grandParent)
        }
        guard fileManager.isWritableFile(atPath: parentDir) else { return false }
        if (try? fileManager.attributesOfItem(atPath: linkPath)) != nil {
            return fileManager.isWritableFile(atPath: linkPath) || fileManager.isDeletableFile(atPath: linkPath)
        }
        return true
    }

    private static func defaultPrivilegedShellRunner(_ shellCommand: String) throws {
        let escaped = shellCommand
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let script = "do shell script \"\(escaped)\" with administrator privileges"
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", script]
        let stderrPipe = Pipe()
        process.standardError = stderrPipe
        process.standardOutput = FileHandle.nullDevice
        try process.run()
        let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            let raw = String(data: errData, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if raw.contains("-128") || raw.localizedCaseInsensitiveContains("User canceled") {
                throw QWCLIInstallerError.userCancelled
            }
            throw QWCLIInstallerError.commandFailed(raw)
        }
    }
}
