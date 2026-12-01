// QWSMCHelperManager.swift — LaunchDaemon plist generation, status, and install orchestration.
// Supports SMAppService.daemon for Developer ID app bundles and LaunchDaemon installation
// via admin authorization or CLI root install for ad-hoc builds and .pkg packages.

import Darwin
import Foundation
import Security
import ServiceManagement

/// Installation and runtime health state of `qwg-smc-helper`.
public enum QWSMCHelperStatus: String, Sendable, Equatable {
    case active
    case requiresApproval
    case installedNotRunning
    case notInstalled
}

/// Manages LaunchDaemon installation, status inspection, and removal for `qwg-smc-helper`.
public enum QWSMCHelperManager {
    public enum ManagerError: Error, LocalizedError {
        case rootRequired(String)
        case helperBinaryMissing
        case commandFailed(String)
        case daemonUnreachable

        public var errorDescription: String? {
            switch self {
            case .rootRequired(let cmd): return "Root privileges required. Run: \(cmd)"
            case .helperBinaryMissing: return "qwg-smc-helper binary not found next to Qwegn.app or qwg"
            case .commandFailed(let msg): return msg
            case .daemonUnreachable: return "qwg-smc-helper installed, but /var/run/qwg-smc.sock did not respond"
            }
        }
    }

    /// LaunchDaemon XML plist for `/Library/LaunchDaemons/ai.qwegn.smc-helper.plist`.
    public static func systemLaunchDaemonPlistXML(
        binaryPath: String = QWSMCHelperConstants.installedBinaryPath
    ) -> String {
        let escaped = xmlEscaped(binaryPath)
        return """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0">
        <dict>
            <key>Label</key>
            <string>\(QWSMCHelperConstants.daemonLabel)</string>
            <key>ProgramArguments</key>
            <array>
                <string>\(escaped)</string>
            </array>
            <key>RunAtLoad</key>
            <true/>
            <key>KeepAlive</key>
            <true/>
            <key>StandardErrorPath</key>
            <string>/var/log/qwg-smc-helper.log</string>
        </dict>
        </plist>
        """
    }

    /// Finds a verified executable `qwg-smc-helper` across bundle, `/Applications`, and `/usr/local/libexec`.
    public static func locateHelperBinary(
        bundleURL: URL? = Bundle.main.bundleURL
    ) -> String? {
        var candidates: [String] = []
        if let bundleURL {
            candidates.append(bundleURL.appendingPathComponent("Contents/MacOS/qwg-smc-helper").path)
            candidates.append(bundleURL.appendingPathComponent("qwg-smc-helper").path)
        }
        candidates.append("/Applications/Qwegn.app/Contents/MacOS/qwg-smc-helper")
        candidates.append(QWSMCHelperConstants.installedBinaryPath)
        return candidates.first { isVerifiedHelperBinary(at: $0, appBundleURL: bundleURL) }
    }

    /// Probes the live helper socket and `launchd`/`SMAppService` registration state.
    public static func currentStatus(socketPath: String = QWSMCHelperConstants.socketPath) -> QWSMCHelperStatus {
        if QWSMCHelperClient.ping(socketPath: socketPath) {
            return .active
        }
        let svcStatus = SMAppService.daemon(plistName: QWSMCHelperConstants.plistFileName).status
        if svcStatus == .requiresApproval {
            return .requiresApproval
        }
        if FileManager.default.fileExists(atPath: QWSMCHelperConstants.systemPlistPath) || svcStatus == .enabled {
            return .installedNotRunning
        }
        return .notInstalled
    }

    /// Installs `/usr/local/libexec/qwg-smc-helper` and `/Library/LaunchDaemons/ai.qwegn.smc-helper.plist` (root only).
    public static func installSystemDaemon(sourceBinaryPath: String) throws {
        guard Darwin.geteuid() == 0 else {
            throw ManagerError.rootRequired("sudo qwg fan-helper install")
        }
        let srcURL = URL(fileURLWithPath: sourceBinaryPath).resolvingSymlinksInPath()
        var srcStat = Darwin.stat()
        guard FileManager.default.isExecutableFile(atPath: srcURL.path),
              isNonWritableRegularFileAndParent(at: srcURL.path, stOut: &srcStat) else {
            throw ManagerError.helperBinaryMissing
        }
        let fm = FileManager.default
        let libexecDir = URL(fileURLWithPath: QWSMCHelperConstants.installedBinaryPath).deletingLastPathComponent().path
        try fm.createDirectory(atPath: libexecDir, withIntermediateDirectories: true)
        _ = Darwin.chown(libexecDir, 0, 0)
        _ = Darwin.chmod(libexecDir, 0o755)

        let dstURL = URL(fileURLWithPath: QWSMCHelperConstants.installedBinaryPath)
        if srcURL.path != dstURL.resolvingSymlinksInPath().path {
            let stageURL = URL(fileURLWithPath: QWSMCHelperConstants.installedBinaryPath + ".staging.\(getpid())")
            try? fm.removeItem(at: stageURL)
            try fm.copyItem(at: srcURL, to: stageURL)
            _ = Darwin.chown(stageURL.path, 0, 0)
            _ = Darwin.chmod(stageURL.path, 0o755)
            _ = try fm.replaceItemAt(dstURL, withItemAt: stageURL)
        }
        _ = Darwin.chown(dstURL.path, 0, 0)
        _ = Darwin.chmod(dstURL.path, 0o755)

        let plistURL = URL(fileURLWithPath: QWSMCHelperConstants.systemPlistPath)
        let launchDaemonsDir = plistURL.deletingLastPathComponent().path
        try fm.createDirectory(atPath: launchDaemonsDir, withIntermediateDirectories: true)
        try systemLaunchDaemonPlistXML().write(to: plistURL, atomically: true, encoding: .utf8)
        _ = Darwin.chown(plistURL.path, 0, 0)
        _ = Darwin.chmod(plistURL.path, 0o644)

        let serviceTarget = "system/\(QWSMCHelperConstants.daemonLabel)"
        _ = runProcess("/bin/launchctl", args: ["bootout", serviceTarget])
        let bootRes = runProcess("/bin/launchctl", args: ["bootstrap", "system", plistURL.path])
        if bootRes.status != 0 {
            throw ManagerError.commandFailed("launchctl bootstrap failed: \(bootRes.output)")
        }
        _ = runProcess("/bin/launchctl", args: ["kickstart", "-k", serviceTarget])

        for _ in 0..<30 {
            if QWSMCHelperClient.ping() { return }
            Thread.sleep(forTimeInterval: 0.1)
        }
        throw ManagerError.daemonUnreachable
    }

    /// Stops `ai.qwegn.smc-helper`, restores System Auto fans, and removes daemon files (root only).
    public static func uninstallSystemDaemon() throws {
        guard Darwin.geteuid() == 0 else {
            throw ManagerError.rootRequired("sudo qwg fan-helper uninstall")
        }
        if QWSMCHelperClient.ping() {
            _ = QWSMCHelperClient.send("AUTO\n")
        }
        _ = runProcess("/bin/launchctl", args: ["bootout", "system/\(QWSMCHelperConstants.daemonLabel)"])
        let fm = FileManager.default
        try? fm.removeItem(atPath: QWSMCHelperConstants.systemPlistPath)
        var st = Darwin.stat()
        if Darwin.lstat(QWSMCHelperConstants.socketPath, &st) == 0 && (st.st_mode & S_IFMT) == S_IFSOCK {
            Darwin.unlink(QWSMCHelperConstants.socketPath)
        }
        try? fm.removeItem(atPath: QWSMCHelperConstants.installedBinaryPath)
    }

    /// Enables the privileged helper from `Qwegn.app` (via `SMAppService` if signed, else admin prompt).
    public static func enableFromApp(bundleURL: URL = Bundle.main.bundleURL) throws -> QWSMCHelperStatus {
        let current = currentStatus()
        if current == .active { return .active }

        let embeddedPlist = bundleURL.appendingPathComponent("Contents/Library/LaunchDaemons/\(QWSMCHelperConstants.plistFileName)").path
        if FileManager.default.fileExists(atPath: embeddedPlist), hasDeveloperIDTeamIdentifier(at: bundleURL) {
            let service = SMAppService.daemon(plistName: QWSMCHelperConstants.plistFileName)
            try? service.register()
            if service.status == .requiresApproval {
                return .requiresApproval
            }
            for _ in 0..<20 {
                if QWSMCHelperClient.ping() { return .active }
                Thread.sleep(forTimeInterval: 0.1)
            }
        }

        guard let helperPath = locateHelperBinary(bundleURL: bundleURL) else {
            throw ManagerError.helperBinaryMissing
        }
        let cmd = "\(shellSingleQuoted(helperPath)) --install"
        let res = runProcess("/usr/bin/osascript", args: ["-e", "do shell script \"\(appleScriptQuoted(cmd))\" with administrator privileges"])
        guard res.status == 0 else {
            throw ManagerError.commandFailed(res.output.isEmpty ? "Administrator authorization was canceled" : res.output)
        }
        let status = currentStatus()
        guard status == .active else {
            throw ManagerError.daemonUnreachable
        }
        return status
    }

    /// Disables and removes the privileged helper from `Qwegn.app`.
    public static func disableFromApp(bundleURL: URL = Bundle.main.bundleURL) throws -> QWSMCHelperStatus {
        let service = SMAppService.daemon(plistName: QWSMCHelperConstants.plistFileName)
        if service.status == .enabled || service.status == .requiresApproval {
            try? service.unregister()
        }
        if FileManager.default.fileExists(atPath: QWSMCHelperConstants.systemPlistPath) || QWSMCHelperClient.ping() {
            guard let helperPath = locateHelperBinary(bundleURL: bundleURL) else {
                throw ManagerError.helperBinaryMissing
            }
            let cmd = "\(shellSingleQuoted(helperPath)) --uninstall"
            let res = runProcess("/usr/bin/osascript", args: ["-e", "do shell script \"\(appleScriptQuoted(cmd))\" with administrator privileges"])
            guard res.status == 0 else {
                throw ManagerError.commandFailed(res.output.isEmpty ? "Administrator authorization was canceled" : res.output)
            }
        }
        return currentStatus()
    }

    public static func shellSingleQuoted(_ arg: String) -> String {
        "'" + arg.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    public static func appleScriptQuoted(_ script: String) -> String {
        script
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }

    private static func xmlEscaped(_ value: String) -> String {
        value
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    private static func isVerifiedHelperBinary(at rawPath: String, appBundleURL: URL?) -> Bool {
        let resolvedPath = URL(fileURLWithPath: rawPath).resolvingSymlinksInPath().path
        var st = Darwin.stat()
        guard FileManager.default.isExecutableFile(atPath: resolvedPath),
              isNonWritableRegularFileAndParent(at: resolvedPath, stOut: &st) else {
            return false
        }
        if resolvedPath == QWSMCHelperConstants.installedBinaryPath {
            return st.st_uid == 0
        }
        let helperURL = URL(fileURLWithPath: resolvedPath)
        guard hasValidStaticCodeSignature(at: helperURL) else { return false }
        if let appBundleURL, let appTeam = developerTeamIdentifier(at: appBundleURL) {
            return developerTeamIdentifier(at: helperURL) == appTeam
        }
        return st.st_uid == 0 || st.st_uid == Darwin.geteuid()
    }

    private static func isNonWritableRegularFileAndParent(at resolvedPath: String, stOut: inout Darwin.stat) -> Bool {
        guard Darwin.lstat(resolvedPath, &stOut) == 0,
              (stOut.st_mode & S_IFMT) == S_IFREG,
              (stOut.st_mode & 0o022) == 0 else {
            return false
        }
        let parentDir = URL(fileURLWithPath: resolvedPath).deletingLastPathComponent().resolvingSymlinksInPath().path
        var parentSt = Darwin.stat()
        guard Darwin.lstat(parentDir, &parentSt) == 0,
              (parentSt.st_mode & S_IFMT) == S_IFDIR,
              (parentSt.st_mode & 0o022) == 0 else {
            return false
        }
        return true
    }

    private static func hasValidStaticCodeSignature(at binaryURL: URL) -> Bool {
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(binaryURL as CFURL, [], &code) == errSecSuccess,
              let staticCode = code else {
            return false
        }
        return SecStaticCodeCheckValidity(staticCode, [], nil) == errSecSuccess
    }

    private static func developerTeamIdentifier(at url: URL) -> String? {
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess,
              let staticCode = code else {
            return nil
        }
        var info: CFDictionary?
        let flags = SecCSFlags(rawValue: kSecCSSigningInformation)
        guard SecCodeCopySigningInformation(staticCode, flags, &info) == errSecSuccess,
              let dict = info as? [String: Any],
              let team = dict[kSecCodeInfoTeamIdentifier as String] as? String,
              !team.isEmpty else {
            return nil
        }
        return team
    }

    private static func hasDeveloperIDTeamIdentifier(at bundleURL: URL) -> Bool {
        developerTeamIdentifier(at: bundleURL) != nil
    }

    private static func runProcess(_ executable: String, args: [String]) -> (status: Int32, output: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = args
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
        } catch {
            return (1, error.localizedDescription)
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        let text = (String(data: data, encoding: .utf8) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return (proc.terminationStatus, text)
    }
}
