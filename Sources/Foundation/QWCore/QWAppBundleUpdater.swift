// QWAppBundleUpdater.swift — Verified .dmg staging and atomic Qwegn.app self-update helpers.

import Foundation

public struct QWStagedAppUpdate: Sendable, Equatable {
    public let stagedAppURL: URL
    public let stagingRootURL: URL

    public init(stagedAppURL: URL, stagingRootURL: URL) {
        self.stagedAppURL = stagedAppURL
        self.stagingRootURL = stagingRootURL
    }
}

public enum QWAppBundleUpdater {
    public static func resolveTargetAppURL(
        bundleURL: URL = Bundle.main.bundleURL,
        executablePath: String = CommandLine.arguments.first ?? ""
    ) -> URL {
        if bundleURL.pathExtension.lowercased() == "app" {
            return bundleURL.standardizedFileURL
        }
        let resolved = URL(fileURLWithPath: executablePath).resolvingSymlinksInPath().standardizedFileURL
        let comps = resolved.pathComponents
        if let appIdx = comps.lastIndex(where: { $0.hasSuffix(".app") }) {
            let prefix = comps[...appIdx].joined(separator: "/").replacingOccurrences(of: "//", with: "/")
            return URL(fileURLWithPath: prefix, isDirectory: true).standardizedFileURL
        }
        return URL(fileURLWithPath: "/Applications/Qwegn.app", isDirectory: true)
    }

    public static func shellSingleQuoted(_ value: String) -> String {
        "'\(value.replacingOccurrences(of: "'", with: "'\\''"))'"
    }

    public static func stageAppBundleFromVerifiedDmg(
        dmgURL: URL,
        expectedSHA256: String,
        targetAppURL: URL,
        fileManager: FileManager = .default
    ) throws -> QWStagedAppUpdate {
        guard try QWUpdateDownloader.verifyCachedPackage(at: dmgURL, expectedSHA256: expectedSHA256) else {
            throw QWUpdateError.missingVerifiedPackage
        }
        let mountURL = fileManager.temporaryDirectory
            .appendingPathComponent("qwegn-dmg-mount-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: mountURL, withIntermediateDirectories: true)

        let attach = runProcess("/usr/bin/hdiutil", arguments: [
            "attach", "-nobrowse", "-readonly", "-mountpoint", mountURL.path, dmgURL.path,
        ])
        guard attach.status == 0 else {
            removeDirectoryQuietly(mountURL)
            throw QWUpdateError.installerLaunchFailed("Failed to mount update .dmg: \(attach.output)")
        }
        defer { detachAndRemoveMountQuietly(mountURL) }

        let mountedApp = mountURL.appendingPathComponent("Qwegn.app", isDirectory: true)
        try validateStagedAppBundle(mountedApp, targetAppURL: targetAppURL, fileManager: fileManager)

        let stagingRoot = fileManager.temporaryDirectory
            .appendingPathComponent("qwegn-app-stage-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: stagingRoot, withIntermediateDirectories: true)
        let stagedApp = stagingRoot.appendingPathComponent("Qwegn.app", isDirectory: true)
        let copy = runProcess("/usr/bin/ditto", arguments: [mountedApp.path, stagedApp.path])
        guard copy.status == 0 else {
            removeDirectoryQuietly(stagingRoot)
            throw QWUpdateError.installerLaunchFailed("Failed to copy Qwegn.app from .dmg: \(copy.output)")
        }
        _ = runProcess("/usr/bin/xattr", arguments: ["-dr", "com.apple.quarantine", stagedApp.path])
        return QWStagedAppUpdate(stagedAppURL: stagedApp, stagingRootURL: stagingRoot)
    }

    public static func performAtomicSwapInPlace(
        staged: QWStagedAppUpdate,
        targetAppURL: URL,
        fileManager: FileManager = .default
    ) throws {
        let parentURL = targetAppURL.deletingLastPathComponent()
        if isParentWritable(parentURL, targetAppURL: targetAppURL, fileManager: fileManager) {
            try swapSynchronously(staged: staged, targetAppURL: targetAppURL, fileManager: fileManager)
            removeDirectoryQuietly(staged.stagingRootURL)
            return
        }
        let script = buildSwapBody(stagedPath: staged.stagedAppURL.path, targetPath: targetAppURL.path)
            + " && rm -rf \(shellSingleQuoted(staged.stagingRootURL.path))"
        let res = runAdminShellScript(script)
        guard res.status == 0 else {
            throw QWUpdateError.installerLaunchFailed(
                res.output.isEmpty ? "Administrator authorization canceled" : res.output
            )
        }
    }

    public static func buildDetachedSwapScript(
        pidToWait: Int32,
        staged: QWStagedAppUpdate,
        targetAppURL: URL,
        relaunchApp: Bool,
        pidsToStop: [Int32] = [],
        extraPidsToWait: [Int32] = [],
        preStopDelaySeconds: Double = 0
    ) -> String {
        let targetQ = shellSingleQuoted(targetAppURL.path)
        let parentQ = shellSingleQuoted(targetAppURL.deletingLastPathComponent().path)
        let stageRootQ = shellSingleQuoted(staged.stagingRootURL.path)
        let swapBody = buildSwapBody(stagedPath: staged.stagedAppURL.path, targetPath: targetAppURL.path)
        let escapedAdmin = swapBody
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let relaunchLine = relaunchApp ? "sleep 0.3\n  /usr/bin/open \(targetQ) >/dev/null 2>&1 || true\n" : ""

        let cleanStopPids = uniquePositivePids(pidsToStop)
        var waitSet = [pidToWait].filter { $0 > 0 }
        for p in uniquePositivePids(extraPidsToWait + cleanStopPids) where !waitSet.contains(p) {
            waitSet.append(p)
        }
        let waitListStr = waitSet.map(String.init).joined(separator: " ")

        var stopBlock = ""
        if !cleanStopPids.isEmpty {
            if preStopDelaySeconds > 0 {
                stopBlock += "sleep \(String(format: "%.2f", preStopDelaySeconds))\n"
            }
            let stopListStr = cleanStopPids.map(String.init).joined(separator: " ")
            stopBlock += """
            for sp in \(stopListStr); do
              kill -TERM "$sp" 2>/dev/null || true
            done
            """
            stopBlock += "\n"
        }

        return """
        #!/bin/sh
        trap '' HUP
        PID=\(pidToWait)
        WAIT_PIDS="\(waitListStr)"
        \(stopBlock)i=0
        while [ "$i" -lt 150 ]; do
          alive=0
          for wp in $WAIT_PIDS; do
            if kill -0 "$wp" 2>/dev/null; then
              alive=1
              break
            fi
          done
          [ "$alive" -eq 0 ] && break
          sleep 0.1
          i=$((i + 1))
        done
        if [ -w \(parentQ) ] && { [ ! -e \(targetQ) ] || [ -w \(targetQ) ]; }; then
          \(swapBody)
        else
          /usr/bin/osascript -e "do shell script \\"\(escapedAdmin)\\" with administrator privileges"
        fi
        RC=$?
        rm -rf \(stageRootQ) >/dev/null 2>&1 || true
        if [ "$RC" -eq 0 ]; then
          \(relaunchLine)exit 0
        fi
        exit "$RC"
        """
    }

    public static func launchDetachedSwapAndRelaunch(
        pidToWait: Int32 = ProcessInfo.processInfo.processIdentifier,
        staged: QWStagedAppUpdate,
        targetAppURL: URL,
        relaunchApp: Bool = true,
        pidsToStop: [Int32] = [],
        extraPidsToWait: [Int32] = [],
        preStopDelaySeconds: Double = 0
    ) throws {
        let scriptURL = staged.stagingRootURL.appendingPathComponent("apply_update.sh", isDirectory: false)
        let script = buildDetachedSwapScript(
            pidToWait: pidToWait,
            staged: staged,
            targetAppURL: targetAppURL,
            relaunchApp: relaunchApp,
            pidsToStop: pidsToStop,
            extraPidsToWait: extraPidsToWait,
            preStopDelaySeconds: preStopDelaySeconds
        )
        try Data(script.utf8).write(to: scriptURL, options: .atomic)
        _ = Darwin.chmod(scriptURL.path, 0o700)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/nohup")
        proc.arguments = ["/bin/sh", scriptURL.path]
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()
    }

    @discardableResult
    public static func relaunchAppBundle(at targetAppURL: URL) -> Bool {
        runProcess("/usr/bin/open", arguments: [targetAppURL.path]).status == 0
    }

    private static func uniquePositivePids(_ raw: [Int32]) -> [Int32] {
        var out: [Int32] = []
        for pid in raw where pid > 0 && !out.contains(pid) {
            out.append(pid)
        }
        return out
    }

    private static func validateStagedAppBundle(
        _ mountedApp: URL,
        targetAppURL: URL,
        fileManager: FileManager
    ) throws {
        let menuBin = mountedApp.appendingPathComponent("Contents/MacOS/qwg-menu").path
        let cliBin = mountedApp.appendingPathComponent("Contents/MacOS/qwg").path
        let agentBin = mountedApp.appendingPathComponent("Contents/MacOS/qwg-agent").path
        guard fileManager.isExecutableFile(atPath: menuBin),
              fileManager.isExecutableFile(atPath: cliBin),
              fileManager.isExecutableFile(atPath: agentBin) else {
            throw QWUpdateError.installerLaunchFailed("Mounted .dmg does not contain a valid Qwegn.app bundle")
        }
        let verify = runProcess("/usr/bin/codesign", arguments: ["--verify", "--deep", "--strict", mountedApp.path])
        guard verify.status == 0 else {
            throw QWUpdateError.installerLaunchFailed("Signature check failed on Qwegn.app: \(verify.output)")
        }
        if fileManager.fileExists(atPath: targetAppURL.path),
           let currentTeam = teamIdentifier(at: targetAppURL),
           teamIdentifier(at: mountedApp) != currentTeam {
            throw QWUpdateError.installerLaunchFailed("Update signature Team ID does not match installed Qwegn.app")
        }
    }

    private static func teamIdentifier(at appURL: URL) -> String? {
        let res = runProcess("/usr/bin/codesign", arguments: ["-dvv", appURL.path])
        guard res.status == 0 else { return nil }
        for line in res.output.components(separatedBy: .newlines) where line.hasPrefix("TeamIdentifier=") {
            let team = String(line.dropFirst("TeamIdentifier=".count)).trimmingCharacters(in: .whitespaces)
            return (team.isEmpty || team == "not set") ? nil : team
        }
        return nil
    }

    private static func buildSwapBody(stagedPath: String, targetPath: String) -> String {
        let stagedQ = shellSingleQuoted(stagedPath)
        let targetQ = shellSingleQuoted(targetPath)
        let backupQ = shellSingleQuoted("\(targetPath).prev.\(UUID().uuidString)")
        return "if [ -e \(targetQ) ]; then mv \(targetQ) \(backupQ); fi && "
            + "(mv \(stagedQ) \(targetQ) || { if [ -e \(backupQ) ]; then mv \(backupQ) \(targetQ); fi; exit 1; }) && "
            + "rm -rf \(backupQ)"
    }

    private static func swapSynchronously(
        staged: QWStagedAppUpdate,
        targetAppURL: URL,
        fileManager: FileManager
    ) throws {
        let backupURL = targetAppURL.deletingLastPathComponent()
            .appendingPathComponent("\(targetAppURL.lastPathComponent).prev.\(UUID().uuidString)", isDirectory: true)
        let hadExisting = fileManager.fileExists(atPath: targetAppURL.path)
        if hadExisting {
            try fileManager.moveItem(at: targetAppURL, to: backupURL)
        }
        do {
            try fileManager.moveItem(at: staged.stagedAppURL, to: targetAppURL)
        } catch {
            if hadExisting && fileManager.fileExists(atPath: backupURL.path) {
                try? fileManager.moveItem(at: backupURL, to: targetAppURL)
            }
            throw error
        }
        if fileManager.fileExists(atPath: backupURL.path) {
            removeDirectoryQuietly(backupURL)
        }
    }

    private static func isParentWritable(
        _ parentURL: URL,
        targetAppURL: URL,
        fileManager: FileManager
    ) -> Bool {
        guard fileManager.isWritableFile(atPath: parentURL.path) else { return false }
        if fileManager.fileExists(atPath: targetAppURL.path) {
            return fileManager.isWritableFile(atPath: targetAppURL.path) || fileManager.isDeletableFile(atPath: targetAppURL.path)
        }
        return true
    }

    private static func detachAndRemoveMountQuietly(_ mountURL: URL) {
        let first = runProcess("/usr/bin/hdiutil", arguments: ["detach", mountURL.path, "-quiet"])
        if first.status != 0 {
            _ = runProcess("/usr/bin/hdiutil", arguments: ["detach", mountURL.path, "-force", "-quiet"])
        }
        removeDirectoryQuietly(mountURL)
    }

    private static func removeDirectoryQuietly(_ url: URL) {
        try? FileManager.default.removeItem(at: url)
    }

    private static func runAdminShellScript(_ shellCommand: String) -> (status: Int32, output: String) {
        let escaped = shellCommand
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let script = "do shell script \"\(escaped)\" with administrator privileges"
        return runProcess("/usr/bin/osascript", arguments: ["-e", script])
    }

    private static func runProcess(_ executable: String, arguments: [String]) -> (status: Int32, output: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            let output = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return (proc.terminationStatus, output)
        } catch {
            return (1, error.localizedDescription)
        }
    }
}
