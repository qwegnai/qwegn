// QWAppBundleUpdaterTests.swift — Tests .dmg staging, signature validation, and atomic app swap.

import Foundation
import XCTest
@testable import QWCore

final class QWAppBundleUpdaterTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-app-upd-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func buildAdHocAppBundle(at appURL: URL, version: String) throws {
        let fm = FileManager.default
        let macOSDir = appURL.appendingPathComponent("Contents/MacOS", isDirectory: true)
        try fm.createDirectory(at: macOSDir, withIntermediateDirectories: true)
        let plist = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0"><dict>
            <key>CFBundleExecutable</key><string>qwg-menu</string>
            <key>CFBundleIdentifier</key><string>ai.qwegn.menu</string>
            <key>CFBundlePackageType</key><string>APPL</string>
            <key>CFBundleShortVersionString</key><string>\(version)</string>
        </dict></plist>
        """
        try Data(plist.utf8).write(to: appURL.appendingPathComponent("Contents/Info.plist"))
        let menuBin = macOSDir.appendingPathComponent("qwg-menu")
        let cliBin = macOSDir.appendingPathComponent("qwg")
        let agentBin = macOSDir.appendingPathComponent("qwg-agent")
        try Data("#!/bin/sh\necho menu-\(version)\n".utf8).write(to: menuBin)
        try Data("#!/bin/sh\necho cli-\(version)\n".utf8).write(to: cliBin)
        try Data("#!/bin/sh\necho agent-\(version)\n".utf8).write(to: agentBin)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: menuBin.path)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cliBin.path)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: agentBin.path)

        let sign = Process()
        sign.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
        sign.arguments = ["--force", "--deep", "--sign", "-", "--timestamp=none", appURL.path]
        sign.standardOutput = FileHandle.nullDevice
        sign.standardError = FileHandle.nullDevice
        try sign.run()
        sign.waitUntilExit()
        XCTAssertEqual(sign.terminationStatus, 0)
    }

    func testBuildDetachedSwapScriptAndResolveTargetAppURL() {
        let resolvedFromApp = QWAppBundleUpdater.resolveTargetAppURL(
            bundleURL: URL(fileURLWithPath: "/Applications/Qwegn.app"),
            executablePath: "/Applications/Qwegn.app/Contents/MacOS/qwg-menu"
        )
        XCTAssertEqual(resolvedFromApp.path, "/Applications/Qwegn.app")

        let resolvedFromNestedCLI = QWAppBundleUpdater.resolveTargetAppURL(
            bundleURL: URL(fileURLWithPath: "/usr/local/bin"),
            executablePath: "/Applications/Qwegn.app/Contents/MacOS/qwg"
        )
        XCTAssertEqual(resolvedFromNestedCLI.path, "/Applications/Qwegn.app")

        let staged = QWStagedAppUpdate(
            stagedAppURL: URL(fileURLWithPath: "/tmp/stage/Qwegn.app"),
            stagingRootURL: URL(fileURLWithPath: "/tmp/stage")
        )
        let script = QWAppBundleUpdater.buildDetachedSwapScript(
            pidToWait: 12345,
            staged: staged,
            targetAppURL: URL(fileURLWithPath: "/Applications/Qwegn.app"),
            relaunchApp: true
        )
        XCTAssertTrue(script.contains("PID=12345"))
        XCTAssertTrue(script.contains("/usr/bin/open '/Applications/Qwegn.app'"))
        XCTAssertTrue(script.contains("osascript"))
        XCTAssertTrue(script.contains("trap '' HUP"))

        let multiScript = QWAppBundleUpdater.buildDetachedSwapScript(
            pidToWait: 111,
            staged: staged,
            targetAppURL: URL(fileURLWithPath: "/Applications/Qwegn.app"),
            relaunchApp: true,
            pidsToStop: [111, 222, 111, -1],
            extraPidsToWait: [333],
            preStopDelaySeconds: 0.5
        )
        XCTAssertTrue(multiScript.contains("sleep 0.50"))
        XCTAssertTrue(multiScript.contains("for sp in 111 222; do"))
        XCTAssertTrue(multiScript.contains("WAIT_PIDS=\"111 333 222\""))
        XCTAssertTrue(multiScript.contains("sleep 0.3"))
        XCTAssertTrue(multiScript.contains("/usr/bin/open '/Applications/Qwegn.app'"))
    }

    func testRunningMenuPIDVerifiesExecutableBasename() throws {
        let dir = try makeTempDir()
        let lockURL = dir.appendingPathComponent("qwg-menu.lock")
        let myPid = ProcessInfo.processInfo.processIdentifier
        try "\(myPid)\n".write(to: lockURL, atomically: true, encoding: .utf8)
        XCTAssertNil(QWEngineInstanceLock.runningMenuPID(lockFilePath: lockURL.path))

        let tempLockURL = dir.appendingPathComponent("menu-acquire.lock")
        let fd = try QWEngineInstanceLock.acquireLockFile(
            at: tempLockURL.path,
            fallbackPIDPath: nil,
            alreadyRunning: { .menuAlreadyRunning(pid: $0) }
        )
        defer {
            _ = flock(fd, LOCK_UN)
            close(fd)
        }
        XCTAssertGreaterThanOrEqual(fd, 0)
        XCTAssertThrowsError(
            try QWEngineInstanceLock.acquireLockFile(
                at: tempLockURL.path,
                fallbackPIDPath: nil,
                alreadyRunning: { .menuAlreadyRunning(pid: $0) }
            )
        ) { error in
            XCTAssertEqual(error as? QWEngineInstanceError, .menuAlreadyRunning(pid: myPid))
        }
    }

    func testStageFromVerifiedDmgAndAtomicSwapUpdatesAppAndSymlinkedCLI() throws {
        if ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" {
            throw XCTSkip("Skip hdiutil disk-image mount test on virtualized GitHub Actions runners")
        }
        let root = try makeTempDir()
        let installDir = root.appendingPathComponent("Apps", isDirectory: true)
        let targetApp = installDir.appendingPathComponent("Qwegn.app", isDirectory: true)
        try buildAdHocAppBundle(at: targetApp, version: "0.50.0")

        let binDir = root.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: binDir, withIntermediateDirectories: true)
        let cliLink = binDir.appendingPathComponent("qwg")
        try FileManager.default.createSymbolicLink(
            atPath: cliLink.path,
            withDestinationPath: targetApp.appendingPathComponent("Contents/MacOS/qwg").path
        )

        let dmgStage = root.appendingPathComponent("dmg-src", isDirectory: true)
        try FileManager.default.createDirectory(at: dmgStage, withIntermediateDirectories: true)
        try buildAdHocAppBundle(at: dmgStage.appendingPathComponent("Qwegn.app", isDirectory: true), version: "0.51.0")
        let dmgURL = root.appendingPathComponent("Qwegn-0.51.0-macos-arm64.dmg")

        let hdi = Process()
        hdi.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
        hdi.arguments = ["create", "-volname", "Qwegn 0.51.0", "-srcfolder", dmgStage.path, "-ov", "-format", "UDZO", dmgURL.path]
        hdi.standardOutput = FileHandle.nullDevice
        hdi.standardError = FileHandle.nullDevice
        try hdi.run()
        hdi.waitUntilExit()
        XCTAssertEqual(hdi.terminationStatus, 0)

        let dmgHash = try QWUpdateDownloader.sha256Hex(ofFileAt: dmgURL)
        let staged = try QWAppBundleUpdater.stageAppBundleFromVerifiedDmg(
            dmgURL: dmgURL,
            expectedSHA256: dmgHash,
            targetAppURL: targetApp
        )
        try QWAppBundleUpdater.performAtomicSwapInPlace(staged: staged, targetAppURL: targetApp)

        let plistText = try String(contentsOf: targetApp.appendingPathComponent("Contents/Info.plist"), encoding: .utf8)
        XCTAssertTrue(plistText.contains("0.51.0"))

        let cliText = try String(contentsOf: cliLink.resolvingSymlinksInPath(), encoding: .utf8)
        XCTAssertTrue(cliText.contains("cli-0.51.0"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.stagingRootURL.path))
    }

    func testStageFromDmgFailsWhenAgentBinaryMissing() throws {
        if ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" {
            throw XCTSkip("Skip hdiutil disk-image mount test on virtualized GitHub Actions runners")
        }
        let root = try makeTempDir()
        let targetApp = root.appendingPathComponent("Target/Qwegn.app", isDirectory: true)
        try buildAdHocAppBundle(at: targetApp, version: "0.50.0")

        let dmgStage = root.appendingPathComponent("dmg-no-agent", isDirectory: true)
        let badApp = dmgStage.appendingPathComponent("Qwegn.app", isDirectory: true)
        try buildAdHocAppBundle(at: badApp, version: "0.51.0")
        try FileManager.default.removeItem(at: badApp.appendingPathComponent("Contents/MacOS/qwg-agent"))
        let dmgURL = root.appendingPathComponent("Qwegn-bad.dmg")

        let hdi = Process()
        hdi.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
        hdi.arguments = ["create", "-volname", "Qwegn Bad", "-srcfolder", dmgStage.path, "-ov", "-format", "UDZO", dmgURL.path]
        hdi.standardOutput = FileHandle.nullDevice
        hdi.standardError = FileHandle.nullDevice
        try hdi.run()
        hdi.waitUntilExit()
        XCTAssertEqual(hdi.terminationStatus, 0)

        let dmgHash = try QWUpdateDownloader.sha256Hex(ofFileAt: dmgURL)
        XCTAssertThrowsError(
            try QWAppBundleUpdater.stageAppBundleFromVerifiedDmg(
                dmgURL: dmgURL,
                expectedSHA256: dmgHash,
                targetAppURL: targetApp
            )
        )
    }
}
