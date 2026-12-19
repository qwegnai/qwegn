// QWCLIInstallerTests.swift — Hermetic tests for Qwegn.app CLI symlink status and installation.

import Foundation
import XCTest
@testable import QWMenuBarUI

final class QWCLIInstallerTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-cli-inst-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func makeExecutable(at url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("#!/bin/sh\necho ok\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    }

    func testStatusAndSymlinkInstallAndRelink() throws {
        let root = try makeTempDir()
        let bundledCLI = root.appendingPathComponent("Qwegn.app/Contents/MacOS/qwg")
        let bundledAgent = root.appendingPathComponent("Qwegn.app/Contents/MacOS/qwg-agent")
        let otherCLI = root.appendingPathComponent("OldQwegn/qwg")
        try makeExecutable(at: bundledCLI)
        try makeExecutable(at: bundledAgent)
        try makeExecutable(at: otherCLI)

        let linkURL = root.appendingPathComponent("bin/qwg")
        let agentLinkURL = root.appendingPathComponent("bin/qwg-agent")

        XCTAssertEqual(
            QWCLIInstaller.status(linkPath: linkURL.path, bundledCLIPath: nil),
            .unavailable
        )
        XCTAssertEqual(
            QWCLIInstaller.status(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path),
            .notInstalled(linkPath: linkURL.path)
        )

        // Direct symlink creation creates missing parent directory and links cleanly.
        try QWCLIInstaller.installSymlink(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path)
        XCTAssertEqual(
            QWCLIInstaller.status(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path),
            .linkedToCurrentApp(
                linkPath: linkURL.path,
                targetPath: bundledCLI.resolvingSymlinksInPath().standardizedFileURL.path
            )
        )
        XCTAssertTrue(
            QWCLIInstaller.status(linkPath: agentLinkURL.path, bundledCLIPath: bundledAgent.path).isLinkedToCurrentApp
        )

        // Replace symlink pointing elsewhere and verify relink.
        try FileManager.default.removeItem(at: linkURL)
        try FileManager.default.createSymbolicLink(atPath: linkURL.path, withDestinationPath: otherCLI.path)
        XCTAssertEqual(
            QWCLIInstaller.status(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path),
            .linkedElsewhere(linkPath: linkURL.path, existingTarget: otherCLI.path)
        )
        try QWCLIInstaller.installSymlink(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path)
        XCTAssertTrue(
            QWCLIInstaller.status(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path).isLinkedToCurrentApp
        )

        // Regular file at destination is reported accurately.
        try FileManager.default.removeItem(at: linkURL)
        try makeExecutable(at: linkURL)
        XCTAssertEqual(
            QWCLIInstaller.status(linkPath: linkURL.path, bundledCLIPath: bundledCLI.path),
            .regularFileExists(linkPath: linkURL.path)
        )
    }

    func testStatusRecognizesSecondaryHomebrewLinkPath() throws {
        let root = try makeTempDir()
        let bundledCLI = root.appendingPathComponent("Qwegn.app/Contents/MacOS/qwg")
        try makeExecutable(at: bundledCLI)

        let usrLocalLink = root.appendingPathComponent("usr-local-bin/qwg")
        let brewLink = root.appendingPathComponent("homebrew-bin/qwg")

        XCTAssertEqual(
            QWCLIInstaller.status(
                linkPaths: [usrLocalLink.path, brewLink.path],
                bundledCLIPath: bundledCLI.path
            ),
            .notInstalled(linkPath: usrLocalLink.path)
        )

        try QWCLIInstaller.installSymlink(
            linkPath: brewLink.path,
            bundledCLIPath: bundledCLI.path,
            privilegedShellRunner: { cmd in
                XCTFail("Expected direct symlink write without privileged runner: \(cmd)")
            }
        )
        let status = QWCLIInstaller.status(
            linkPaths: [usrLocalLink.path, brewLink.path],
            bundledCLIPath: bundledCLI.path
        )
        XCTAssertEqual(
            status,
            .linkedToCurrentApp(
                linkPath: brewLink.path,
                targetPath: bundledCLI.resolvingSymlinksInPath().standardizedFileURL.path
            )
        )

        let suite = "ai.qwegn.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertFalse(
            QWCLIInstaller.shouldPromptOnFirstLaunch(
                defaults: defaults,
                bundlePath: "/Applications/Qwegn.app",
                cliStatus: status,
                environment: [:]
            )
        )
    }

    func testShellSingleQuotedAndFirstLaunchGate() {
        XCTAssertEqual(QWCLIInstaller.shellSingleQuoted("/Applications/My App's/qwg"), "'/Applications/My App'\\''s/qwg'")

        let suite = "ai.qwegn.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        XCTAssertTrue(
            QWCLIInstaller.shouldPromptOnFirstLaunch(
                defaults: defaults,
                bundlePath: "/Applications/Qwegn.app",
                cliStatus: .notInstalled(linkPath: "/usr/local/bin/qwg"),
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWCLIInstaller.shouldPromptOnFirstLaunch(
                defaults: defaults,
                bundlePath: "/Applications/Qwegn.app",
                cliStatus: .linkedToCurrentApp(linkPath: "/usr/local/bin/qwg", targetPath: "/Applications/Qwegn.app/Contents/MacOS/qwg"),
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWCLIInstaller.shouldPromptOnFirstLaunch(
                defaults: defaults,
                bundlePath: "/tmp/qwg-menu",
                cliStatus: .notInstalled(linkPath: "/usr/local/bin/qwg"),
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWCLIInstaller.shouldPromptOnFirstLaunch(
                defaults: defaults,
                bundlePath: "/Applications/Qwegn.app",
                cliStatus: .notInstalled(linkPath: "/usr/local/bin/qwg"),
                environment: ["XCTestConfigurationFilePath": "/tmp/test.xctestconfiguration"]
            )
        )
        defaults.set(true, forKey: QWCLIInstaller.firstLaunchDefaultsKey)
        XCTAssertFalse(
            QWCLIInstaller.shouldPromptOnFirstLaunch(
                defaults: defaults,
                bundlePath: "/Applications/Qwegn.app",
                cliStatus: .notInstalled(linkPath: "/usr/local/bin/qwg"),
                environment: [:]
            )
        )
    }

    func testFanHelperPromptPolicy() {
        XCTAssertTrue(
            QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
                newPolicy: "proactive",
                needsEnablement: true,
                isUpdating: false,
                environment: [:]
            )
        )
        XCTAssertTrue(
            QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
                newPolicy: "max",
                needsEnablement: true,
                isUpdating: false,
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
                newPolicy: "auto",
                needsEnablement: true,
                isUpdating: false,
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
                newPolicy: "proactive",
                needsEnablement: false,
                isUpdating: false,
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
                newPolicy: "max",
                needsEnablement: true,
                isUpdating: true,
                environment: [:]
            )
        )
        XCTAssertFalse(
            QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
                newPolicy: "max",
                needsEnablement: true,
                isUpdating: false,
                environment: ["XCTestConfigurationFilePath": "/tmp/test.xctestconfiguration"]
            )
        )
    }
}
