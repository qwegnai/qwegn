// QWPullReceipt.swift — Hugging Face file fingerprints, pull receipts,
// and fast local-vs-remote pack diffing for delta updates.

import CryptoKit
import Foundation
import QWCore

/// Fingerprint of one downloadable repository file from Hugging Face tree metadata.
public struct QWPullFileFingerprint: Codable, Sendable, Equatable {
    public let path: String
    public let size: Int64
    public let gitOid: String?
    public let lfsOid: String?

    public init(path: String, size: Int64, gitOid: String? = nil, lfsOid: String? = nil) {
        self.path = path
        self.size = size
        self.gitOid = gitOid
        self.lfsOid = lfsOid
    }
}

/// Receipt saved inside a pulled pack folder to verify exact file revisions on disk.
public struct QWPullReceipt: Codable, Sendable, Equatable {
    public static let filename = ".qwg-pull-receipt.json"

    public let repoId: String
    public let commitSha: String?
    public let pulledAt: String
    public let files: [String: QWPullFileFingerprint]

    public init(
        repoId: String,
        commitSha: String? = nil,
        pulledAt: String,
        files: [String: QWPullFileFingerprint]
    ) {
        self.repoId = repoId
        self.commitSha = commitSha
        self.pulledAt = pulledAt
        self.files = files
    }

    public static func load(from packDirectory: URL) -> QWPullReceipt? {
        let url = packDirectory.appendingPathComponent(filename)
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(QWPullReceipt.self, from: data)
    }

    public static func save(_ receipt: QWPullReceipt, to packDirectory: URL) {
        let url = packDirectory.appendingPathComponent(filename)
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        guard let data = try? enc.encode(receipt) else { return }
        try? data.write(to: url, options: .atomic)
    }
}

/// Result of comparing remote downloadable repository files against a local pack folder.
public struct QWPullDiffSummary: Equatable, Sendable {
    public let changedFiles: [QWPullFileFingerprint]
    public let updateBytes: Int64

    public var updateAvailable: Bool { !changedFiles.isEmpty }
    public var updateFileCount: Int { changedFiles.count }

    public init(changedFiles: [QWPullFileFingerprint], updateBytes: Int64) {
        self.changedFiles = changedFiles
        self.updateBytes = updateBytes
    }
}

/// Parses HF file trees and diffs local model folders against remote fingerprints.
public enum QWPullDiff {
    public static let defaultInlineHashCapBytes: Int64 = 8 * 1024 * 1024

    private struct ManifestFileEntry: Decodable {
        let bytes: Int64?
        let sha256: String?
    }

    /// Extracts downloadable file fingerprints from an HF `/tree/main?recursive=true` JSON array.
    public static func parseHFFileTree(_ data: Data) throws -> [QWPullFileFingerprint] {
        guard let entries = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw NSError(
                domain: "QWCli.pull",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Unexpected HF tree response format"]
            )
        }
        return parseHFFileTreeEntries(entries)
    }

    /// Extracts downloadable file fingerprints from already-parsed HF tree JSON dictionaries.
    public static func parseHFFileTreeEntries(_ entries: [[String: Any]]) -> [QWPullFileFingerprint] {
        var out: [QWPullFileFingerprint] = []
        out.reserveCapacity(entries.count)
        for entry in entries {
            guard (entry["type"] as? String) == "file",
                  let path = entry["path"] as? String,
                  QWCli.shouldDownloadRepoFile(path) else { continue }
            let lfs = entry["lfs"] as? [String: Any]
            let lfsSize = (lfs?["size"] as? NSNumber)?.int64Value
            let directSize = (entry["size"] as? NSNumber)?.int64Value
            let size = max(0, lfsSize ?? directSize ?? 0)
            let gitOid = normalizedToken(entry["oid"] as? String)
            let lfsOid = normalizedToken(lfs?["oid"] as? String)
            out.append(QWPullFileFingerprint(path: path, size: size, gitOid: gitOid, lfsOid: lfsOid))
        }
        return out
    }

    /// Compares remote downloadable files against `localPackPath`, returning absent or changed files.
    public static func diff(
        remoteFiles: [QWPullFileFingerprint],
        localPackPath: String,
        maxInlineHashBytes: Int64 = defaultInlineHashCapBytes
    ) -> QWPullDiffSummary {
        let dir = resolvePackDirectory(localPackPath)
        let receipt = QWPullReceipt.load(from: dir)
        let manifest = loadPackManifest(from: dir)
        var changed: [QWPullFileFingerprint] = []
        var bytes: Int64 = 0
        for remote in remoteFiles {
            if !fileMatchesLocal(
                remote: remote,
                packDir: dir,
                receipt: receipt,
                manifest: manifest,
                maxInlineHashBytes: maxInlineHashBytes
            ) {
                changed.append(remote)
                bytes += max(0, remote.size)
            }
        }
        return QWPullDiffSummary(changedFiles: changed, updateBytes: bytes)
    }

    /// Resolves a model pack path (directory or file inside a pack) to its pack directory URL.
    public static func resolvePackDirectory(_ packPath: String) -> URL {
        let expanded = packPath.trimmingCharacters(in: .whitespacesAndNewlines).expandingTildePath
        let rawURL = URL(fileURLWithPath: expanded)
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: rawURL.path, isDirectory: &isDir), !isDir.boolValue {
            return rawURL.deletingLastPathComponent()
        }
        return rawURL
    }

    private static func fileMatchesLocal(
        remote: QWPullFileFingerprint,
        packDir: URL,
        receipt: QWPullReceipt?,
        manifest: [String: ManifestFileEntry],
        maxInlineHashBytes: Int64
    ) -> Bool {
        guard let dstURL = try? QWCli.validatedRelativeDestination(baseDir: packDir, relativePath: remote.path) else {
            return true
        }
        let fm = FileManager.default
        guard fm.fileExists(atPath: dstURL.path) else { return false }
        let resolvedURL = dstURL.resolvingSymlinksInPath()
        guard let attrs = try? fm.attributesOfItem(atPath: resolvedURL.path),
              let sizeNum = attrs[.size] as? NSNumber else {
            return false
        }
        let localSize = sizeNum.int64Value
        if remote.size > 0 && localSize != remote.size { return false }

        if let rec = receipt?.files[remote.path] {
            if let remoteLfs = normalizedToken(remote.lfsOid),
               let recLfs = normalizedToken(rec.lfsOid) {
                return recLfs.caseInsensitiveCompare(remoteLfs) == .orderedSame
                    && (rec.size == 0 || rec.size == localSize)
            }
            if let remoteGit = normalizedToken(remote.gitOid),
               let recGit = normalizedToken(rec.gitOid) {
                return recGit.caseInsensitiveCompare(remoteGit) == .orderedSame
                    && (rec.size == 0 || rec.size == localSize)
            }
        }

        if let remoteLfs = normalizedToken(remote.lfsOid) {
            if let sidecar = readSidecarSHA256(for: dstURL) {
                return sidecar.caseInsensitiveCompare(remoteLfs) == .orderedSame
            }
            if let entry = manifest[remote.path],
               let sha = normalizedToken(entry.sha256),
               entry.bytes == nil || entry.bytes == localSize {
                return sha.caseInsensitiveCompare(remoteLfs) == .orderedSame
            }
            if localSize <= maxInlineHashBytes,
               let computed = sha256Hex(of: resolvedURL) {
                return computed.caseInsensitiveCompare(remoteLfs) == .orderedSame
            }
            return true
        }

        if let remoteGit = normalizedToken(remote.gitOid),
           localSize <= maxInlineHashBytes,
           let computed = gitBlobSHA1Hex(of: resolvedURL) {
            return computed.caseInsensitiveCompare(remoteGit) == .orderedSame
        }
        return true
    }

    private static func loadPackManifest(from packDir: URL) -> [String: ManifestFileEntry] {
        let url = packDir.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([String: ManifestFileEntry].self, from: data) else {
            return [:]
        }
        return decoded
    }

    private static func readSidecarSHA256(for fileURL: URL) -> String? {
        let sidecarURL = URL(fileURLWithPath: fileURL.path + ".sha256")
        guard let text = try? String(contentsOf: sidecarURL, encoding: .utf8) else { return nil }
        let token = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: { $0.isWhitespace })
            .first
            .map(String.init)
        guard let hex = normalizedToken(token), hex.count == 64 else { return nil }
        return hex
    }

    private static func sha256Hex(of url: URL) -> String? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    public static func gitBlobSHA1Hex(of url: URL) -> String? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return gitBlobSHA1Hex(for: data)
    }

    public static func gitBlobSHA1Hex(for data: Data) -> String {
        var sha1 = Insecure.SHA1()
        let header = Data("blob \(data.count)\0".utf8)
        sha1.update(data: header)
        sha1.update(data: data)
        return sha1.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func normalizedToken(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else { return nil }
        return trimmed
    }
}
