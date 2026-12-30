// QWCli+AutoPull.swift — Hugging Face repo ID detection and auto-pull helper
// for `qwg run` and `qwg repl` when a requested `org/repo` pack is absent locally.

import Foundation
import QWCore

extension QWCli {
    private static let hfBlockedExtensions = [".qwp", ".safetensors", ".gguf"]

    /// Returns true when `ref` looks strictly like a two-segment Hugging Face `org/repo` ID.
    public static func isHuggingFaceRepoID(_ ref: String) -> Bool {
        let trimmed = ref.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.hasPrefix("/"),
              !trimmed.hasPrefix("~"),
              !trimmed.hasPrefix("."),
              !trimmed.contains(".."),
              !trimmed.contains("://"),
              trimmed.rangeOfCharacter(from: .whitespacesAndNewlines) == nil
        else { return false }

        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        let org = String(parts[0])
        let repo = String(parts[1])
        guard isValidHFSegment(org), isValidHFSegment(repo) else { return false }
        let lowerRepo = repo.lowercased()
        if hfBlockedExtensions.contains(where: { lowerRepo.hasSuffix($0) }) {
            return false
        }
        return true
    }

    private static func isValidHFSegment(_ seg: String) -> Bool {
        guard !seg.isEmpty, let first = seg.unicodeScalars.first else { return false }
        let isStartValid = CharacterSet.alphanumerics.contains(first)
        guard isStartValid else { return false }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        return seg.unicodeScalars.allSatisfy { allowed.contains($0) }
    }

    /// Returns ordered Hugging Face companion drafter repo candidates (DFlash2/DSpine) for a target `org/repo`.
    public static func companionDrafterRepoCandidates(
        for repoID: String,
        configuredCompanion: String? = nil
    ) -> [String] {
        QWModelRoot.companionDrafterRepoCandidates(
            primaryRepo: repoID,
            configuredCompanion: configuredCompanion
        )
    }

    /// Performs a bounded HTTP GET check against Hugging Face `?blobs=true` metadata.
    public static func defaultHFMetadataProbe(_ url: URL) throws -> (statusCode: Int, data: Data) {
        var req = URLRequest(url: url, timeoutInterval: 3.0)
        req.httpMethod = "GET"
        if let tok = ProcessInfo.processInfo.environment["HF_TOKEN"] ?? ProcessInfo.processInfo.environment["HUGGING_FACE_HUB_TOKEN"],
           !tok.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            req.setValue("Bearer \(tok.trimmingCharacters(in: .whitespacesAndNewlines))", forHTTPHeaderField: "Authorization")
        }
        let sem = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable {
            var code: Int = 0
            var data: Data = Data()
            var error: Error? = nil
        }
        let box = Box()
        let task = URLSession.shared.dataTask(with: req) { data, resp, err in
            box.error = err
            if let data { box.data = data }
            if let http = resp as? HTTPURLResponse { box.code = http.statusCode }
            sem.signal()
        }
        task.resume()
        if sem.wait(timeout: .now() + 3.5) == .timedOut {
            task.cancel()
            throw URLError(.timedOut)
        }
        if let err = box.error { throw err }
        return (box.code, box.data)
    }

    private static func companionPackQWPBytes(from blobsJSON: Data) -> Int64? {
        guard let obj = try? JSONSerialization.jsonObject(with: blobsJSON) as? [String: Any],
              let siblings = obj["siblings"] as? [[String: Any]] else {
            return nil
        }
        var total: Int64 = 0
        var sawQWP = false
        for s in siblings {
            guard let name = s["rfilename"] as? String, name.hasSuffix(".qwp") else { continue }
            guard let rawSize = s["size"] as? NSNumber else { continue }
            let sz = rawSize.int64Value
            guard sz > 0 else { continue }
            sawQWP = true
            total += sz
        }
        return sawQWP ? total : nil
    }

    private static func directoryFileBytes(at path: String, fileManager fm: FileManager) -> Int64 {
        guard let items = try? fm.contentsOfDirectory(atPath: path) else { return 0 }
        var total: Int64 = 0
        for item in items {
            let full = (path as NSString).appendingPathComponent(item)
            if let attrs = try? fm.attributesOfItem(atPath: full),
               let sz = attrs[.size] as? NSNumber {
                total += sz.int64Value
            }
        }
        return total
    }

    /// Best-effort pulls a small (`< 2 GiB`) companion `-DFlash2-`/`-DSpine-` repo when UMA and network allow.
    @discardableResult
    public static func autoPullCompanionDrafterIfAvailable(
        primaryRepo: String,
        primaryLocalPath: String,
        modelsDirectory: URL,
        skipDrafterPull: Bool,
        offline: Bool = false,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default,
        log: (String) -> Void = { line in
            FileHandle.standardError.write(Data((line + "\n").utf8))
        },
        probeMetadata: (URL) throws -> (statusCode: Int, data: Data) = defaultHFMetadataProbe,
        pull: (String, URL) throws -> URL = { repo, dest in
            try QWCli.pullCheckpoint(repo: repo, folder: dest)
        }
    ) -> URL? {
        let minHostRAM = 24 * 1_073_741_824
        guard !skipDrafterPull, !offline,
              environment["QW_OFFLINE"] != "1",
              environment["GITHUB_ACTIONS"] != "true",
              physicalMemoryBytes == nil || physicalMemoryBytes! >= minHostRAM else {
            return nil
        }
        let configuredCompanion = QWModelCatalog.loadPrimaryDescriptor(at: primaryLocalPath)?.qwegnCompanionQWP
        let candidates = companionDrafterRepoCandidates(for: primaryRepo, configuredCompanion: configuredCompanion)
        guard !candidates.isEmpty else { return nil }
        for cand in candidates {
            let leaf = String(cand.split(separator: "/")[1])
            let candDir = modelsDirectory.appendingPathComponent(leaf, isDirectory: true)
            if fileManager.fileExists(atPath: candDir.path), QWModelRoot(url: candDir).kind != nil {
                return candDir
            }
        }
        let primaryBytes = directoryFileBytes(at: primaryLocalPath, fileManager: fileManager)
        let maxDrafterBytes: Int64 = 2_147_483_648
        let reserveBytes: Int64 = 8 * 1_073_741_824
        for cand in candidates {
            guard let url = URL(string: "https://huggingface.co/api/models/\(cand)?blobs=true") else { continue }
            guard let resp = try? probeMetadata(url), resp.statusCode == 200,
                  let drafterBytes = companionPackQWPBytes(from: resp.data),
                  drafterBytes < maxDrafterBytes else {
                continue
            }
            if let hostRAM = physicalMemoryBytes,
               primaryBytes + drafterBytes + reserveBytes > Int64(hostRAM) {
                continue
            }
            log("qwg pull: companion drafter '\(cand)' found; pulling into \(modelsDirectory.path)...")
            do {
                return try pull(cand, modelsDirectory)
            } catch {
                log("qwg pull: warning: companion drafter pull '\(cand)' skipped (\(error))")
                return nil
            }
        }
        return nil
    }

    /// Reuses an existing complete local pack path, resumes incomplete `.part` HF downloads, or pulls absent `org/repo`.
    /// When `probeRemoteRepo` is provided, also best-effort pulls a matching companion drafter pack if available.
    public static func resolveOrAutoPullModelRef(
        rawRef: String,
        resolvedPath: String,
        modelsDirectory: URL,
        verb: String,
        fileManager: FileManager = .default,
        log: (String) -> Void = { line in
            FileHandle.standardError.write(Data((line + "\n").utf8))
        },
        autoPullCompanion: Bool = false,
        probeRemoteRepo: ((String) -> Bool)? = nil,
        pull: (String, URL) throws -> URL = { repo, dest in
            try QWCli.pullCheckpoint(repo: repo, folder: dest)
        }
    ) throws -> String {
        let trimmed = rawRef.trimmingCharacters(in: .whitespacesAndNewlines)
        let isHF = isHuggingFaceRepoID(trimmed)
        func pullCompanionIfNeeded(savedPath: String) {
            if let probeRemoteRepo {
                let configured = QWModelCatalog.loadPrimaryDescriptor(at: savedPath)?.qwegnCompanionQWP
                let candidates = companionDrafterRepoCandidates(for: trimmed, configuredCompanion: configured)
                let alreadyInstalled = candidates.contains { cand in
                    let candLeaf = String(cand.split(separator: "/")[1])
                    let candDir = modelsDirectory.appendingPathComponent(candLeaf, isDirectory: true)
                    return fileManager.fileExists(atPath: candDir.path) && QWModelRoot(url: candDir).kind != nil
                }
                if !alreadyInstalled, let match = candidates.first(where: probeRemoteRepo) {
                    log("\(verb): companion drafter '\(match)' found; pulling into \(modelsDirectory.path)...")
                    do {
                        _ = try pull(match, modelsDirectory)
                    } catch {
                        log("\(verb): warning: companion drafter pull '\(match)' skipped (\(error))")
                    }
                }
            } else if autoPullCompanion {
                _ = autoPullCompanionDrafterIfAvailable(
                    primaryRepo: trimmed,
                    primaryLocalPath: savedPath,
                    modelsDirectory: modelsDirectory,
                    skipDrafterPull: false,
                    fileManager: fileManager,
                    log: log,
                    pull: pull
                )
            }
        }
        if !resolvedPath.isEmpty && fileManager.fileExists(atPath: resolvedPath) {
            let root = QWModelRoot(url: URL(fileURLWithPath: resolvedPath))
            let needsResume = isHF && root.kind == nil && root.firstIncompletePartFile(fileManager: fileManager) != nil
            if !needsResume {
                return resolvedPath
            }
            log("\(verb): incomplete download detected at '\(resolvedPath)'; resuming '\(trimmed)'...")
            let saved = try pull(trimmed, modelsDirectory)
            pullCompanionIfNeeded(savedPath: saved.path)
            return saved.path
        }
        guard isHF else {
            return resolvedPath
        }
        let leaf = String(trimmed.split(separator: "/")[1])
        let localDir = modelsDirectory.appendingPathComponent(leaf, isDirectory: true)
        if fileManager.fileExists(atPath: localDir.path) {
            let root = QWModelRoot(url: localDir)
            if root.kind != nil {
                return localDir.path
            }
            if root.firstIncompletePartFile(fileManager: fileManager) != nil {
                log("\(verb): incomplete download detected at '\(localDir.path)'; resuming '\(trimmed)'...")
                let saved = try pull(trimmed, modelsDirectory)
                pullCompanionIfNeeded(savedPath: saved.path)
                return saved.path
            }
        }
        log("\(verb): model '\(trimmed)' not found locally; pulling from Hugging Face into \(modelsDirectory.path)...")
        let saved = try pull(trimmed, modelsDirectory)
        pullCompanionIfNeeded(savedPath: saved.path)
        return saved.path
    }
}
