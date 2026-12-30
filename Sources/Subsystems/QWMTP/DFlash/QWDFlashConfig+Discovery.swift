// QWDFlashConfig+Discovery.swift — Target-aware and backend-aware DFlash 2 / DSpine
// drafter pack auto-discovery and quantization preference ranking.
import Foundation
import QWCore
import QWLoad

extension QWDFlashConfig {
    internal static func discoverInstalledDrafterPath(
        in modelsDirectory: URL = URL(fileURLWithPath: QWPaths.modelsDirectoryPath),
        dspineOnly: Bool
    ) -> String {
        let fm = FileManager.default
        guard fm.fileExists(atPath: modelsDirectory.path),
              let entries = try? fm.contentsOfDirectory(
                  at: modelsDirectory, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]
              ) else {
            return ""
        }
        var dflashMatches: [String] = []
        var dspineMatches: [String] = []
        for url in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let isDir = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            guard isDir || url.pathExtension == "qwp", isDrafterPack(at: url) else { continue }
            let cfg = load(from: url)
            if cfg.isDSpine {
                dspineMatches.append(url.path)
            } else if !dspineOnly {
                dflashMatches.append(url.path)
            }
        }
        let rankSort: (String, String) -> Bool = { lhs, rhs in
            let lr = Self.drafterQuantPreferenceRank(lhs)
            let rr = Self.drafterQuantPreferenceRank(rhs)
            return lr != rr ? lr > rr : lhs < rhs
        }
        if dspineOnly { return dspineMatches.sorted(by: rankSort).first ?? "" }
        if let first = dflashMatches.sorted(by: rankSort).first {
            return first
        }
        return dspineMatches.sorted(by: rankSort).first ?? ""
    }

    public static let defaultDSpinePackPath: String =
        discoverInstalledDrafterPath(dspineOnly: true)

    public static let defaultPackPath: String =
        discoverInstalledDrafterPath(dspineOnly: false)

    /// Scans `<target>/`, sibling `<targetPrefix>-{DFlash2,DSpine}-*`, and `~/.qwg/models` for a compatible drafter pack.
    public static func defaultPackPath(
        for target: QWModelDescriptor?,
        targetPackPath: String? = nil,
        preferDSpine: Bool = false
    ) -> String {
        resolveAutoDrafterPath(
            for: target,
            targetPackPath: targetPackPath,
            modelsDirectory: URL(fileURLWithPath: QWPaths.modelsDirectoryPath),
            preferDSpine: preferDSpine
        )
    }

    public static func defaultPackPath(
        for target: QWModelDescriptor?,
        modelsDirectory: URL,
        targetPackPath: String? = nil,
        preferDSpine: Bool = false
    ) -> String {
        resolveAutoDrafterPath(
            for: target,
            targetPackPath: targetPackPath,
            modelsDirectory: modelsDirectory,
            preferDSpine: preferDSpine
        )
    }

    internal static func isCompatibleConfig(_ cfg: QWDFlashConfig, target: QWModelDescriptor) -> Bool {
        let layerBound = cfg.usesVirtualCapture(for: target)
            ? max(target.numLayers, target.executionPlan.count)
            : target.numLayers
        return cfg.hiddenSize == target.hidden
            && cfg.vocabSize == target.vocab
            && !cfg.targetLayerIds.isEmpty
            && cfg.targetLayerIds.allSatisfy { (0...layerBound).contains($0) }
    }

    internal static func stripQuantSuffixTokens(_ dirName: String) -> String {
        QWModelRoot.stripQuantSuffixTokens(dirName)
    }

    internal static func stripTrailingRevisionSuffix(_ stem: String) -> String? {
        QWModelRoot.stripTrailingRevisionSuffix(stem)
    }

    private static func resolveLocalNestedDrafter(
        targetPackPath: String?,
        target: QWModelDescriptor?,
        preferDSpine: Bool
    ) -> (nestedMatch: String?, targetPrefixLower: String?, parentDir: URL?) {
        guard let rawTarget = targetPackPath?.trimmingCharacters(in: .whitespacesAndNewlines), !rawTarget.isEmpty else {
            return (nil, nil, nil)
        }
        let fm = FileManager.default
        let tURL = rawTarget.expandingTildePath.canonicalFileURL
        var isDirObj: ObjCBool = false
        let exists = fm.fileExists(atPath: tURL.path, isDirectory: &isDirObj)
        let tDir = ((exists && !isDirObj.boolValue) || tURL.pathExtension == "qwp")
            ? tURL.deletingLastPathComponent()
            : tURL
        let localCandidates = [
            tDir.appendingPathComponent("dflash.qwp"),
            tDir.appendingPathComponent("assets/dflash.qwp"),
            tDir.appendingPathComponent("dflash_draft"),
            tDir.appendingPathComponent("assets/dflash_draft"),
            tDir.appendingPathComponent("dspine.qwp"),
            tDir.appendingPathComponent("assets/dspine.qwp"),
            tDir.appendingPathComponent("dspine_draft"),
            tDir.appendingPathComponent("assets/dspine_draft"),
            tDir.appendingPathComponent("drafter")
        ]
        for url in localCandidates where fm.fileExists(atPath: url.path) && isDrafterPack(at: url) {
            let cfg = load(from: url, target: target)
            guard cfg.isDSpine == preferDSpine else { continue }
            if let target {
                if Self.isCompatibleConfig(cfg, target: target) {
                    return (url.path, nil, nil)
                }
            } else {
                return (url.path, nil, nil)
            }
        }
        let stripped = stripQuantSuffixTokens(tDir.lastPathComponent).lowercased()
        let prefix = stripped.isEmpty ? nil : stripped
        let parent = tDir.deletingLastPathComponent()
        return (nil, prefix, fm.fileExists(atPath: parent.path) ? parent : nil)
    }

    /// Resolves nested (`dflash_draft/`, `dflash.qwp`) or sibling (`<prefix>-{DFlash2,DSpine}-*`) drafter packs.
    public static func resolveAutoDrafterPath(
        for target: QWModelDescriptor?,
        targetPackPath: String? = nil,
        modelsDirectory: URL = URL(fileURLWithPath: QWPaths.modelsDirectoryPath),
        preferDSpine: Bool = false,
        requirePrefixMatch: Bool = false
    ) -> String {
        let local = resolveLocalNestedDrafter(targetPackPath: targetPackPath, target: target, preferDSpine: preferDSpine)
        if let nested = local.nestedMatch { return nested }
        guard let target else {
            return requirePrefixMatch ? "" : (preferDSpine ? defaultDSpinePackPath : defaultPackPath)
        }

        let fm = FileManager.default
        var searchRoots: [URL] = []
        if let parentDir = local.parentDir { searchRoots.append(parentDir) }
        if fm.fileExists(atPath: modelsDirectory.path),
           !searchRoots.contains(where: { $0.standardizedFileURL == modelsDirectory.standardizedFileURL }) {
            searchRoots.append(modelsDirectory)
        }

        var exactPrefixDFlash: [String] = []
        var revPrefixDFlash: [String] = []
        var dflashMatches: [String] = []
        var exactPrefixDSpine: [String] = []
        var revPrefixDSpine: [String] = []
        var dspineMatches: [String] = []
        var seenPaths = Set<String>()
        for rootDir in searchRoots {
            guard let entries = try? fm.contentsOfDirectory(
                at: rootDir, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]
            ) else { continue }
            for url in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let stdPath = url.standardizedFileURL.path
                guard seenPaths.insert(stdPath).inserted else { continue }
                let isDir = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
                guard isDir || url.pathExtension == "qwp", isDrafterPack(at: url) else { continue }
                let cfg = load(from: url, target: target)
                guard Self.isCompatibleConfig(cfg, target: target) else { continue }
                let lowerName = url.lastPathComponent.lowercased()
                let revPfx = local.targetPrefixLower.flatMap(Self.stripTrailingRevisionSuffix)
                if cfg.isDSpine {
                    if let pfx = local.targetPrefixLower, lowerName.hasPrefix(pfx + "-dspine") {
                        exactPrefixDSpine.append(url.path)
                    } else if let rPfx = revPfx, lowerName.hasPrefix(rPfx + "-dspine") {
                        revPrefixDSpine.append(url.path)
                    } else {
                        dspineMatches.append(url.path)
                    }
                } else if let pfx = local.targetPrefixLower, lowerName.hasPrefix(pfx + "-dflash2") {
                    exactPrefixDFlash.append(url.path)
                } else if let rPfx = revPfx, lowerName.hasPrefix(rPfx + "-dflash2") {
                    revPrefixDFlash.append(url.path)
                } else {
                    dflashMatches.append(url.path)
                }
            }
        }
        let rankSort: (String, String) -> Bool = { lhs, rhs in
            let lr = Self.drafterQuantPreferenceRank(lhs)
            let rr = Self.drafterQuantPreferenceRank(rhs)
            return lr != rr ? lr > rr : lhs < rhs
        }
        let orderedBuckets: [[String]]
        if requirePrefixMatch {
            orderedBuckets = preferDSpine
                ? [exactPrefixDSpine, revPrefixDSpine, exactPrefixDFlash, revPrefixDFlash]
                : [exactPrefixDFlash, revPrefixDFlash, exactPrefixDSpine, revPrefixDSpine]
        } else {
            orderedBuckets = preferDSpine
                ? [exactPrefixDSpine, revPrefixDSpine, dspineMatches, exactPrefixDFlash, revPrefixDFlash, dflashMatches]
                : [exactPrefixDFlash, revPrefixDFlash, dflashMatches, exactPrefixDSpine, revPrefixDSpine, dspineMatches]
        }
        for bucket in orderedBuckets {
            if let first = bucket.sorted(by: rankSort).first { return first }
        }
        return ""
    }

    /// Ranks compatible drafter packs so pure 4-bit SHVQ precedes HQ4 and mixed sub-4-bit packs.
    public static func drafterQuantPreferenceRank(_ packPath: String) -> Int {
        let lower = URL(fileURLWithPath: packPath).lastPathComponent.lowercased()
        let hasSub4Bit = lower.contains("shvq3") || lower.contains("shvq2") || lower.contains("shvq15")
        if lower.contains("shvq4") && !hasSub4Bit { return 2 }
        return hasSub4Bit ? 0 : 1
    }
}
