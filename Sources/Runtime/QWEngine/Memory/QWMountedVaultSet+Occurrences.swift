// QWMountedVaultSet+Occurrences.swift — Exact literal/symbol occurrence search
// across mounted Cognitive Vault v2 packs using the universal inverted index.

import Foundation
import QWCore
import QWDecision

extension QWMountedVaultSet {
    /// Searches all matching files in `activePacks` for exact line occurrences of `query`,
    /// enforcing symlink containment, path filters, and prompt-injection quarantine.
    func recallOccurrences(
        query: String,
        activePacks: [PackMount],
        options: RecallOptions,
        t0: CFAbsoluteTime
    ) -> QWVaultV2RecallOutcome {
        let parsed = Self.parseOccurrenceTerms(query)
        let screenMode = options.screenPassages ? "local-only" : "disabled"
        guard !parsed.lineTerms.isEmpty else {
            return QWVaultV2RecallOutcome(
                mountedPacks: activePacks.map(\.packName), recalledFiles: [], recalledItems: [],
                astSlices: [], quarantinedCount: 0, quarantinedItems: [], estimatedTokens: 0,
                screenMode: screenMode, latencyMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, recallBlock: ""
            )
        }

        let multiPack = activePacks.count > 1
        var quarantined: [QWVaultV2QuarantinedItem] = []
        var recalledFiles: [String] = []
        var recalledItems: [QWVaultV2RecalledItem] = []
        var matchSections: [String] = []
        var totalLineMatches = 0
        var totalFilesMatched = 0
        var usedTokens = 48

        struct FileMatchGroup {
            let pack: PackMount
            let entry: QWMemoryManifest.FileEntry
            let displayPath: String
            let lines: [(lineNumber: Int, text: String)]
        }
        var groups: [FileMatchGroup] = []

        for p in activePacks {
            let includeCortex = options.includeCortexFiles || !p.isPrimaryCortex
            let entryByPath = Dictionary(uniqueKeysWithValues: p.manifest.files.map { ($0.relativePath, $0) })
            let idx = QWMemoryInvertedIndex.resolve(rootURL: p.rootURL, manifest: p.manifest, preloaded: p.spanIndex)

            let allowedPred: (String) -> Bool = { relPath in
                guard let entry = entryByPath[relPath] else { return false }
                if !includeCortex && entry.inCortex { return false }
                let fileCid = "\(p.packName)::\(relPath)"
                if options.excludedPaths.contains(relPath) || options.excludedPaths.contains(fileCid) {
                    return false
                }
                return Self.matchesPathFilters(relativePath: relPath, packName: p.packName, options: options)
            }

            let candidatePaths: [String]
            if !parsed.indexTokens.isEmpty {
                candidatePaths = idx.candidatePathsForTerms(
                    parsed.indexTokens,
                    requireAll: parsed.requireAll,
                    allowedPaths: allowedPred
                )
            } else {
                candidatePaths = p.manifest.files.map(\.relativePath).filter(allowedPred).sorted()
            }

            for relPath in candidatePaths {
                guard let entry = entryByPath[relPath],
                      let text = QWDocumentIngestor.readFormattedText(for: entry, rootURL: p.rootURL),
                      !text.isEmpty else {
                    continue
                }
                if options.screenPassages && QWCognitiveRails.hasPromptInjectionPattern(text) {
                    quarantined.append(QWVaultV2QuarantinedItem(
                        id: "\(p.packName)::\(relPath)",
                        reason: "local_injection_pattern",
                        injectionScore: 0.99
                    ))
                    continue
                }
                let fileLines = text.components(separatedBy: .newlines)
                var matchedLines: [(lineNumber: Int, text: String)] = []
                for (lineIdx, rawLine) in fileLines.enumerated() {
                    let matches: Bool
                    if parsed.requireAll {
                        matches = parsed.lineTerms.allSatisfy { term in
                            parsed.caseSensitive ? rawLine.contains(term) : rawLine.localizedCaseInsensitiveContains(term)
                        }
                    } else {
                        matches = parsed.lineTerms.contains { term in
                            parsed.caseSensitive ? rawLine.contains(term) : rawLine.localizedCaseInsensitiveContains(term)
                        }
                    }
                    if matches {
                        let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
                        let clipped = trimmed.count > 180 ? (String(trimmed.prefix(180)) + "...") : trimmed
                        matchedLines.append((lineIdx + 1, clipped))
                    }
                }
                if !matchedLines.isEmpty {
                    totalFilesMatched += 1
                    totalLineMatches += matchedLines.count
                    let displayPath = multiPack ? "\(p.packName):\(relPath)" : relPath
                    groups.append(FileMatchGroup(pack: p, entry: entry, displayPath: displayPath, lines: matchedLines))
                }
            }
        }

        groups.sort { a, b in
            if a.lines.count != b.lines.count { return a.lines.count > b.lines.count }
            return a.displayPath < b.displayPath
        }

        var shownMatches = 0
        let fileCap = max(options.maxFiles, 20)
        let perFileLineCap = groups.count > 4 ? max(2, min(12, options.maxTokens / max(1, groups.count * 65))) : 12
        let overflowReserve = groups.count > 4 ? min(192, max(64, groups.count * 8)) : 0
        let bodyBudget = max(256, options.maxTokens - overflowReserve)
        var omittedGroups: [FileMatchGroup] = []
        for (idx, group) in groups.enumerated() {
            if recalledItems.count >= fileCap {
                omittedGroups.append(contentsOf: groups[idx...])
                break
            }
            let shortSHA = String(group.entry.sha256.prefix(8))
            var blockLines: [String] = []
            for m in group.lines.prefix(perFileLineCap) {
                blockLines.append("[OCCURRENCE: \(group.displayPath)#L\(m.lineNumber) sha256:\(shortSHA)] \(m.text)")
            }
            if group.lines.count > perFileLineCap {
                blockLines.append("  (+\(group.lines.count - perFileLineCap) more match(es) in \(group.displayPath))")
            }
            let section = blockLines.joined(separator: "\n") + "\n"
            let est = max(1, (section.utf8.count + 3) / 4)
            if !recalledItems.isEmpty && usedTokens + est > bodyBudget {
                omittedGroups.append(contentsOf: groups[idx...])
                break
            }
            matchSections.append(section)
            shownMatches += min(perFileLineCap, group.lines.count)
            recalledFiles.append(group.displayPath)
            recalledItems.append(QWVaultV2RecalledItem(
                packName: group.pack.packName,
                workspace: group.pack.rootURL.path,
                relativePath: group.entry.relativePath,
                sourceKind: group.entry.sourceKind.rawValue,
                anchor: "#L\(group.lines[0].lineNumber)",
                rrfScore: Double(group.lines.count),
                relevanceScore: 1.0,
                injectionScore: 0.0
            ))
            usedTokens += est
        }
        if !omittedGroups.isEmpty {
            let maxListed = 20
            let preview = omittedGroups.prefix(maxListed).map { "\($0.displayPath) (\($0.lines.count))" }.joined(separator: ", ")
            let moreSuffix = omittedGroups.count > maxListed ? ", ... (+\(omittedGroups.count - maxListed) more)" : ""
            let overflowLine = "[OCCURRENCES OVERFLOW: +\(omittedGroups.count) file(s): \(preview)\(moreSuffix)]\n"
            matchSections.append(overflowLine)
            usedTokens += max(1, (overflowLine.utf8.count + 3) / 4)
        }

        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        guard !matchSections.isEmpty else {
            return QWVaultV2RecallOutcome(
                mountedPacks: activePacks.map(\.packName), recalledFiles: [], recalledItems: [],
                astSlices: [], quarantinedCount: quarantined.count, quarantinedItems: quarantined,
                estimatedTokens: 0, screenMode: screenMode, latencyMs: latencyMs, recallBlock: ""
            )
        }
        let packBanner = activePacks.map(\.packName).joined(separator: "+")
        var block = "\n<|memory_vault_recall|>\n"
        block += "[QWG VAULT OCCURRENCES: \(totalFilesMatched) file(s), \(totalLineMatches) match(es) (\(shownMatches) shown) in '\(packBanner)']\n"
        block += matchSections.joined(separator: "\n")
        if !block.hasSuffix("\n") { block += "\n" }
        block += "</|memory_vault_recall|>"

        return QWVaultV2RecallOutcome(
            mountedPacks: activePacks.map(\.packName),
            recalledFiles: recalledFiles,
            recalledItems: recalledItems,
            astSlices: [],
            quarantinedCount: quarantined.count,
            quarantinedItems: quarantined,
            estimatedTokens: usedTokens,
            screenMode: screenMode,
            latencyMs: latencyMs,
            recallBlock: block
        )
    }

    private static func parseOccurrenceTerms(_ query: String) -> (
        lineTerms: [String], indexTokens: [String], requireAll: Bool, caseSensitive: Bool
    ) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ([], [], true, false) }

        var lineTerms: [String] = []
        if trimmed.hasPrefix("\""), trimmed.hasSuffix("\""), trimmed.count >= 3 {
            lineTerms = [String(trimmed.dropFirst().dropLast())]
        } else {
            lineTerms = trimmed
                .split(whereSeparator: \.isWhitespace)
                .map { String($0).trimmingCharacters(in: CharacterSet(charactersIn: "\"'")) }
                .filter { $0.count >= 2 }
        }
        if lineTerms.isEmpty { lineTerms = [trimmed] }

        var idxTokens: [String] = []
        var seen: Set<String> = []
        for term in lineTerms {
            for sub in term.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }) where sub.count >= 3 {
                let s = String(sub)
                if seen.insert(s).inserted { idxTokens.append(s) }
            }
        }
        let hasCamelOrSnake = lineTerms.contains { t in
            t.contains("_") || t.contains(".") || t.contains("(") || (t.contains(where: \.isUppercase) && t.contains(where: \.isLowercase))
        }
        return (lineTerms, idxTokens, lineTerms.count <= 2, hasCamelOrSnake)
    }
}
