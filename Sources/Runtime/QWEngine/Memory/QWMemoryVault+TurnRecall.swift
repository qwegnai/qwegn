// QWMemoryVault+TurnRecall.swift — Synchronous Vault v2 surgical span + 1-hop AST turn recall
// and per-turn frozen `<|memory_delta|>` snapshots for 100% multi-turn prefix-cache invariance.
import Foundation
import QWCore
import QWDecision

extension QWMemoryVault {
    public struct FrozenTurnDelta: Sendable, Equatable {
        public let deltaBlock: String
        public let diskDigests: [String: String]

        public init(deltaBlock: String = "", diskDigests: [String: String] = [:]) {
            self.deltaBlock = deltaBlock
            self.diskDigests = diskDigests
        }
    }

    private final class TurnRecallCacheStore: @unchecked Sendable {
        static let maxRecallEntries = 2_048
        static let recallEvictBatch = 512
        static let maxTailDeltaEntries = 1_024
        static let tailDeltaEvictBatch = 256

        let lock = NSLock()
        var v2RecallCache: [String: VaultRecallResult] = [:]
        var v2RecallOrder: [String] = []
        var tailDeltaCache: [String: FrozenTurnDelta] = [:]
        var tailDeltaOrder: [String] = []

        func readRecall(forKey key: String) -> VaultRecallResult? {
            guard let value = v2RecallCache[key] else { return nil }
            promote(&v2RecallOrder, key: key)
            return value
        }

        func readTailDelta(forKey key: String) -> FrozenTurnDelta? {
            guard let value = tailDeltaCache[key] else { return nil }
            promote(&tailDeltaOrder, key: key)
            return value
        }

        func storeRecall(_ value: VaultRecallResult, forKey key: String) {
            if v2RecallCache[key] == nil {
                if v2RecallCache.count >= Self.maxRecallEntries {
                    let dropCount = min(Self.recallEvictBatch, v2RecallOrder.count)
                    for oldKey in v2RecallOrder.prefix(dropCount) {
                        v2RecallCache.removeValue(forKey: oldKey)
                    }
                    v2RecallOrder.removeFirst(dropCount)
                }
                v2RecallOrder.append(key)
            } else {
                promote(&v2RecallOrder, key: key)
            }
            v2RecallCache[key] = value
        }

        func storeTailDelta(_ value: FrozenTurnDelta, forKey key: String) {
            if tailDeltaCache[key] == nil {
                if tailDeltaCache.count >= Self.maxTailDeltaEntries {
                    let dropCount = min(Self.tailDeltaEvictBatch, tailDeltaOrder.count)
                    for oldKey in tailDeltaOrder.prefix(dropCount) {
                        tailDeltaCache.removeValue(forKey: oldKey)
                    }
                    tailDeltaOrder.removeFirst(dropCount)
                }
                tailDeltaOrder.append(key)
            } else {
                promote(&tailDeltaOrder, key: key)
            }
            tailDeltaCache[key] = value
        }

        private func promote(_ order: inout [String], key: String) {
            if order.last == key { return }
            if let idx = order.firstIndex(of: key) {
                order.remove(at: idx)
            }
            order.append(key)
        }
    }

    private static let turnCacheStore = TurnRecallCacheStore()

    /// Clears memoized turn-level Vault v2 and `<|memory_delta|>` snapshots on pack mount/unmount.
    public static func clearTurnRecallCaches() {
        turnCacheStore.lock.withLock {
            turnCacheStore.v2RecallCache.removeAll(keepingCapacity: false)
            turnCacheStore.v2RecallOrder.removeAll(keepingCapacity: false)
            turnCacheStore.tailDeltaCache.removeAll(keepingCapacity: false)
            turnCacheStore.tailDeltaOrder.removeAll(keepingCapacity: false)
        }
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint over UTF-8 text for turn-snapshot keying.
    public static func turnFingerprint(_ text: String) -> String {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        for b in text.utf8 {
            h ^= UInt64(b)
            h = h &* 0x1000_0000_01b3
        }
        return String(format: "%016llx", h)
    }

    private static func manifestStamp(_ manifest: QWMemoryManifest) -> String {
        let ts = manifest.caches.first?.createdAtEpochSec ?? 0
        return "\(manifest.rootPath)|\(ts)|\(manifest.files.count)|\(manifest.gitHeadSHA ?? "")"
    }

    /// Replays a frozen `<|memory_delta|>` on historical turns or computes and freezes a live
    /// tail delta on the active turn, skipping files already emitted at the same disk digest.
    public static func resolveTurnTailDelta(
        manifest: QWMemoryManifest,
        turnKey: String,
        excludingPaths: Set<String> = [],
        priorDiskDigests: [String: String] = [:],
        cortexOnly: Bool = true,
        isHistorical: Bool,
        fileManager: FileManager = .default
    ) -> FrozenTurnDelta {
        let key = "\(manifestStamp(manifest))|\(turnKey)"
        if isHistorical {
            let cached: FrozenTurnDelta? = turnCacheStore.lock.withLock {
                turnCacheStore.readTailDelta(forKey: key)
            }
            return cached ?? FrozenTurnDelta()
        }
        let overlay = QWMemoryPack.computeDelta(
            for: manifest,
            excludingPaths: excludingPaths,
            knownDiskDigests: priorDiskDigests,
            cortexOnly: cortexOnly,
            fileManager: fileManager
        )
        let frozen = FrozenTurnDelta(deltaBlock: overlay.deltaBlock, diskDigests: overlay.diskDigests)
        turnCacheStore.lock.withLock {
            turnCacheStore.storeTailDelta(frozen, forKey: key)
        }
        return frozen
    }

    /// Recalls surgical Vault v2 line spans + 1-hop AST declaration slices when indexed artifacts
    /// are available (freezing historical snapshots for prefix invariance), else falls back to v1.
    public static func recallTurnContext(
        query: String,
        manifest: QWMemoryManifest,
        vaultSet: QWMountedVaultSet? = nil,
        excludedPaths: Set<String> = [],
        maxFiles: Int = 4,
        maxTokens: Int = defaultVaultRecallTokenBudget,
        includeCortexFiles: Bool = false,
        preserveHistoricalSnapshot: Bool = false,
        fileManager: FileManager = .default
    ) -> VaultRecallResult {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, maxFiles > 0, maxTokens >= 256 else { return VaultRecallResult() }

        let activePacks = resolveTurnPacks(manifest: manifest, vaultSet: vaultSet, fileManager: fileManager)
        let hasV2Index = activePacks.contains { $0.spanIndex != nil || $0.manifest.spanIndexFile != nil }
            || activePacks.count > 1
        let exclKey = excludedPaths.sorted().joined(separator: ",")
        let packKey = activePacks.isEmpty
            ? manifestStamp(manifest)
            : activePacks.map(\.cacheIdentityStamp).joined(separator: ";")
        let cacheKey = "\(packKey)|\(includeCortexFiles)|\(maxFiles)|\(maxTokens)|\(turnFingerprint(trimmed + "|" + exclKey))"

        if preserveHistoricalSnapshot {
            let cached: VaultRecallResult? = turnCacheStore.lock.withLock {
                turnCacheStore.readRecall(forKey: cacheKey)
            }
            return cached ?? VaultRecallResult()
        }

        let resolved: VaultRecallResult
        if hasV2Index {
            let v2Result = runLocalVaultV2SpanRecall(
                query: trimmed, activePacks: activePacks, excludedPaths: excludedPaths,
                maxFiles: maxFiles, maxTokens: maxTokens,
                includeCortexFiles: includeCortexFiles, fileManager: fileManager
            )
            if !v2Result.isEmpty || activePacks.contains(where: { $0.spanIndex != nil || $0.manifest.spanIndexFile != nil }) {
                resolved = v2Result
            } else {
                resolved = recallVaultContext(
                    query: trimmed, manifest: manifest,
                    includeCortexFiles: includeCortexFiles, excludedPaths: excludedPaths,
                    maxFiles: maxFiles, maxTokens: maxTokens,
                    preserveHistoricalSnapshot: false,
                    fileManager: fileManager
                )
            }
        } else {
            resolved = recallVaultContext(
                query: trimmed, manifest: manifest,
                includeCortexFiles: includeCortexFiles, excludedPaths: excludedPaths,
                maxFiles: maxFiles, maxTokens: maxTokens,
                preserveHistoricalSnapshot: false,
                fileManager: fileManager
            )
        }
        turnCacheStore.lock.withLock {
            turnCacheStore.storeRecall(resolved, forKey: cacheKey)
        }
        return resolved
    }

    private static func resolveTurnPacks(
        manifest: QWMemoryManifest,
        vaultSet: QWMountedVaultSet?,
        fileManager: FileManager
    ) -> [QWMountedVaultSet.PackMount] {
        if let vaultSet, !vaultSet.packs.isEmpty {
            return vaultSet.packs
        }
        let rootURL = URL(fileURLWithPath: manifest.rootPath, isDirectory: true).standardizedFileURL
        let hasDiskSpan = fileManager.fileExists(atPath: QWMemoryManifest.spanIndexURL(in: rootURL).path)
        let hasDiskGraph = fileManager.fileExists(atPath: QWMemoryManifest.symbolGraphURL(in: rootURL).path)
        guard hasDiskSpan || hasDiskGraph || manifest.spanIndexFile != nil || manifest.symbolGraphFile != nil else {
            return []
        }
        return [QWMountedVaultSet.PackMount(rootURL: rootURL, manifest: manifest, isPrimaryCortex: true)]
    }

    /// Detects structural code/path intent (backticks, path separators, extensions, or compound identifiers).
    private static func hasExplicitCodeOrPathSignal(_ query: String) -> Bool {
        if query.contains("`") || query.contains("/") { return true }
        let parts = query.split { !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "." }
        for raw in parts {
            let tok = String(raw).trimmingCharacters(in: CharacterSet(charactersIn: "."))
            guard tok.count >= 4 else { continue }
            if tok.contains("_") && tok.count >= 5 { return true }
            if tok.contains(".") {
                let segs = tok.split(separator: ".")
                if segs.count >= 2, segs.last!.count >= 1, segs.last!.count <= 6,
                   segs.last!.allSatisfy({ $0.isLetter || $0.isNumber }) { return true }
            }
            let hasUpper = tok.contains(where: { $0.isUppercase })
            let hasLower = tok.contains(where: { $0.isLowercase })
            if hasUpper && hasLower && tok.dropFirst().contains(where: { $0.isUppercase }) { return true }
        }
        return false
    }

    private static func mentionsPackFile(_ lowerQuery: String, activePacks: [QWMountedVaultSet.PackMount], inCortex: Bool) -> Bool {
        activePacks.contains { pack in
            pack.manifest.files.contains { e in
                guard e.inCortex == inCortex else { return false }
                let rel = e.relativePath.lowercased()
                let base = URL(fileURLWithPath: rel).lastPathComponent
                return lowerQuery.contains(rel) || (base.count >= 5 && lowerQuery.contains(base))
            }
        }
    }

    private static func runLocalVaultV2SpanRecall(
        query: String,
        activePacks: [QWMountedVaultSet.PackMount],
        excludedPaths: Set<String>,
        maxFiles: Int,
        maxTokens: Int,
        includeCortexFiles: Bool,
        fileManager: FileManager
    ) -> VaultRecallResult {
        let lowerQuery = query.lowercased()
        let codeSignal = hasExplicitCodeOrPathSignal(query)
        let mentionsCortex = !includeCortexFiles && mentionsPackFile(lowerQuery, activePacks: activePacks, inCortex: true)
        let mentionsVault = mentionsPackFile(lowerQuery, activePacks: activePacks, inCortex: false)
        if mentionsCortex && !mentionsVault && !codeSignal { return VaultRecallResult() }
        struct HitItem {
            let pack: QWMountedVaultSet.PackMount
            let entry: QWMemoryManifest.FileEntry
            let unit: QWMemoryInvertedIndex.IndexedUnit
            let score: Double
        }
        var hits: [HitItem] = []
        for pack in activePacks {
            let allowCortex = includeCortexFiles || !pack.isPrimaryCortex
            let entryByPath = Dictionary(uniqueKeysWithValues: pack.manifest.files.map { ($0.relativePath, $0) })
            let spanIdx = QWMemoryInvertedIndex.resolve(
                rootURL: pack.rootURL, manifest: pack.manifest, preloaded: pack.spanIndex
            )
            let bm25 = spanIdx.searchBM25(
                query: query,
                allowedPaths: { rel in
                    guard let e = entryByPath[rel] else { return false }
                    if !allowCortex && e.inCortex { return false }
                    return !excludedPaths.contains(rel) && !excludedPaths.contains("\(pack.packName)::\(rel)")
                },
                maxSpansPerFile: 2,
                topK: max(maxFiles * 3, 12)
            )
            for h in bm25 {
                if let entry = entryByPath[h.unit.relativePath] {
                    hits.append(HitItem(pack: pack, entry: entry, unit: h.unit, score: h.score))
                }
            }
        }
        guard !hits.isEmpty else { return VaultRecallResult() }
        hits.sort { a, b in
            if abs(a.score - b.score) > 1e-9 { return a.score > b.score }
            if a.entry.relativePath != b.entry.relativePath { return a.entry.relativePath < b.entry.relativePath }
            return a.unit.startLine < b.unit.startLine
        }
        let topScore = hits[0].score
        let baseMin: Double = (codeSignal || mentionsVault) ? ((mentionsCortex && !mentionsVault) ? 6.0 : 0.25) : 9.0
        let minScore = max(baseMin, topScore * 0.45)
        let filteredHits = hits.filter { $0.score >= minScore }
        guard !filteredHits.isEmpty else { return VaultRecallResult() }

        let multiPack = activePacks.count > 1
        let surgicalBudget = min(maxTokens, 2_560)
        let astReserve = min(640, surgicalBudget / 4)
        let primaryBudget = max(256, surgicalBudget - astReserve - 64)
        let maxSpanLines = 96
        let maxSpanTokens = 896
        var usedTokens = 32
        var sections: [String] = []
        var recalledFiles: [String] = []
        var recalledKeySet: Set<String> = []
        var primaryForAST: [(packName: String, relativePath: String, content: String)] = []

        for hit in filteredHits {
            if sections.count >= min(maxFiles, 3) { break }
            guard let fullText = QWDocumentIngestor.readFormattedText(
                for: hit.entry, rootURL: hit.pack.rootURL, fileManager: fileManager
            ), !fullText.isEmpty else { continue }
            let lines = fullText.components(separatedBy: .newlines)
            guard !lines.isEmpty else { continue }
            let lo = max(0, min(lines.count - 1, hit.unit.startLine - 1))
            let rawHi = hit.unit.endLine >= hit.unit.startLine ? (hit.unit.endLine - 1) : (lines.count - 1)
            let hi = max(lo, min(lines.count - 1, min(rawHi, lo + maxSpanLines - 1)))
            let sliceBody = lines[lo...hi].joined(separator: "\n")
            guard !QWCognitiveRails.hasPromptInjectionPattern(sliceBody) else { continue }

            let displayPath = multiPack ? "\(hit.pack.packName):\(hit.entry.relativePath)" : hit.entry.relativePath
            let anchorSuffix = hit.unit.anchor.map { " \($0)" } ?? ""
            let shortSHA = String(hit.entry.sha256.prefix(8))
            let bodyNorm = sliceBody.hasSuffix("\n") ? sliceBody : (sliceBody + "\n")
            var section = "[VAULT SPAN: \(displayPath)#L\(lo + 1)-L\(hi + 1)\(anchorSuffix) sha256:\(shortSHA)]\n" + bodyNorm
            var est = max(1, (section.utf8.count + 3) / 4)
            let spanCap = min(maxSpanTokens, max(256, primaryBudget - usedTokens))
            if est > spanCap {
                if !sections.isEmpty && (primaryBudget - usedTokens) < 256 { break }
                let clipped = String(bodyNorm.prefix(max(512, spanCap * 3)))
                section = "[VAULT SPAN: \(displayPath)#L\(lo + 1)-L\(hi + 1)\(anchorSuffix) sha256:\(shortSHA) truncated]\n" + clipped + "\n"
                est = max(1, (section.utf8.count + 3) / 4)
            }
            sections.append(section)
            if !recalledFiles.contains(hit.entry.relativePath) {
                recalledFiles.append(hit.entry.relativePath)
            }
            recalledKeySet.insert(hit.entry.relativePath)
            recalledKeySet.insert("\(hit.pack.packName):\(hit.entry.relativePath)")
            primaryForAST.append((hit.pack.packName, hit.entry.relativePath, sliceBody))
            usedTokens += est
        }
        guard !sections.isEmpty else { return VaultRecallResult() }

        appendOneHopASTSlices(
            query: query, activePacks: activePacks, primaryForAST: primaryForAST,
            recalledKeySet: recalledKeySet, includeCortexFiles: includeCortexFiles,
            astReserve: astReserve, maxTokens: surgicalBudget,
            sections: &sections, usedTokens: &usedTokens
        )

        let packLabel = activePacks.map(\.packName).joined(separator: ", ")
        var block = "\n<|memory_vault_recall|>\n"
        block += "[QWG COGNITIVE VAULT v2 RECALL: \(recalledFiles.count) file(s) from '\(packLabel)' — surgical spans & 1-hop AST slices]\n"
        block += sections.joined(separator: "\n")
        if !block.hasSuffix("\n") { block += "\n" }
        block += "</|memory_vault_recall|>"
        return VaultRecallResult(recallBlock: block, recalledFiles: recalledFiles, estimatedTokens: usedTokens)
    }

    private static func appendOneHopASTSlices(
        query: String,
        activePacks: [QWMountedVaultSet.PackMount],
        primaryForAST: [(packName: String, relativePath: String, content: String)],
        recalledKeySet: Set<String>,
        includeCortexFiles: Bool,
        astReserve: Int,
        maxTokens: Int,
        sections: inout [String],
        usedTokens: inout Int
    ) {
        let graphs: [(packName: String, manifest: QWMemoryManifest, graph: QWMemorySymbolGraph)] = activePacks.compactMap {
            guard let g = $0.symbolGraph else { return nil }
            return ($0.packName, $0.manifest, g)
        }
        guard !graphs.isEmpty, !primaryForAST.isEmpty else { return }
        let remCap = min(astReserve, max(0, maxTokens - usedTokens - 32))
        let primaryName = activePacks.first(where: \.isPrimaryCortex)?.packName
        let expanded = QWMemorySymbolGraph.expandOneHopSlices(
            query: query, primaryFiles: primaryForAST, mountedGraphs: graphs,
            alreadyRecalledKeys: recalledKeySet,
            excludePrimaryCortexPackName: includeCortexFiles ? nil : primaryName,
            maxSliceTokens: remCap
        )
        let safeLines = expanded.slices.compactMap { slice -> String? in
            guard !QWCognitiveRails.hasPromptInjectionPattern(slice.signaturePreview) else { return nil }
            let pfx = slice.packName.map { "\($0):" } ?? ""
            return "[AST 1-HOP SLICE: \(pfx)\(slice.relativePath)#L\(slice.startLine)-L\(slice.endLine) (\(slice.kind) \(slice.symbol))]\n\(slice.signaturePreview)"
        }
        if !safeLines.isEmpty {
            let astBlock = safeLines.joined(separator: "\n\n") + "\n"
            sections.append(astBlock)
            usedTokens += max(1, (astBlock.utf8.count + 3) / 4)
        }
    }
}
