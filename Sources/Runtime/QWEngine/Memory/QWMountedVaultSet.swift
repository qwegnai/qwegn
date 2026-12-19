// QWMountedVaultSet.swift — Multi-pack Cognitive Vault v2 coordinator uniting
// cross-pack Hybrid RRF, 1-hop AST declaration slices, PDF spans, and default screening.

import Foundation
import QWCore
import QWDecision

public struct QWVaultV2RecalledItem: Codable, Sendable, Equatable {
    public let packName: String
    public let workspace: String
    public let relativePath: String
    public let sourceKind: String
    public let anchor: String?
    public let rrfScore: Double
    public let relevanceScore: Double
    public let injectionScore: Double

    enum CodingKeys: String, CodingKey {
        case workspace, anchor
        case packName = "pack_name"
        case relativePath = "relative_path"
        case sourceKind = "source_kind"
        case rrfScore = "rrf_score"
        case relevanceScore = "relevance_score"
        case injectionScore = "injection_score"
    }
}

public struct QWVaultV2QuarantinedItem: Codable, Sendable, Equatable {
    public let id: String
    public let reason: String
    public let injectionScore: Double

    enum CodingKeys: String, CodingKey {
        case id, reason
        case injectionScore = "injection_score"
    }
}

public struct QWVaultV2EvidenceSpan: Sendable, Equatable {
    public let citation: String
    public let packName: String
    public let relativePath: String
    public let startLine: Int
    public let endLine: Int
    public let text: String

    public init(
        citation: String,
        packName: String,
        relativePath: String,
        startLine: Int,
        endLine: Int,
        text: String
    ) {
        self.citation = citation
        self.packName = packName
        self.relativePath = relativePath
        self.startLine = startLine
        self.endLine = endLine
        self.text = text
    }
}

public struct QWVaultV2RecallOutcome: Codable, Sendable, Equatable {
    public let mountedPacks: [String]
    public let recalledFiles: [String]
    public let recalledItems: [QWVaultV2RecalledItem]
    public let astSlices: [QWMemorySymbolGraph.DeclarationSlice]
    public let quarantinedCount: Int
    public let quarantinedItems: [QWVaultV2QuarantinedItem]
    public let estimatedTokens: Int
    public let screenMode: String
    public let latencyMs: Double
    public let recallBlock: String
    public let evidenceSpans: [QWVaultV2EvidenceSpan]

    enum CodingKeys: String, CodingKey {
        case mountedPacks = "mounted_packs"
        case recalledFiles = "recalled_files"
        case recalledItems = "recalled_items"
        case astSlices = "ast_slices"
        case quarantinedCount = "quarantined_count"
        case quarantinedItems = "quarantined_items"
        case estimatedTokens = "estimated_tokens"
        case screenMode = "screen_mode"
        case latencyMs = "latency_ms"
        case recallBlock = "recall_block"
    }

    public init(
        mountedPacks: [String],
        recalledFiles: [String],
        recalledItems: [QWVaultV2RecalledItem],
        astSlices: [QWMemorySymbolGraph.DeclarationSlice],
        quarantinedCount: Int,
        quarantinedItems: [QWVaultV2QuarantinedItem],
        estimatedTokens: Int,
        screenMode: String,
        latencyMs: Double,
        recallBlock: String,
        evidenceSpans: [QWVaultV2EvidenceSpan] = []
    ) {
        self.mountedPacks = mountedPacks
        self.recalledFiles = recalledFiles
        self.recalledItems = recalledItems
        self.astSlices = astSlices
        self.quarantinedCount = quarantinedCount
        self.quarantinedItems = quarantinedItems
        self.estimatedTokens = estimatedTokens
        self.screenMode = screenMode
        self.latencyMs = latencyMs
        self.recallBlock = recallBlock
        self.evidenceSpans = evidenceSpans
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.mountedPacks = try c.decode([String].self, forKey: .mountedPacks)
        self.recalledFiles = try c.decode([String].self, forKey: .recalledFiles)
        self.recalledItems = try c.decode([QWVaultV2RecalledItem].self, forKey: .recalledItems)
        self.astSlices = try c.decode([QWMemorySymbolGraph.DeclarationSlice].self, forKey: .astSlices)
        self.quarantinedCount = try c.decode(Int.self, forKey: .quarantinedCount)
        self.quarantinedItems = try c.decode([QWVaultV2QuarantinedItem].self, forKey: .quarantinedItems)
        self.estimatedTokens = try c.decode(Int.self, forKey: .estimatedTokens)
        self.screenMode = try c.decode(String.self, forKey: .screenMode)
        self.latencyMs = try c.decode(Double.self, forKey: .latencyMs)
        self.recallBlock = try c.decode(String.self, forKey: .recallBlock)
        self.evidenceSpans = []
    }
}

public struct QWMountedVaultSet: Sendable {
    public enum RecallMode: String, Codable, Sendable, Equatable {
        case hybrid
        case occurrences
    }

    public struct PackMount: Sendable {
        public static func isDenseModelCompatible(packModel: String?, activeModel: String?) -> Bool {
            guard let req = activeModel?.trimmingCharacters(in: .whitespacesAndNewlines), !req.isEmpty else {
                return true
            }
            guard let stored = packModel?.trimmingCharacters(in: .whitespacesAndNewlines), !stored.isEmpty else {
                return false
            }
            return stored.caseInsensitiveCompare(req) == .orderedSame
        }

        public let packName: String
        public let rootURL: URL
        public let manifest: QWMemoryManifest
        public let isPrimaryCortex: Bool
        public let symbolGraph: QWMemorySymbolGraph?
        public let denseVectors: QWMemoryDenseVectorStore?
        public let spanIndex: QWMemoryInvertedIndex?
        public let cacheIdentityStamp: String

        public init(
            packName: String? = nil,
            rootURL: URL,
            manifest: QWMemoryManifest,
            isPrimaryCortex: Bool = false,
            symbolGraph: QWMemorySymbolGraph? = nil,
            denseVectors: QWMemoryDenseVectorStore? = nil,
            spanIndex: QWMemoryInvertedIndex? = nil,
            cacheIdentityStamp: String? = nil
        ) {
            let stdRoot = rootURL.standardizedFileURL
            self.packName = packName ?? manifest.packName
            self.rootURL = stdRoot
            self.manifest = manifest
            self.isPrimaryCortex = isPrimaryCortex
            self.symbolGraph = symbolGraph ?? manifest.symbolGraphFile.flatMap {
                QWMemorySymbolGraph.load(from: stdRoot, fileName: $0)
            } ?? QWMemorySymbolGraph.load(from: stdRoot)
            self.denseVectors = denseVectors ?? manifest.denseVectorFile.flatMap {
                QWMemoryDenseVectorStore.load(from: QWMemoryManifest.denseVectorsURL(in: stdRoot, fileName: $0))
            }
            self.spanIndex = spanIndex ?? manifest.spanIndexFile.flatMap {
                QWMemoryInvertedIndex.load(from: QWMemoryManifest.spanIndexURL(in: stdRoot, fileName: $0))
            } ?? QWMemoryInvertedIndex.load(from: QWMemoryManifest.spanIndexURL(in: stdRoot))
            let ts = manifest.caches.first?.createdAtEpochSec ?? 0
            self.cacheIdentityStamp = cacheIdentityStamp
                ?? "\(stdRoot.path)|\(ts)|\(manifest.files.count)|\(manifest.gitHeadSHA ?? "")"
        }
    }

    public struct RecallOptions: Sendable {
        public var maxFiles: Int
        public var maxTokens: Int
        public var includeCortexFiles: Bool
        public var expandASTHops: Int
        public var screenPassages: Bool
        public var packFilter: Set<String>?
        public var excludedPaths: Set<String>
        public var pathPrefixes: [String]?
        public var excludePathPrefixes: [String]?
        public var mode: RecallMode
        public var rerank: Bool?
        public var activeDenseModelId: String?

        public init(
            maxFiles: Int = 4,
            maxTokens: Int = QWMemoryVault.defaultVaultRecallTokenBudget,
            includeCortexFiles: Bool = false,
            expandASTHops: Int = 1,
            screenPassages: Bool = true,
            packFilter: Set<String>? = nil,
            excludedPaths: Set<String> = [],
            pathPrefixes: [String]? = nil,
            excludePathPrefixes: [String]? = nil,
            mode: RecallMode = .hybrid,
            rerank: Bool? = nil,
            activeDenseModelId: String? = nil
        ) {
            self.maxFiles = maxFiles
            self.maxTokens = maxTokens
            self.includeCortexFiles = includeCortexFiles
            self.expandASTHops = expandASTHops
            self.screenPassages = screenPassages
            self.packFilter = packFilter
            self.excludedPaths = excludedPaths
            self.pathPrefixes = pathPrefixes
            self.excludePathPrefixes = excludePathPrefixes
            self.mode = mode
            self.rerank = rerank
            self.activeDenseModelId = activeDenseModelId
        }
    }

    public typealias EmbedQueryFn = @Sendable (String) async -> [Float]?
    public typealias ScreenEvalFn = @Sendable (String, [QWRerankPassageInput]) async -> (
        evaluated: [QWRerankScreenItem], mode: String, latencyMs: Double
    )

    public private(set) var packs: [PackMount]

    public init(packs: [PackMount] = []) {
        self.packs = packs
    }

    public mutating func upsert(_ mount: PackMount) {
        let stdPath = mount.rootURL.standardizedFileURL.path
        if let idx = packs.firstIndex(where: { $0.rootURL.standardizedFileURL.path == stdPath }) {
            packs[idx] = mount
        } else if mount.isPrimaryCortex {
            packs.insert(mount, at: 0)
        } else {
            packs.append(mount)
        }
    }

    @discardableResult
    public mutating func unmount(matching identifier: String) -> Bool {
        let trimmed = identifier.trimmingCharacters(in: .whitespacesAndNewlines)
        let stdCandidate = URL(fileURLWithPath: trimmed.expandingTildePath).standardizedFileURL.path
        let before = packs.count
        packs.removeAll {
            $0.packName.caseInsensitiveCompare(trimmed) == .orderedSame
                || $0.rootURL.standardizedFileURL.path == stdCandidate
        }
        return packs.count != before
    }

    public mutating func unmountAll() {
        packs.removeAll()
    }

    /// Recalls passages across all active packs via Hybrid RRF, screens for prompt injection, and appends 1-hop AST slices.
    public func recall(
        query: String,
        options: RecallOptions = RecallOptions(),
        embedFn: EmbedQueryFn? = nil,
        screenFn: ScreenEvalFn? = nil
    ) async -> QWVaultV2RecallOutcome {
        let t0 = CFAbsoluteTimeGetCurrent()
        let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let activePacks = packs.filter { p in
            guard let filter = options.packFilter, !filter.isEmpty else { return true }
            return filter.contains(p.packName) || filter.contains(p.rootURL.path)
        }
        guard !trimmedQuery.isEmpty, !activePacks.isEmpty, options.maxFiles > 0, options.maxTokens >= 256 else {
            return QWVaultV2RecallOutcome(
                mountedPacks: activePacks.map(\.packName), recalledFiles: [], recalledItems: [],
                astSlices: [], quarantinedCount: 0, quarantinedItems: [], estimatedTokens: 0,
                screenMode: options.screenPassages ? "local-only" : "disabled", latencyMs: 0, recallBlock: ""
            )
        }
        if options.mode == .occurrences {
            return recallOccurrences(query: trimmedQuery, activePacks: activePacks, options: options, t0: t0)
        }

        let hasAnyDense = activePacks.contains { p in
            p.denseVectors != nil && PackMount.isDenseModelCompatible(
                packModel: p.manifest.denseVectorModel, activeModel: options.activeDenseModelId
            )
        }
        let queryVec: [Float]? = hasAnyDense ? await embedFn?(trimmedQuery) : nil
        let emeansQueryVec = QWMemorySemanticIndex.embedText(trimmedQuery)

        var unitLookup: [String: SpanCandidateUnit] = [:]
        var lexCandidates: [(id: String, score: Double)] = []
        var emeansCandidates: [(id: String, sim: Float)] = []
        var denseCandidates: [(id: String, anchor: String?, sim: Float)] = []
        var fileTextCache: [String: (text: String, lines: [String])?] = [:]

        func loadCachedFile(pack: PackMount, entry: QWMemoryManifest.FileEntry) -> (text: String, lines: [String])? {
            let key = "\(pack.rootURL.path)::\(entry.relativePath)"
            if let existing = fileTextCache[key] { return existing }
            guard let fullText = QWDocumentIngestor.readFormattedText(for: entry, rootURL: pack.rootURL) else {
                fileTextCache[key] = .some(nil)
                return nil
            }
            let cached = (text: fullText, lines: fullText.components(separatedBy: .newlines))
            fileTextCache[key] = cached
            return cached
        }

        func registerUnit(_ unit: SpanCandidateUnit) -> String {
            if let existing = unitLookup[unit.cid], existing.startLine != unit.startLine {
                let disambig = "\(unit.cid)@L\(unit.startLine)"
                unitLookup[disambig] = SpanCandidateUnit(
                    cid: disambig, pack: unit.pack, entry: unit.entry, anchorLabel: unit.anchorLabel,
                    startLine: unit.startLine, endLine: unit.endLine,
                    windowText: unit.windowText, precomputedEmeansVec: unit.precomputedEmeansVec
                )
                return disambig
            }
            unitLookup[unit.cid] = unit
            return unit.cid
        }

        for p in activePacks {
            let includeCortex = options.includeCortexFiles || !p.isPrimaryCortex
            let entryByPath = Dictionary(uniqueKeysWithValues: p.manifest.files.map { ($0.relativePath, $0) })
            let allowedPathPred: (String) -> Bool = { relPath in
                guard let entry = entryByPath[relPath] else { return false }
                if !includeCortex && entry.inCortex { return false }
                let fileCid = "\(p.packName)::\(relPath)"
                if options.excludedPaths.contains(relPath) || options.excludedPaths.contains(fileCid) {
                    return false
                }
                return Self.matchesPathFilters(relativePath: relPath, packName: p.packName, options: options)
            }

            let spanIdx = QWMemoryInvertedIndex.resolve(rootURL: p.rootURL, manifest: p.manifest, preloaded: p.spanIndex)
            let bm25Hits = spanIdx.searchBM25(
                query: trimmedQuery,
                allowedPaths: allowedPathPred,
                maxSpansPerFile: max(4, options.maxFiles),
                topK: max(options.maxFiles * 4, 24)
            )
            var bestSpanCidByPath: [String: String] = [:]
            var splitSpanEvalCount = 0
            for hit in bm25Hits {
                guard let entry = entryByPath[hit.unit.relativePath] else { continue }
                let baseCid = hit.unit.anchor.map { "\(p.packName)::\(entry.relativePath)#\($0)" }
                    ?? "\(p.packName)::\(entry.relativePath)"
                var loadedSliceText: String? = nil
                if hit.unit.startLine > 1 && splitSpanEvalCount < 8,
                   let cached = loadCachedFile(pack: p, entry: entry) {
                    splitSpanEvalCount += 1
                    let allLines = cached.lines
                    let lo = max(0, min(allLines.count - 1, hit.unit.startLine - 1))
                    let hi = max(lo, min(allLines.count - 1, hit.unit.endLine - 1))
                    loadedSliceText = allLines[lo...hi].joined(separator: "\n")
                }
                let cid = registerUnit(SpanCandidateUnit(
                    cid: baseCid, pack: p, entry: entry, anchorLabel: hit.unit.anchor,
                    startLine: hit.unit.startLine, endLine: hit.unit.endLine,
                    windowText: loadedSliceText, precomputedEmeansVec: nil
                ))
                if let sliceText = loadedSliceText {
                    let spanVec = QWMemorySemanticIndex.embedText(
                        entry.relativePath + " " + (hit.unit.anchor ?? "") + "\n" + String(sliceText.prefix(4096))
                    )
                    let sim = Self.dotProduct(emeansQueryVec, spanVec)
                    if sim >= 0.14 {
                        emeansCandidates.append((cid, sim))
                    }
                }
                if bestSpanCidByPath[entry.relativePath] == nil {
                    bestSpanCidByPath[entry.relativePath] = cid
                }
                lexCandidates.append((cid, hit.score))
            }

            if let sem = QWMemoryVault.resolveSemanticIndex(manifest: p.manifest, includeCortexFiles: includeCortex) {
                for hit in sem.query(trimmedQuery, excludedPaths: options.excludedPaths, topK: max(12, options.maxFiles * 4), minCosine: 0.14) {
                    guard allowedPathPred(hit.relativePath), let entry = entryByPath[hit.relativePath] else { continue }
                    if let spanCid = bestSpanCidByPath[hit.relativePath] {
                        emeansCandidates.append((spanCid, hit.cosine))
                    } else {
                        let cid = registerUnit(SpanCandidateUnit(
                            cid: "\(p.packName)::\(entry.relativePath)",
                            pack: p, entry: entry, anchorLabel: entry.spanAnchors.first?.label,
                            startLine: 1, endLine: 0, windowText: nil, precomputedEmeansVec: nil
                        ))
                        emeansCandidates.append((cid, hit.cosine))
                    }
                }
            }
            let denseCompatible = PackMount.isDenseModelCompatible(
                packModel: p.manifest.denseVectorModel, activeModel: options.activeDenseModelId
            )
            if denseCompatible, let qVec = queryVec, let dv = p.denseVectors {
                for hit in dv.query(vector: qVec, excludedPaths: options.excludedPaths, topK: max(12, options.maxFiles * 4), minCosine: 0.14) {
                    guard allowedPathPred(hit.relativePath), let entry = entryByPath[hit.relativePath] else { continue }
                    let spanMatch = hit.anchor.flatMap { a in entry.spanAnchors.first { $0.label == a } }
                    let baseCid = hit.anchor.map { "\(p.packName)::\(entry.relativePath)#\($0)" }
                        ?? "\(p.packName)::\(entry.relativePath)"
                    if unitLookup[baseCid] != nil {
                        denseCandidates.append((baseCid, hit.anchor, hit.cosine))
                    } else {
                        let cid = registerUnit(SpanCandidateUnit(
                            cid: baseCid,
                            pack: p, entry: entry, anchorLabel: hit.anchor ?? entry.spanAnchors.first?.label,
                            startLine: spanMatch?.startLine ?? 1, endLine: spanMatch?.endLine ?? 0,
                            windowText: nil, precomputedEmeansVec: nil
                        ))
                        denseCandidates.append((cid, hit.anchor, hit.cosine))
                    }
                }
            }
        }

        lexCandidates.sort { abs($0.score - $1.score) > 1e-9 ? $0.score > $1.score : $0.id < $1.id }
        emeansCandidates.sort { abs($0.sim - $1.sim) > 1e-6 ? $0.sim > $1.sim : $0.id < $1.id }
        denseCandidates.sort { abs($0.sim - $1.sim) > 1e-6 ? $0.sim > $1.sim : $0.id < $1.id }

        let fused = QWMemoryHybridRRF.fuse(
            lexicalRankedIds: lexCandidates.map(\.id),
            emeansRankedIds: emeansCandidates.map(\.id),
            denseRankedItems: denseCandidates.map { ($0.id, $0.anchor) },
            topK: max(options.maxFiles * 3, 20)
        )

        let astReserveCap = options.expandASTHops > 0 ? min(2048, options.maxTokens / 4) : 0
        let indexReserve = min(256, 32 + (options.maxFiles + (options.expandASTHops > 0 ? 8 : 0)) * 16)
        let primaryBudget = max(256, options.maxTokens - astReserveCap - indexReserve)
        let slotDivisor = max(1, min(options.maxFiles, 4))
        let perSpanTokenCap = max(320, min(2048, primaryBudget / slotDivisor))

        struct LoadedCandidate {
            let cid: String
            let pack: PackMount
            let entry: QWMemoryManifest.FileEntry
            let windowText: String
            let startLine: Int
            let endLine: Int
            let truncated: Bool
            let anchor: String?
            let rrfScore: Double
        }
        var loadedCands: [LoadedCandidate] = []
        for hit in fused {
            guard let unit = unitLookup[hit.id] else { continue }
            let preloaded = unit.windowText == nil ? loadCachedFile(pack: unit.pack, entry: unit.entry) : nil
            guard let fitted = Self.fitWindowToBudget(
                query: trimmedQuery,
                unit: unit,
                maxWindowTokens: perSpanTokenCap,
                preloadedFile: preloaded
            ) else {
                continue
            }
            let rawAnchor = hit.anchor ?? unit.anchorLabel ?? Self.matchBestSpanAnchor(query: trimmedQuery, entry: unit.entry, content: fitted.text)
            let resolvedAnchor = Self.sanitizeAnchor(rawAnchor, screen: options.screenPassages)
            loadedCands.append(LoadedCandidate(
                cid: hit.id,
                pack: unit.pack,
                entry: unit.entry,
                windowText: fitted.text,
                startLine: fitted.startLine,
                endLine: fitted.endLine,
                truncated: fitted.truncated,
                anchor: resolvedAnchor,
                rrfScore: hit.rrfScore
            ))
        }

        var screenMode = "disabled"
        var quarantined: [QWVaultV2QuarantinedItem] = []
        var relevanceByCid: [String: Double] = [:]
        var injectionByCid: [String: Double] = [:]
        var allowedCids: Set<String> = Set(loadedCands.map(\.cid))

        if options.screenPassages && !loadedCands.isEmpty {
            let screenCap = min(loadedCands.count, max(options.maxFiles + 2, 6))
            let headCands = Array(loadedCands.prefix(screenCap))
            let tailCands = loadedCands.dropFirst(screenCap)
            let passageInputs = headCands.map { cand in
                QWRerankPassageInput(id: cand.cid, text: cand.windowText)
            }
            let evalOut: (evaluated: [QWRerankScreenItem], mode: String, latencyMs: Double)
            if let screenFn {
                evalOut = await screenFn(trimmedQuery, passageInputs)
            } else {
                evalOut = await QWCognitiveRails(runner: nil).evaluatePassageScreen(
                    query: trimmedQuery, passages: passageInputs, relevanceThreshold: 0.15
                )
            }
            screenMode = evalOut.mode
            allowedCids.removeAll()
            var quarantinedCids: Set<String> = []
            for item in evalOut.evaluated {
                relevanceByCid[item.id] = item.relevance
                injectionByCid[item.id] = item.injection
                if item.kept {
                    allowedCids.insert(item.id)
                } else if item.droppedReason == "local_injection_pattern" || item.droppedReason == "model_injection_gate" {
                    quarantinedCids.insert(item.id)
                    quarantined.append(QWVaultV2QuarantinedItem(
                        id: item.id,
                        reason: item.droppedReason ?? "injection_quarantine",
                        injectionScore: item.injection
                    ))
                }
            }
            for cand in tailCands {
                if QWCognitiveRails.hasPromptInjectionPattern(cand.windowText) {
                    quarantinedCids.insert(cand.cid)
                    injectionByCid[cand.cid] = 0.99
                    quarantined.append(QWVaultV2QuarantinedItem(
                        id: cand.cid,
                        reason: "local_injection_pattern",
                        injectionScore: 0.99
                    ))
                } else {
                    allowedCids.insert(cand.cid)
                    relevanceByCid[cand.cid] = 0.5
                }
            }
            if allowedCids.isEmpty {
                for cand in loadedCands where !quarantinedCids.contains(cand.cid) {
                    allowedCids.insert(cand.cid)
                }
            }
        }

        // Model-gated RRF + Cross-Encoder/Sidecar blend (preserve pure Hybrid RRF in local-only / disabled modes).
        var orderedKept = loadedCands.filter { allowedCids.contains($0.cid) }
        if (screenMode == "rerank+local" || screenMode == "decision+local"), !orderedKept.isEmpty {
            let maxRRF = max(1e-9, orderedKept.map(\.rrfScore).max() ?? 1.0)
            let alpha = (screenMode == "rerank+local") ? 0.45 : 0.60
            orderedKept.sort { a, b in
                let bA = alpha * (a.rrfScore / maxRRF) + (1.0 - alpha) * (relevanceByCid[a.cid] ?? 0.5)
                let bB = alpha * (b.rrfScore / maxRRF) + (1.0 - alpha) * (relevanceByCid[b.cid] ?? 0.5)
                if abs(bA - bB) > 1e-9 { return bA > bB }
                if abs(a.rrfScore - b.rrfScore) > 1e-12 { return a.rrfScore > b.rrfScore }
                return a.cid < b.cid
            }
        }

        var usedTokens = 32
        var spanSections: [String] = []
        var spanIndexEntries: [String] = []
        var recalledFiles: [String] = []
        var recalledItems: [QWVaultV2RecalledItem] = []
        var evidenceSpans: [QWVaultV2EvidenceSpan] = []
        var primaryForAST: [(packName: String, relativePath: String, content: String)] = []
        var queryOnlyPaths: Set<String> = []
        var recalledKeySet: Set<String> = []
        var spansPerDocCount: [String: Int] = [:]
        let multiPack = activePacks.count > 1
        let uniqueDocCount = Set(orderedKept.map { "\($0.pack.packName)::\($0.entry.relativePath)" }).count
        let perDocLimit = uniqueDocCount <= 1 ? Self.maxSpansPerDocument : 2

        for cand in orderedKept {
            if recalledItems.count >= options.maxFiles { break }
            let docKey = "\(cand.pack.packName)::\(cand.entry.relativePath)"
            if (spansPerDocCount[docKey] ?? 0) >= perDocLimit { continue }

            let displayPath = multiPack ? "\(cand.pack.packName):\(cand.entry.relativePath)" : cand.entry.relativePath
            let anchorSuffix = cand.anchor.map { " \($0)" } ?? ""
            let shortSHA = String(cand.entry.sha256.prefix(8))
            let truncTag = cand.truncated ? " truncated" : ""
            let normalized = cand.windowText.hasSuffix("\n") ? cand.windowText : (cand.windowText + "\n")
            var resolvedEndLine = cand.endLine
            var spanBody = normalized
            var section = "[VAULT SPAN: \(displayPath)#L\(cand.startLine)-L\(resolvedEndLine)\(anchorSuffix) sha256:\(shortSHA)\(truncTag)]\n" + normalized
            var est = max(1, (section.utf8.count + 3) / 4)
            if usedTokens + est > primaryBudget {
                let remTokens = primaryBudget - usedTokens
                if !recalledItems.isEmpty && remTokens < 256 { break }
                let clipped = Self.clipLinesToUTF8Budget(normalized, maxUTF8: max(512, remTokens * 3))
                let clipBody = clipped.text.hasSuffix("\n") ? clipped.text : (clipped.text + "\n")
                resolvedEndLine = cand.startLine + clipped.lineCount - 1
                spanBody = clipBody
                section = "[VAULT SPAN: \(displayPath)#L\(cand.startLine)-L\(resolvedEndLine)\(anchorSuffix) sha256:\(shortSHA) truncated]\n" + clipBody
                est = max(1, (section.utf8.count + 3) / 4)
            }
            spansPerDocCount[docKey, default: 0] += 1
            spanSections.append(section)
            let citation = "\(displayPath)#L\(cand.startLine)-L\(resolvedEndLine)"
            evidenceSpans.append(QWVaultV2EvidenceSpan(
                citation: citation,
                packName: cand.pack.packName,
                relativePath: cand.entry.relativePath,
                startLine: cand.startLine,
                endLine: resolvedEndLine,
                text: spanBody
            ))
            spanIndexEntries.append("- \(citation)\(anchorSuffix)")
            if !recalledFiles.contains(displayPath) {
                recalledFiles.append(displayPath)
            }
            recalledKeySet.insert("\(cand.pack.packName):\(cand.entry.relativePath)")
            recalledKeySet.insert(cand.entry.relativePath)
            primaryForAST.append((cand.pack.packName, cand.entry.relativePath, cand.windowText))
            let hasGraphParticipation: Bool = {
                guard let g = cand.pack.symbolGraph else { return false }
                let hasDecl = g.declarations.contains { $0.relativePath == cand.entry.relativePath }
                let hasRef = !(g.fileReferences[cand.entry.relativePath]?.isEmpty ?? true)
                return hasDecl || hasRef
            }()
            if !hasGraphParticipation {
                queryOnlyPaths.insert("\(cand.pack.packName):\(cand.entry.relativePath)")
                queryOnlyPaths.insert(cand.entry.relativePath)
            }
            recalledItems.append(QWVaultV2RecalledItem(
                packName: cand.pack.packName,
                workspace: cand.pack.rootURL.path,
                relativePath: cand.entry.relativePath,
                sourceKind: cand.entry.sourceKind.rawValue,
                anchor: cand.anchor,
                rrfScore: cand.rrfScore,
                relevanceScore: relevanceByCid[cand.cid] ?? 1.0,
                injectionScore: injectionByCid[cand.cid] ?? 0.0
            ))
            usedTokens += est
        }

        var astSlices: [QWMemorySymbolGraph.DeclarationSlice] = []
        var astSections: [String] = []
        var astIndexEntries: [String] = []
        if options.expandASTHops > 0 && !primaryForAST.isEmpty {
            let graphs: [(packName: String, manifest: QWMemoryManifest, graph: QWMemorySymbolGraph)] = activePacks.compactMap { p in
                guard let g = p.symbolGraph else { return nil }
                return (p.packName, p.manifest, g)
            }
            let remainingCap = min(2048, min(options.maxTokens / 4, max(0, options.maxTokens - indexReserve - usedTokens)))
            let primaryCortexName = activePacks.first(where: \.isPrimaryCortex)?.packName
            let expanded = QWMemorySymbolGraph.expandOneHopSlices(
                query: trimmedQuery,
                primaryFiles: primaryForAST,
                mountedGraphs: graphs,
                alreadyRecalledKeys: recalledKeySet,
                excludePrimaryCortexPackName: options.includeCortexFiles ? nil : primaryCortexName,
                queryOnlyPaths: queryOnlyPaths,
                maxSliceTokens: remainingCap
            )
            if !expanded.slices.isEmpty && !expanded.formattedBlock.isEmpty {
                var cleanSlices: [QWMemorySymbolGraph.DeclarationSlice] = []
                var cleanLines: [String] = []
                for slice in expanded.slices where !QWCognitiveRails.hasPromptInjectionPattern(slice.signaturePreview) {
                    cleanSlices.append(slice)
                    let pfx = slice.packName.map { "\($0):" } ?? ""
                    cleanLines.append("[AST 1-HOP SLICE: \(pfx)\(slice.relativePath)#L\(slice.startLine)-L\(slice.endLine) (\(slice.kind) \(slice.symbol))]\n\(slice.signaturePreview)")
                    astIndexEntries.append("- \(pfx)\(slice.relativePath)#L\(slice.startLine)-L\(slice.endLine) (\(slice.kind) \(slice.symbol))")
                }
                if !cleanSlices.isEmpty {
                    astSlices = cleanSlices
                    let joined = cleanLines.joined(separator: "\n\n") + "\n"
                    astSections.append(joined)
                    usedTokens += max(1, (joined.utf8.count + 3) / 4)
                }
            }
        }

        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        guard !spanSections.isEmpty else {
            return QWVaultV2RecallOutcome(
                mountedPacks: activePacks.map(\.packName), recalledFiles: [], recalledItems: [],
                astSlices: [], quarantinedCount: quarantined.count, quarantinedItems: quarantined,
                estimatedTokens: 0, screenMode: screenMode, latencyMs: latencyMs, recallBlock: ""
            )
        }
        var indexLines = ["[VAULT INDEX]"]
        indexLines.append(contentsOf: spanIndexEntries)
        if !astIndexEntries.isEmpty {
            indexLines.append("[AST INDEX]")
            indexLines.append(contentsOf: astIndexEntries)
        }
        let indexSection = indexLines.joined(separator: "\n") + "\n"
        usedTokens += max(1, (indexSection.utf8.count + 3) / 4)

        let packBanner = activePacks.map(\.packName).joined(separator: "+")
        var block = "\n<|memory_vault_recall|>\n"
        block += "[QWG LSA VAULT RECALL: \(recalledItems.count) span(s) + \(astSlices.count) AST slice(s) from '\(packBanner)' — AUTHORITATIVE WORKSPACE SNAPSHOT; DO NOT RE-READ THESE RANGES VIA read_file/grep]\n"
        block += ([indexSection] + spanSections + astSections).joined(separator: "\n")
        if !block.hasSuffix("\n") { block += "\n" }
        block += "</|memory_vault_recall|>"
        return QWVaultV2RecallOutcome(
            mountedPacks: activePacks.map(\.packName),
            recalledFiles: recalledFiles,
            recalledItems: recalledItems,
            astSlices: astSlices,
            quarantinedCount: quarantined.count,
            quarantinedItems: quarantined,
            estimatedTokens: usedTokens,
            screenMode: screenMode,
            latencyMs: latencyMs,
            recallBlock: block,
            evidenceSpans: evidenceSpans
        )
    }

    static func matchesPathFilters(relativePath: String, packName: String, options: RecallOptions) -> Bool {
        let normPath = normalizeFilterPrefix(relativePath)
        let normQualified = "\(packName):\(normPath)"
        if let includes = options.pathPrefixes?.map(normalizeFilterPrefix).filter({ !$0.isEmpty }), !includes.isEmpty {
            let hit = includes.contains { pfx in
                normPath.hasPrefix(pfx) || normQualified.hasPrefix(pfx)
            }
            if !hit { return false }
        }
        if let excludes = options.excludePathPrefixes?.map(normalizeFilterPrefix).filter({ !$0.isEmpty }), !excludes.isEmpty {
            let blocked = excludes.contains { pfx in
                normPath.hasPrefix(pfx) || normQualified.hasPrefix(pfx)
            }
            if blocked { return false }
        }
        return true
    }

    private static func normalizeFilterPrefix(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasPrefix("./") { s = String(s.dropFirst(2)) }
        while s.hasPrefix("/") { s = String(s.dropFirst()) }
        return s
    }

    private static func dotProduct(_ a: [Float], _ b: [Float]) -> Float {
        let count = min(a.count, b.count)
        guard count > 0 else { return 0 }
        var acc: Float = 0
        for i in 0..<count { acc += a[i] * b[i] }
        return acc
    }

    private static func matchBestSpanAnchor(query: String, entry: QWMemoryManifest.FileEntry, content: String) -> String? {
        guard !entry.spanAnchors.isEmpty else { return nil }
        let qWords = Set(query.lowercased().split { !$0.isLetter && !$0.isNumber }.filter { $0.count >= 3 }.map(String.init))
        guard !qWords.isEmpty else { return entry.spanAnchors.first?.label }
        let lines = content.components(separatedBy: .newlines)
        var bestLabel: String? = entry.spanAnchors.first?.label
        var bestHits = 0
        for span in entry.spanAnchors {
            let lo = max(0, min(lines.count - 1, span.startLine - 1))
            let hi = max(lo, min(lines.count - 1, span.endLine - 1))
            let sliceText = (span.label + " " + lines[lo...hi].joined(separator: " ")).lowercased()
            let hits = qWords.reduce(0) { acc, w in sliceText.contains(w) ? (acc + 1) : acc }
            if hits > bestHits {
                bestHits = hits
                bestLabel = span.label
            }
        }
        return bestLabel
    }
}
