// QWMemoryInvertedIndex.swift — Format-agnostic span-level BM25 + exact-identifier
// inverted index (`"QWGIDX01"`) for sub-millisecond Cognitive Vault v2 recall.

import Foundation
import QWCore

public struct QWMemoryInvertedIndex: Sendable, Equatable {
    public static let magicBytes: [UInt8] = Array("QWGIDX01".utf8)
    public static let formatVersion: UInt32 = 1

    public struct IndexedUnit: Sendable, Equatable {
        public let relativePath: String
        public let anchor: String?
        public let startLine: Int
        public let endLine: Int
        public let tokenLength: Int

        public init(relativePath: String, anchor: String?, startLine: Int, endLine: Int, tokenLength: Int) {
            self.relativePath = relativePath
            self.anchor = anchor
            self.startLine = startLine
            self.endLine = endLine
            self.tokenLength = tokenLength
        }
    }

    public struct Posting: Sendable, Equatable {
        public let unitIndex: UInt32
        public let tf: UInt16

        public init(unitIndex: UInt32, tf: UInt16) {
            self.unitIndex = unitIndex
            self.tf = tf
        }
    }

    public struct SearchHit: Sendable, Equatable {
        public let unit: IndexedUnit
        public let score: Double
        public let hasExactIdentHit: Bool
    }

    private struct FilePathMeta: Sendable {
        let lowerRel: String
        let fileName: String
        let stem: String
        let parts: [(part: String, subs: [String])]
    }

    public let units: [IndexedUnit]
    public let exactPostings: [String: [Posting]]
    public let termPostings: [String: [Posting]]
    public let subtokenPostings: [String: [Posting]]
    public let avgUnitLength: Double
    private let totalUnitsByFile: [String: Int]
    private let pathMetaByFile: [String: FilePathMeta]

    public static func == (lhs: QWMemoryInvertedIndex, rhs: QWMemoryInvertedIndex) -> Bool {
        lhs.units == rhs.units
            && lhs.exactPostings == rhs.exactPostings
            && lhs.termPostings == rhs.termPostings
            && lhs.subtokenPostings == rhs.subtokenPostings
            && lhs.avgUnitLength == rhs.avgUnitLength
    }

    private static let glueStopwords: Set<String> = [
        "the", "and", "for", "with", "from", "that", "this", "what", "where", "when",
        "which", "how", "does", "are", "was", "were", "have", "has", "had", "into",
        "about", "can", "will", "should", "would", "could", "our", "your", "their",
        "not", "but", "you", "all", "any", "each", "more", "most", "other", "some",
        "such", "than", "then", "them", "these", "they", "those", "very", "also"
    ]

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var lazyCache: [String: QWMemoryInvertedIndex] = [:]

    public init(
        units: [IndexedUnit],
        exactPostings: [String: [Posting]],
        termPostings: [String: [Posting]],
        subtokenPostings: [String: [Posting]] = [:],
        avgUnitLength: Double
    ) {
        self.units = units
        self.exactPostings = exactPostings
        self.termPostings = termPostings
        self.subtokenPostings = subtokenPostings
        self.avgUnitLength = max(1.0, avgUnitLength)
        var countsByFile: [String: Int] = [:]
        var metaByFile: [String: FilePathMeta] = [:]
        for u in units {
            let relPath = u.relativePath
            countsByFile[relPath, default: 0] += 1
            if metaByFile[relPath] == nil {
                metaByFile[relPath] = Self.buildFilePathMeta(relPath)
            }
        }
        self.totalUnitsByFile = countsByFile
        self.pathMetaByFile = metaByFile
    }

    private static func buildFilePathMeta(_ relPath: String) -> FilePathMeta {
        let lowerRel = relPath.lowercased()
        let fileName = (lowerRel as NSString).lastPathComponent
        let stem = (fileName as NSString).deletingPathExtension
        var parts: [(part: String, subs: [String])] = []
        for rawPart in lowerRel.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }) {
            let part = String(rawPart)
            let subs = decompoundASCII(part).filter { $0.count >= 3 }
            if part.count >= 3 || !subs.isEmpty {
                parts.append((part: part, subs: subs))
            }
        }
        return FilePathMeta(lowerRel: lowerRel, fileName: fileName, stem: stem, parts: parts)
    }

    /// Resolves a persisted or lazily-built span index for `pack` (cached in-memory per manifest snapshot).
    public static func resolve(
        rootURL: URL,
        manifest: QWMemoryManifest,
        preloaded: QWMemoryInvertedIndex? = nil
    ) -> QWMemoryInvertedIndex {
        if let preloaded { return preloaded }
        let firstSHA = manifest.files.first?.sha256 ?? ""
        let lastSHA = manifest.files.last?.sha256 ?? ""
        let cacheKey = "\(rootURL.standardizedFileURL.path)|\(manifest.files.count)|\(firstSHA)|\(lastSHA)"
        if let cached = cacheLock.withLock({ lazyCache[cacheKey] }) {
            return cached
        }
        if let fileName = manifest.spanIndexFile,
           let loaded = load(from: QWMemoryManifest.spanIndexURL(in: rootURL, fileName: fileName)) {
            cacheLock.withLock {
                if lazyCache.count >= 16 { lazyCache.removeAll(keepingCapacity: true) }
                lazyCache[cacheKey] = loaded
            }
            return loaded
        }
        let built = build(entries: manifest.files, rootURL: rootURL)
        cacheLock.withLock {
            if lazyCache.count >= 16 { lazyCache.removeAll(keepingCapacity: true) }
            lazyCache[cacheKey] = built
        }
        return built
    }

    /// Builds a full-content span-level inverted index across all manifest entries without truncation.
    public static func build(
        entries: [QWMemoryManifest.FileEntry],
        rootURL: URL,
        contentsByPath: [String: String]? = nil
    ) -> QWMemoryInvertedIndex {
        var units: [IndexedUnit] = []
        var exactPostings: [String: [Posting]] = [:]
        var termPostings: [String: [Posting]] = [:]
        var subtokenPostings: [String: [Posting]] = [:]
        var totalLength = 0

        for entry in entries {
            totalLength += appendEntryUnits(
                entry: entry,
                rootURL: rootURL,
                contentsByPath: contentsByPath,
                units: &units,
                exactPostings: &exactPostings,
                termPostings: &termPostings,
                subtokenPostings: &subtokenPostings
            )
        }

        let avg = units.isEmpty ? 1.0 : Double(totalLength) / Double(units.count)
        return QWMemoryInvertedIndex(
            units: units,
            exactPostings: exactPostings,
            termPostings: termPostings,
            subtokenPostings: subtokenPostings,
            avgUnitLength: avg
        )
    }

    internal static func appendEntryUnits(
        entry: QWMemoryManifest.FileEntry,
        rootURL: URL,
        contentsByPath: [String: String]?,
        units: inout [IndexedUnit],
        exactPostings: inout [String: [Posting]],
        termPostings: inout [String: [Posting]],
        subtokenPostings: inout [String: [Posting]]
    ) -> Int {
        var addedLength = 0
        let content = contentsByPath?[entry.relativePath]
            ?? QWDocumentIngestor.readFormattedText(for: entry, rootURL: rootURL)
            ?? ""
        let spans: [QWMemoryManifest.SpanAnchor]
        if entry.spanAnchors.count > 1 {
            spans = entry.spanAnchors
        } else if !content.isEmpty, (entry.byteCount > 4096 || content.utf8.count > 4096) {
            spans = QWDocumentIngestor.extractStructuralSpans(content: content)
        } else {
            spans = []
        }

        if spans.count > 1 && !content.isEmpty {
            let lines = content.components(separatedBy: .newlines)
            for span in spans {
                let lo = max(0, min(lines.count - 1, span.startLine - 1))
                let hi = max(lo, min(lines.count - 1, span.endLine - 1))
                let slice = lines[lo...hi].joined(separator: "\n")
                let uIdx = UInt32(units.count)
                let tokLen = indexUnit(
                    unitIndex: uIdx,
                    relativePath: entry.relativePath,
                    anchor: span.label,
                    text: slice,
                    exactPostings: &exactPostings,
                    termPostings: &termPostings,
                    subtokenPostings: &subtokenPostings
                )
                addedLength += tokLen
                units.append(IndexedUnit(
                    relativePath: entry.relativePath,
                    anchor: span.label,
                    startLine: lo + 1,
                    endLine: hi + 1,
                    tokenLength: tokLen
                ))
            }
        } else {
            let lineCount = content.isEmpty ? 1 : max(1, content.components(separatedBy: .newlines).count)
            let uIdx = UInt32(units.count)
            let firstAnchor = entry.spanAnchors.first?.label
            let tokLen = indexUnit(
                unitIndex: uIdx,
                relativePath: entry.relativePath,
                anchor: firstAnchor,
                text: content,
                exactPostings: &exactPostings,
                termPostings: &termPostings,
                subtokenPostings: &subtokenPostings
            )
            addedLength += tokLen
            units.append(IndexedUnit(
                relativePath: entry.relativePath,
                anchor: firstAnchor,
                startLine: 1,
                endLine: lineCount,
                tokenLength: tokLen
            ))
        }
        return addedLength
    }

    /// Searches spans with Okapi BM25 + exact-identifier IDF + path match boost, capped per file for fairness.
    public func searchBM25(
        query: String,
        allowedPaths: ((String) -> Bool)? = nil,
        maxSpansPerFile: Int = 2,
        topK: Int = 24
    ) -> [SearchHit] {
        guard !units.isEmpty, topK > 0 else { return [] }
        let nDocs = Double(units.count)
        let (exactIdents, wholeTerms, subTerms) = Self.extractQueryTokens(query)
        guard !exactIdents.isEmpty || !wholeTerms.isEmpty || !subTerms.isEmpty else { return [] }

        var scores: [Int: Double] = [:]
        var wholeHitCounts: [Int: Int] = [:]
        var subHitCounts: [Int: Int] = [:]
        var exactHitUnits: Set<Int> = []
        var rareExactHitUnits: Set<Int> = []
        let k1 = 1.2
        let b = 0.75

        for term in wholeTerms {
            guard let postings = termPostings[term], !postings.isEmpty else { continue }
            let df = Double(postings.count)
            let idf = log((nDocs - df + 0.5) / (df + 0.5) + 1.0)
            guard idf > 0 else { continue }
            for p in postings {
                let uIdx = Int(p.unitIndex)
                if let allowedPaths, !allowedPaths(units[uIdx].relativePath) { continue }
                let tf = Double(p.tf)
                let dl = Double(max(1, units[uIdx].tokenLength))
                let bm25 = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgUnitLength))
                scores[uIdx, default: 0.0] += bm25
                wholeHitCounts[uIdx, default: 0] += 1
            }
        }

        for term in subTerms {
            guard let postings = subtokenPostings[term], !postings.isEmpty else { continue }
            let df = Double(postings.count)
            let idf = log((nDocs - df + 0.5) / (df + 0.5) + 1.0)
            guard idf > 0 else { continue }
            for p in postings {
                let uIdx = Int(p.unitIndex)
                if let allowedPaths, !allowedPaths(units[uIdx].relativePath) { continue }
                let tf = Double(p.tf)
                let dl = Double(max(1, units[uIdx].tokenLength))
                let bm25 = 0.35 * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgUnitLength))
                scores[uIdx, default: 0.0] += bm25
                subHitCounts[uIdx, default: 0] += 1
            }
        }

        let rareThreshold = max(3, units.count / 10)
        for ident in exactIdents {
            guard let postings = exactPostings[ident], !postings.isEmpty else { continue }
            let df = Double(postings.count)
            let idfExact = log((nDocs + 1.0) / (df + 0.5)) + 0.5
            let isRare = postings.count <= rareThreshold
            for p in postings {
                let uIdx = Int(p.unitIndex)
                if let allowedPaths, !allowedPaths(units[uIdx].relativePath) { continue }
                exactHitUnits.insert(uIdx)
                if isRare { rareExactHitUnits.insert(uIdx) }
                let tfBonus = p.tf > 1 ? 0.5 * idfExact : 0.0
                scores[uIdx, default: 0.0] += 2.5 * idfExact + tfBonus
            }
        }

        guard !scores.isEmpty else { return [] }
        let lowerQuery = query.lowercased()
        let allQueryTermSet = Set(wholeTerms).union(subTerms)
        var matchedUnitsByFile: [String: Int] = [:]
        for uIdx in scores.keys { matchedUnitsByFile[units[uIdx].relativePath, default: 0] += 1 }

        var filteredScores: [Int: Double] = [:]
        for (uIdx, cur) in scores {
            let relPath = units[uIdx].relativePath
            let meta = pathMetaByFile[relPath] ?? Self.buildFilePathMeta(relPath)

            var pathTokenHits = 0
            for entry in meta.parts {
                if entry.part.count >= 3 && allQueryTermSet.contains(entry.part) {
                    pathTokenHits += 1
                }
                for sub in entry.subs where allQueryTermSet.contains(sub) {
                    pathTokenHits += 1
                }
            }

            let hasExact = exactHitUnits.contains(uIdx)
            let hasWhole = (wholeHitCounts[uIdx] ?? 0) > 0
            let subCount = subHitCounts[uIdx] ?? 0
            if !hasExact && !hasWhole && pathTokenHits == 0 && subCount < 2 {
                continue
            }

            var pathBoost = 0.0
            if lowerQuery.contains(meta.lowerRel) {
                pathBoost = 12.0
            } else if meta.fileName.count >= 4 && lowerQuery.contains(meta.fileName) {
                pathBoost = 9.0
            } else if meta.stem.count >= 4 && allQueryTermSet.contains(meta.stem) {
                pathBoost = 6.5
            } else if pathTokenHits >= 2 {
                pathBoost = min(10.0, Double(pathTokenHits) * 3.0)
            } else if pathTokenHits == 1 {
                pathBoost = 2.0
            }

            var adjusted = cur + pathBoost
            let fileUnits = totalUnitsByFile[relPath] ?? 1
            let matchedUnits = matchedUnitsByFile[relPath] ?? 1
            if fileUnits >= 8 && matchedUnits >= 4 && pathBoost == 0.0 {
                adjusted *= 0.70
            }
            filteredScores[uIdx] = adjusted
        }
        guard !filteredScores.isEmpty else { return [] }
        let bestScore = filteredScores.values.max() ?? 0.0
        if bestScore >= 3.0 {
            let minKeep = bestScore * 0.10
            filteredScores = filteredScores.filter { uIdx, sc in
                sc >= minKeep || rareExactHitUnits.contains(uIdx)
            }
        }

        let sorted = filteredScores.sorted { lhs, rhs in
            if abs(lhs.value - rhs.value) > 1e-9 { return lhs.value > rhs.value }
            let uL = units[lhs.key]
            let uR = units[rhs.key]
            if uL.relativePath != uR.relativePath { return uL.relativePath < uR.relativePath }
            return uL.startLine < uR.startLine
        }

        let capPerFile = max(1, maxSpansPerFile)
        var perFileCount: [String: Int] = [:]
        var out: [SearchHit] = []
        out.reserveCapacity(min(topK, sorted.count))
        for (uIdx, sc) in sorted {
            let unit = units[uIdx]
            let count = perFileCount[unit.relativePath] ?? 0
            if count >= capPerFile { continue }
            perFileCount[unit.relativePath] = count + 1
            out.append(SearchHit(unit: unit, score: sc, hasExactIdentHit: exactHitUnits.contains(uIdx)))
            if out.count >= topK { break }
        }
        return out
    }

    /// Returns all unique file paths matching every term in `terms` (or union if `requireAll == false`).
    public func candidatePathsForTerms(
        _ terms: [String],
        requireAll: Bool = true,
        allowedPaths: ((String) -> Bool)? = nil
    ) -> [String] {
        let cleaned = terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return [] }
        var sets: [Set<String>] = []
        sets.reserveCapacity(cleaned.count)
        for t in cleaned {
            var paths: Set<String> = []
            if let exact = exactPostings[t], !exact.isEmpty {
                for p in exact {
                    let rp = units[Int(p.unitIndex)].relativePath
                    if allowedPaths?(rp) ?? true { paths.insert(rp) }
                }
            } else if let lower = termPostings[t.lowercased()] {
                for p in lower {
                    let rp = units[Int(p.unitIndex)].relativePath
                    if allowedPaths?(rp) ?? true { paths.insert(rp) }
                }
            }
            sets.append(paths)
        }
        guard var acc = sets.first else { return [] }
        for s in sets.dropFirst() {
            if requireAll { acc.formIntersection(s) }
            else { acc.formUnion(s) }
        }
        return acc.sorted()
    }

    // MARK: - Binary Persistence (`"QWGIDX01"`)

    public func save(to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var out = Data()
        out.reserveCapacity(units.count * 64 + exactPostings.count * 32 + termPostings.count * 32)
        out.append(contentsOf: Self.magicBytes)
        Self.appendUInt32LE(Self.formatVersion, to: &out)
        Self.appendUInt32LE(UInt32(units.count), to: &out)
        for u in units {
            Self.appendString(u.relativePath, to: &out)
            Self.appendOptionalString(u.anchor, to: &out)
            Self.appendUInt32LE(UInt32(max(0, u.startLine)), to: &out)
            Self.appendUInt32LE(UInt32(max(0, u.endLine)), to: &out)
            Self.appendUInt32LE(UInt32(max(0, u.tokenLength)), to: &out)
        }
        Self.appendUInt64LE(avgUnitLength.bitPattern, to: &out)
        Self.appendPostingMap(exactPostings, to: &out)
        Self.appendPostingMap(termPostings, to: &out)
        Self.appendPostingMap(subtokenPostings, to: &out)
        try out.write(to: url, options: .atomic)
    }

    public static func load(from url: URL) -> QWMemoryInvertedIndex? {
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url),
              data.count >= 24 else {
            return nil
        }
        return data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> QWMemoryInvertedIndex? in
            let bytes = raw.bindMemory(to: UInt8.self)
            guard bytes.count >= 24 else { return nil }
            for i in 0..<8 where bytes[i] != magicBytes[i] { return nil }
            var pos = 8
            guard let ver = readUInt32LE(bytes, pos: &pos), ver == formatVersion,
                  let unitCount = readUInt32LE(bytes, pos: &pos) else {
                return nil
            }
            var units: [IndexedUnit] = []
            units.reserveCapacity(Int(unitCount))
            for _ in 0..<unitCount {
                guard let relPath = readString(bytes, pos: &pos),
                      let anchor = readOptionalString(bytes, pos: &pos),
                      let sLine = readUInt32LE(bytes, pos: &pos),
                      let eLine = readUInt32LE(bytes, pos: &pos),
                      let tLen = readUInt32LE(bytes, pos: &pos) else {
                    return nil
                }
                units.append(IndexedUnit(
                    relativePath: relPath,
                    anchor: anchor,
                    startLine: Int(sLine),
                    endLine: Int(eLine),
                    tokenLength: Int(tLen)
                ))
            }
            guard let avgBits = readUInt64LE(bytes, pos: &pos),
                  let exact = readPostingMap(bytes, pos: &pos),
                  let terms = readPostingMap(bytes, pos: &pos) else {
                return nil
            }
            let subs = readPostingMap(bytes, pos: &pos) ?? [:]
            return QWMemoryInvertedIndex(
                units: units,
                exactPostings: exact,
                termPostings: terms,
                subtokenPostings: subs,
                avgUnitLength: Double(bitPattern: avgBits)
            )
        }
    }

    // MARK: - Tokenization & Binary Helpers

    internal static func indexUnit(
        unitIndex: UInt32,
        relativePath: String,
        anchor: String?,
        text: String,
        exactPostings: inout [String: [Posting]],
        termPostings: inout [String: [Posting]],
        subtokenPostings: inout [String: [Posting]]
    ) -> Int {
        var exactTF: [String: Int] = [:]
        var termTF: [String: Int] = [:]
        var subTF: [String: Int] = [:]
        var tokenTotal = 0

        func addToken(_ tok: String, weight: Int) {
            guard tok.count >= 3, tok.count <= 64 else { return }
            exactTF[tok, default: 0] += weight
            let low = tok.lowercased()
            if !glueStopwords.contains(low) {
                termTF[low, default: 0] += weight
                tokenTotal += weight
            }
            for sub in decompoundASCII(tok) where sub.count >= 3 && sub != low && !glueStopwords.contains(sub) {
                subTF[sub, default: 0] += weight
            }
        }

        forEachIdentifier(in: relativePath) { addToken($0, weight: 2) }
        if let anchor {
            forEachIdentifier(in: anchor) { addToken($0, weight: 2) }
        }
        forEachIdentifier(in: text) { addToken($0, weight: 1) }

        for (tok, count) in exactTF {
            exactPostings[tok, default: []].append(Posting(unitIndex: unitIndex, tf: UInt16(min(count, Int(UInt16.max)))))
        }
        for (term, count) in termTF {
            termPostings[term, default: []].append(Posting(unitIndex: unitIndex, tf: UInt16(min(count, Int(UInt16.max)))))
        }
        for (sub, count) in subTF {
            subtokenPostings[sub, default: []].append(Posting(unitIndex: unitIndex, tf: UInt16(min(count, Int(UInt16.max)))))
        }
        return max(1, tokenTotal)
    }

    private static func extractQueryTokens(_ query: String) -> (exact: [String], whole: [String], sub: [String]) {
        var exact: [String] = []
        var exactSeen: Set<String> = []
        var whole: [String] = []
        var wholeSeen: Set<String> = []
        var sub: [String] = []
        var subSeen: Set<String> = []
        forEachIdentifier(in: query) { tok in
            guard tok.count >= 3, tok.count <= 64 else { return }
            if exactSeen.insert(tok).inserted { exact.append(tok) }
            let low = tok.lowercased()
            if !glueStopwords.contains(low), wholeSeen.insert(low).inserted {
                whole.append(low)
            }
            for s in decompoundASCII(tok) where s.count >= 3 && s != low && !glueStopwords.contains(s) {
                if subSeen.insert(s).inserted { sub.append(s) }
            }
        }
        for w in whole {
            if subSeen.insert(w).inserted { sub.append(w) }
        }
        return (exact, whole, sub)
    }

    private static func forEachIdentifier(in text: String, _ body: (String) -> Void) {
        let utf8 = Array(text.utf8)
        let n = utf8.count
        var i = 0
        while i < n {
            if isIdentByte(utf8[i]) {
                let start = i
                while i < n && isIdentByte(utf8[i]) { i += 1 }
                if i - start >= 3 && i - start <= 64 {
                    body(String(decoding: utf8[start..<i], as: UTF8.self))
                }
            } else {
                i += 1
            }
        }
    }

    private static func isIdentByte(_ b: UInt8) -> Bool {
        (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 95
    }

    private static func decompoundASCII(_ tok: String) -> [String] {
        let bytes = Array(tok.utf8)
        guard bytes.count >= 4 else { return [] }
        var out: [String] = []
        var cur: [UInt8] = []
        for i in 0..<bytes.count {
            let b = bytes[i]
            if b == 95 {
                if cur.count >= 3 { out.append(String(decoding: cur, as: UTF8.self).lowercased()) }
                cur.removeAll(keepingCapacity: true)
                continue
            }
            let isUpper = (b >= 65 && b <= 90)
            if isUpper && !cur.isEmpty {
                let prev = cur[cur.count - 1]
                let prevLower = (prev >= 97 && prev <= 122)
                let prevUpper = (prev >= 65 && prev <= 90)
                let nextLower = (i + 1 < bytes.count) && (bytes[i + 1] >= 97 && bytes[i + 1] <= 122)
                if prevLower || (prevUpper && nextLower && cur.count >= 2) {
                    if cur.count >= 3 { out.append(String(decoding: cur, as: UTF8.self).lowercased()) }
                    cur.removeAll(keepingCapacity: true)
                }
            }
            cur.append(b)
        }
        if cur.count >= 3 { out.append(String(decoding: cur, as: UTF8.self).lowercased()) }
        return out
    }

    private static func appendUInt16LE(_ v: UInt16, to data: inout Data) {
        let le = v.littleEndian
        data.append(UInt8(truncatingIfNeeded: le))
        data.append(UInt8(truncatingIfNeeded: le >> 8))
    }

    private static func appendUInt32LE(_ v: UInt32, to data: inout Data) {
        let le = v.littleEndian
        data.append(UInt8(truncatingIfNeeded: le))
        data.append(UInt8(truncatingIfNeeded: le >> 8))
        data.append(UInt8(truncatingIfNeeded: le >> 16))
        data.append(UInt8(truncatingIfNeeded: le >> 24))
    }

    private static func appendUInt64LE(_ v: UInt64, to data: inout Data) {
        let le = v.littleEndian
        for shift in stride(from: 0, through: 56, by: 8) {
            data.append(UInt8(truncatingIfNeeded: le >> shift))
        }
    }

    private static func appendString(_ s: String, to data: inout Data) {
        let utf8 = s.utf8
        let count = min(utf8.count, Int(UInt16.max) - 1)
        appendUInt16LE(UInt16(count), to: &data)
        data.append(contentsOf: utf8.prefix(count))
    }

    private static func appendOptionalString(_ s: String?, to data: inout Data) {
        guard let s else { appendUInt16LE(UInt16.max, to: &data); return }
        appendString(s, to: &data)
    }

    private static func appendPostingMap(_ map: [String: [Posting]], to data: inout Data) {
        appendUInt32LE(UInt32(map.count), to: &data)
        for (term, list) in map {
            appendString(term, to: &data)
            appendUInt32LE(UInt32(list.count), to: &data)
            for p in list {
                appendUInt32LE(p.unitIndex, to: &data)
                appendUInt16LE(p.tf, to: &data)
            }
        }
    }

    private static func readUInt16LE(_ bytes: UnsafeBufferPointer<UInt8>, pos: inout Int) -> UInt16? {
        guard pos + 2 <= bytes.count else { return nil }
        let v = UInt16(bytes[pos]) | (UInt16(bytes[pos + 1]) << 8)
        pos += 2
        return UInt16(littleEndian: v)
    }

    private static func readUInt32LE(_ bytes: UnsafeBufferPointer<UInt8>, pos: inout Int) -> UInt32? {
        guard pos + 4 <= bytes.count else { return nil }
        let b0 = UInt32(bytes[pos])
        let b1 = UInt32(bytes[pos + 1]) << 8
        let b2 = UInt32(bytes[pos + 2]) << 16
        let b3 = UInt32(bytes[pos + 3]) << 24
        pos += 4
        return UInt32(littleEndian: b0 | b1 | b2 | b3)
    }

    private static func readUInt64LE(_ bytes: UnsafeBufferPointer<UInt8>, pos: inout Int) -> UInt64? {
        guard pos + 8 <= bytes.count else { return nil }
        var val: UInt64 = 0
        for idx in 0..<8 {
            val |= UInt64(bytes[pos + idx]) << (idx * 8)
        }
        pos += 8
        return UInt64(littleEndian: val)
    }

    private static func readString(_ bytes: UnsafeBufferPointer<UInt8>, pos: inout Int) -> String? {
        guard let len = readUInt16LE(bytes, pos: &pos) else { return nil }
        let n = Int(len)
        guard pos + n <= bytes.count else { return nil }
        let s = String(decoding: bytes[pos..<(pos + n)], as: UTF8.self)
        pos += n
        return s
    }

    private static func readOptionalString(_ bytes: UnsafeBufferPointer<UInt8>, pos: inout Int) -> String?? {
        guard let len = readUInt16LE(bytes, pos: &pos) else { return nil }
        if len == UInt16.max { return .some(nil) }
        let n = Int(len)
        guard pos + n <= bytes.count else { return nil }
        let s = String(decoding: bytes[pos..<(pos + n)], as: UTF8.self)
        pos += n
        return .some(s)
    }

    private static func readPostingMap(_ bytes: UnsafeBufferPointer<UInt8>, pos: inout Int) -> [String: [Posting]]? {
        guard let count = readUInt32LE(bytes, pos: &pos) else { return nil }
        var map: [String: [Posting]] = [:]
        map.reserveCapacity(Int(count))
        for _ in 0..<count {
            guard let term = readString(bytes, pos: &pos),
                  let pCount = readUInt32LE(bytes, pos: &pos) else {
                return nil
            }
            var list: [Posting] = []
            list.reserveCapacity(Int(pCount))
            for _ in 0..<pCount {
                guard let uIdx = readUInt32LE(bytes, pos: &pos),
                      let tf = readUInt16LE(bytes, pos: &pos) else {
                    return nil
                }
                list.append(Posting(unitIndex: uIdx, tf: tf))
            }
            map[term] = list
        }
        return map
    }
}
