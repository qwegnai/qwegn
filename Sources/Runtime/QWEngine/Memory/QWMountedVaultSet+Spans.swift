// QWMountedVaultSet+Spans.swift — Span-keyed retrieval units, dense chunking,
// and query/declaration-centered code/document windowing for Vault v2.

import Foundation
import QWCore
import QWDecision

extension QWMountedVaultSet {
    /// Maximum spans recalled from any single document (e.g. TOC + 2 deep sections) without starving code files.
    static let maxSpansPerDocument: Int = 3

    /// Clips text on line boundaries to fit within a UTF-8 byte budget without bisecting lines or scalars.
    static func clipLinesToUTF8Budget(_ text: String, maxUTF8: Int) -> (text: String, lineCount: Int, clipped: Bool) {
        guard text.utf8.count > maxUTF8 else {
            let trimmed = text.hasSuffix("\n") ? String(text.dropLast()) : text
            let lineCount = max(1, trimmed.components(separatedBy: .newlines).count)
            return (trimmed, lineCount, false)
        }
        let budget = max(64, maxUTF8)
        let lines = text.components(separatedBy: .newlines)
        var kept: [String] = []
        var usedBytes = 0
        for line in lines {
            let lineBytes = line.utf8.count
            let sepBytes = kept.isEmpty ? 0 : 1
            if usedBytes + sepBytes + lineBytes <= budget {
                kept.append(line)
                usedBytes += sepBytes + lineBytes
            } else {
                if kept.isEmpty {
                    var prefix = ""
                    var count = 0
                    for ch in line {
                        let chBytes = ch.utf8.count
                        if count + chBytes > budget { break }
                        prefix.append(ch)
                        count += chBytes
                    }
                    return (prefix, 1, true)
                }
                break
            }
        }
        return (kept.joined(separator: "\n"), max(1, kept.count), true)
    }

    /// Normalizes and screens an anchor label before hoisting into `[VAULT INDEX]` or span headers.
    static func sanitizeAnchor(_ raw: String?, screen: Bool) -> String? {
        guard let raw else { return nil }
        let collapsed = raw
            .replacingOccurrences(of: "[\r\n\t]+", with: " ", options: .regularExpression)
            .unicodeScalars
            .filter { !CharacterSet.controlCharacters.contains($0) }
        var clean = String(String.UnicodeScalarView(collapsed))
            .replacingOccurrences(of: " {2,}", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return nil }
        if clean.count > 96 {
            clean = String(clean.prefix(96)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if screen && QWCognitiveRails.hasPromptInjectionPattern(clean) {
            return nil
        }
        return clean
    }

    struct SpanCandidateUnit {
        let cid: String
        let pack: PackMount
        let entry: QWMemoryManifest.FileEntry
        let anchorLabel: String?
        let startLine: Int
        let endLine: Int
        let windowText: String?
        let precomputedEmeansVec: [Float]?
    }

    /// Builds dense `.qvec` chunk inputs across structural spans (preserving all PDF pages and capping oversized files at 32 spans).
    public static func buildDenseChunkInputs(
        discoveredFiles: [QWMemoryPack.DiscoveredFile]
    ) -> [(path: String, anchor: String?, snippet: String)] {
        var out: [(path: String, anchor: String?, snippet: String)] = []
        for f in discoveredFiles {
            if f.spanAnchors.count > 1 {
                let maxSpansPerDenseFile = (f.sourceKind == .pdfPageSpan) ? f.spanAnchors.count : 32
                let lines = f.content.components(separatedBy: .newlines)
                let chosenSpans: [QWMemoryManifest.SpanAnchor]
                if f.spanAnchors.count <= maxSpansPerDenseFile {
                    chosenSpans = f.spanAnchors
                } else {
                    let strideVal = Double(f.spanAnchors.count - 1) / Double(maxSpansPerDenseFile - 1)
                    var sampled: [QWMemoryManifest.SpanAnchor] = []
                    sampled.reserveCapacity(maxSpansPerDenseFile)
                    for i in 0..<maxSpansPerDenseFile {
                        let idx = min(f.spanAnchors.count - 1, Int((Double(i) * strideVal).rounded()))
                        sampled.append(f.spanAnchors[idx])
                    }
                    chosenSpans = sampled
                }
                for span in chosenSpans {
                    let lo = max(0, min(lines.count - 1, span.startLine - 1))
                    let hi = max(lo, min(lines.count - 1, span.endLine - 1))
                    let body = lines[lo...hi].joined(separator: "\n")
                    guard !body.isEmpty else { continue }
                    let snippet = "\(f.relativePath) \(span.label)\n" + String(body.prefix(2048))
                    out.append((f.relativePath, span.label, snippet))
                }
            } else {
                let firstAnchor = f.spanAnchors.first?.label
                let snippet = f.relativePath + "\n" + String(f.content.prefix(2048))
                out.append((f.relativePath, firstAnchor, snippet))
            }
        }
        return out
    }

    /// Keeps spans verbatim when fitting budget; centers around matched declaration or peak query-hit region when oversized.
    static func fitWindowToBudget(
        query: String,
        unit: SpanCandidateUnit,
        maxWindowTokens: Int,
        preloadedFile: (text: String, lines: [String])? = nil
    ) -> (text: String, startLine: Int, endLine: Int, truncated: Bool)? {
        let resolvedText: String
        let baseStartLine: Int
        var cachedWholeLines: [String]? = nil
        if let text = unit.windowText {
            resolvedText = text
            baseStartLine = max(1, unit.startLine)
        } else {
            let loadedText: String
            let allLines: [String]?
            if let preloadedFile {
                guard !preloadedFile.text.isEmpty else { return nil }
                loadedText = preloadedFile.text
                allLines = preloadedFile.lines
            } else {
                guard let diskText = QWDocumentIngestor.readFormattedText(for: unit.entry, rootURL: unit.pack.rootURL),
                      !diskText.isEmpty else {
                    return nil
                }
                loadedText = diskText
                allLines = nil
            }
            if unit.startLine > 1 || unit.endLine > 0 {
                let splitLines = allLines ?? loadedText.components(separatedBy: .newlines)
                let lo = max(0, min(splitLines.count - 1, unit.startLine - 1))
                let hi = unit.endLine > 0 ? max(lo, min(splitLines.count - 1, unit.endLine - 1)) : (splitLines.count - 1)
                resolvedText = splitLines[lo...hi].joined(separator: "\n")
                baseStartLine = lo + 1
            } else {
                resolvedText = loadedText
                baseStartLine = 1
                cachedWholeLines = allLines
            }
        }
        let rawEst = max(1, (resolvedText.utf8.count + 3) / 4)
        let lines = cachedWholeLines ?? resolvedText.components(separatedBy: .newlines)
        let totalEndLine = baseStartLine + max(1, lines.count) - 1
        guard rawEst > maxWindowTokens else {
            return (resolvedText, baseStartLine, totalEndLine, false)
        }

        let maxUTF8 = max(512, maxWindowTokens * 3)
        let qLower = query.lowercased()
        let queryWords = Set(
            qLower.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init).filter { $0.count >= 3 }
        )
        let queryIdents = Set(
            query.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init).filter { $0.count >= 4 }
        )

        if let graph = unit.pack.symbolGraph {
            let fileDecls = graph.declarations.filter { decl in
                decl.relativePath == unit.entry.relativePath
                    && decl.startLine >= baseStartLine
                    && decl.startLine <= totalEndLine
            }
            let matchedDecl = fileDecls.filter { decl in
                queryIdents.contains(decl.symbol) || queryWords.contains(decl.symbol.lowercased()) || qLower.contains(decl.symbol.lowercased())
            }.max { a, b in
                let exactA = queryIdents.contains(a.symbol) ? 1 : 0
                let exactB = queryIdents.contains(b.symbol) ? 1 : 0
                if exactA != exactB { return exactA < exactB }
                return a.symbol.count < b.symbol.count
            }
            if let bestDecl = matchedDecl {
                let relStart = max(0, bestDecl.startLine - baseStartLine)
                let relEnd = max(relStart, min(lines.count - 1, bestDecl.endLine - baseStartLine))
                let lo = max(0, relStart - 20)
                let hi = min(lines.count - 1, relEnd + 80)
                let sliced = lines[lo...hi].joined(separator: "\n")
                let clipped = clipLinesToUTF8Budget(sliced, maxUTF8: maxUTF8)
                return (clipped.text, baseStartLine + lo, baseStartLine + lo + clipped.lineCount - 1, clipped.clipped || lo > 0 || hi < lines.count - 1)
            }
        }

        if !queryIdents.isEmpty || !queryWords.isEmpty {
            var lineScores = [Int](repeating: 0, count: lines.count)
            var maxLineScore = 0
            for (idx, line) in lines.enumerated() {
                var sc = 0
                for ident in queryIdents where line.contains(ident) { sc += 6 }
                let lowLine = line.lowercased()
                for w in queryWords where lowLine.contains(w) { sc += 2 }
                lineScores[idx] = sc
                if sc > maxLineScore { maxLineScore = sc }
            }
            if maxLineScore > 0 {
                let win = min(40, lines.count)
                var curSum = lineScores.prefix(win).reduce(0, +)
                var bestStart = 0
                var bestSum = curSum
                if win < lines.count {
                    for i in win..<lines.count {
                        curSum += lineScores[i] - lineScores[i - win]
                        if curSum > bestSum {
                            bestSum = curSum
                            bestStart = i - win + 1
                        }
                    }
                }
                let lo = max(0, bestStart - 15)
                let hi = min(lines.count - 1, bestStart + win + 45)
                let sliced = lines[lo...hi].joined(separator: "\n")
                let clipped = clipLinesToUTF8Budget(sliced, maxUTF8: maxUTF8)
                return (clipped.text, baseStartLine + lo, baseStartLine + lo + clipped.lineCount - 1, clipped.clipped || lo > 0 || hi < lines.count - 1)
            }
        }

        let clipped = clipLinesToUTF8Budget(resolvedText, maxUTF8: maxUTF8)
        return (clipped.text, baseStartLine, baseStartLine + clipped.lineCount - 1, true)
    }
}
