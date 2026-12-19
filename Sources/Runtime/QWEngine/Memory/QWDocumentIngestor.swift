// QWDocumentIngestor.swift — Contained workspace path guard, PDFKit page-span
// extractor, and Markdown heading span indexer for Cognitive Vault v2.

import CryptoKit
import Foundation
import PDFKit
import QWCore

public enum QWDocumentIngestor {
    /// Maximum single PDF file size ingested into Vault v2 (32 MiB).
    public static let maxPDFFileBytes: Int = 32 * 1024 * 1024

    public struct IngestedDocument: Sendable, Equatable {
        public let content: String
        public let sha256: String
        public let byteCount: Int
        public let mtimeEpochSec: Int64
        public let sourceKind: QWMemoryManifest.SourceKind
        public let spanAnchors: [QWMemoryManifest.SpanAnchor]
    }

    private static let pdfTextCacheLock = NSLock()
    nonisolated(unsafe) private static var pdfTextCache: [String: String] = [:]

    /// Resolves and caches the canonical trailing-slash prefix for `rootURL` once per scan.
    public static func canonicalRootPrefix(
        for rootURL: URL,
        fileManager: FileManager = .default
    ) -> String? {
        var rootIsDir: ObjCBool = false
        guard fileManager.fileExists(atPath: rootURL.path, isDirectory: &rootIsDir), rootIsDir.boolValue else {
            return nil
        }
        let canonicalRoot = rootURL.resolvingSymlinksInPath().standardizedFileURL.path
        return canonicalRoot.hasSuffix("/") ? canonicalRoot : (canonicalRoot + "/")
    }

    /// Validates that `candidateURL` resolves strictly inside a precomputed `canonicalRootPrefix`.
    public static func validateContainedURL(
        _ candidateURL: URL,
        insideCanonicalRootPrefix rootPrefix: String,
        fileManager: FileManager = .default
    ) -> URL? {
        var st = Darwin.stat()
        guard Darwin.lstat(candidateURL.path, &st) == 0 else {
            return nil
        }
        let canonicalRoot = rootPrefix.count > 1 && rootPrefix.hasSuffix("/")
            ? String(rootPrefix.dropLast())
            : rootPrefix
        let canonicalCand = candidateURL.resolvingSymlinksInPath().standardizedFileURL.path
        guard canonicalCand == canonicalRoot || canonicalCand.hasPrefix(rootPrefix) else {
            return nil
        }
        return URL(fileURLWithPath: canonicalCand, isDirectory: false)
    }

    /// Validates that `rootURL` exists as a directory (Law 26) and `candidateURL` resolves strictly inside it.
    public static func validateContainedURL(
        _ candidateURL: URL,
        inside rootURL: URL,
        fileManager: FileManager = .default
    ) -> URL? {
        guard let rootPrefix = canonicalRootPrefix(for: rootURL, fileManager: fileManager) else {
            return nil
        }
        return validateContainedURL(candidateURL, insideCanonicalRootPrefix: rootPrefix, fileManager: fileManager)
    }

    /// Extracts 1-based `[PDF: <relativePath>#p<N>]` page spans from an unlocked PDF inside `rootURL`.
    public static func ingestPDF(
        at candidateURL: URL,
        relativePath: String,
        rootURL: URL,
        maxBytes: Int = maxPDFFileBytes,
        fileManager: FileManager = .default
    ) -> IngestedDocument? {
        guard let resolvedURL = validateContainedURL(candidateURL, inside: rootURL, fileManager: fileManager),
              let attrs = try? fileManager.attributesOfItem(atPath: resolvedURL.path),
              let fileType = attrs[.type] as? FileAttributeType,
              fileType == .typeRegular,
              let size = (attrs[.size] as? NSNumber)?.intValue,
              size > 0, size <= maxBytes,
              let rawData = try? Data(contentsOf: resolvedURL) else {
            return nil
        }
        guard let doc = PDFDocument(data: rawData), !doc.isLocked, doc.pageCount > 0 else {
            return nil
        }
        let digest = SHA256.hash(data: rawData).map { String(format: "%02x", $0) }.joined()
        let mtime = Int64((attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)

        var linesOut: [String] = []
        var anchors: [QWMemoryManifest.SpanAnchor] = []
        var currentLine = 1

        for idx in 0..<doc.pageCount {
            let pageNum = idx + 1
            guard let rawPage = doc.page(at: idx)?.string else { continue }
            let cleanedLines = rawPage
                .components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespaces) }
            let nonEmpty = cleanedLines.contains { !$0.isEmpty }
            guard nonEmpty else { continue }

            let marker = "[PDF: \(relativePath)#p\(pageNum)]"
            let startLine = currentLine
            linesOut.append(marker)
            currentLine += 1
            var prevBlank = false
            for ln in cleanedLines {
                if ln.isEmpty {
                    if !prevBlank {
                        linesOut.append("")
                        currentLine += 1
                        prevBlank = true
                    }
                } else {
                    linesOut.append(ln)
                    currentLine += 1
                    prevBlank = false
                }
            }
            let endLine = max(startLine, currentLine - 1)
            anchors.append(QWMemoryManifest.SpanAnchor(
                label: "#p\(pageNum)",
                startLine: startLine,
                endLine: endLine,
                pageNumber: pageNum
            ))
        }
        guard !linesOut.isEmpty else { return nil }
        let formatted = linesOut.joined(separator: "\n") + "\n"
        cachePDFText(formatted, key: "\(resolvedURL.path)|\(digest)")
        return IngestedDocument(
            content: formatted,
            sha256: digest,
            byteCount: size,
            mtimeEpochSec: mtime,
            sourceKind: .pdfPageSpan,
            spanAnchors: anchors
        )
    }

    /// Extracts ATX heading line-range anchors (`#`, `##`, `###`) from Markdown/text documents.
    public static func extractMarkdownSpans(content: String) -> [QWMemoryManifest.SpanAnchor] {
        let lines = content.components(separatedBy: .newlines)
        return extractMarkdownSpans(lines: lines)
    }

    private static func extractMarkdownSpans(lines: [String]) -> [QWMemoryManifest.SpanAnchor] {
        guard !lines.isEmpty else { return [] }
        var headings: [(title: String, line: Int)] = []
        var inFence = false
        for (i, raw) in lines.enumerated() {
            let trimmed = raw.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                inFence.toggle()
                continue
            }
            if inFence { continue }
            if trimmed.hasPrefix("# ") || trimmed.hasPrefix("## ") || trimmed.hasPrefix("### ") {
                let label = String(trimmed.prefix(80))
                headings.append((label, i + 1))
            }
        }
        guard !headings.isEmpty else { return [] }
        var anchors: [QWMemoryManifest.SpanAnchor] = []
        anchors.reserveCapacity(headings.count)
        for (idx, h) in headings.enumerated() {
            let endLine = (idx + 1 < headings.count) ? max(h.line, headings[idx + 1].line - 1) : lines.count
            anchors.append(QWMemoryManifest.SpanAnchor(label: h.title, startLine: h.line, endLine: endLine))
        }
        return anchors
    }

    /// Extracts format-agnostic structural spans (ATX headings when present, else natural blank/indent boundaries).
    public static func extractStructuralSpans(
        content: String,
        targetLines: Int = 100,
        minLinesForSplit: Int = 100,
        maxSpanLines: Int = 140,
        overlapLines: Int = 10
    ) -> [QWMemoryManifest.SpanAnchor] {
        let lines = content.components(separatedBy: .newlines)
        guard !lines.isEmpty else { return [] }
        let atx = extractMarkdownSpans(lines: lines)
        let hasSubheadings = atx.contains { $0.label.hasPrefix("## ") || $0.label.hasPrefix("### ") }
        let looksLikeHeadingDoc = !atx.isEmpty && (
            hasSubheadings || atx.count <= max(4, lines.count / 12)
        )
        if looksLikeHeadingDoc {
            var expanded: [QWMemoryManifest.SpanAnchor] = []
            for span in atx {
                let len = span.endLine - span.startLine + 1
                if len <= maxSpanLines {
                    expanded.append(span)
                } else {
                    let sub = splitRangeIntoStructuralBlocks(
                        lines: lines,
                        rangeStartLine: span.startLine,
                        rangeEndLine: span.endLine,
                        targetLines: targetLines,
                        maxSpanLines: maxSpanLines,
                        overlapLines: overlapLines,
                        headingPrefix: span.label
                    )
                    expanded.append(contentsOf: sub)
                }
            }
            return expanded
        }
        if lines.count <= minLinesForSplit && content.utf8.count <= 4096 {
            return []
        }
        return splitRangeIntoStructuralBlocks(
            lines: lines,
            rangeStartLine: 1,
            rangeEndLine: lines.count,
            targetLines: targetLines,
            maxSpanLines: maxSpanLines,
            overlapLines: overlapLines,
            headingPrefix: nil
        )
    }

    private static func splitRangeIntoStructuralBlocks(
        lines: [String],
        rangeStartLine: Int,
        rangeEndLine: Int,
        targetLines: Int,
        maxSpanLines: Int,
        overlapLines: Int,
        headingPrefix: String?
    ) -> [QWMemoryManifest.SpanAnchor] {
        let totalLo = max(0, rangeStartLine - 1)
        let totalHi = min(lines.count - 1, rangeEndLine - 1)
        guard totalLo <= totalHi else { return [] }
        let spanCount = totalHi - totalLo + 1
        if spanCount <= maxSpanLines && headingPrefix != nil {
            return [QWMemoryManifest.SpanAnchor(label: headingPrefix!, startLine: rangeStartLine, endLine: rangeEndLine)]
        }

        var out: [QWMemoryManifest.SpanAnchor] = []
        var cur = totalLo
        let minWindow = max(40, min(65, targetLines - 25))
        while cur <= totalHi {
            let remaining = totalHi - cur + 1
            if remaining <= maxSpanLines {
                let label = spanLabel(lines: lines, lo: cur, hi: totalHi, prefix: headingPrefix)
                out.append(QWMemoryManifest.SpanAnchor(label: label, startLine: cur + 1, endLine: totalHi + 1))
                break
            }
            let searchLo = min(totalHi, cur + minWindow)
            let searchHi = min(totalHi, cur + maxSpanLines - 1)
            let ideal = min(totalHi, cur + targetLines - 1)
            var bestBreak: Int? = nil
            var bestScore = Int.min
            var sawBlankBoundary = false

            if searchLo <= searchHi {
                for idx in searchLo...searchHi {
                    let trimmed = lines[idx].trimmingCharacters(in: .whitespaces)
                    if trimmed.isEmpty {
                        sawBlankBoundary = true
                        var score = 100 - abs(idx - ideal)
                        if idx + 1 <= totalHi {
                            let nextRaw = lines[idx + 1]
                            let nextTrim = nextRaw.trimmingCharacters(in: .whitespaces)
                            let nextIndent = nextRaw.prefix { $0 == " " || $0 == "\t" }.count
                            let isComment = nextTrim.hasPrefix("//") || nextTrim.hasPrefix("/*") || nextTrim.hasPrefix("*") || nextTrim.hasPrefix("--")
                            let hasStructPunct = nextTrim.contains(":") || nextTrim.contains("{") || nextTrim.contains("(")
                                || nextTrim.contains("=") || nextTrim.contains("[") || nextTrim.hasPrefix("#")
                            if !nextTrim.isEmpty && !isComment && nextIndent <= 4 && hasStructPunct {
                                score += 60
                            }
                        }
                        if score > bestScore {
                            bestScore = score
                            bestBreak = idx
                        }
                    }
                }
            }

            let endIdx = bestBreak ?? ideal
            let label = spanLabel(lines: lines, lo: cur, hi: endIdx, prefix: headingPrefix)
            out.append(QWMemoryManifest.SpanAnchor(label: label, startLine: cur + 1, endLine: endIdx + 1))
            if endIdx >= totalHi { break }
            if sawBlankBoundary {
                cur = endIdx + 1
            } else {
                cur = max(cur + 1, endIdx + 1 - max(0, min(overlapLines, (endIdx - cur) / 2)))
            }
        }
        return out
    }

    private static func spanLabel(lines: [String], lo: Int, hi: Int, prefix: String?) -> String {
        if let prefix, !prefix.isEmpty {
            let shortPfx = prefix.count > 48 ? String(prefix.prefix(48)) : prefix
            return "\(shortPfx) #L\(lo + 1)-L\(hi + 1)"
        }
        for i in lo...hi {
            let trimmed = lines[i].trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("//") || trimmed.hasPrefix("/*") || trimmed.hasPrefix("*") || trimmed.hasPrefix("--") {
                continue
            }
            return trimmed.count > 72 ? String(trimmed.prefix(72)) : trimmed
        }
        return "L\(lo + 1)-L\(hi + 1)"
    }

    /// Reads formatted UTF-8 text for any manifest `FileEntry`, enforcing symlink containment inside `rootURL`.
    public static func readFormattedText(
        for entry: QWMemoryManifest.FileEntry,
        rootURL: URL,
        fileManager: FileManager = .default
    ) -> String? {
        let candidate = rootURL.appendingPathComponent(entry.relativePath, isDirectory: false)
        guard let resolved = validateContainedURL(candidate, inside: rootURL, fileManager: fileManager) else {
            return nil
        }
        if entry.sourceKind == .pdfPageSpan || entry.relativePath.lowercased().hasSuffix(".pdf") {
            let key = "\(resolved.path)|\(entry.sha256)"
            if let cached = pdfTextCacheLock.withLock({ pdfTextCache[key] }) {
                return cached
            }
            return ingestPDF(
                at: candidate,
                relativePath: entry.relativePath,
                rootURL: rootURL,
                fileManager: fileManager
            )?.content
        }
        guard let text = try? String(contentsOf: resolved, encoding: .utf8), !text.isEmpty else {
            return nil
        }
        return text
    }

    public static func invalidateCachedPDFText(forResolvedPath resolvedPath: String) {
        let prefix = resolvedPath + "|"
        pdfTextCacheLock.withLock {
            pdfTextCache = pdfTextCache.filter { !$0.key.hasPrefix(prefix) }
        }
    }

    private static func cachePDFText(_ text: String, key: String) {
        pdfTextCacheLock.withLock {
            if pdfTextCache.count >= 128 {
                pdfTextCache.removeAll(keepingCapacity: true)
            }
            pdfTextCache[key] = text
        }
    }
}
