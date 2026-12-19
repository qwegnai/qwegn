// QWMemorySymbolGraph.swift — Multi-language declaration & 1-hop reference slice
// graph persisted at `.qwg/symbol_graph.json` for Cognitive Vault v2.

import Foundation
import QWCore

public struct QWMemorySymbolGraph: Codable, Sendable, Equatable {
    public struct DeclarationSlice: Codable, Sendable, Equatable {
        public let symbol: String
        public let kind: String
        public let relativePath: String
        public let startLine: Int
        public let endLine: Int
        public let signaturePreview: String
        public let packName: String?

        public init(
            symbol: String,
            kind: String,
            relativePath: String,
            startLine: Int,
            endLine: Int,
            signaturePreview: String,
            packName: String? = nil
        ) {
            self.symbol = symbol
            self.kind = kind
            self.relativePath = relativePath
            self.startLine = startLine
            self.endLine = endLine
            self.signaturePreview = signaturePreview
            self.packName = packName
        }

        public func withPackName(_ name: String) -> DeclarationSlice {
            DeclarationSlice(
                symbol: symbol,
                kind: kind,
                relativePath: relativePath,
                startLine: startLine,
                endLine: endLine,
                signaturePreview: signaturePreview,
                packName: name
            )
        }
    }

    public static let maxSliceLines: Int = 24

    public let declarations: [DeclarationSlice]
    /// Maps `relativePath -> [referenced symbol names]` declared in other files.
    public let fileReferences: [String: [String]]

    public init(declarations: [DeclarationSlice] = [], fileReferences: [String: [String]] = [:]) {
        self.declarations = declarations
        self.fileReferences = fileReferences
    }

    private static let nonCodeExtensions: Set<String> = [
        "md", "mdx", "rst", "txt", "pdf", "json", "yaml", "yml",
        "toml", "csv", "tsv", "html", "css", "xml", "svg",
    ]
    private static let typeKeywords: Set<String> = [
        "protocol", "interface", "trait", "struct", "class", "actor", "enum", "union",
        "record", "type", "typealias", "typedef", "namespace", "module", "package",
        "message", "service",
    ]
    private static let callableKeywords: Set<String> = [
        "func", "function", "fn", "def", "defun", "sub", "proc", "method", "rpc",
        "kernel", "vertex", "fragment", "shader",
    ]
    private static let controlFlowTokens: Set<String> = [
        "if", "else", "for", "while", "switch", "return", "catch", "guard", "case",
        "throw", "yield", "await", "try", "assert", "new", "delete", "sizeof",
        "init", "deinit", "subscript", "let", "var", "val", "const", "extension", "impl",
    ]
    private static let ignoredModifiers: Set<String> = [
        "public", "internal", "open", "final", "static", "async", "unsafe", "mut", "pub",
        "export", "default", "abstract", "override", "nonisolated", "indirect", "convenience",
        "required", "lazy", "weak", "unowned", "dynamic", "protected", "extern", "inline",
        "const", "constexpr", "virtual", "metal_func", "__global__", "__device__",
        "void", "float", "uint", "int", "half", "bfloat", "bool",
    ]
    private static let excludedSymbols: Set<String> = [
        "CodingKeys", "String", "Int", "UInt", "UInt8", "UInt16", "UInt32", "UInt64",
        "Int8", "Int16", "Int32", "Int64", "Float", "Float16", "Double", "Bool", "Void",
        "Data", "Error", "Array", "Dictionary", "Set", "Optional", "Result", "Any", "Self",
        "Object", "Number", "Promise", "List", "Dict", "Tuple", "None",
    ]

    static func isNonCodePath(_ relativePath: String) -> Bool {
        let ext = (relativePath.lowercased() as NSString).pathExtension
        return nonCodeExtensions.contains(ext)
    }

    static func isCompoundIdentifier(_ sym: String) -> Bool {
        if sym.contains("_") { return true }
        let scalars = Array(sym.unicodeScalars)
        guard scalars.count >= 4 else { return false }
        var sawUpperToLower = false
        var sawCamelTransition = false
        for i in 1..<scalars.count {
            let prev = scalars[i - 1]
            let cur = scalars[i]
            let prevUpper = CharacterSet.uppercaseLetters.contains(prev)
            let prevLower = CharacterSet.lowercaseLetters.contains(prev)
            let curUpper = CharacterSet.uppercaseLetters.contains(cur)
            let curLower = CharacterSet.lowercaseLetters.contains(cur)
            let curDigit = CharacterSet.decimalDigits.contains(cur)
            if prevUpper && curLower {
                sawUpperToLower = true
                if i >= 2 && CharacterSet.uppercaseLetters.contains(scalars[i - 2]) {
                    sawCamelTransition = true
                }
            }
            if prevLower && (curUpper || curDigit) {
                sawCamelTransition = true
            }
        }
        return sawUpperToLower && sawCamelTransition
    }

    /// Builds a declaration + cross-file reference graph across code files.
    public static func build(files: [(relativePath: String, content: String)]) -> QWMemorySymbolGraph {
        var decls: [DeclarationSlice] = []
        var bySymbol: [String: Set<String>] = [:]

        for item in files where !isNonCodePath(item.relativePath) {
            let fileDecls = extractDeclarations(from: item.content, relativePath: item.relativePath)
            for d in fileDecls {
                decls.append(d)
                bySymbol[d.symbol, default: []].insert(d.relativePath)
            }
        }

        let knownSymbols = Set(bySymbol.keys)
        var refsByFile: [String: [String]] = [:]
        if !knownSymbols.isEmpty {
            for item in files where !isNonCodePath(item.relativePath) {
                let tokens = extractIdentifiers(from: item.content)
                let matched = tokens.intersection(knownSymbols).filter { sym in
                    guard let paths = bySymbol[sym] else { return false }
                    return paths.contains { $0 != item.relativePath }
                }
                if !matched.isEmpty {
                    refsByFile[item.relativePath] = matched.sorted()
                }
            }
        }
        return QWMemorySymbolGraph(declarations: decls, fileReferences: refsByFile)
    }

    /// Incrementally updates an existing symbol graph by reusing declarations and references for `unchangedPaths`.
    public static func updateIncremental(
        existing: QWMemorySymbolGraph?,
        files: [(relativePath: String, content: String)],
        unchangedPaths: Set<String>
    ) -> QWMemorySymbolGraph {
        guard let existing, !unchangedPaths.isEmpty else {
            return build(files: files)
        }
        var existingDeclsByPath: [String: [DeclarationSlice]] = [:]
        var oldDeclPathsBySymbol: [String: Set<String>] = [:]
        for d in existing.declarations {
            existingDeclsByPath[d.relativePath, default: []].append(d)
            oldDeclPathsBySymbol[d.symbol, default: []].insert(d.relativePath)
        }

        var decls: [DeclarationSlice] = []
        var bySymbol: [String: Set<String>] = [:]
        var codeFiles: [(relativePath: String, content: String)] = []
        codeFiles.reserveCapacity(files.count)

        for item in files where !isNonCodePath(item.relativePath) {
            codeFiles.append(item)
            let fileDecls: [DeclarationSlice]
            if unchangedPaths.contains(item.relativePath) {
                fileDecls = existingDeclsByPath[item.relativePath] ?? []
            } else {
                fileDecls = extractDeclarations(from: item.content, relativePath: item.relativePath)
            }
            for d in fileDecls {
                decls.append(d)
                bySymbol[d.symbol, default: []].insert(d.relativePath)
            }
        }

        let knownSymbols = Set(bySymbol.keys)
        guard !knownSymbols.isEmpty else {
            return QWMemorySymbolGraph(declarations: decls, fileReferences: [:])
        }

        let oldKnownSymbols = Set(oldDeclPathsBySymbol.keys)
        let addedSymbols = knownSymbols.subtracting(oldKnownSymbols)
        var newlySharedBySelfOnlyPath: [String: Set<String>] = [:]
        for (sym, newPaths) in bySymbol {
            guard let oldPaths = oldDeclPathsBySymbol[sym], oldPaths.count == 1, let sole = oldPaths.first else {
                continue
            }
            if newPaths.contains(where: { $0 != sole }) {
                newlySharedBySelfOnlyPath[sole, default: []].insert(sym)
            }
        }

        var refsByFile: [String: [String]] = [:]
        for item in codeFiles {
            let relPath = item.relativePath
            if unchangedPaths.contains(relPath) {
                let extraCandidates = addedSymbols.union(newlySharedBySelfOnlyPath[relPath] ?? [])
                var kept = Set((existing.fileReferences[relPath] ?? []).filter { sym in
                    bySymbol[sym]?.contains(where: { $0 != relPath }) == true
                })
                if !extraCandidates.isEmpty {
                    let tokens = extractIdentifiers(from: item.content)
                    for sym in tokens.intersection(extraCandidates) {
                        if bySymbol[sym]?.contains(where: { $0 != relPath }) == true {
                            kept.insert(sym)
                        }
                    }
                }
                if !kept.isEmpty {
                    refsByFile[relPath] = kept.sorted()
                }
            } else {
                let tokens = extractIdentifiers(from: item.content)
                let matched = tokens.intersection(knownSymbols).filter { sym in
                    bySymbol[sym]?.contains(where: { $0 != relPath }) == true
                }
                if !matched.isEmpty {
                    refsByFile[relPath] = matched.sorted()
                }
            }
        }
        return QWMemorySymbolGraph(declarations: decls, fileReferences: refsByFile)
    }

    public func save(to rootURL: URL, fileName: String = "symbol_graph.json") throws {
        let dir = QWMemoryManifest.qwgDirectoryURL(in: rootURL)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        let data = try enc.encode(self)
        try data.write(to: QWMemoryManifest.symbolGraphURL(in: rootURL, fileName: fileName), options: .atomic)
    }

    public static func load(from rootURL: URL, fileName: String = "symbol_graph.json") -> QWMemorySymbolGraph? {
        let url = QWMemoryManifest.symbolGraphURL(in: rootURL, fileName: fileName)
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else {
            return nil
        }
        return try? JSONDecoder().decode(QWMemorySymbolGraph.self, from: data)
    }

    /// Expands 1-hop referenced type/callable declarations across mounted packs up to `maxSliceTokens` (`<= 25%` Vault budget).
    public static func expandOneHopSlices(
        query: String,
        primaryFiles: [(packName: String, relativePath: String, content: String)],
        mountedGraphs: [(packName: String, manifest: QWMemoryManifest, graph: QWMemorySymbolGraph)],
        alreadyRecalledKeys: Set<String>,
        excludePrimaryCortexPackName: String? = nil,
        queryOnlyPaths: Set<String> = [],
        maxSliceTokens: Int = 2048
    ) -> (slices: [DeclarationSlice], formattedBlock: String, estimatedTokens: Int) {
        guard !primaryFiles.isEmpty, !mountedGraphs.isEmpty, maxSliceTokens >= 64 else {
            return ([], "", 0)
        }
        var referencedCounts: [String: Int] = [:]
        var queryOnlyRefCounts: [String: Int] = [:]
        for pf in primaryFiles {
            let windowIdents = extractIdentifiers(from: pf.content)
            let isQueryOnly = queryOnlyPaths.contains(pf.relativePath)
                || queryOnlyPaths.contains("\(pf.packName):\(pf.relativePath)")
                || isNonCodePath(pf.relativePath)
            if isQueryOnly {
                for ident in windowIdents {
                    queryOnlyRefCounts[ident, default: 0] += 1
                }
            } else {
                for ident in windowIdents {
                    referencedCounts[ident, default: 0] += 1
                }
                if let g = mountedGraphs.first(where: { $0.packName == pf.packName })?.graph,
                   let precomputed = g.fileReferences[pf.relativePath], !precomputed.isEmpty {
                    for sym in precomputed where windowIdents.contains(sym) {
                        referencedCounts[sym, default: 0] += 2
                    }
                }
            }
        }
        guard !referencedCounts.isEmpty || !queryOnlyRefCounts.isEmpty else { return ([], "", 0) }

        var declPathsBySymbol: [String: Set<String>] = [:]
        var docFreq: [String: Int] = [:]
        var totalFiles = 0
        for mg in mountedGraphs {
            totalFiles += mg.manifest.files.count
            for d in mg.graph.declarations {
                declPathsBySymbol[d.symbol, default: []].insert("\(mg.packName):\(d.relativePath)")
            }
            for (_, syms) in mg.graph.fileReferences {
                for sym in syms { docFreq[sym, default: 0] += 1 }
            }
        }

        let queryLower = query.lowercased()
        let queryWords = Set(
            queryLower.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init).filter { $0.count >= 3 }
        )
        let queryIdents = Set(
            query.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init).filter { $0.count >= 4 }
        )

        struct Candidate {
            let slice: DeclarationSlice
            let score: Int
            let queryMentions: Bool
            let idfBonus: Int
            let declCount: Int
        }
        var candidates: [Candidate] = []
        var seenSliceKeys: Set<String> = []

        for mg in mountedGraphs {
            let cortexSet: Set<String> = (mg.packName == excludePrimaryCortexPackName)
                ? Set(mg.manifest.files.filter(\.inCortex).map(\.relativePath))
                : []
            for d in mg.graph.declarations {
                let queryMentions = queryIdents.contains(d.symbol) || queryWords.contains(d.symbol.lowercased())
                let codeRef = referencedCounts[d.symbol] ?? 0
                let refCount = codeRef > 0 ? codeRef : (queryMentions ? (queryOnlyRefCounts[d.symbol] ?? 0) : 0)
                guard refCount > 0 else { continue }
                guard !excludedSymbols.contains(d.symbol) else { continue }
                let firstSigLine = d.signaturePreview.split(whereSeparator: \.isNewline)
                    .first?.trimmingCharacters(in: .whitespaces) ?? ""
                if firstSigLine.hasPrefix("private ") || firstSigLine.hasPrefix("fileprivate ") {
                    continue
                }
                if !isCompoundIdentifier(d.symbol) && !queryMentions {
                    continue
                }
                let declCount = declPathsBySymbol[d.symbol]?.count ?? 1
                if declCount >= 4 && !queryMentions && !queryLower.contains(d.relativePath.lowercased()) {
                    continue
                }
                let fileKey = "\(mg.packName):\(d.relativePath)"
                if alreadyRecalledKeys.contains(fileKey) || alreadyRecalledKeys.contains(d.relativePath) {
                    continue
                }
                if cortexSet.contains(d.relativePath) { continue }
                let sliceKey = "\(fileKey)#\(d.symbol)#\(d.startLine)"
                if seenSliceKeys.contains(sliceKey) { continue }
                seenSliceKeys.insert(sliceKey)

                let df = docFreq[d.symbol] ?? 0
                let idfBonus = Int((log(Double(max(totalFiles, 1) + 2) / Double(df + 1)) * 20.0).rounded())
                let ambiguityPenalty = max(0, declCount - 1) * 25
                let kindBonus = typeKeywords.contains(d.kind) ? 20 : 10
                let score = min(refCount, 4) * 20 + idfBonus + kindBonus + (queryMentions ? 60 : 0) - ambiguityPenalty
                guard score > 0 else { continue }
                candidates.append(Candidate(
                    slice: d.withPackName(mg.packName),
                    score: score,
                    queryMentions: queryMentions,
                    idfBonus: idfBonus,
                    declCount: declCount
                ))
            }
        }
        guard !candidates.isEmpty else { return ([], "", 0) }
        candidates.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            if a.queryMentions != b.queryMentions { return a.queryMentions }
            if a.idfBonus != b.idfBonus { return a.idfBonus > b.idfBonus }
            if a.declCount != b.declCount { return a.declCount < b.declCount }
            if a.slice.relativePath != b.slice.relativePath { return a.slice.relativePath < b.slice.relativePath }
            return a.slice.startLine < b.slice.startLine
        }

        var chosen: [DeclarationSlice] = []
        var blocks: [String] = []
        var seenSymbols: Set<String> = []
        var usedTokens = 16
        for cand in candidates {
            let d = cand.slice
            if seenSymbols.contains(d.symbol) { continue }
            let coveredByExisting = chosen.contains { existing in
                existing.packName == d.packName
                    && existing.relativePath == d.relativePath
                    && existing.startLine <= d.startLine
                    && existing.endLine >= d.endLine
            }
            if coveredByExisting { continue }
            let pfx = d.packName.map { "\($0):" } ?? ""
            let header = "[AST 1-HOP SLICE: \(pfx)\(d.relativePath)#L\(d.startLine)-L\(d.endLine) (\(d.kind) \(d.symbol))]"
            let snippet = header + "\n" + d.signaturePreview + (d.signaturePreview.hasSuffix("\n") ? "" : "\n")
            let est = max(1, (snippet.utf8.count + 3) / 4)
            if usedTokens + est > maxSliceTokens { continue }
            seenSymbols.insert(d.symbol)
            chosen.append(d)
            blocks.append(snippet)
            usedTokens += est
            if chosen.count >= 8 { break }
        }
        guard !chosen.isEmpty else { return ([], "", 0) }
        return (chosen, blocks.joined(separator: "\n"), usedTokens)
    }

    private static func extractDeclarations(from content: String, relativePath: String) -> [DeclarationSlice] {
        let lines = content.components(separatedBy: .newlines)
        guard !lines.isEmpty else { return [] }
        var out: [DeclarationSlice] = []
        var seen: Set<String> = []

        for idx in 0..<lines.count {
            let raw = lines[idx]
            let trimmed = raw.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("//") || trimmed.hasPrefix("/*") || trimmed.hasPrefix("*") || trimmed.hasPrefix("#") {
                continue
            }
            let indent = raw.prefix { $0 == " " || $0 == "\t" }.count
            if indent > 8 { continue }

            guard let (kind, sym) = parseUniversalDeclaration(trimmed: trimmed, indent: indent), !seen.contains(sym) else {
                continue
            }
            seen.insert(sym)
            let endIdx = computeSliceEndIndex(lines: lines, startIdx: idx, isType: typeKeywords.contains(kind))
            let preview = lines[idx...endIdx].joined(separator: "\n")
            out.append(DeclarationSlice(
                symbol: sym,
                kind: kind,
                relativePath: relativePath,
                startLine: idx + 1,
                endLine: endIdx + 1,
                signaturePreview: preview
            ))
            if out.count >= 128 { break }
        }
        return out
    }

    private static func parseUniversalDeclaration(trimmed: String, indent: Int) -> (kind: String, symbol: String)? {
        let rest = stripLeadingAttributes(trimmed)
        let words = rest.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init)
        guard !words.isEmpty else { return nil }

        var wIdx = 0
        while wIdx < words.count {
            let low = words[wIdx].lowercased()
            if low == "private" || low == "fileprivate" { return nil }
            if ignoredModifiers.contains(low) || low == "typedef" {
                wIdx += 1
                continue
            }
            break
        }
        guard wIdx < words.count else { return nil }
        let kw = words[wIdx].lowercased()
        if controlFlowTokens.contains(kw) { return nil }

        if kw == "using", wIdx + 1 < words.count, rest.contains("=") {
            let sym = words[wIdx + 1]
            return isValidDeclaredSymbol(sym, indent: indent) ? ("type", sym) : nil
        }

        if typeKeywords.contains(kw) {
            var nameIdx = wIdx + 1
            if kw == "enum", nameIdx < words.count, words[nameIdx].lowercased() == "class" {
                nameIdx += 1
            }
            guard nameIdx < words.count else { return nil }
            let sym = words[nameIdx]
            let kind = (kw == "union") ? "struct" : (kw == "typealias" || kw == "typedef" ? "type" : kw)
            return isValidDeclaredSymbol(sym, indent: indent) ? (kind, sym) : nil
        }

        if callableKeywords.contains(kw) {
            let afterKw = rest.range(of: words[wIdx]).map { String(rest[$0.upperBound...]).trimmingCharacters(in: .whitespaces) } ?? ""
            var targetText = afterKw
            if targetText.hasPrefix("("), let closeParen = findBalancedClosingParen(in: targetText) {
                targetText = String(targetText[targetText.index(after: closeParen)...]).trimmingCharacters(in: .whitespaces)
            }
            let targetWords = targetText.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init)
            guard let sym = targetWords.first else { return nil }
            guard targetText.contains("(") || targetText.contains("<") || targetText.contains(":") else { return nil }
            if controlFlowTokens.contains(sym.lowercased()) { return nil }
            let outKind = (kw == "kernel" || kw == "vertex" || kw == "fragment" || kw == "shader") ? "kernel" : "func"
            return isValidDeclaredSymbol(sym, indent: indent, allowSimpleAtIndent: true) ? (outKind, sym) : nil
        }

        guard indent <= 4, let parenIdx = rest.firstIndex(of: "(") else { return nil }
        let beforeParen = String(rest[..<parenIdx])
        if beforeParen.contains("=") || beforeParen.contains(".") || beforeParen.contains("->") { return nil }
        let callWords = beforeParen.split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init)
        guard callWords.count >= 2, let sym = callWords.last else { return nil }
        let hasCallableModifier = words.prefix(wIdx).contains { mod in
            let m = mod.lowercased()
            return m == "metal_func" || m == "inline" || m == "extern" || m == "virtual"
                || m == "override" || m == "static" || m == "public" || m == "internal"
                || m == "protected" || m == "async" || m == "__global__" || m == "__device__"
        }
        guard hasCallableModifier || indent == 0 else { return nil }
        return isValidDeclaredSymbol(sym, indent: indent) ? ("func", sym) : nil
    }

    private static func isValidDeclaredSymbol(_ sym: String, indent: Int, allowSimpleAtIndent: Bool = false) -> Bool {
        guard sym.count >= (allowSimpleAtIndent && indent > 0 ? 5 : 4),
              !excludedSymbols.contains(sym),
              !ignoredModifiers.contains(sym.lowercased()),
              !controlFlowTokens.contains(sym.lowercased()) else {
            return false
        }
        return indent == 0 || allowSimpleAtIndent || isCompoundIdentifier(sym)
    }

    private static func findBalancedClosingParen(in text: String) -> String.Index? {
        var depth = 0
        for idx in text.indices {
            if text[idx] == "(" { depth += 1 }
            else if text[idx] == ")" {
                depth -= 1
                if depth == 0 { return idx }
            }
        }
        return nil
    }

    private static func stripLeadingAttributes(_ trimmed: String) -> String {
        var s = trimmed
        while true {
            if s.hasPrefix("@") {
                var idx = s.index(after: s.startIndex)
                while idx < s.endIndex, s[idx].isLetter || s[idx].isNumber || s[idx] == "_" {
                    idx = s.index(after: idx)
                }
                let afterIdent = s[idx...].drop(while: { $0 == " " || $0 == "\t" })
                if afterIdent.first == "(" {
                    var depth = 0
                    var cur = afterIdent.startIndex
                    while cur < afterIdent.endIndex {
                        let ch = afterIdent[cur]
                        if ch == "(" { depth += 1 }
                        else if ch == ")" {
                            depth -= 1
                            if depth == 0 {
                                cur = afterIdent.index(after: cur)
                                break
                            }
                        }
                        cur = afterIdent.index(after: cur)
                    }
                    s = String(afterIdent[cur...]).trimmingCharacters(in: .whitespaces)
                    continue
                }
                s = String(afterIdent)
                continue
            }
            if s.hasPrefix("#["), let close = s.range(of: "]") {
                s = String(s[close.upperBound...]).trimmingCharacters(in: .whitespaces)
                continue
            }
            if s.hasPrefix("[["), let end = s.range(of: "]]") {
                s = String(s[end.upperBound...]).trimmingCharacters(in: .whitespaces)
                continue
            }
            if s.hasPrefix("template") {
                let after = s.dropFirst("template".count).trimmingCharacters(in: .whitespaces)
                if after.hasPrefix("<") {
                    var depth = 0
                    var endIdx: String.Index?
                    for idx in after.indices {
                        if after[idx] == "<" { depth += 1 }
                        else if after[idx] == ">" {
                            depth -= 1
                            if depth == 0 { endIdx = idx; break }
                        }
                    }
                    if let endIdx {
                        s = String(after[after.index(after: endIdx)...]).trimmingCharacters(in: .whitespaces)
                        continue
                    }
                }
            }
            break
        }
        return s
    }

    private static func computeSliceEndIndex(lines: [String], startIdx: Int, isType: Bool) -> Int {
        let capIdx = min(lines.count - 1, startIdx + (isType ? maxSliceLines - 1 : min(15, maxSliceLines - 1)))
        var braceBalance = 0
        var sawOpenBrace = false
        for i in startIdx...capIdx {
            let line = lines[i]
            for ch in line {
                if ch == "{" { braceBalance += 1; sawOpenBrace = true }
                else if ch == "}" { braceBalance -= 1 }
            }
            if !isType && (sawOpenBrace || line.trimmingCharacters(in: .whitespaces).hasSuffix(":")) && i >= startIdx + 1 {
                return i
            }
            if sawOpenBrace && braceBalance <= 0 {
                return i
            }
        }
        return capIdx
    }

    internal static func extractIdentifiers(from text: String) -> Set<String> {
        var set: Set<String> = []
        for sub in text.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }) {
            guard sub.count >= 4, sub.count <= 64 else { continue }
            let s = String(sub)
            if excludedSymbols.contains(s) { continue }
            let isInteresting = (s.first?.isUppercase == true) || s.contains("_")
            if isInteresting { set.insert(s) }
        }
        return set
    }
}
