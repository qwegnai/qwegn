// QWEngineLifecycleActor+TokenPrefix.swift — Logprobs, stop suffixes, and incremental token prefix encoding.

import Foundation
import QWCli
import QWCore
import QWEngine
import QWHAL
import QWHead
import QWKV
import QWMM
import QWQuant
import QWToken
import QWVision

extension QWEngineLifecycleActor {
    nonisolated static func makeLogprobEntry(_ lp: QWTokenLogprob, tokenizer: QWTokenizer) -> ChatLogprobTokenEntry {
        let tokStr = (try? tokenizer.decode([lp.tokenId], skipSpecialTokens: false)) ?? ""
        let tokBytes = Array(tokStr.utf8).map { Int($0) }
        let tops: [ChatLogprobTokenEntry.TopLogprob] = lp.topCandidates.map { cand in
            let cStr = (try? tokenizer.decode([cand.tokenId], skipSpecialTokens: false)) ?? ""
            let cBytes = Array(cStr.utf8).map { Int($0) }
            return ChatLogprobTokenEntry.TopLogprob(token: cStr, logprob: cand.logprob, bytes: cBytes)
        }
        return ChatLogprobTokenEntry(token: tokStr, logprob: lp.logprob, bytes: tokBytes, topLogprobs: tops)
    }

    struct IncrementalStopScanner: @unchecked Sendable {
        struct Entry {
            let stop: String
            let bytes: [UInt8]
            let properPrefixes: [[UInt8]]
        }
        let entries: [Entry]
        let isEmpty: Bool

        init(stops: [String]) {
            var built: [Entry] = []
            for stop in stops where !stop.isEmpty {
                var prefixes: [[UInt8]] = []
                var idx = stop.endIndex
                while idx > stop.startIndex {
                    idx = stop.index(before: idx)
                    if idx > stop.startIndex {
                        prefixes.append(Array(stop[..<idx].utf8))
                    }
                }
                built.append(Entry(stop: stop, bytes: Array(stop.utf8), properPrefixes: prefixes))
            }
            self.entries = built
            self.isEmpty = built.isEmpty
        }

        func firstMatch(in utf8: [UInt8], previousCount: Int) -> (byteOffset: Int, stop: String)? {
            var earliest: (byteOffset: Int, stop: String)? = nil
            for entry in entries {
                let m = entry.bytes.count
                guard m > 0, utf8.count >= m else { continue }
                let scanStart = max(0, previousCount - (m - 1))
                let scanEnd = utf8.count - m
                guard scanStart <= scanEnd else { continue }
                let firstByte = entry.bytes[0]
                for i in scanStart...scanEnd where utf8[i] == firstByte {
                    if let current = earliest, i >= current.byteOffset { break }
                    var matched = true
                    for j in 1..<m where utf8[i + j] != entry.bytes[j] {
                        matched = false
                        break
                    }
                    if matched {
                        earliest = (i, entry.stop)
                        break
                    }
                }
            }
            return earliest
        }

        func heldSuffixUTF8Count(in utf8: [UInt8]) -> Int {
            var best = 0
            for entry in entries {
                for prefix in entry.properPrefixes {
                    let len = prefix.count
                    guard len > best, utf8.count >= len else { continue }
                    if utf8[(utf8.count - len)..<utf8.count].elementsEqual(prefix) {
                        best = len
                        break
                    }
                }
            }
            return best
        }
    }

    struct IncrementalJSONObjectTracker: Sendable {
        private var started = false
        private var depth = 0
        private var inString = false
        private var escaped = false
        private var scannedCount = 0
        private(set) var completedByteOffset: Int? = nil

        mutating func advance(utf8: [UInt8]) {
            guard completedByteOffset == nil, scannedCount < utf8.count else { return }
            for idx in scannedCount..<utf8.count {
                let b = utf8[idx]
                if inString {
                    if escaped {
                        escaped = false
                    } else if b == 0x5C {
                        escaped = true
                    } else if b == 0x22 {
                        inString = false
                    }
                    continue
                }
                if b == 0x22 {
                    inString = true
                } else if b == 0x7B {
                    depth += 1
                    started = true
                } else if b == 0x7D {
                    depth -= 1
                    if started && depth == 0 {
                        scannedCount = idx + 1
                        completedByteOffset = idx + 1
                        return
                    }
                }
            }
            scannedCount = utf8.count
        }
    }

    nonisolated static func firstCompleteJsonObjectEnd(in text: String) -> String.Index? {
        var depth = 0
        var inString = false
        var escaped = false
        var started = false
        for idx in text.indices {
            let ch = text[idx]
            if inString {
                if escaped {
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inString = false
                }
                continue
            }
            if ch == "\"" {
                inString = true
            } else if ch == "{" {
                depth += 1
                started = true
            } else if ch == "}" {
                depth -= 1
                if started && depth == 0 {
                    return text.index(after: idx)
                }
            }
        }
        return nil
    }

    private struct WireTurnSplit {
        let matchMode: TurnBoundaryMatchMode
        let systemWire: String?
        let penultimateWire: String?
        let newPrefixWire: String
        let tailWire: String
    }

    /// Probes the tokenizer for BPE-safe template-native turn delimiters present in `wire` across
    /// ChatML, Inkling-2, GigaChat, Gemma, Llama-3, GLM, DeepSeek, Kimi, Maxwell, and Ernie templates.
    private nonisolated static func detectTurnBoundarySpec(
        tokenizer tok: QWTokenizer,
        wire: String
    ) -> (matchMode: TurnBoundaryMatchMode, tokens: [String], isAfterEnd: Bool, roleBeforeMarker: Bool)? {
        let singleStarts = ["<|im_start|>", "<|ernie:im_start|>", "<|maxwell_start|>",
                            "<start_of_turn>", "<|start_header_id|>", "<role>"]
        for m in singleStarts where tok.isIncrementalBoundarySafe(marker: m, afterEnd: false) && wire.contains(m) {
            return (.beforeStart([Array(m.utf8)]), [m], false, false)
        }
        let multiStartFamilies: [[String]] = [
            ["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"],
            ["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"],
            ["<|im_system|>", "<|im_user|>", "<|im_assistant|>"],
            ["<｜System｜>", "<｜User｜>", "<｜Assistant｜>"],
            ["[SYSTEM_PROMPT]", "[INST]", "[TOOL_RESULTS]"],
        ]
        for family in multiStartFamilies {
            let safe = family.filter { tok.isIncrementalBoundarySafe(marker: $0, afterEnd: false) }
            if safe.count >= 2 && safe.contains(where: { wire.contains($0) }) {
                return (.beforeStart(safe.map { Array($0.utf8) }), safe, false, false)
            }
        }
        let endDelimiters = ["<|message_sep|>\n\n", "<|message_sep|>", "<|end_message|>", "<|eot_id|>", "<end_of_turn>"]
        for e in endDelimiters where tok.isIncrementalBoundarySafe(marker: e, afterEnd: true) && wire.contains(e) {
            return (.afterEnd(Array(e.utf8)), [e], true, false)
        }
        for roleSep in ["<|role_sep|>\n", "<|role_sep|>"]
        where tok.isIncrementalBoundarySafe(marker: roleSep, afterEnd: false) && wire.contains(roleSep) {
            return (.beforeStart([Array(roleSep.utf8)]), [roleSep], false, true)
        }
        return nil
    }

    private nonisolated static func leadingBOSOffset(in wire: String) -> String.Index {
        let bosPrefixes = ["<|begin_of_text|>", "<｜begin▁of▁sentence｜>", "[gMASK]<sop>", "<bos>", "<|bos|>", "<s>"]
        var idx = wire.startIndex
        var advanced = true
        while advanced {
            advanced = false
            for bos in bosPrefixes where wire[idx...].hasPrefix(bos) {
                idx = wire.index(idx, offsetBy: bos.count)
                advanced = true
                break
            }
        }
        return idx
    }

    private nonisolated static func splitWireAtTurnBoundaries(
        wire: String, tokenizer tok: QWTokenizer
    ) -> WireTurnSplit? {
        guard let spec = detectTurnBoundarySpec(tokenizer: tok, wire: wire) else { return nil }
        let contentStart = leadingBOSOffset(in: wire)
        let minSplit = spec.isAfterEnd ? wire.startIndex : contentStart
        var offsets: [String.Index] = []
        for token in spec.tokens {
            var searchStart = wire.startIndex
            while searchStart < wire.endIndex,
                  let r = wire.range(of: token, range: searchStart..<wire.endIndex) {
                let splitIdx = spec.isAfterEnd ? r.upperBound : r.lowerBound
                if splitIdx > minSplit && splitIdx < wire.endIndex {
                    offsets.append(splitIdx)
                }
                searchStart = r.upperBound
            }
        }
        offsets.sort()
        var uniqueOffsets: [String.Index] = []
        for idx in offsets where uniqueOffsets.last != idx { uniqueOffsets.append(idx) }
        guard let lastSplit = uniqueOffsets.last else { return nil }

        let systemWire: String? = {
            let body = wire[contentStart...]
            if spec.roleBeforeMarker {
                let startsWithSys = spec.tokens.contains { m in
                    body.hasPrefix("system\(m)") || body.hasPrefix("developer\(m)")
                }
                if startsWithSys, uniqueOffsets.count >= 2, uniqueOffsets[1] <= lastSplit {
                    return String(wire[..<uniqueOffsets[1]])
                }
                return nil
            }
            let isSysFirst = body.hasPrefix("system") || body.hasPrefix("developer")
                || body.hasPrefix("<|message_system|>") || body.hasPrefix("<|system|>")
                || body.hasPrefix("<|im_system|>") || body.hasPrefix("[SYSTEM_PROMPT]")
                || body.hasPrefix("<｜System｜>")
                || spec.tokens.contains { m in
                    body.hasPrefix("\(m)system") || body.hasPrefix("\(m)developer")
                }
            return isSysFirst ? String(wire[..<uniqueOffsets[0]]) : nil
        }()

        let penultimateWire: String? = {
            guard uniqueOffsets.count >= 2 else { return nil }
            let prevSplit = uniqueOffsets[uniqueOffsets.count - 2]
            guard prevSplit < lastSplit else { return nil }
            let candidate = String(wire[..<prevSplit])
            return candidate == systemWire ? nil : candidate
        }()
        return WireTurnSplit(
            matchMode: spec.matchMode, systemWire: systemWire, penultimateWire: penultimateWire,
            newPrefixWire: String(wire[..<lastSplit]), tailWire: String(wire[lastSplit...])
        )
    }

    private nonisolated func encodeWireFromMatchedPrefix(
        matched: CachedTokenPrefixEntry,
        split: WireTurnSplit,
        tokenizer tok: QWTokenizer,
        packPath: String,
        saltKey: String,
        maxEntries: Int
    ) throws -> (tokens: [Int], systemPrefixTokenCount: Int?, penultimateTurnTokenCount: Int?)? {
        let newPrefixWire = split.newPrefixWire
        let newUTF8Count = newPrefixWire.utf8.count
        let deltaStart = newPrefixWire.utf8.index(newPrefixWire.utf8.startIndex, offsetBy: matched.prefixWire.utf8.count)
        let deltaWire = String(newPrefixWire[deltaStart...])
        if deltaWire.isEmpty {
            let tailTokens = try tok.encode(split.tailWire)
            let resolvedPen = matched.penultimateTokenCount
                ?? split.penultimateWire.flatMap { tokenPrefixCache.exactTokenCount(for: $0, packPath: packPath, saltKey: saltKey) }
            return (matched.prefixTokens + tailTokens, matched.systemTokenCount, resolvedPen)
        }
        guard TokenPrefixCacheBox.isSafeSplit(
            prefixWire: matched.prefixWire, fullWire: newPrefixWire,
            splitUTF8Offset: matched.prefixWire.utf8.count, matchMode: split.matchMode
        ) else { return nil }
        let sysCount = matched.systemTokenCount
            ?? (split.systemWire != nil && matched.prefixWire == split.systemWire ? matched.prefixTokens.count : nil)
        var penCount: Int? = nil
        let updatedPrefixTokens: [Int]
        if let penW = split.penultimateWire, penW == matched.prefixWire {
            penCount = matched.prefixTokens.count
            updatedPrefixTokens = matched.prefixTokens + (try tok.encode(deltaWire))
        } else if let penW = split.penultimateWire,
                  penW.utf8.count > matched.prefixWire.utf8.count,
                  penW.utf8.count < newUTF8Count,
                  newPrefixWire.utf8.starts(with: penW.utf8),
                  TokenPrefixCacheBox.isSafeSplit(prefixWire: penW, fullWire: newPrefixWire,
                                                  splitUTF8Offset: penW.utf8.count, matchMode: split.matchMode) {
            let midLen = penW.utf8.count - matched.prefixWire.utf8.count
            let midEnd = deltaWire.utf8.index(deltaWire.utf8.startIndex, offsetBy: midLen)
            let penTokens = matched.prefixTokens + (try tok.encode(String(deltaWire[..<midEnd])))
            penCount = penTokens.count
            tokenPrefixCache.store(
                CachedTokenPrefixEntry(
                    packPath: packPath, cacheSalt: saltKey, prefixWire: penW,
                    prefixTokens: penTokens, systemTokenCount: sysCount, penultimateTokenCount: nil
                ),
                maxEntries: maxEntries, preserveExisting: true
            )
            updatedPrefixTokens = penTokens + (try tok.encode(String(deltaWire[midEnd...])))
        } else {
            updatedPrefixTokens = matched.prefixTokens + (try tok.encode(deltaWire))
        }
        tokenPrefixCache.store(
            CachedTokenPrefixEntry(
                packPath: packPath, cacheSalt: saltKey, prefixWire: newPrefixWire,
                prefixTokens: updatedPrefixTokens, systemTokenCount: sysCount, penultimateTokenCount: penCount
            ),
            maxEntries: maxEntries
        )
        return (updatedPrefixTokens + (try tok.encode(split.tailWire)), sysCount, penCount)
    }

    private nonisolated func encodeWireFromColdSplit(
        split: WireTurnSplit,
        tokenizer tok: QWTokenizer,
        packPath: String,
        saltKey: String,
        maxEntries: Int
    ) throws -> (tokens: [Int], systemPrefixTokenCount: Int?, penultimateTurnTokenCount: Int?) {
        let newPrefixWire = split.newPrefixWire
        let newUTF8Count = newPrefixWire.utf8.count
        var resolvedSys: Int? = nil
        var resolvedPen: Int? = nil
        var cursorUTF8 = 0
        var accTokens: [Int] = []
        if let sysW = split.systemWire, sysW.utf8.count < newUTF8Count, newPrefixWire.utf8.starts(with: sysW.utf8),
           TokenPrefixCacheBox.isSafeSplit(prefixWire: sysW, fullWire: newPrefixWire,
                                           splitUTF8Offset: sysW.utf8.count, matchMode: split.matchMode) {
            let sysTokens = try tok.encode(sysW)
            resolvedSys = sysTokens.count
            accTokens = sysTokens
            cursorUTF8 = sysW.utf8.count
            tokenPrefixCache.store(
                CachedTokenPrefixEntry(
                    packPath: packPath, cacheSalt: saltKey, prefixWire: sysW, prefixTokens: sysTokens,
                    systemTokenCount: sysTokens.count, penultimateTokenCount: nil
                ),
                maxEntries: maxEntries, preserveExisting: true
            )
        }
        if let penW = split.penultimateWire, penW.utf8.count > cursorUTF8, penW.utf8.count < newUTF8Count,
           newPrefixWire.utf8.starts(with: penW.utf8),
           TokenPrefixCacheBox.isSafeSplit(prefixWire: penW, fullWire: newPrefixWire,
                                           splitUTF8Offset: penW.utf8.count, matchMode: split.matchMode) {
            let startIdx = newPrefixWire.utf8.index(newPrefixWire.utf8.startIndex, offsetBy: cursorUTF8)
            let endIdx = newPrefixWire.utf8.index(newPrefixWire.utf8.startIndex, offsetBy: penW.utf8.count)
            accTokens.append(contentsOf: try tok.encode(String(newPrefixWire[startIdx..<endIdx])))
            cursorUTF8 = penW.utf8.count
            resolvedPen = accTokens.count
            tokenPrefixCache.store(
                CachedTokenPrefixEntry(
                    packPath: packPath, cacheSalt: saltKey, prefixWire: penW, prefixTokens: accTokens,
                    systemTokenCount: resolvedSys, penultimateTokenCount: nil
                ),
                maxEntries: maxEntries, preserveExisting: true
            )
        }
        let prefixTokens: [Int]
        if cursorUTF8 == 0 {
            prefixTokens = try tok.encode(newPrefixWire)
            if let sysW = split.systemWire, sysW.utf8.count == newUTF8Count {
                resolvedSys = prefixTokens.count
            }
        } else {
            let remStart = newPrefixWire.utf8.index(newPrefixWire.utf8.startIndex, offsetBy: cursorUTF8)
            prefixTokens = accTokens + (try tok.encode(String(newPrefixWire[remStart...])))
        }
        tokenPrefixCache.store(
            CachedTokenPrefixEntry(
                packPath: packPath, cacheSalt: saltKey, prefixWire: newPrefixWire,
                prefixTokens: prefixTokens, systemTokenCount: resolvedSys, penultimateTokenCount: resolvedPen
            ),
            maxEntries: maxEntries
        )
        return (prefixTokens + (try tok.encode(split.tailWire)), resolvedSys, resolvedPen)
    }

    /// Incrementally encodes a rendered chat wire string on caller executor using a lock-protected
    /// token prefix cache up to turn boundaries across concurrent sessions.
    nonisolated func encodeWireIncrementallyWithSystemPrefix(
        wire: String,
        tokenizer tok: QWTokenizer,
        packPath: String,
        cachePrompt: Bool = true,
        cacheSalt: String? = nil
    ) throws -> (tokens: [Int], systemPrefixTokenCount: Int?, penultimateTurnTokenCount: Int?) {
        guard cachePrompt, let split = Self.splitWireAtTurnBoundaries(wire: wire, tokenizer: tok) else {
            return (try tok.encode(wire), nil, nil)
        }
        let saltKey = cacheSalt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let maxEntries = max(12, getConfig().maxConcurrentSessions * 2 + 4)
        if let matched = tokenPrefixCache.lookupBestPrefix(
            newPrefixWire: split.newPrefixWire, packPath: packPath, saltKey: saltKey, matchMode: split.matchMode
        ), let hit = try encodeWireFromMatchedPrefix(
            matched: matched, split: split, tokenizer: tok,
            packPath: packPath, saltKey: saltKey, maxEntries: maxEntries
        ) {
            return hit
        }
        return try encodeWireFromColdSplit(
            split: split, tokenizer: tok, packPath: packPath, saltKey: saltKey, maxEntries: maxEntries
        )
    }

    nonisolated public func isVisionEnabled() -> Bool? {
        statusBox.getVisionBackend()?.isVisionEnabled
    }

    nonisolated public func isVisionResident() -> Bool? {
        statusBox.getVisionBackend()?.isLoaded
    }

    nonisolated public func validateRequestCapabilities(_ request: ChatCompletionRequest) throws {
        guard !request.extractImageUrls().isEmpty || !request.extractVideoInputs().isEmpty else { return }
        let cfg = statusBox.getConfig()
        guard !cfg.visionDisabledExplicitly else {
            throw QWMultimodalError.badArgument(
                "Vision tower is disabled (--no-load-vision). Enable --load-vision to process multimodal inputs."
            )
        }
        let state = statusBox.engineState()
        if state.isLoaded {
            if let vb = statusBox.getVisionBackend() {
                guard vb.isVisionEnabled else {
                    throw QWMultimodalError.badArgument(
                        "Vision tower is disabled (--no-load-vision). Enable --load-vision to process multimodal inputs."
                    )
                }
                return
            }
            let desc = statusBox.getLoadedParamsInfo()?.modelDescriptor
            let hasVisDesc = (desc?.visDepth ?? 0) > 0 || desc?.visionTowerConfig != nil
            if !state.capabilities.contains(.vision) || !hasVisDesc
                || !QWVisionOnDemandBackend.hasVisionWeights(modelPath: cfg.packPath) {
                throw QWMultimodalError.badArgument("Loaded model does not support vision inputs.")
            }
        } else if !QWVisionOnDemandBackend.hasVisionWeights(modelPath: cfg.packPath) {
            throw QWMultimodalError.badArgument("Model pack does not contain vision weights.")
        }
    }

    nonisolated static func prepareTokenHeal(
        prepared: QWPreparedChatPrompt,
        request: ChatCompletionRequest,
        promptTokens: [Int],
        systemPrefixTokenCount: Int?,
        stops: Set<Int>,
        tokenizer: QWTokenizer,
        vocabulary: Int,
        supportsTokenConstraints: Bool,
        hasImages: Bool
    ) -> (promptTokens: [Int], constraint: (any QWTokenConstraint)?, stripUTF8Count: Int, didPeel: Bool) {
        guard prepared.isAssistantPrefill,
              prepared.activeConstraint == nil,
              supportsTokenConstraints,
              !hasImages,
              promptTokens.count >= 2 else {
            return (promptTokens, prepared.activeConstraint, 0, false)
        }
        let prefillText = request.messages.last?.extractTextContent() ?? ""
        let prefillUTF8 = Array(prefillText.utf8)
        let lastTok = promptTokens[promptTokens.count - 1]
        guard !prefillUTF8.isEmpty,
              !stops.contains(lastTok),
              (promptTokens.count - 1) >= (systemPrefixTokenCount ?? 0) else {
            return (promptTokens, prepared.activeConstraint, 0, false)
        }
        let table = QWStructuredOutput.tokenTable(for: tokenizer, vocabulary: vocabulary)
        guard lastTok >= 0 && lastTok < table.vocabulary,
              let tokBytes = table.bytes[lastTok], !tokBytes.isEmpty,
              tokBytes.count <= prefillUTF8.count,
              prefillUTF8.suffix(tokBytes.count).elementsEqual(tokBytes) else {
            return (promptTokens, prepared.activeConstraint, 0, false)
        }
        var probe = QWStreamDecoder(tokenizer)
        guard let healedStr = try? probe.decode(lastTok, skipSpecialTokens: true),
              !healedStr.isEmpty, probe.flush().isEmpty else {
            return (promptTokens, prepared.activeConstraint, 0, false)
        }
        let constraint = QWPrefixHealingConstraint(prefixBytes: tokBytes, table: table)
        guard constraint.hasSupport else {
            return (promptTokens, prepared.activeConstraint, 0, false)
        }
        return (Array(promptTokens.dropLast()), constraint, healedStr.utf8.count, true)
    }
}
