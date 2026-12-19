// QWTokenizer+Tekken.swift — Native Mistral Tekken v15 BPE loader, min-rank encoder, and file resolver.
import Foundation
import QWCore

final class TekkenVocabTable: @unchecked Sendable {
    struct DecodeResult {
        let table: TekkenVocabTable
        let addedList: [(String, Int)]
        let specialIds: Set<Int>
        let idToPiece: [Int: String]
        let rawAddedPats: [QWTokenizer.AddedPattern]
        let rawAddedFirstByte: [Bool]
        let cachedSpecialStrings: [String]
    }

    private struct PairCandidate {
        let rank: Int32
        let bytePos: Int
        let leftNode: Int
        let rightNode: Int
        let expectedLeftEnd: Int
        let expectedRightEnd: Int
    }

    let numSpecialTokens: Int
    let totalVocabCount: Int
    let regex: NSRegularExpression
    private let bytesPool: [UInt8]
    private let entryOffsets: [UInt32]
    private let entryLens: [UInt16]
    private let entryRanks: [Int32]
    private let rankToEntry: [Int32]
    private let slots: [Int32]
    private let slotMask: Int

    private init(
        numSpecialTokens: Int,
        totalVocabCount: Int,
        regex: NSRegularExpression,
        bytesPool: [UInt8],
        entryOffsets: [UInt32],
        entryLens: [UInt16],
        entryRanks: [Int32],
        rankToEntry: [Int32],
        slots: [Int32]
    ) {
        self.numSpecialTokens = numSpecialTokens
        self.totalVocabCount = totalVocabCount
        self.regex = regex
        self.bytesPool = bytesPool
        self.entryOffsets = entryOffsets
        self.entryLens = entryLens
        self.entryRanks = entryRanks
        self.rankToEntry = rankToEntry
        self.slots = slots
        self.slotMask = slots.count - 1
    }

    static func parse(root: [String: Any]) throws -> DecodeResult {
        guard let config = root["config"] as? [String: Any],
              let pattern = config["pattern"] as? String,
              let vocabArr = root["vocab"] as? [[String: Any]] else {
            throw QWTokenizer.Error.badJSON("tekken config/vocab shape unexpected")
        }
        let numSpecial = (config["default_num_special_tokens"] as? Int) ?? 1000
        guard let compiledRegex = try? NSRegularExpression(pattern: pattern) else {
            throw QWTokenizer.Error.regex("ICU refused tekken pattern")
        }

        let (bytesPool, entryOffsets, entryLens, entryRanks, rankToEntry, slots) = try buildVocabIndex(vocabArr)
        let configuredTotal = (config["num_vocab_tokens"] as? Int) ?? (numSpecial + rankToEntry.count)
        let totalVocabCount = max(configuredTotal, numSpecial + rankToEntry.count)

        let table = TekkenVocabTable(
            numSpecialTokens: numSpecial,
            totalVocabCount: totalVocabCount,
            regex: compiledRegex,
            bytesPool: bytesPool,
            entryOffsets: entryOffsets,
            entryLens: entryLens,
            entryRanks: entryRanks,
            rankToEntry: rankToEntry,
            slots: slots
        )
        let sp = try buildSpecialTables(specialArr: root["special_tokens"] as? [[String: Any]], numSpecial: numSpecial)
        return DecodeResult(
            table: table,
            addedList: sp.addedList,
            specialIds: sp.specialIds,
            idToPiece: sp.idToPiece,
            rawAddedPats: sp.rawAddedPats,
            rawAddedFirstByte: sp.rawAddedFirstByte,
            cachedSpecialStrings: sp.cachedSpecialStrings
        )
    }

    private static func buildVocabIndex(
        _ vocabArr: [[String: Any]]
    ) throws -> ([UInt8], [UInt32], [UInt16], [Int32], [Int32], [Int32]) {
        var bytesPool: [UInt8] = []
        bytesPool.reserveCapacity(vocabArr.count * 6)
        var offsets: [UInt32] = []
        var lens: [UInt16] = []
        var ranks: [Int32] = []
        offsets.reserveCapacity(vocabArr.count)
        lens.reserveCapacity(vocabArr.count)
        ranks.reserveCapacity(vocabArr.count)

        var maxRank = -1
        for entry in vocabArr {
            guard let rank = entry["rank"] as? Int, rank >= 0,
                  let b64 = entry["token_bytes"] as? String,
                  let rawData = Data(base64Encoded: b64) else {
                throw QWTokenizer.Error.badJSON("tekken vocab entry missing rank/token_bytes")
            }
            guard rawData.count <= Int(UInt16.max) else {
                throw QWTokenizer.Error.badJSON("tekken token_bytes length exceeds UInt16")
            }
            offsets.append(UInt32(bytesPool.count))
            lens.append(UInt16(rawData.count))
            ranks.append(Int32(rank))
            bytesPool.append(contentsOf: rawData)
            if rank > maxRank { maxRank = rank }
        }

        var rankToEntry = [Int32](repeating: -1, count: max(0, maxRank + 1))
        for (i, r) in ranks.enumerated() {
            rankToEntry[Int(r)] = Int32(i)
        }

        var cap = 256
        while cap < vocabArr.count * 2 { cap <<= 1 }
        var slots = [Int32](repeating: -1, count: cap)
        let mask = cap - 1
        bytesPool.withUnsafeBufferPointer { poolBuf in
            guard let base = poolBuf.baseAddress else { return }
            for i in 0..<offsets.count {
                let ptr = base.advanced(by: Int(offsets[i]))
                let len = Int(lens[i])
                let h = QWWordMergeCache.hashBytes(ptr, count: len)
                var idx = Int(h & UInt64(mask))
                while slots[idx] >= 0 {
                    idx = (idx + 1) & mask
                }
                slots[idx] = Int32(i)
            }
        }
        return (bytesPool, offsets, lens, ranks, rankToEntry, slots)
    }

    private struct SpecialTables {
        let addedList: [(String, Int)]
        let specialIds: Set<Int>
        let idToPiece: [Int: String]
        let rawAddedPats: [QWTokenizer.AddedPattern]
        let rawAddedFirstByte: [Bool]
        let cachedSpecialStrings: [String]
    }

    private static func buildSpecialTables(
        specialArr: [[String: Any]]?,
        numSpecial: Int
    ) throws -> SpecialTables {
        var addedList: [(String, Int)] = []
        var spIds = Set<Int>()
        var idToPiece: [Int: String] = [:]
        var rawPats: [QWTokenizer.AddedPattern] = []
        var rawFirst = [Bool](repeating: false, count: 256)
        var spStrings: [String] = []

        for (ord, entry) in (specialArr ?? []).enumerated() {
            guard let rank = entry["rank"] as? Int, rank >= 0, rank < numSpecial,
                  let tokenStr = entry["token_str"] as? String else {
                throw QWTokenizer.Error.badJSON("tekken special_tokens entry malformed")
            }
            let isControl = (entry["is_control"] as? Bool) ?? true
            idToPiece[rank] = tokenStr
            if isControl {
                spIds.insert(rank)
            }
            if !tokenStr.isEmpty && !tokenStr.hasPrefix("<SPECIAL_") {
                addedList.append((tokenStr, rank))
                let utf8 = Array(tokenStr.utf8)
                rawPats.append(QWTokenizer.AddedPattern(
                    pat: utf8, ord: ord, id: rank, singleWord: false,
                    lstrip: false, rstrip: false, normalized: false
                ))
                rawFirst[Int(utf8[0])] = true
                if isControl { spStrings.append(tokenStr) }
            }
        }
        rawPats.sort { $0.pat.count != $1.pat.count ? $0.pat.count > $1.pat.count : $0.ord < $1.ord }
        spStrings.sort { $0.utf8.count != $1.utf8.count ? $0.utf8.count > $1.utf8.count : $0 < $1 }
        return SpecialTables(
            addedList: addedList,
            specialIds: spIds,
            idToPiece: idToPiece,
            rawAddedPats: rawPats,
            rawAddedFirstByte: rawFirst,
            cachedSpecialStrings: spStrings
        )
    }

    func lookupRank(_ ptr: UnsafePointer<UInt8>, count: Int) -> Int32 {
        let h = QWWordMergeCache.hashBytes(ptr, count: count)
        var idx = Int(h & UInt64(slotMask))
        return bytesPool.withUnsafeBufferPointer { poolBuf -> Int32 in
            guard let poolBase = poolBuf.baseAddress else { return -1 }
            while true {
                let entryIdx = slots[idx]
                if entryIdx < 0 { return -1 }
                let e = Int(entryIdx)
                if Int(entryLens[e]) == count {
                    let ePtr = poolBase.advanced(by: Int(entryOffsets[e]))
                    if count == 0 || memcmp(ePtr, ptr, count) == 0 {
                        return entryRanks[e]
                    }
                }
                idx = (idx + 1) & slotMask
            }
        }
    }

    func tokenBytes(forId id: Int) -> ArraySlice<UInt8>? {
        let rank = id - numSpecialTokens
        guard rank >= 0, rank < rankToEntry.count else { return nil }
        let entryIdx = Int(rankToEntry[rank])
        guard entryIdx >= 0 else { return nil }
        let lo = Int(entryOffsets[entryIdx])
        let hi = lo + Int(entryLens[entryIdx])
        return bytesPool[lo..<hi]
    }

    func tokenId(forText text: String) -> Int? {
        guard !text.isEmpty else { return nil }
        let utf8 = Array(text.utf8)
        let rank = utf8.withUnsafeBufferPointer { buf -> Int32 in
            guard let base = buf.baseAddress else { return -1 }
            return lookupRank(base, count: utf8.count)
        }
        return rank >= 0 ? (numSpecialTokens + Int(rank)) : nil
    }

    func pieceString(forId id: Int) -> String? {
        guard let slice = tokenBytes(forId: id) else { return nil }
        return String(decoding: slice, as: UTF8.self)
    }

    func encodePiece(_ ptr: UnsafePointer<UInt8>, count: Int, into ids: inout [Int]) throws {
        if count <= 0 { return }
        let wholeRank = lookupRank(ptr, count: count)
        if wholeRank >= 0 {
            ids.append(numSpecialTokens + Int(wholeRank))
            return
        }
        if count == 1 {
            throw QWTokenizer.Error.unresolvedByte(String(format: "0x%02X", ptr[0]))
        }
        var segEnd = Array(1...count)
        var prevNode = Array(-1..<(count - 1))
        var nextNode = Array(1...count)
        nextNode[count - 1] = -1
        var alive = [Bool](repeating: true, count: count)
        var heap: [PairCandidate] = []
        heap.reserveCapacity(count)

        for i in 0..<(count - 1) {
            let r = lookupRank(ptr.advanced(by: i), count: 2)
            if r >= 0 {
                pushCandidate(&heap, PairCandidate(
                    rank: r, bytePos: i, leftNode: i, rightNode: i + 1,
                    expectedLeftEnd: i + 1, expectedRightEnd: i + 2
                ))
            }
        }
        while let top = popCandidate(&heap) {
            let l = top.leftNode
            let r = top.rightNode
            if !alive[l] || !alive[r] || nextNode[l] != r
                || segEnd[l] != top.expectedLeftEnd || segEnd[r] != top.expectedRightEnd {
                continue
            }
            segEnd[l] = segEnd[r]
            alive[r] = false
            let rn = nextNode[r]
            nextNode[l] = rn
            if rn >= 0 { prevNode[rn] = l }

            let ln = prevNode[l]
            if ln >= 0 {
                let len = segEnd[l] - ln
                let nr = lookupRank(ptr.advanced(by: ln), count: len)
                if nr >= 0 {
                    pushCandidate(&heap, PairCandidate(
                        rank: nr, bytePos: ln, leftNode: ln, rightNode: l,
                        expectedLeftEnd: segEnd[ln], expectedRightEnd: segEnd[l]
                    ))
                }
            }
            if rn >= 0 {
                let len = segEnd[rn] - l
                let nr = lookupRank(ptr.advanced(by: l), count: len)
                if nr >= 0 {
                    pushCandidate(&heap, PairCandidate(
                        rank: nr, bytePos: l, leftNode: l, rightNode: rn,
                        expectedLeftEnd: segEnd[l], expectedRightEnd: segEnd[rn]
                    ))
                }
            }
        }

        var cur = 0
        while cur >= 0 {
            let e = segEnd[cur]
            let rank = lookupRank(ptr.advanced(by: cur), count: e - cur)
            guard rank >= 0 else {
                let snippet = String(decoding: UnsafeBufferPointer(start: ptr.advanced(by: cur), count: min(16, e - cur)), as: UTF8.self)
                throw QWTokenizer.Error.unresolvedByte(snippet)
            }
            ids.append(numSpecialTokens + Int(rank))
            cur = nextNode[cur]
        }
    }

    private func pushCandidate(_ heap: inout [PairCandidate], _ item: PairCandidate) {
        heap.append(item)
        var i = heap.count - 1
        while i > 0 {
            let p = (i - 1) >> 1
            if comesBefore(heap[i], heap[p]) {
                heap.swapAt(i, p)
                i = p
            } else {
                break
            }
        }
    }

    private func popCandidate(_ heap: inout [PairCandidate]) -> PairCandidate? {
        guard !heap.isEmpty else { return nil }
        let top = heap[0]
        if heap.count == 1 {
            heap.removeLast()
            return top
        }
        heap[0] = heap.removeLast()
        var i = 0
        let n = heap.count
        while true {
            let l = (i << 1) + 1
            if l >= n { break }
            let r = l + 1
            let best = (r < n && comesBefore(heap[r], heap[l])) ? r : l
            if comesBefore(heap[best], heap[i]) {
                heap.swapAt(i, best)
                i = best
            } else {
                break
            }
        }
        return top
    }

    @inline(__always)
    private func comesBefore(_ a: PairCandidate, _ b: PairCandidate) -> Bool {
        if a.rank != b.rank { return a.rank < b.rank }
        return a.bytePos < b.bytePos
    }
}

extension QWTokenizer {
    /// Resolves `tokenizer.json` or `tekken.json` inside `directory`, preferring `tokenizer.json`.
    public static func resolveTokenizerFile(
        in directory: URL,
        fileManager fm: FileManager = .default
    ) -> URL? {
        QWModelRoot.resolveTokenizerFile(in: directory, fileManager: fm)
    }

    static func encodeTekkenChunk(
        _ bytes: [UInt8],
        _ cLo: Int,
        _ cHi: Int,
        table: TekkenVocabTable,
        stripes: [WordCacheStripe],
        ids: inout [Int]
    ) throws {
        let seg = String(decoding: bytes[cLo..<cHi], as: UTF8.self)
        let segBytes = cHi - cLo
        let segIsASCII = isPureASCII(bytes, cLo, cHi)
        let utf16Len = segIsASCII ? segBytes : (seg as NSString).length
        var u2b: [Int]? = nil
        var pieces: [(Int, Int)] = []
        var cursor = 0
        table.regex.enumerateMatches(in: seg, range: NSRange(location: 0, length: utf16Len)) { mr, _, _ in
            guard let r = mr?.range, r.length > 0 else { return }
            let b0: Int
            let b1: Int
            if segIsASCII {
                b0 = r.location
                b1 = r.location + r.length
            } else {
                let tbl = u2b ?? {
                    let built = QWTokenizer.utf16ToByteTable(seg)
                    u2b = built
                    return built
                }()
                b0 = tbl[r.location]
                b1 = tbl[r.location + r.length]
            }
            if b0 > cursor { pieces.append((cLo + cursor, cLo + b0)) }
            if b1 > b0 { pieces.append((cLo + b0, cLo + b1)) }
            cursor = max(cursor, b1)
        }
        if cursor < segBytes { pieces.append((cLo + cursor, cHi)) }

        var tokScratch: [Int] = []
        for (pLo, pHi) in pieces where pHi > pLo {
            let byteLen = pHi - pLo
            var missHash: UInt64? = nil
            if byteLen <= QWWordMergeCache.maxKeyBytes {
                let (hit, h) = bytes.withUnsafeBufferPointer { buf -> (Bool, UInt64) in
                    guard let base = buf.baseAddress else { return (false, 0) }
                    let ptr = base.advanced(by: pLo)
                    let hash = QWWordMergeCache.hashBytes(ptr, count: byteLen)
                    let found = stripes[Int(hash & 0xF)].lookup(ptr, count: byteLen, hash: hash, into: &ids)
                    return (found, hash)
                }
                if hit { continue }
                missHash = h
            }
            tokScratch.removeAll(keepingCapacity: true)
            try bytes.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                try table.encodePiece(base.advanced(by: pLo), count: byteLen, into: &tokScratch)
            }
            if let hash = missHash {
                bytes.withUnsafeBufferPointer { buf in
                    guard let base = buf.baseAddress else { return }
                    stripes[Int(hash & 0xF)].insert(base.advanced(by: pLo), count: byteLen, hash: hash, tokens: tokScratch)
                }
            }
            ids.append(contentsOf: tokScratch)
        }
    }
}
