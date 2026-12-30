// QWInkling2PrefixCache+Save.swift — Standalone binary .qwcache serialization and shared-base pinning for Inkling-2.
import Darwin
import Foundation
import QWAttn
import QWCore
import QWMTP

extension QWInkling2PrefixCache {
    private static let standaloneMagic: [UInt8] = Array("QWGINK2C".utf8)
    private static let standaloneVersion: UInt32 = 1
    private static let flagFinalNorm: UInt32 = 1 << 0
    private static let flagDSpark: UInt32 = 1 << 1
    private static let flagDFlash: UInt32 = 1 << 2
    private static let flagLSA: UInt32 = 1 << 3
    private static let flagLSAMZFPolar: UInt32 = 1 << 4

    func storeSharedBase(entry: Entry) {
        core.ensureByteLimit(atLeast: max(core.byteLimit, entry.byteCount + (256 << 20)))
        let stored = core.store(
            key: entry.key, value: entry, charge: entry.byteCount,
            tokenCount: entry.key.tokens.count, isSharedBase: true
        )
        if stored {
            onRetain?(entry.key.tokens.count, entry.byteCount, core.state.bytes, core.byteLimit)
        }
    }

    func removeSharedBaseEntries() {
        core.removeSharedBaseEntries()
    }

    static func writeStandaloneFile(
        entry: Entry, to outputURL: URL, geometryDigest: String,
        kvModeRaw: UInt32, slidingWindow: Int, hidden: Int, vocab: Int
    ) throws -> Int {
        guard !entry.key.tokens.isEmpty, slidingWindow >= 0, hidden > 0, vocab > 0 else {
            throw QWEngineError.state("invalid Inkling-2 standalone cache header parameters")
        }
        let digestData = Data(geometryDigest.utf8)
        let hasDSpark = entry.dsparkSlices != nil && entry.dsparkLastTap != nil
        var flags: UInt32 = 0
        if entry.finalNormRow != nil { flags |= flagFinalNorm }
        if hasDSpark { flags |= flagDSpark }
        if entry.dflashState != nil { flags |= flagDFlash }
        if entry.lsaIndexerData != nil {
            flags |= flagLSA
            if entry.key.lsaMZFPolar { flags |= flagLSAMZFPolar }
        }

        var out = Data()
        out.append(contentsOf: standaloneMagic)
        for v in [standaloneVersion, kvModeRaw, UInt32(slidingWindow), UInt32(hidden),
                  UInt32(vocab), UInt32(entry.visitSlices.count),
                  UInt32(entry.key.tokens.count), flags, UInt32(digestData.count)] {
            appendLE(&out, v)
        }
        out.append(digestData)
        for tok in entry.key.tokens { appendLE(&out, Int32(tok)) }
        appendBlob64(&out, entry.convData)

        for slice in entry.visitSlices {
            out.append(slice.isSliding ? 1 : 0)
            appendLE(&out, UInt32(slice.startAbsPos))
            appendLE(&out, UInt32(slice.rowCount))
            appendBlob64(&out, slice.kPay)
            appendBlob64(&out, slice.vPay)
            appendBlob64(&out, slice.kMeta)
            appendBlob64(&out, slice.vMeta)
        }
        if let norm = entry.finalNormRow { appendBlob32(&out, norm) }
        if let dTap = entry.dsparkLastTap, let dSlices = entry.dsparkSlices {
            appendBlob32(&out, dTap)
            appendLE(&out, UInt32(dSlices.count))
            for ds in dSlices {
                out.append(ds.isSliding ? 1 : 0)
                appendLE(&out, UInt32(ds.startPos))
                appendLE(&out, UInt32(ds.count))
                appendBlob64(&out, ds.kData)
                appendBlob64(&out, ds.vData)
            }
        }
        if let df = entry.dflashState { appendBlob64(&out, df) }
        if let lsa = entry.lsaIndexerData { appendBlob64(&out, lsa) }

        try FileManager.default.createDirectory(at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try out.write(to: outputURL, options: .atomic)
        Darwin.chmod(outputURL.path, mode_t(0o600))
        return out.count
    }

    static func readStandaloneFile(
        from fileURL: URL, expectedGeometryDigest: String, expectedKVModeRaw: UInt32,
        expectedSlidingWindow: Int, expectedHidden: Int, expectedVocab: Int,
        slot: Ink2SlotState, lsaOperator: QWLSAOperator?, hasDFlash: Bool
    ) throws -> Entry {
        var r = BinaryReader(data: try Data(contentsOf: fileURL))
        guard Array(try r.readData(count: standaloneMagic.count)) == standaloneMagic else {
            throw QWEngineError.state("invalid Inkling-2 .qwcache magic")
        }
        let version = try r.readUInt32()
        guard version == standaloneVersion else {
            throw QWEngineError.state("unsupported Inkling-2 .qwcache version \(version)")
        }
        let kvModeRaw = try r.readUInt32()
        let (slidingWindow, hidden, vocab) = (Int(try r.readUInt32()), Int(try r.readUInt32()), Int(try r.readUInt32()))
        let (visitCount, tokenCount) = (Int(try r.readUInt32()), Int(try r.readUInt32()))
        let (flags, digestByteCount) = (try r.readUInt32(), Int(try r.readUInt32()))

        guard (flags & ~0x1F) == 0, kvModeRaw == expectedKVModeRaw,
              slidingWindow == expectedSlidingWindow, hidden == expectedHidden,
              vocab == expectedVocab, visitCount == slot.visitKVs.count,
              tokenCount > 0, tokenCount < slot.capacity else {
            throw QWEngineError.state("Inkling-2 .qwcache geometry, kvMode, or capacity mismatch")
        }
        guard try r.readData(count: digestByteCount) == Data(expectedGeometryDigest.utf8) else {
            throw QWEngineError.state("Inkling-2 .qwcache geometry digest mismatch")
        }
        let tokens: [Int] = try (0..<tokenCount).map { _ in
            let tok = Int(try r.readInt32())
            guard tok >= 0, tok < expectedVocab else {
                throw QWEngineError.state("Inkling-2 .qwcache token \(tok) out of vocab \(expectedVocab)")
            }
            return tok
        }
        let convData = try r.readBlob64()
        guard convData.count == slot.convStatesSlab.length else {
            throw QWEngineError.state("Inkling-2 .qwcache conv state length mismatch")
        }
        var totalBytes = convData.count
        var visitSlices: [VisitSlice] = []
        visitSlices.reserveCapacity(visitCount)

        for idx in 0..<visitCount {
            let kv = slot.visitKVs[idx]
            let isSliding = try r.readBoolByte("visit flag")
            let (startAbsPos, rowCount) = (Int(try r.readUInt32()), Int(try r.readUInt32()))
            let expectedStart = kv.isSliding ? max(0, tokenCount - expectedSlidingWindow) : 0
            guard isSliding == kv.isSliding, startAbsPos == expectedStart, startAbsPos + rowCount == tokenCount,
                  (isSliding ? rowCount <= kv.ringCap : tokenCount <= kv.ringCap) else {
                throw QWEngineError.state("Inkling-2 .qwcache visit slice bounds mismatch at visit \(idx)")
            }
            let (kPay, vPay, kMeta, vMeta) = (try r.readBlob64(), try r.readBlob64(), try r.readBlob64(), try r.readBlob64())
            let expPay = rowCount * kv.rowBytes
            let expMeta = expectedKVModeRaw != 0 ? rowCount * kv.metaRowBytes : 0
            guard kPay.count == expPay, vPay.count == expPay, kMeta.count == expMeta, vMeta.count == expMeta else {
                throw QWEngineError.state("Inkling-2 .qwcache visit payload size mismatch at visit \(idx)")
            }
            totalBytes += kPay.count + vPay.count + kMeta.count + vMeta.count
            visitSlices.append(VisitSlice(isSliding: isSliding, startAbsPos: startAbsPos, rowCount: rowCount,
                                          kPay: kPay, vPay: vPay, kMeta: kMeta, vMeta: vMeta))
        }
        var finalNormRow: Data? = nil
        if (flags & flagFinalNorm) != 0 {
            let norm = try r.readBlob32()
            guard norm.count == expectedHidden * 2 else { throw QWEngineError.state("Inkling-2 .qwcache finalNormRow length mismatch") }
            finalNormRow = norm
            totalBytes += norm.count
        }
        var dsparkLastTap: Data? = nil
        var dsparkSlices: [QWInkling2DSpark.KVSlice]? = nil
        if (flags & flagDSpark) != 0 {
            let tap = try r.readBlob32()
            let dsCount = Int(try r.readUInt32())
            totalBytes += tap.count
            dsparkSlices = try (0..<dsCount).map { _ in
                let isSliding = try r.readBoolByte("DSpark slice flag")
                let (startPos, count) = (Int(try r.readUInt32()), Int(try r.readUInt32()))
                let (kData, vData) = (try r.readBlob64(), try r.readBlob64())
                totalBytes += kData.count + vData.count
                return QWInkling2DSpark.KVSlice(isSliding: isSliding, startPos: startPos, count: count, kData: kData, vData: vData)
            }
            dsparkLastTap = tap
        }
        let dflashState = (flags & flagDFlash) != 0 ? try r.readBlob64() : nil
        totalBytes += dflashState?.count ?? 0
        _ = hasDFlash
        let fileLSAPolar = (flags & flagLSAMZFPolar) != 0
        if fileLSAPolar && (flags & flagLSA) == 0 {
            throw QWEngineError.state("Inkling-2 .qwcache sets LSA MZF Polar flag without LSA payload")
        }
        let lsaData = (flags & flagLSA) != 0 ? try r.readBlob64() : nil
        totalBytes += lsaData?.count ?? 0
        if let lsa = lsaOperator {
            let livePolar = lsa.mzfMode.usesPolarSidecars
            guard fileLSAPolar == livePolar else {
                throw QWEngineError.state(
                    "Inkling-2 .qwcache LSA MZF layout mismatch (cache=\(fileLSAPolar ? "polar" : "fp16"), live=\(livePolar ? "polar" : "fp16"))")
            }
            guard let lsaData, lsa.isValidIndexerState(lsaData, position: tokenCount) else {
                throw QWEngineError.state("Inkling-2 .qwcache lacks valid LSA indexer state")
            }
        }
        guard r.isAtEnd else { throw QWEngineError.state("Inkling-2 .qwcache contains trailing bytes") }
        return Entry(
            key: Key(salt: nil, lsaMZFPolar: fileLSAPolar, tokens: tokens), convData: convData, visitSlices: visitSlices,
            dsparkSlices: dsparkSlices, dsparkLastTap: dsparkLastTap, dflashState: dflashState,
            lsaIndexerData: lsaData, finalNormRow: finalNormRow, byteCount: totalBytes
        )
    }

    private static func appendLE<T: FixedWidthInteger>(_ out: inout Data, _ value: T) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
    }

    private static func appendBlob32(_ out: inout Data, _ blob: Data) {
        appendLE(&out, UInt32(blob.count)); out.append(blob)
    }

    private static func appendBlob64(_ out: inout Data, _ blob: Data) {
        appendLE(&out, UInt64(blob.count)); out.append(blob)
    }
}

private struct BinaryReader {
    let data: Data
    var offset: Int
    init(data: Data) { self.data = data; self.offset = data.startIndex }
    var isAtEnd: Bool { offset == data.endIndex }

    mutating func readData(count: Int) throws -> Data {
        guard count >= 0, count <= data.endIndex - offset else {
            throw QWEngineError.state("truncated Inkling-2 .qwcache payload")
        }
        let slice = Data(data[offset..<(offset + count)])
        offset += count
        return slice
    }

    mutating func readBoolByte(_ label: String) throws -> Bool {
        guard offset < data.endIndex else { throw QWEngineError.state("truncated Inkling-2 .qwcache payload") }
        let b = data[offset]; offset += 1
        guard b == 0 || b == 1 else { throw QWEngineError.state("invalid Inkling-2 .qwcache \(label)") }
        return b != 0
    }

    mutating func readUInt32() throws -> UInt32 {
        guard 4 <= data.endIndex - offset else { throw QWEngineError.state("truncated Inkling-2 .qwcache payload") }
        let v = UInt32(data[offset]) | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16) | (UInt32(data[offset + 3]) << 24)
        offset += 4
        return v
    }

    mutating func readInt32() throws -> Int32 { Int32(bitPattern: try readUInt32()) }
    mutating func readUInt64() throws -> UInt64 {
        UInt64(try readUInt32()) | (UInt64(try readUInt32()) << 32)
    }
    mutating func readBlob32() throws -> Data { try readData(count: Int(try readUInt32())) }
    mutating func readBlob64() throws -> Data {
        let rawLen = try readUInt64()
        guard rawLen <= UInt64(Int.max), let len = Int(exactly: rawLen) else {
            throw QWEngineError.state("Inkling-2 .qwcache section length overflow")
        }
        return try readData(count: len)
    }
}
