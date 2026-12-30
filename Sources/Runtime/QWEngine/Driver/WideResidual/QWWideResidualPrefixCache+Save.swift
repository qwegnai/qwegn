// QWWideResidualPrefixCache+Save.swift — Standalone binary .qwcache serialization and shared-base mounting for WideResidual.
import Darwin
import Foundation
import QWCore

extension QWWideResidualPrefixCache {
    private static let standaloneMagic: [UInt8] = Array("QWGWRC01".utf8)
    private static let standaloneVersion: UInt32 = 1
    private static let flagFinalNormBF16: UInt32 = 1 << 0
    private static let flagFinalNormRotF16: UInt32 = 1 << 1
    private static let flagMTP: UInt32 = 1 << 2
    private static let flagMZFPolar: UInt32 = 1 << 3

    static func writeStandaloneFile(
        entry: Entry,
        to outputURL: URL,
        geometryDigest: String,
        hidden: Int,
        vocab: Int
    ) throws -> Int {
        guard !entry.key.tokens.isEmpty, hidden > 0, vocab > 0 else {
            throw QWEngineError.state("invalid WideResidual standalone cache header parameters")
        }
        let digestData = Data(geometryDigest.utf8)
        var flags: UInt32 = 0
        if entry.finalNormRowBF16 != nil { flags |= flagFinalNormBF16 }
        if entry.finalNormRotRowF16 != nil { flags |= flagFinalNormRotF16 }
        if entry.mtpSlice != nil { flags |= flagMTP }
        if entry.key.mzfPolar { flags |= flagMZFPolar }

        var out = Data()
        out.append(contentsOf: standaloneMagic)
        let hdr: [UInt32] = [
            standaloneVersion,
            entry.key.kvModeRaw,
            UInt32(hidden),
            UInt32(vocab),
            UInt32(entry.gdpData.count),
            UInt32(entry.convData.count),
            UInt32(entry.smqaSlices.count),
            UInt32(entry.key.tokens.count),
            flags,
            UInt32(digestData.count),
        ]
        for v in hdr { appendLE(&out, v) }
        out.append(digestData)
        for tok in entry.key.tokens { appendLE(&out, Int32(tok)) }

        for blob in entry.gdpData { appendBlob64(&out, blob) }
        for blob in entry.convData { appendBlob64(&out, blob) }
        for slice in entry.smqaSlices {
            appendBlob64(&out, slice.kPay)
            appendBlob64(&out, slice.vPay)
            appendBlob64(&out, slice.idxK)
        }
        if let mtp = entry.mtpSlice {
            appendBlob64(&out, mtp.kPay)
            appendBlob64(&out, mtp.vPay)
            appendBlob64(&out, mtp.idxK)
        }
        if let normBF = entry.finalNormRowBF16 { appendBlob32(&out, normBF) }
        if let normF16 = entry.finalNormRotRowF16 { appendBlob32(&out, normF16) }

        try FileManager.default.createDirectory(
            at: outputURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try out.write(to: outputURL, options: .atomic)
        Darwin.chmod(outputURL.path, mode_t(0o600))
        return out.count
    }

    static func readStandaloneFile(
        from fileURL: URL,
        expectedGeometryDigest: String,
        expectedKVModeRaw: UInt32,
        expectedMZFPolar: Bool,
        expectedHidden: Int,
        expectedVocab: Int,
        slot: WRSlotState
    ) throws -> Entry {
        var r = WRBinaryReader(data: try Data(contentsOf: fileURL))
        guard Array(try r.readData(count: standaloneMagic.count)) == standaloneMagic else {
            throw QWEngineError.state("invalid WideResidual .qwcache magic")
        }
        let version = try r.readUInt32()
        guard version == standaloneVersion else {
            throw QWEngineError.state("unsupported WideResidual .qwcache version \(version)")
        }
        let kvModeRaw = try r.readUInt32()
        let hidden = Int(try r.readUInt32())
        let vocab = Int(try r.readUInt32())
        let gdpCount = Int(try r.readUInt32())
        let convCount = Int(try r.readUInt32())
        let smqaCount = Int(try r.readUInt32())
        let tokenCount = Int(try r.readUInt32())
        let flags = try r.readUInt32()
        let digestByteCount = Int(try r.readUInt32())

        guard (flags & ~0x0F) == 0,
              kvModeRaw == expectedKVModeRaw,
              hidden == expectedHidden,
              vocab == expectedVocab,
              gdpCount == slot.gdpStates.count,
              convCount == slot.convStates.count,
              smqaCount == slot.smqaPools.count,
              tokenCount > 0,
              tokenCount < slot.capacity else {
            throw QWEngineError.state("WideResidual .qwcache geometry, kvMode, or capacity mismatch")
        }
        guard try r.readData(count: digestByteCount) == Data(expectedGeometryDigest.utf8) else {
            throw QWEngineError.state("WideResidual .qwcache geometry digest mismatch")
        }
        let fileMZFPolar = (flags & flagMZFPolar) != 0
        guard fileMZFPolar == expectedMZFPolar else {
            let hint = "rebuild with `qwg index` or launch with `--mzf-mode \(fileMZFPolar ? "polar_nax" : "off")`"
            throw QWEngineError.state(
                "WideResidual .qwcache MZF layout mismatch (cache=\(fileMZFPolar ? "polar" : "fp16"), live=\(expectedMZFPolar ? "polar" : "fp16")); \(hint)"
            )
        }
        let tokens: [Int] = try (0..<tokenCount).map { _ in
            let tok = Int(try r.readInt32())
            guard tok >= 0, tok < expectedVocab else {
                throw QWEngineError.state("WideResidual .qwcache token \(tok) out of vocab \(expectedVocab)")
            }
            return tok
        }

        var totalBytes = 0
        var gdpData: [Data] = []
        gdpData.reserveCapacity(gdpCount)
        for i in 0..<gdpCount {
            let d = try r.readBlob64()
            guard d.count == slot.gdpStates[i].length else {
                throw QWEngineError.state("WideResidual .qwcache GDP state length mismatch at layer \(i)")
            }
            totalBytes += d.count
            gdpData.append(d)
        }

        var convData: [Data] = []
        convData.reserveCapacity(convCount)
        for i in 0..<convCount {
            let d = try r.readBlob64()
            guard d.count == slot.convStates[i].length else {
                throw QWEngineError.state("WideResidual .qwcache conv state length mismatch at layer \(i)")
            }
            totalBytes += d.count
            convData.append(d)
        }

        let pagesNeeded = max(0, (tokenCount + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
        var smqaSlices: [KVPageSlice] = []
        smqaSlices.reserveCapacity(smqaCount)
        for i in 0..<smqaCount {
            let pool = slot.smqaPools[i]
            let (kPay, vPay, idxK) = (try r.readBlob64(), try r.readBlob64(), try r.readBlob64())
            guard kPay.count == pagesNeeded * pool.kvPageBytes,
                  vPay.count == pagesNeeded * pool.kvPageBytes,
                  idxK.count == pagesNeeded * pool.idxPageBytes else {
                throw QWEngineError.state("WideResidual .qwcache sMQA payload size mismatch at layer \(i)")
            }
            totalBytes += kPay.count + vPay.count + idxK.count
            smqaSlices.append(KVPageSlice(kPay: kPay, vPay: vPay, idxK: idxK))
        }

        var mtpSlice: KVPageSlice? = nil
        if (flags & flagMTP) != 0 {
            let (kPay, vPay, idxK) = (try r.readBlob64(), try r.readBlob64(), try r.readBlob64())
            if let mp = slot.mtpPool {
                let mtpPages = max(0, ((max(0, tokenCount - 1)) + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
                guard kPay.count == mtpPages * mp.kvPageBytes,
                      vPay.count == mtpPages * mp.kvPageBytes,
                      idxK.count == mtpPages * mp.idxPageBytes else {
                    throw QWEngineError.state("WideResidual .qwcache MTP payload size mismatch")
                }
                totalBytes += kPay.count + vPay.count + idxK.count
                mtpSlice = KVPageSlice(kPay: kPay, vPay: vPay, idxK: idxK)
            }
        }

        var finalNormRowBF16: Data? = nil
        if (flags & flagFinalNormBF16) != 0 {
            let norm = try r.readBlob32()
            guard norm.count == expectedHidden * 2 else {
                throw QWEngineError.state("WideResidual .qwcache finalNormBF16 length mismatch")
            }
            if slot.mtpPool != nil && mtpSlice != nil {
                finalNormRowBF16 = norm
                totalBytes += norm.count
            }
        }

        var finalNormRotRowF16: Data? = nil
        if (flags & flagFinalNormRotF16) != 0 {
            let norm = try r.readBlob32()
            guard norm.count == expectedHidden * 2 else {
                throw QWEngineError.state("WideResidual .qwcache finalNormRotF16 length mismatch")
            }
            finalNormRotRowF16 = norm
            totalBytes += norm.count
        }
        guard r.isAtEnd else {
            throw QWEngineError.state("WideResidual .qwcache contains trailing bytes")
        }
        return Entry(
            key: Key(salt: nil, kvModeRaw: kvModeRaw, mzfPolar: fileMZFPolar, tokens: tokens),
            gdpData: gdpData, convData: convData, smqaSlices: smqaSlices, mtpSlice: mtpSlice,
            finalNormRowBF16: finalNormRowBF16, finalNormRotRowF16: finalNormRotRowF16,
            byteCount: totalBytes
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

private struct WRBinaryReader {
    let data: Data
    var offset: Int
    init(data: Data) { self.data = data; self.offset = data.startIndex }
    var isAtEnd: Bool { offset == data.endIndex }

    mutating func readData(count: Int) throws -> Data {
        guard count >= 0, count <= data.endIndex - offset else {
            throw QWEngineError.state("truncated WideResidual .qwcache payload")
        }
        let slice = Data(data[offset..<(offset + count)])
        offset += count
        return slice
    }

    mutating func readUInt32() throws -> UInt32 {
        guard 4 <= data.endIndex - offset else { throw QWEngineError.state("truncated WideResidual .qwcache payload") }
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
            throw QWEngineError.state("WideResidual .qwcache section length overflow")
        }
        return try readData(count: len)
    }
}
