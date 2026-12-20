import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWLoad
import QWQuant

/// L1 (P4-AD-60): the MTP draft LM head in q4g, file-backed via mmap.
///
/// The draft head is a DRAFT-ONLY artifact: the target verification always
final class QWMTPTDraftHead {
    let geometry: QWModelGeometry
    static let headName = "lm_head.weight"

    let n: Int            // vocab rows (248320)
    let k: Int            // hidden columns (5120)
    let view: QWWeightView
    /// The mapped planes' own buffers — anti-aliasing law: the GEMV output
    /// must never live inside one of them (C23 clobber class).
    let mappedBuffers: [any MTLBuffer]
    private let f2plan: QWGemmPlan

    init(geometry: QWModelGeometry, hal: QWHal, sidecar: QWQuant.Pack) throws {
        self.geometry = geometry
        let entry = try sidecar.entry(Self.headName)
        guard let n = entry.nRows, let k = entry.kCols, entry.quantized else {
            throw QWEngineDriverError.state("draft head '\(Self.headName)' is not a quantized 2-D plane")
        }
        guard n == geometry.vocab, k == geometry.hidden else {
            throw QWEngineDriverError.state("draft head requires [\(geometry.vocab), \(geometry.hidden)] (got [\(n), \(k)])")
        }
        guard let hq4Off = entry.hq4Off else {
            throw QWEngineDriverError.state("draft head missing hq4_off plane offset")
        }
        let path = sidecar.url.path

        func mapped(_ offset: Int, _ bytes: Int, _ elems: Int) throws -> QWTensorValue {
            let descriptor = open(path, O_RDONLY)
            guard descriptor >= 0 else {
                throw QWEngineDriverError.state("draft head file open: \(String(cString: strerror(errno)))")
            }
            defer { close(descriptor) }
            var info = stat()
            guard fstat(descriptor, &info) == 0 else {
                throw QWEngineDriverError.state("draft head file stat: \(String(cString: strerror(errno)))")
            }
            guard info.st_size >= 0, let fileBytes = Int(exactly: info.st_size),
                  offset >= 0, bytes > 0, offset % 2 == 0,
                  bytes <= fileBytes - offset else {
                throw QWEngineDriverError.state("draft head plane \(offset)+\(bytes) exceeds file")
            }
            let page = Int(getpagesize()), alignedOffset = offset / page * page
            let byteOffset = offset - alignedOffset
            guard bytes <= Int.max - byteOffset - page else {
                throw QWEngineDriverError.state("draft head plane length overflow")
            }
            let length = (bytes + byteOffset + page - 1) / page * page
            guard length <= hal.device.maxBufferLength else {
                throw QWEngineDriverError.state("draft head plane exceeds Metal buffer limit")
            }
            guard let address = mmap(nil, length, PROT_READ, MAP_SHARED,
                                     descriptor, off_t(alignedOffset)),
                  address != MAP_FAILED else {
                throw QWEngineDriverError.state("draft head mmap: \(String(cString: strerror(errno)))")
            }
            guard let mapped = hal.device.makeBuffer(bytesNoCopy: address, length: length,
                options: .storageModeShared,
                deallocator: { pointer, size in munmap(pointer, size) }) else {
                munmap(address, length)
                throw QWEngineDriverError.state("Metal cannot wrap draft head mapping")
            }
            hal.makeResident([mapped])
            return QWTensorValue(region: QWMRegion(buffer: mapped, base: 0, length: length),
                                 offset: byteOffset, shape: QWTensorShape([elems], .f16))
        }

        self.n = n
        self.k = k
        guard let rawKind = QWCheckpointTensorLoader.containerKind(from: entry),
              let totalBytes = PlaneLayout.hq4.byteCount(entry),
              totalBytes > 0, totalBytes % 2 == 0 else {
            throw QWEngineDriverError.state("draft head unsupported quant bits=\(entry.hqBits) group=\(entry.hqGroup)")
        }
        let blocks = try mapped(hq4Off, totalBytes, totalBytes / 2)
        self.mappedBuffers = [blocks.region.buffer]
        let resolvedKind: QWWeightView.ContainerKind
        if !hal.weightBasis.rotatesActivations {
            switch rawKind {
            case .incumbentHQ4G32, .rotatedHQ:
                resolvedKind = .nativeAffine(bits: entry.hqBits, group: entry.hqGroup)
            default:
                resolvedKind = rawKind
            }
        } else {
            resolvedKind = rawKind
        }
        guard let v = QWWeightView(blocks: blocks, n: n, k: k, containerKind: resolvedKind) else {
            throw QWEngineDriverError.state("draft head QWWeightView layout invalid")
        }
        self.view = v
        self.f2plan = QWGemm.plan(QWGemmShape(m: 1, n: n, k: k), dtype: .q4g, epi: .none, vocab: n)
    }

    private func viewForVocabRows(_ vocabRows: Int?) throws -> (view: QWWeightView, effectiveRows: Int) {
        guard let vocabRows, vocabRows < n else { return (view, n) }
        guard vocabRows > 0 else {
            throw QWEngineDriverError.state("draft head vocabRows=\(vocabRows) must be positive")
        }
        let sliceRows = view.isInt8NAX ? min(n, ((vocabRows + 15) / 16) * 16) : vocabRows
        if sliceRows == n {
            return (view, vocabRows)
        }
        let sliced = view.blocks.slice(byteOffset: 0, count: (sliceRows * view.rowBytes) / 2, dtype: .f16)
        guard let sub = view.subview(blocks: sliced, n: sliceRows, k: k) else {
            throw QWEngineDriverError.state("draft head failed to slice to vocabRows=\(vocabRows)")
        }
        return (sub, vocabRows)
    }

    /// Encode the draft head GEMV (M=1) on the caller's encoder:
    /// x [K] f16 → y [N] f32.
    func encode(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                x: QWTensorValue, gs: QWTensorValue? = nil, y: QWTensorValue,
                vocabRows: Int? = nil) throws {
        let (targetView, effRows) = try viewForVocabRows(vocabRows)
        guard x.shape.dtype == .f16, x.shape.elementCount == k,
              y.shape.dtype == .f32, y.shape.elementCount >= effRows else {
            throw QWEngineDriverError.state("draft head x/y shape mismatch")
        }
        for buf in mappedBuffers {
            guard y.region.buffer !== buf else {
                throw QWEngineDriverError.state("draft head output aliases a mapped plane")
            }
        }
        if targetView.isInt8NAX {
            try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: targetView, x: x, y: y,
                                            rows: 1, nOverride: effRows, scratch: hal.w4a8Scratch)
            return
        }
        if !targetView.isIncumbentContainer {
            try QWGemmAQ.encode(enc, hal: hal, blocks: targetView.blocks, x: x, y: y,
                                n: effRows, k: k, bits: targetView.bits, group: targetView.groupSize,
                                isSHVQ: targetView.isSHVQ)
            return
        }
        let plan = targetView.n == n
            ? f2plan
            : QWGemm.plan(QWGemmShape(m: 1, n: targetView.n, k: k), dtype: .q4g, epi: .none, vocab: targetView.n)
        try QWGemm.encode(enc, hal: hal, plan: plan, x: x, xGroupSum: gs, wQ4: targetView, y: y)
    }

    func encodeBatched(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                       x: QWTensorValue, gs: QWTensorValue? = nil, y: QWTensorValue,
                       m: Int, vocabRows: Int? = nil) throws {
        guard (2...16).contains(m) else {
            throw QWEngineDriverError.state("batched draft head m must be 2…16 (got \(m))")
        }
        let (targetView, effRows) = try viewForVocabRows(vocabRows)
        guard x.shape.dtype == .f16, x.shape.elementCount == m * k,
              y.shape.dtype == .f32, y.shape.elementCount >= m * effRows else {
            throw QWEngineDriverError.state("batched draft head x/y shape mismatch")
        }
        for buf in mappedBuffers {
            guard y.region.buffer !== buf else {
                throw QWEngineDriverError.state("draft head output aliases a mapped plane")
            }
        }
        if targetView.isInt8NAX {
            try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: targetView, x: x, y: y,
                                            rows: m, nOverride: effRows, scratch: hal.w4a8Scratch)
            return
        }
        try QWHead.encodeBatched(enc, hal: hal, view: targetView, x: x, gs: gs, y: y, m: m, preferNAX: true)
    }
}
