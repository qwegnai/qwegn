// QWHFSafeTensorsLayerStreamer.swift — Streaming raw-HF and MLX8 SafeTensors checkpoint source.
// Streams layers O(1) via F_NOCACHE pread + reusable <=256 MiB staging into caller QWSubArena slabs.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWQuant

/// Layer-by-layer `QWStreamingCheckpointSource` over raw HF SafeTensors and `qwegn_gym` `mlx8_dir`.
public final class QWHFSafeTensorsLayerStreamer: QWStreamingCheckpointSource, @unchecked Sendable {
    public let index: QWHFSafeTensorsIndex
    public let descriptor: QWModelDescriptor
    public let weightBasis: QWWeightBasis = .standard
    public let sourceKind: QWCheckpointSourceKind
    public let reader: QWCoalescedShardReader
    public let encoder: QWHFDequantEncoder

    public var isMLXCheckpoint: Bool { sourceKind == .mlxAffine }
    public var maxLayerSlabBytes: Int { index.maxLayerSlabBytes }
    public var epilogueSlabBytes: Int { index.epilogueSlabBytes }

    static let maxStagingBytes = 256 << 20
    private let stagingLock = NSLock()
    private var sharedStaging: (any MTLBuffer)?

    private struct PrefetchSlot {
        let layer: Int
        let buffer: any MTLBuffer
        let offsets: [String: (offset: Int, length: Int)]
    }
    private let prefetchLock = NSLock()
    private var prefetched: PrefetchSlot?

    public init(url: URL, descriptor: QWModelDescriptor, hal: QWHal) throws {
        self.descriptor = descriptor
        self.index = try QWHFSafeTensorsIndex(url: url, numLayers: descriptor.numLayers, includePLENgrams: false)
        self.sourceKind = index.isMLXAffineCheckpoint ? .mlxAffine : .rawHF
        self.reader = QWCoalescedShardReader(slcBudgetBytes: hal.caps.slcBudgetBytes)
        self.encoder = try QWHFDequantEncoder(hal: hal)
    }

    /// Unified factory opening `.qwp` packs, raw HF snapshots, or `qwegn_gym` `mlx8_dir` directories.
    public static func open(
        url: URL,
        descriptor: QWModelDescriptor,
        hal: QWHal,
        preference: QWWeightSourcePreference = .auto
    ) throws -> any QWStreamingCheckpointSource {
        let root = try QWModelRoot.existing(url: url, preference: preference)
        let ext = url.pathExtension.lowercased()
        if ext == "qwp" || (preference != .safetensors && root.kind == .qwp1) {
            let pack = try QWQuant.Pack(url: root.weights, descriptor: descriptor)
            return QWP1LayerWeightSource(pack: pack)
        }
        let target = (ext == "safetensors" || url.lastPathComponent.hasSuffix(".index.json")) ? url : root.directory
        return try QWHFSafeTensorsLayerStreamer(url: target, descriptor: descriptor, hal: hal)
    }

    public func layerSlabBytes(for layer: Int) -> Int {
        (0..<index.perLayerSlabBytes.count).contains(layer) ? index.perLayerSlabBytes[layer] : maxLayerSlabBytes
    }

    public func hasTensor(_ name: String) -> Bool {
        if QWHFTensorCanonicalizer.resolve(name, index: index, descriptor: descriptor) != nil { return true }
        if let (l, tail) = QWHFTensorCanonicalizer.splitLayerTail(name),
           (tail == "mlp.experts.gate_up_proj" || tail == "mlp.experts.down_proj") {
            return hasAnyExpertLayout(layer: l)
        }
        return false
    }

    public func tensorShape(_ name: String) -> [Int]? {
        guard let plan = QWHFTensorCanonicalizer.resolve(name, index: index, descriptor: descriptor) else {
            return nil
        }
        switch plan {
        case .direct(let s):
            if let qk = detectQuantKind(for: s), let (r, k) = try? matrixDims(of: s, quantKind: qk) {
                return [r, k]
            }
            return s.shape
        case .concat(let parts):
            guard let first = parts.first, first.shape.count >= 2 else { return nil }
            let k = (try? matrixDims(of: first, quantKind: detectQuantKind(for: first)).k) ?? first.shape.last!
            var totalR = 0
            for p in parts {
                guard let (r, pk) = try? matrixDims(of: p, quantKind: detectQuantKind(for: p)), pk == k else {
                    return nil
                }
                totalR += r
            }
            return [totalR, k]
        default:
            return nil
        }
    }

    public func resetArena(_ arena: QWSubArena) { arena.reset() }

    /// Current wired bytes held by the reusable staging buffer.
    public var currentStagingBytes: Int { stagingLock.withLock { sharedStaging?.length ?? 0 } }

    /// Drops any prefetched layer buffer reference so caller slot arenas can be freed before Epilogue.
    public func clearPrefetch() { prefetchLock.withLock { prefetched = nil } }

    /// Releases the reusable staging buffer after the layer loop finishes.
    public func releaseStaging() { stagingLock.withLock { sharedStaging = nil } }

    /// Prefetches raw bytes for `layer` into `stagingBuf` on a caller/background queue for overlap.
    @discardableResult
    public func prefetchLayerRawBytes(_ layer: Int, into stagingBuf: any MTLBuffer) throws -> Int {
        let slices = index.layerSlices(for: layer)
        guard !slices.isEmpty else { return 0 }
        let cap = stagingBuf.length
        let basePtr = stagingBuf.contents()
        var cursor = 0
        var map: [String: (offset: Int, length: Int)] = [:]
        var reqs: [QWCoalescedShardReader.ReadRequest] = []
        reqs.reserveCapacity(slices.count)
        for s in slices {
            let aligned = qwAlignUp(cursor, 16)
            guard aligned + s.byteLength <= cap else { continue }
            reqs.append(QWCoalescedShardReader.ReadRequest(slice: s, dstPtr: basePtr, dstOffset: aligned))
            map[s.name] = (aligned, s.byteLength)
            cursor = aligned + s.byteLength
        }
        if !reqs.isEmpty {
            try withExtendedLifetime(stagingBuf) {
                try reader.readBatch(reqs, shardURLs: index.shardURLs, shardSizes: index.shardSizes)
            }
        }
        prefetchLock.withLock { prefetched = PrefetchSlot(layer: layer, buffer: stagingBuf, offsets: map) }
        return cursor
    }

    public func loadLinearView(
        names: [String], n: Int, k: Int, dtype: QWDType,
        transform: QWTensorTransform, into arena: QWSubArena, hal: QWHal
    ) throws -> QWWeightView {
        guard !names.isEmpty, n > 0, k > 0 else {
            throw QWStreamingSourceError.invalidShape(name: names.first ?? "<empty>", expected: "n>0,k>0", actual: "[\(n),\(k)]")
        }
        let plans = try names.map { name -> (String, QWHFTensorCanonicalizer.ResolvedPlan) in
            guard let p = QWHFTensorCanonicalizer.resolve(name, index: index, descriptor: descriptor) else {
                throw QWStreamingSourceError.missingTensor(name)
            }
            return (name, p)
        }
        if isMLXCheckpoint, transform == .none,
           let view = try tryLoadMLXAffineLinear(plans: plans, n: n, k: k, into: arena, hal: hal) {
            return view
        }
        let targetDtype: QWDType = (dtype == .f16) ? .f16 : .bf16
        if plans.contains(where: { if case .gdnDeinterleavePart = $0.1 { return true }; return false }) {
            return try loadGDNDeinterleavedLinear(plans: plans, n: n, k: k, targetDtype: targetDtype, into: arena, hal: hal)
        }
        try validatePlannedLinearRows(plans: plans, expectedN: n, expectedK: k)
        let dst = try arena.allocate(QWTensorShape([n * k], targetDtype))
        let dstBuf = dst.region.buffer, dstBase = dst.region.base + dst.offset
        var rowCursor = 0, idx = 0
        while idx < plans.count {
            let (name, plan) = plans[idx]
            if case let .mlaDeinterleavePart(src, true, qh, nopeD, ropeD) = plan,
               idx + 1 < plans.count,
               case let .mlaDeinterleavePart(src2, false, qh2, nopeD2, ropeD2) = plans[idx + 1].1,
               src == src2, qh == qh2, nopeD == nopeD2, ropeD == ropeD2 {
                let rows = qh * (nopeD + ropeD)
                try materializeMLADeinterleaveBoth(
                    name: name, src: src, qHeads: qh, nopeDim: nopeD, ropeDim: ropeD, k: k,
                    targetDtype: targetDtype, dstBuf: dstBuf, dstOffset: dstBase + rowCursor * k * 2, hal: hal)
                rowCursor += rows; idx += 2; continue
            }
            rowCursor += try materializeLinearPlan(
                name: name, plan: plan, k: k, targetDtype: targetDtype,
                dstBuf: dstBuf, dstOffset: dstBase + rowCursor * k * 2, hal: hal)
            idx += 1
        }
        guard rowCursor == n else {
            throw QWStreamingSourceError.invalidShape(name: names[0], expected: "[\(n), \(k)]", actual: "[\(rowCursor), \(k)]")
        }
        try applyLinearTransform(transform, name: names[0], dst: dst, n: n, k: k, dtype: targetDtype, hal: hal)
        guard let view = QWWeightView(blocks: dst, n: n, k: k, containerKind: targetDtype == .f16 ? .f16 : .bf16) else {
            throw QWStreamingSourceError.invalidLayout(name: names[0], reason: "QWWeightView validation failed")
        }
        return view
    }

    public func loadTensor(
        names: [String], dtype: QWDType, transform: QWTensorTransform,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWTensorValue {
        guard !names.isEmpty else { throw QWStreamingSourceError.missingTensor("<empty>") }
        guard dtype == .bf16 || dtype == .f16 || dtype == .f32 || dtype == .i32 else {
            throw QWStreamingSourceError.unsupportedDtype(name: names[0], dtype: dtype)
        }
        let plans = try names.map { name -> (String, QWHFTensorCanonicalizer.ResolvedPlan) in
            guard let p = QWHFTensorCanonicalizer.resolve(name, index: index, descriptor: descriptor) else {
                throw QWStreamingSourceError.missingTensor(name)
            }
            return (name, p)
        }
        // Fast path: verbatim raw copy when dtype matches and no transform/quantization applies.
        if transform == .none, let direct = try tryDirectRawTensorCopy(plans: plans, dtype: dtype, into: arena) {
            return direct
        }
        // Fast path: Inkling-2 message_queries raw BF16 interleave when dtype == .bf16 and transform == .none.
        if transform == .none, plans.count == 1, case let .ink2MessageQueries(cpq, cpkv) = plans[0].1,
           cpq.dtype == .bf16, cpkv.dtype == .bf16, dtype == .bf16 {
            return try loadInk2MessageQueriesBF16(cpq: cpq, cpkv: cpkv, into: arena)
        }
        var floats: [Float] = []
        for (name, plan) in plans {
            try appendPlanFloats(name: name, plan: plan, into: &floats, hal: hal)
        }
        try applyHostTransform(transform, to: &floats, name: names[0])
        let dst = try arena.allocate(QWTensorShape([floats.count], dtype))
        let dstPtr = dst.region.pointer.advanced(by: dst.offset)
        try withExtendedLifetime(dst.region.buffer) {
            try Self.writeCheckedFloats(floats, as: dtype, into: dstPtr, name: names[0])
        }
        return dst
    }

    // MARK: - Staging & Prefetch-Aware Reading

    func withStagingBuffer<R>(minBytes: Int, hal: QWHal, _ body: (any MTLBuffer) throws -> R) throws -> R {
        let req = max(64 << 10, qwAlignUp(minBytes, 16_384))
        guard req <= Self.maxStagingBytes else {
            throw QWStreamingSourceError.invalidLayout(name: "staging", reason: "requested \(req) B > 256 MiB staging cap")
        }
        return try stagingLock.withLock {
            if let existing = sharedStaging, existing.device === hal.device, existing.length >= req {
                return try body(existing)
            }
            sharedStaging = nil
            let allocBytes = min(Self.maxStagingBytes, max(4 << 20, req))
            guard let buf = hal.device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
                throw QWStreamingSourceError.invalidLayout(name: "staging", reason: "cannot allocate \(allocBytes) B staging buffer")
            }
            sharedStaging = buf
            return try body(buf)
        }
    }

    func readSlices(_ items: [(slice: QWHFSafeTensorsIndex.TensorSlice, dstPtr: UnsafeMutableRawPointer, dstOffset: Int)]) throws {
        guard !items.isEmpty else { return }
        let slot: PrefetchSlot? = prefetchLock.withLock { prefetched }
        var diskReqs: [QWCoalescedShardReader.ReadRequest] = []
        if let slot {
            let pBase = slot.buffer.contents()
            withExtendedLifetime(slot.buffer) {
                for item in items where item.slice.byteLength > 0 {
                    if let hit = slot.offsets[item.slice.name], hit.length == item.slice.byteLength {
                        item.dstPtr.advanced(by: item.dstOffset)
                            .copyMemory(from: pBase.advanced(by: hit.offset), byteCount: hit.length)
                    } else {
                        diskReqs.append(QWCoalescedShardReader.ReadRequest(
                            slice: item.slice, dstPtr: item.dstPtr, dstOffset: item.dstOffset))
                    }
                }
            }
        } else {
            diskReqs = items.filter { $0.slice.byteLength > 0 }.map {
                QWCoalescedShardReader.ReadRequest(slice: $0.slice, dstPtr: $0.dstPtr, dstOffset: $0.dstOffset)
            }
        }
        if !diskReqs.isEmpty {
            try reader.readBatch(diskReqs, shardURLs: index.shardURLs, shardSizes: index.shardSizes)
        }
    }

    func readSliceData(_ slice: QWHFSafeTensorsIndex.TensorSlice) throws -> Data {
        guard slice.byteLength > 0 else { return Data() }
        var out = Data(count: slice.byteLength)
        try out.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress else { throw QWPOSIXError.invalidArgument("empty buffer") }
            try readSlices([(slice, base, 0)])
        }
        return out
    }

    func readSliceFloats(_ slice: QWHFSafeTensorsIndex.TensorSlice, hal: QWHal) throws -> [Float] {
        if let kind = detectQuantKind(for: slice) {
            let (rows, k) = try matrixDims(of: slice, quantKind: kind)
            guard let tmp = hal.device.makeBuffer(length: max(16, rows * k * 2), options: .storageModeShared) else {
                throw QWStreamingSourceError.invalidLayout(name: slice.name, reason: "temp dequant alloc failed")
            }
            _ = try materializeMatrix2D(slice, k: k, targetDtype: .bf16, dstBuf: tmp, dstOffset: 0, hal: hal)
            let p = tmp.contents().assumingMemoryBound(to: UInt16.self)
            return withExtendedLifetime(tmp) {
                (0..<(rows * k)).map { Float(bitPattern: UInt32(UInt16(littleEndian: p[$0])) << 16) }
            }
        }
        let data = try readSliceData(slice)
        var out: [Float] = []
        Self.appendRawFloats(from: data, dtype: slice.dtype, into: &out)
        return out
    }

    // MARK: - 2D Matrix & Virtual Linear Materialization

    enum RawQuantKind {
        case fp8B128(scaleInv: QWHFSafeTensorsIndex.TensorSlice)
        case mxfp4G32(scaleInv: QWHFSafeTensorsIndex.TensorSlice)
        case mxfp8G32(scale: QWHFSafeTensorsIndex.TensorSlice)
        case nvfp4G16(scale: QWHFSafeTensorsIndex.TensorSlice, s2: QWHFSafeTensorsIndex.TensorSlice?,
                      amax: QWHFSafeTensorsIndex.TensorSlice?, denom: QWHFSafeTensorsIndex.TensorSlice?)
    }

    func detectQuantKind(for slice: QWHFSafeTensorsIndex.TensorSlice) -> RawQuantKind? {
        let name = slice.name
        if name.hasSuffix(".blocks"), let sc = index.slice(String(name.dropLast(7)) + ".scales"),
           (slice.dtype == .u8 || slice.dtype == .i8), (sc.dtype == .u8 || sc.dtype == .f8E8M0) {
            return .mxfp4G32(scaleInv: sc)
        }
        if let sInv = index.slice(name + "_scale_inv") {
            if (slice.dtype == .u8 || slice.dtype == .i8) && (sInv.dtype == .f8E8M0 || (sInv.dtype == .u8 && sInv.shape.last.map { $0 * 16 } == slice.shape.last)) {
                return .mxfp4G32(scaleInv: sInv)
            }
            if slice.dtype == .f8E4M3 && sInv.dtype == .f8E8M0 {
                return .mxfp8G32(scale: sInv)
            }
            if slice.dtype == .f8E4M3 {
                return .fp8B128(scaleInv: sInv)
            }
        }
        let stem = name.hasSuffix(".weight") ? String(name.dropLast(7)) : name
        if let sc = index.slice(name + "_scale") ?? (name.hasSuffix(".weight") ? index.slice(stem + ".scales") : nil) {
            if slice.dtype == .u32 && index.slice(stem + ".biases") != nil { return nil }
            let s2 = index.slice(stem + ".weight_scale_2") ?? index.slice(name + "_scale_2")
            let amax = index.slice(name + "_amax"), denom = index.slice(name + "_outer_scale_denominator")
            if s2 != nil || (amax != nil && denom != nil) {
                return .nvfp4G16(scale: sc, s2: s2, amax: amax, denom: denom)
            }
            if sc.dtype == .f8E8M0 || slice.dtype == .f8E4M3 {
                return .mxfp8G32(scale: sc)
            }
            if slice.dtype == .u8 || slice.dtype == .i8 || slice.dtype == .u32 {
                return .nvfp4G16(scale: sc, s2: nil, amax: nil, denom: nil)
            }
        }
        return nil
    }

    func matrixDims(of slice: QWHFSafeTensorsIndex.TensorSlice, quantKind: RawQuantKind?) throws -> (rows: Int, k: Int) {
        guard slice.shape.count >= 2, let last = slice.shape.last, last > 0 else {
            throw QWStreamingSourceError.invalidShape(name: slice.name, expected: "rank>=2", actual: "\(slice.shape)")
        }
        let rows = slice.shape.dropLast().reduce(1, *)
        let k: Int
        switch quantKind {
        case .mxfp4G32: k = last * 2
        case .nvfp4G16: k = slice.dtype == .u32 ? (last * 8) : (last * 2)
        default: k = last
        }
        return (rows, k)
    }

    private func validatePlannedLinearRows(
        plans: [(String, QWHFTensorCanonicalizer.ResolvedPlan)], expectedN: Int, expectedK: Int
    ) throws {
        var totalRows = 0
        for (name, plan) in plans {
            switch plan {
            case .direct(let s):
                let (r, sk) = try matrixDims(of: s, quantKind: detectQuantKind(for: s))
                guard sk == expectedK else {
                    throw QWStreamingSourceError.invalidShape(name: name, expected: "k=\(expectedK)", actual: "k=\(sk)")
                }
                totalRows += r
            case .concat(let parts):
                for s in parts {
                    let (r, sk) = try matrixDims(of: s, quantKind: detectQuantKind(for: s))
                    guard sk == expectedK else {
                        throw QWStreamingSourceError.invalidShape(name: name, expected: "k=\(expectedK)", actual: "k=\(sk)")
                    }
                    totalRows += r
                }
            case .mlaDeinterleavePart(_, let wantNope, let qh, let nopeD, let ropeD):
                totalRows += qh * (wantNope ? nopeD : ropeD)
            case .mlaFusedQBGateIdx(let qBParts, _, _, _, _, let extraParts):
                for s in qBParts + extraParts {
                    let (r, sk) = try matrixDims(of: s, quantKind: detectQuantKind(for: s))
                    guard sk == expectedK else {
                        throw QWStreamingSourceError.invalidShape(name: name, expected: "k=\(expectedK)", actual: "k=\(sk)")
                    }
                    totalRows += r
                }
            default:
                return
            }
        }
        guard totalRows == expectedN else {
            throw QWStreamingSourceError.invalidShape(
                name: plans[0].0, expected: "[\(expectedN), \(expectedK)]", actual: "[\(totalRows), \(expectedK)]")
        }
    }

    private func materializeLinearPlan(
        name: String, plan: QWHFTensorCanonicalizer.ResolvedPlan, k: Int,
        targetDtype: QWDType, dstBuf: any MTLBuffer, dstOffset: Int, hal: QWHal
    ) throws -> Int {
        switch plan {
        case .direct(let s):
            return try materializeMatrix2D(s, k: k, targetDtype: targetDtype, dstBuf: dstBuf, dstOffset: dstOffset, hal: hal)
        case .concat(let slices):
            var rows = 0
            for s in slices {
                rows += try materializeMatrix2D(s, k: k, targetDtype: targetDtype,
                                                dstBuf: dstBuf, dstOffset: dstOffset + rows * k * 2, hal: hal)
            }
            return rows
        case let .mlaDeinterleavePart(src, wantNope, qh, nopeD, ropeD):
            let totalRows = qh * (nopeD + ropeD), partRows = qh * (wantNope ? nopeD : ropeD)
            guard let tmp = hal.device.makeBuffer(length: totalRows * k * 2, options: .storageModeShared),
                  let tmpOut = hal.device.makeBuffer(length: totalRows * k * 2, options: .storageModeShared) else {
                throw QWStreamingSourceError.invalidLayout(name: name, reason: "MLA scratch alloc failed")
            }
            _ = try materializeMatrix2D(src, k: k, targetDtype: .bf16, dstBuf: tmp, dstOffset: 0, hal: hal)
            let nopeBytes = qh * nopeD * k * 2
            try encoder.deinterleaveMLAQBF16(name: name, src: tmp, srcOffset: 0,
                                             dstNope: tmpOut, nopeOffset: 0, dstRope: tmpOut, ropeOffset: nopeBytes,
                                             qHeads: qh, nopeDim: nopeD, ropeDim: ropeD, inDim: k)
            let srcOff = wantNope ? 0 : nopeBytes
            if targetDtype == .f16 {
                try encoder.castBF16ToF16(name: name, src: tmpOut, srcOffset: srcOff,
                                          dst: dstBuf, dstOffset: dstOffset, count: partRows * k)
            } else {
                let dPtr = dstBuf.contents().advanced(by: dstOffset), sPtr = tmpOut.contents().advanced(by: srcOff)
                withExtendedLifetime((dstBuf, tmpOut)) { dPtr.copyMemory(from: sPtr, byteCount: partRows * k * 2) }
            }
            return partRows
        case let .mlaFusedQBGateIdx(qBParts, needsDeinterleave, qh, nopeD, ropeD, extraParts):
            var rows = 0
            if needsDeinterleave {
                try materializeMLADeinterleaveBoth(name: name, src: qBParts[0], qHeads: qh, nopeDim: nopeD, ropeDim: ropeD,
                                                   k: k, targetDtype: targetDtype, dstBuf: dstBuf, dstOffset: dstOffset, hal: hal)
                rows += qh * (nopeD + ropeD)
            } else {
                for s in qBParts {
                    rows += try materializeMatrix2D(s, k: k, targetDtype: targetDtype,
                                                    dstBuf: dstBuf, dstOffset: dstOffset + rows * k * 2, hal: hal)
                }
            }
            for s in extraParts {
                rows += try materializeMatrix2D(s, k: k, targetDtype: targetDtype,
                                                dstBuf: dstBuf, dstOffset: dstOffset + rows * k * 2, hal: hal)
            }
            return rows
        default:
            throw QWStreamingSourceError.invalidLayout(name: name, reason: "unsupported linear plan")
        }
    }

    private func materializeMLADeinterleaveBoth(
        name: String, src: QWHFSafeTensorsIndex.TensorSlice, qHeads: Int, nopeDim: Int, ropeDim: Int,
        k: Int, targetDtype: QWDType, dstBuf: any MTLBuffer, dstOffset: Int, hal: QWHal
    ) throws {
        let totalRows = qHeads * (nopeDim + ropeDim)
        guard let tmp = hal.device.makeBuffer(length: totalRows * k * 2, options: .storageModeShared) else {
            throw QWStreamingSourceError.invalidLayout(name: name, reason: "MLA temp alloc failed")
        }
        _ = try materializeMatrix2D(src, k: k, targetDtype: .bf16, dstBuf: tmp, dstOffset: 0, hal: hal)
        let nopeBytes = qHeads * nopeDim * k * 2
        if targetDtype == .bf16 {
            try encoder.deinterleaveMLAQBF16(name: name, src: tmp, srcOffset: 0,
                                             dstNope: dstBuf, nopeOffset: dstOffset,
                                             dstRope: dstBuf, ropeOffset: dstOffset + nopeBytes,
                                             qHeads: qHeads, nopeDim: nopeDim, ropeDim: ropeDim, inDim: k)
        } else {
            guard let tmpOut = hal.device.makeBuffer(length: totalRows * k * 2, options: .storageModeShared) else {
                throw QWStreamingSourceError.invalidLayout(name: name, reason: "MLA f16 temp alloc failed")
            }
            try encoder.deinterleaveMLAQBF16(name: name, src: tmp, srcOffset: 0,
                                             dstNope: tmpOut, nopeOffset: 0, dstRope: tmpOut, ropeOffset: nopeBytes,
                                             qHeads: qHeads, nopeDim: nopeDim, ropeDim: ropeDim, inDim: k)
            try encoder.castBF16ToF16(name: name, src: tmpOut, srcOffset: 0,
                                      dst: dstBuf, dstOffset: dstOffset, count: totalRows * k)
        }
    }

    func materializeMatrix2D(
        _ slice: QWHFSafeTensorsIndex.TensorSlice, k expectedK: Int, targetDtype: QWDType,
        dstBuf: any MTLBuffer, dstOffset: Int, hal: QWHal
    ) throws -> Int {
        let qKind = detectQuantKind(for: slice)
        let (rows, k) = try matrixDims(of: slice, quantKind: qKind)
        guard k == expectedK else {
            throw QWStreamingSourceError.invalidShape(name: slice.name, expected: "k=\(expectedK)", actual: "k=\(k)")
        }
        if let qKind {
            try dequantQuantMatrix(slice: slice, kind: qKind, rows: rows, k: k,
                                   outIsF16: targetDtype == .f16, dstBuf: dstBuf, dstOffset: dstOffset, hal: hal)
            return rows
        }
        if (slice.dtype == .bf16 && targetDtype == .bf16) || (slice.dtype == .f16 && targetDtype == .f16) {
            let dstPtr = dstBuf.contents()
            try withExtendedLifetime(dstBuf) { try readSlices([(slice, dstPtr, dstOffset)]) }
            return rows
        }
        let elemBytes = slice.dtype.bitSize / 8
        let chunkRows = max(1, min(rows, (Self.maxStagingBytes / max(1, k * elemBytes))))
        var r0 = 0
        while r0 < rows {
            let cnt = min(chunkRows, rows - r0)
            let rawOff = r0 * k * elemBytes, rawLen = cnt * k * elemBytes
            let subSlice = QWHFSafeTensorsIndex.TensorSlice(
                name: slice.name, shardIndex: slice.shardIndex, dtype: slice.dtype,
                shape: [cnt, k], fileOffset: slice.fileOffset + rawOff, byteLength: rawLen)
            try withStagingBuffer(minBytes: rawLen, hal: hal) { stg in
                let stgPtr = stg.contents()
                try withExtendedLifetime(stg) {
                    try reader.readBatch([QWCoalescedShardReader.ReadRequest(slice: subSlice, dstPtr: stgPtr, dstOffset: 0)],
                                         shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                }
                let outOff = dstOffset + r0 * k * 2
                switch (slice.dtype, targetDtype) {
                case (.f32, .bf16):
                    try encoder.castF32ToBF16(name: slice.name, src: stg, srcOffset: 0, dst: dstBuf, dstOffset: outOff, count: cnt * k)
                case (.f16, .bf16):
                    try encoder.castF16ToBF16(name: slice.name, src: stg, srcOffset: 0, dst: dstBuf, dstOffset: outOff, count: cnt * k)
                case (.bf16, .f16):
                    try encoder.castBF16ToF16(name: slice.name, src: stg, srcOffset: 0, dst: dstBuf, dstOffset: outOff, count: cnt * k)
                case (.f32, .f16):
                    let srcF = stg.contents().assumingMemoryBound(to: Float.self)
                    let dstH = dstBuf.contents().advanced(by: outOff).assumingMemoryBound(to: UInt16.self)
                    try withExtendedLifetime((stg, dstBuf)) {
                        for i in 0..<(cnt * k) {
                            let v = srcF[i]
                            guard v.isFinite, abs(v) <= 65504.0 else {
                                throw QWStreamingSourceError.invalidLayout(name: slice.name, reason: "F32->F16 range/NaN error")
                            }
                            dstH[i] = Float16(v).bitPattern
                        }
                    }
                default:
                    throw QWStreamingSourceError.unsupportedDtype(name: slice.name, dtype: targetDtype)
                }
            }
            r0 += cnt
        }
        return rows
    }

    private func dequantQuantMatrix(
        slice: QWHFSafeTensorsIndex.TensorSlice, kind: RawQuantKind, rows: Int, k: Int,
        outIsF16: Bool, dstBuf: any MTLBuffer, dstOffset: Int, hal: QWHal
    ) throws {
        switch kind {
        case .fp8B128(let sInv):
            let sCode: UInt32 = (sInv.dtype == .bf16) ? 1 : (sInv.dtype == .f16 ? 2 : 0)
            let bN = index.fp8BlockN, bK = index.fp8BlockK
            let sCols = (k + bK - 1) / bK, sElemB = sInv.dtype.bitSize / 8
            let maxBlockRows = max(1, (Self.maxStagingBytes - 65536) / max(1, bN * k + sCols * sElemB))
            let chunkRows = min(rows, maxBlockRows * bN)
            var r0 = 0
            while r0 < rows {
                let cnt = min(chunkRows, rows - r0)
                let wLen = cnt * k, sRow0 = r0 / bN, sRowCnt = (cnt + bN - 1) / bN, sLen = sRowCnt * sCols * sElemB
                let scOff = qwAlignUp(wLen, 16)
                let wSub = QWHFSafeTensorsIndex.TensorSlice(name: slice.name, shardIndex: slice.shardIndex, dtype: slice.dtype,
                                                            shape: [cnt, k], fileOffset: slice.fileOffset + r0 * k, byteLength: wLen)
                let sSub = QWHFSafeTensorsIndex.TensorSlice(name: sInv.name, shardIndex: sInv.shardIndex, dtype: sInv.dtype,
                                                            shape: [sRowCnt, sCols], fileOffset: sInv.fileOffset + sRow0 * sCols * sElemB, byteLength: sLen)
                try withStagingBuffer(minBytes: scOff + sLen, hal: hal) { stg in
                    let p = stg.contents()
                    try withExtendedLifetime(stg) {
                        if r0 == 0 && cnt == rows { try readSlices([(slice, p, 0), (sInv, p, scOff)]) }
                        else {
                            try reader.readBatch([.init(slice: wSub, dstPtr: p, dstOffset: 0), .init(slice: sSub, dstPtr: p, dstOffset: scOff)],
                                                 shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                        }
                    }
                    try encoder.dequantFP8B128(name: slice.name, src: stg, srcOffset: 0, scaleInv: stg, scaleOffset: scOff,
                                               dst: dstBuf, dstOffset: dstOffset + r0 * k * 2, slices: 1, n: cnt, k: k,
                                               blockN: bN, blockK: bK, scaleDtype: sCode, outIsF16: outIsF16)
                }
                r0 += cnt
            }
        case .mxfp4G32(let sInv):
            let wRowB = slice.byteLength / max(1, rows), scRowB = sInv.byteLength / max(1, rows)
            let chunkRows = max(1, min(rows, (Self.maxStagingBytes - 65536) / max(1, wRowB + scRowB)))
            var r0 = 0
            while r0 < rows {
                let cnt = min(chunkRows, rows - r0)
                let wLen = cnt * wRowB, scLen = cnt * scRowB, scOff = qwAlignUp(wLen, 16)
                try withStagingBuffer(minBytes: scOff + scLen, hal: hal) { stg in
                    let p = stg.contents()
                    try withExtendedLifetime(stg) {
                        if r0 == 0 && cnt == rows { try readSlices([(slice, p, 0), (sInv, p, scOff)]) }
                        else {
                            try reader.readBatch([
                                .init(shardIndex: slice.shardIndex, fileOffset: slice.fileOffset + r0 * wRowB, byteLength: wLen, dstPtr: p, dstOffset: 0),
                                .init(shardIndex: sInv.shardIndex, fileOffset: sInv.fileOffset + r0 * scRowB, byteLength: scLen, dstPtr: p, dstOffset: scOff),
                            ], shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                        }
                    }
                    try encoder.dequantMXFP4G32(name: slice.name, weights: stg, wOffset: 0, scales: stg, scOffset: scOff,
                                                dst: dstBuf, dstOffset: dstOffset + r0 * k * 2, rows: cnt, k: k, outIsF16: outIsF16)
                }
                r0 += cnt
            }
        case .mxfp8G32(let sc):
            let wRowB = slice.byteLength / max(1, rows), scRowB = sc.byteLength / max(1, rows)
            let chunkRows = max(1, min(rows, (Self.maxStagingBytes - 65536) / max(1, wRowB + scRowB)))
            var r0 = 0
            while r0 < rows {
                let cnt = min(chunkRows, rows - r0)
                let wLen = cnt * wRowB, scLen = cnt * scRowB, scOff = qwAlignUp(wLen, 16)
                try withStagingBuffer(minBytes: scOff + scLen, hal: hal) { stg in
                    let p = stg.contents()
                    try withExtendedLifetime(stg) {
                        if r0 == 0 && cnt == rows { try readSlices([(slice, p, 0), (sc, p, scOff)]) }
                        else {
                            try reader.readBatch([
                                .init(shardIndex: slice.shardIndex, fileOffset: slice.fileOffset + r0 * wRowB, byteLength: wLen, dstPtr: p, dstOffset: 0),
                                .init(shardIndex: sc.shardIndex, fileOffset: sc.fileOffset + r0 * scRowB, byteLength: scLen, dstPtr: p, dstOffset: scOff),
                            ], shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                        }
                    }
                    try encoder.dequantMXFP8G32(name: slice.name, weights: stg, wOffset: 0, scales: stg, scOffset: scOff,
                                                dst: dstBuf, dstOffset: dstOffset + r0 * k * 2, rows: cnt, k: k, outIsF16: outIsF16)
                }
                r0 += cnt
            }
        case .nvfp4G16(let sc, let s2, let amax, let denom):
            let s2Vals: [Float]? = try computeOptionalS2(s2: s2, amax: amax, denom: denom, name: slice.name, hal: hal)
            let s2Bytes = (s2Vals?.count ?? 0) * 4
            let wRowB = slice.byteLength / max(1, rows), scRowB = sc.byteLength / max(1, rows)
            let chunkRows = max(1, min(rows, (Self.maxStagingBytes - 65536 - s2Bytes) / max(1, wRowB + scRowB)))
            var r0 = 0
            while r0 < rows {
                let cnt = min(chunkRows, rows - r0)
                let wLen = cnt * wRowB, scLen = cnt * scRowB
                let scOff = qwAlignUp(wLen, 16), s2Off = qwAlignUp(scOff + scLen, 16)
                try withStagingBuffer(minBytes: s2Off + s2Bytes, hal: hal) { stg in
                    let p = stg.contents()
                    try withExtendedLifetime(stg) {
                        if r0 == 0 && cnt == rows { try readSlices([(slice, p, 0), (sc, p, scOff)]) }
                        else {
                            try reader.readBatch([
                                .init(shardIndex: slice.shardIndex, fileOffset: slice.fileOffset + r0 * wRowB, byteLength: wLen, dstPtr: p, dstOffset: 0),
                                .init(shardIndex: sc.shardIndex, fileOffset: sc.fileOffset + r0 * scRowB, byteLength: scLen, dstPtr: p, dstOffset: scOff),
                            ], shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                        }
                        if let vals = s2Vals, !vals.isEmpty {
                            vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                                if let b = raw.baseAddress { p.advanced(by: s2Off).copyMemory(from: b, byteCount: raw.count) }
                            }
                        }
                    }
                    try encoder.dequantNVFP4G16(name: slice.name, weights: stg, wOffset: 0, scales: stg, scOffset: scOff,
                                                scales2: s2Vals != nil ? stg : nil, s2Offset: s2Off,
                                                dst: dstBuf, dstOffset: dstOffset + r0 * k * 2, rows: cnt, k: k, outIsF16: outIsF16)
                }
                r0 += cnt
            }
        }
    }

    private func loadGDNDeinterleavedLinear(
        plans: [(String, QWHFTensorCanonicalizer.ResolvedPlan)], n: Int, k: Int,
        targetDtype: QWDType, into arena: QWSubArena, hal: QWHal
    ) throws -> QWWeightView {
        guard case let .gdnDeinterleavePart(qkvz, ba, _, qkH, vH, kD, vD, hid) = plans.first(where: {
            if case .gdnDeinterleavePart = $0.1 { return true }; return false
        })?.1 else { throw QWStreamingSourceError.invalidLayout(name: plans[0].0, reason: "missing GDN plan") }
        let qkvRows = 2 * qkH * kD + vH * vD, zRows = vH * vD
        let qkvB = qkvRows * hid * 2, zB = zRows * hid * 2, aB = vH * hid * 2
        let hasBA = (ba != nil)
        guard let srcQkvz = hal.device.makeBuffer(length: max(16, (qkvRows + zRows) * hid * 2), options: .storageModeShared),
              let srcBA = hal.device.makeBuffer(length: max(16, (hasBA ? 2 * vH : 1) * hid * 2), options: .storageModeShared),
              let outAll = hal.device.makeBuffer(length: qkvB + zB + 2 * aB, options: .storageModeShared) else {
            throw QWStreamingSourceError.invalidLayout(name: plans[0].0, reason: "GDN deinterleave alloc failed")
        }
        _ = try materializeMatrix2D(qkvz, k: hid, targetDtype: .bf16, dstBuf: srcQkvz, dstOffset: 0, hal: hal)
        if let ba { _ = try materializeMatrix2D(ba, k: hid, targetDtype: .bf16, dstBuf: srcBA, dstOffset: 0, hal: hal) }
        try encoder.deinterleaveGDNQkvzBABF16(
            name: plans[0].0, srcQkvz: srcQkvz, qkvzOffset: 0, srcBA: srcBA, baOffset: 0,
            dstQkv: outAll, qkvOffset: 0, dstZ: outAll, zOffset: qkvB,
            dstA: outAll, aOffset: qkvB + zB, dstB: outAll, bOffset: qkvB + zB + aB,
            qkHeads: qkH, vHeads: vH, kDim: kD, vDim: vD, hidden: hid, hasBA: hasBA)
        let dst = try arena.allocate(QWTensorShape([n * k], targetDtype))
        let dstBuf = dst.region.buffer, dstBase = dst.region.base + dst.offset
        var rowOff = 0
        for (name, plan) in plans {
            guard case let .gdnDeinterleavePart(_, _, part, _, _, _, _, _) = plan else {
                rowOff += try materializeLinearPlan(name: name, plan: plan, k: k, targetDtype: targetDtype,
                                                    dstBuf: dstBuf, dstOffset: dstBase + rowOff * k * 2, hal: hal)
                continue
            }
            let (sOff, rows): (Int, Int) = switch part {
            case .qkv: (0, qkvRows)
            case .z: (qkvB, zRows)
            case .a: (qkvB + zB, vH)
            case .b: (qkvB + zB + aB, vH)
            }
            if targetDtype == .f16 {
                try encoder.castBF16ToF16(name: name, src: outAll, srcOffset: sOff,
                                          dst: dstBuf, dstOffset: dstBase + rowOff * k * 2, count: rows * k)
            } else {
                let dPtr = dstBuf.contents().advanced(by: dstBase + rowOff * k * 2)
                let sPtr = outAll.contents().advanced(by: sOff)
                withExtendedLifetime((dstBuf, outAll)) { dPtr.copyMemory(from: sPtr, byteCount: rows * k * 2) }
            }
            rowOff += rows
        }
        guard rowOff == n, let view = QWWeightView(blocks: dst, n: n, k: k, containerKind: targetDtype == .f16 ? .f16 : .bf16) else {
            throw QWStreamingSourceError.invalidShape(name: plans[0].0, expected: "[\(n),\(k)]", actual: "[\(rowOff),\(k)]")
        }
        return view
    }
}
