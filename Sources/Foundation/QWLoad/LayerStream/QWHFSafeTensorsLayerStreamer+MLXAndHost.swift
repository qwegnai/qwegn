// QWHFSafeTensorsLayerStreamer+MLXAndHost.swift — MLX8 affine repacking and host transform helpers.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWQuant

extension QWHFSafeTensorsLayerStreamer {
    // MARK: - MLX Affine (`qwegn_gym` `mlx8_dir`)

    private struct MLXAffineSpec {
        let weight: QWHFSafeTensorsIndex.TensorSlice
        let scales: QWHFSafeTensorsIndex.TensorSlice
        let biases: QWHFSafeTensorsIndex.TensorSlice
        let rows: Int, cols: Int, bits: Int, group: Int, groups: Int, scaleDType: UInt32
    }

    private func mlxAffineSpec(for slice: QWHFSafeTensorsIndex.TensorSlice, rows: Int, cols: Int) -> MLXAffineSpec? {
        guard slice.dtype == .u32, slice.name.hasSuffix(".weight") else { return nil }
        let stem = String(slice.name.dropLast(".weight".count))
        guard let sc = index.slice(stem + ".scales"), let bi = index.slice(stem + ".biases"),
              sc.dtype == bi.dtype, let sElems = sc.elementCount, sElems == bi.elementCount,
              rows > 0, cols > 0, sElems % rows == 0 else { return nil }
        let groups = sElems / rows
        guard groups > 0, cols % groups == 0 else { return nil }
        let group = cols / groups, packedCols = slice.shape.last ?? 0
        guard packedCols > 0, (packedCols * 32) % cols == 0 else { return nil }
        let bits = (packedCols * 32) / cols
        guard QWAQBlock.isSupported(bits: bits, group: group) else { return nil }
        let dt: UInt32
        switch sc.dtype { case .bf16: dt = 0; case .f16: dt = 1; default: return nil }
        return MLXAffineSpec(weight: slice, scales: sc, biases: bi, rows: rows, cols: cols,
                             bits: bits, group: group, groups: groups, scaleDType: dt)
    }

    func tryLoadMLXAffineLinear(
        plans: [(String, QWHFTensorCanonicalizer.ResolvedPlan)], n: Int, k: Int,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWWeightView? {
        var slices: [QWHFSafeTensorsIndex.TensorSlice] = []
        for (_, plan) in plans {
            switch plan {
            case .direct(let s): slices.append(s)
            case .concat(let list): slices.append(contentsOf: list)
            default: return nil
            }
        }
        var specs: [MLXAffineSpec] = [], totalRows = 0
        for s in slices {
            let r = s.shape.dropLast().reduce(1, *)
            guard let sp = mlxAffineSpec(for: s, rows: r, cols: k) else { return nil }
            specs.append(sp); totalRows += r
        }
        guard totalRows == n, let first = specs.first,
              specs.allSatisfy({ $0.bits == first.bits && $0.group == first.group }) else { return nil }
        let rowB = QWAQBlock.rowBytes(bits: first.bits, group: first.group, k: k)
        let dst = try arena.allocate(QWTensorShape([(n * rowB) / 2], .f16))
        var rowOff = 0
        for sp in specs {
            try repackMLXAffineInto(sp, dstBuf: dst.region.buffer,
                                    dstByteOffset: dst.region.base + dst.offset + rowOff * rowB, hal: hal)
            rowOff += sp.rows
        }
        return QWWeightView(blocks: dst, n: n, k: k, containerKind: .nativeAffine(bits: first.bits, group: first.group))
    }

    func tryLoadMLXAffineExperts(
        layer l: Int, gateUpNames: [String], upNames: [String]?, downNames: [String],
        experts: Int, inter: Int, inDim: Int, outDim: Int, into arena: QWSubArena, hal: QWHal
    ) throws -> QWStagedMoEBanks? {
        let separateUp = (upNames?.isEmpty == false)
        let guFused = gateUpNames.count == 1 ? QWHFTensorCanonicalizer.resolveDirect(gateUpNames[0], index: index, descriptor: descriptor) : nil
        let dnSlice = downNames.count == 1 ? QWHFTensorCanonicalizer.resolveDirect(downNames[0], index: index, descriptor: descriptor) : nil
        if !separateUp, let guS = guFused, let dnS = dnSlice,
           let guSp = mlxAffineSpec(for: guS, rows: experts * 2 * inter, cols: inDim),
           let dnSp = mlxAffineSpec(for: dnS, rows: experts * outDim, cols: inter) {
            let guT = try arena.allocate(QWTensorShape([(experts * 2 * inter * QWAQBlock.rowBytes(bits: guSp.bits, group: guSp.group, k: inDim)) / 2], .f16))
            let dnT = try arena.allocate(QWTensorShape([(experts * outDim * QWAQBlock.rowBytes(bits: dnSp.bits, group: dnSp.group, k: inter)) / 2], .f16))
            try repackMLXAffineInto(guSp, dstBuf: guT.region.buffer, dstByteOffset: guT.region.base + guT.offset, hal: hal)
            try repackMLXAffineInto(dnSp, dstBuf: dnT.region.buffer, dstByteOffset: dnT.region.base + dnT.offset, hal: hal)
            guard let guV = QWWeightView(blocks: guT, n: experts * 2 * inter, k: inDim, containerKind: .nativeAffine(bits: guSp.bits, group: guSp.group)),
                  let dnV = QWWeightView(blocks: dnT, n: experts * outDim, k: inter, containerKind: .nativeAffine(bits: dnSp.bits, group: dnSp.group)) else { return nil }
            return QWStagedMoEBanks(gateUp: .weightView(guV), up: nil, down: .weightView(dnV))
        }
        if let lists = resolve2DExpertSlices(layer: l, gateUpNames: gateUpNames, upNames: upNames,
                                             downNames: downNames, experts: experts),
           let gSpecs = resolve2DMLXSpecs(lists.gate, rows: inter, cols: inDim),
           let uSpecs = resolve2DMLXSpecs(lists.up, rows: inter, cols: inDim),
           let dSpecs = resolve2DMLXSpecs(lists.down, rows: outDim, cols: inter) {
            let g0 = gSpecs[0], d0 = dSpecs[0]
            let guRowB = QWAQBlock.rowBytes(bits: g0.bits, group: g0.group, k: inDim)
            let dnRowB = QWAQBlock.rowBytes(bits: d0.bits, group: d0.group, k: inter)
            let guT = try arena.allocate(QWTensorShape([(experts * 2 * inter * guRowB) / 2], .f16))
            let dnT = try arena.allocate(QWTensorShape([(experts * outDim * dnRowB) / 2], .f16))
            for e in 0..<experts {
                let gOff = guT.region.base + guT.offset + (e * 2 * inter) * guRowB
                let uOff = gOff + inter * guRowB
                try repackMLXAffineInto(gSpecs[e], dstBuf: guT.region.buffer, dstByteOffset: gOff, hal: hal)
                try repackMLXAffineInto(uSpecs[e], dstBuf: guT.region.buffer, dstByteOffset: uOff, hal: hal)
                try repackMLXAffineInto(dSpecs[e], dstBuf: dnT.region.buffer,
                                        dstByteOffset: dnT.region.base + dnT.offset + e * outDim * dnRowB, hal: hal)
            }
            guard let guV = QWWeightView(blocks: guT, n: experts * 2 * inter, k: inDim, containerKind: .nativeAffine(bits: g0.bits, group: g0.group)),
                  let dnV = QWWeightView(blocks: dnT, n: experts * outDim, k: inter, containerKind: .nativeAffine(bits: d0.bits, group: d0.group)) else { return nil }
            return QWStagedMoEBanks(gateUp: .weightView(guV), up: nil, down: .weightView(dnV))
        }
        let gS = (separateUp ? QWHFTensorCanonicalizer.resolveDirect(gateUpNames[0], index: index, descriptor: descriptor) : nil)
            ?? QWHFTensorCanonicalizer.resolveDirect("layers.\(l).mlp.switch_mlp.gate_proj.weight", index: index, descriptor: descriptor)
        let uS = (separateUp ? QWHFTensorCanonicalizer.resolveDirect(upNames![0], index: index, descriptor: descriptor) : nil)
            ?? QWHFTensorCanonicalizer.resolveDirect("layers.\(l).mlp.switch_mlp.up_proj.weight", index: index, descriptor: descriptor)
        let dS = dnSlice ?? QWHFTensorCanonicalizer.resolveDirect("layers.\(l).mlp.switch_mlp.down_proj.weight", index: index, descriptor: descriptor)
        guard let gS, let uS, let dS,
              let gSp = mlxAffineSpec(for: gS, rows: experts * inter, cols: inDim),
              let uSp = mlxAffineSpec(for: uS, rows: experts * inter, cols: inDim),
              let dSp = mlxAffineSpec(for: dS, rows: experts * outDim, cols: inter),
              gSp.bits == uSp.bits, gSp.group == uSp.group, gSp.scaleDType == uSp.scaleDType else { return nil }

        let dnRowB = QWAQBlock.rowBytes(bits: dSp.bits, group: dSp.group, k: inter)
        let dnT = try arena.allocate(QWTensorShape([(experts * outDim * dnRowB) / 2], .f16))
        try repackMLXAffineInto(dSp, dstBuf: dnT.region.buffer, dstByteOffset: dnT.region.base + dnT.offset, hal: hal)
        guard let dnV = QWWeightView(blocks: dnT, n: experts * outDim, k: inter, containerKind: .nativeAffine(bits: dSp.bits, group: dSp.group)) else { return nil }
        let guRowB = QWAQBlock.rowBytes(bits: gSp.bits, group: gSp.group, k: inDim)
        if separateUp {
            let gT = try arena.allocate(QWTensorShape([(experts * inter * guRowB) / 2], .f16))
            let uT = try arena.allocate(QWTensorShape([(experts * inter * guRowB) / 2], .f16))
            try repackMLXAffineInto(gSp, dstBuf: gT.region.buffer, dstByteOffset: gT.region.base + gT.offset, hal: hal)
            try repackMLXAffineInto(uSp, dstBuf: uT.region.buffer, dstByteOffset: uT.region.base + uT.offset, hal: hal)
            guard let gV = QWWeightView(blocks: gT, n: experts * inter, k: inDim, containerKind: .nativeAffine(bits: gSp.bits, group: gSp.group)),
                  let uV = QWWeightView(blocks: uT, n: experts * inter, k: inDim, containerKind: .nativeAffine(bits: uSp.bits, group: uSp.group)) else { return nil }
            return QWStagedMoEBanks(gateUp: .weightView(gV), up: .weightView(uV), down: .weightView(dnV))
        }
        let guT = try arena.allocate(QWTensorShape([(experts * 2 * inter * guRowB) / 2], .f16))
        try repackMLXAffineSwitchGateUpInto(gate: gSp, up: uSp, experts: experts, inter: inter,
                                            dstBuf: guT.region.buffer, dstByteOffset: guT.region.base + guT.offset, hal: hal)
        guard let guV = QWWeightView(blocks: guT, n: experts * 2 * inter, k: inDim, containerKind: .nativeAffine(bits: gSp.bits, group: gSp.group)) else { return nil }
        return QWStagedMoEBanks(gateUp: .weightView(guV), up: nil, down: .weightView(dnV))
    }

    private func resolve2DMLXSpecs(_ slices: [QWHFSafeTensorsIndex.TensorSlice], rows: Int, cols: Int) -> [MLXAffineSpec]? {
        var specs: [MLXAffineSpec] = []
        specs.reserveCapacity(slices.count)
        for s in slices {
            guard let sp = mlxAffineSpec(for: s, rows: rows, cols: cols) else { return nil }
            specs.append(sp)
        }
        guard let first = specs.first,
              specs.allSatisfy({ $0.bits == first.bits && $0.group == first.group }) else { return nil }
        return specs
    }

    private func repackMLXAffineInto(_ sp: MLXAffineSpec, dstBuf: any MTLBuffer, dstByteOffset: Int, hal: QWHal) throws {
        let pso = try hal.pipeline("qwg_repack_mlx_affine_to_aq_m5")
        guard let flags = hal.device.makeBuffer(length: 16, options: .storageModeShared) else {
            throw QWAQRepacker.RepackError.deviceUnavailable(reason: "flags alloc failed")
        }
        let wRowB = sp.weight.byteLength / sp.rows, sbRowB = sp.scales.byteLength / sp.rows
        let dstRowB = QWAQBlock.rowBytes(bits: sp.bits, group: sp.group, k: sp.cols)
        let chunkRows = max(1, min(sp.rows, (Self.maxStagingBytes - 65536) / max(1, wRowB + 2 * sbRowB)))
        var r0 = 0
        while r0 < sp.rows {
            let cnt = min(chunkRows, sp.rows - r0)
            let wLen = cnt * wRowB, sbLen = cnt * sbRowB
            let scOff = qwAlignUp(wLen, 16), biOff = qwAlignUp(scOff + sbLen, 16)
            try withStagingBuffer(minBytes: biOff + sbLen, hal: hal) { stg in
                let p = stg.contents()
                try withExtendedLifetime(stg) {
                    if r0 == 0 && cnt == sp.rows {
                        try readSlices([(sp.weight, p, 0), (sp.scales, p, scOff), (sp.biases, p, biOff)])
                    } else {
                        try reader.readBatch([
                            .init(shardIndex: sp.weight.shardIndex, fileOffset: sp.weight.fileOffset + r0 * wRowB, byteLength: wLen, dstPtr: p, dstOffset: 0),
                            .init(shardIndex: sp.scales.shardIndex, fileOffset: sp.scales.fileOffset + r0 * sbRowB, byteLength: sbLen, dstPtr: p, dstOffset: scOff),
                            .init(shardIndex: sp.biases.shardIndex, fileOffset: sp.biases.fileOffset + r0 * sbRowB, byteLength: sbLen, dstPtr: p, dstOffset: biOff),
                        ], shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                    }
                }
                let flagPtr = flags.contents()
                try withExtendedLifetime(flags) {
                    flagPtr.storeBytes(of: UInt32(0), as: UInt32.self)
                    var rowsU = UInt32(cnt), colsU = UInt32(sp.cols), bitsU = UInt32(sp.bits), grpU = UInt32(sp.group), dtU = sp.scaleDType
                    guard let (cb, enc) = hal.begin() else { throw QWAQRepacker.RepackError.deviceUnavailable(reason: "no cb") }
                    enc.setComputePipelineState(pso)
                    enc.setBuffer(stg, offset: 0, index: 0); enc.setBuffer(stg, offset: scOff, index: 1); enc.setBuffer(stg, offset: biOff, index: 2)
                    enc.setBuffer(dstBuf, offset: dstByteOffset + r0 * dstRowB, index: 3)
                    enc.setBytes(&rowsU, length: 4, index: 4); enc.setBytes(&colsU, length: 4, index: 5)
                    enc.setBytes(&bitsU, length: 4, index: 6); enc.setBytes(&grpU, length: 4, index: 7); enc.setBytes(&dtU, length: 4, index: 8)
                    enc.setBuffer(flags, offset: 0, index: 9)
                    let tgs = min(1024, max(1, (cnt * sp.groups + 255) / 256))
                    enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    if let err = cb.error { throw QWAQRepacker.RepackError.repackFailed(name: sp.weight.name, message: err.localizedDescription) }
                    let refused = flagPtr.load(as: UInt32.self)
                    guard refused == 0 else { throw QWAQRepacker.RepackError.headersNotExact(name: sp.weight.name, count: Int(refused)) }
                }
            }
            r0 += cnt
        }
    }

    private func repackMLXAffineSwitchGateUpInto(
        gate: MLXAffineSpec, up: MLXAffineSpec, experts: Int, inter: Int,
        dstBuf: any MTLBuffer, dstByteOffset: Int, hal: QWHal
    ) throws {
        let pso = try hal.pipeline("qwg_repack_mlx_affine_switch_gate_up_to_aq_m5")
        guard let flags = hal.device.makeBuffer(length: 16, options: .storageModeShared) else {
            throw QWAQRepacker.RepackError.deviceUnavailable(reason: "flags alloc failed")
        }
        let expW = gate.weight.byteLength / experts, expSB = gate.scales.byteLength / experts
        let dstExpB = 2 * inter * QWAQBlock.rowBytes(bits: gate.bits, group: gate.group, k: gate.cols)
        let chunkE = max(1, min(experts, (Self.maxStagingBytes - 65536) / max(1, 2 * (expW + 2 * expSB))))
        var e0 = 0
        while e0 < experts {
            let cnt = min(chunkE, experts - e0)
            let wLen = cnt * expW, sbLen = cnt * expSB
            let o1 = qwAlignUp(wLen, 16), o2 = qwAlignUp(o1 + sbLen, 16), o3 = qwAlignUp(o2 + sbLen, 16)
            let o4 = qwAlignUp(o3 + wLen, 16), o5 = qwAlignUp(o4 + sbLen, 16)
            try withStagingBuffer(minBytes: o5 + sbLen, hal: hal) { stg in
                let p = stg.contents()
                try withExtendedLifetime(stg) {
                    try reader.readBatch([
                        .init(shardIndex: gate.weight.shardIndex, fileOffset: gate.weight.fileOffset + e0 * expW, byteLength: wLen, dstPtr: p, dstOffset: 0),
                        .init(shardIndex: gate.scales.shardIndex, fileOffset: gate.scales.fileOffset + e0 * expSB, byteLength: sbLen, dstPtr: p, dstOffset: o1),
                        .init(shardIndex: gate.biases.shardIndex, fileOffset: gate.biases.fileOffset + e0 * expSB, byteLength: sbLen, dstPtr: p, dstOffset: o2),
                        .init(shardIndex: up.weight.shardIndex, fileOffset: up.weight.fileOffset + e0 * expW, byteLength: wLen, dstPtr: p, dstOffset: o3),
                        .init(shardIndex: up.scales.shardIndex, fileOffset: up.scales.fileOffset + e0 * expSB, byteLength: sbLen, dstPtr: p, dstOffset: o4),
                        .init(shardIndex: up.biases.shardIndex, fileOffset: up.biases.fileOffset + e0 * expSB, byteLength: sbLen, dstPtr: p, dstOffset: o5),
                    ], shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                }
                let flagPtr = flags.contents()
                try withExtendedLifetime(flags) {
                    flagPtr.storeBytes(of: UInt32(0), as: UInt32.self)
                    var expU = UInt32(cnt), interU = UInt32(inter), colsU = UInt32(gate.cols)
                    var bitsU = UInt32(gate.bits), grpU = UInt32(gate.group), dtU = gate.scaleDType
                    guard let (cb, enc) = hal.begin() else { throw QWAQRepacker.RepackError.deviceUnavailable(reason: "no cb") }
                    enc.setComputePipelineState(pso)
                    enc.setBuffer(stg, offset: 0, index: 0); enc.setBuffer(stg, offset: o1, index: 1); enc.setBuffer(stg, offset: o2, index: 2)
                    enc.setBuffer(stg, offset: o3, index: 3); enc.setBuffer(stg, offset: o4, index: 4); enc.setBuffer(stg, offset: o5, index: 5)
                    enc.setBuffer(dstBuf, offset: dstByteOffset + e0 * dstExpB, index: 6)
                    enc.setBytes(&expU, length: 4, index: 7); enc.setBytes(&interU, length: 4, index: 8); enc.setBytes(&colsU, length: 4, index: 9)
                    enc.setBytes(&bitsU, length: 4, index: 10); enc.setBytes(&grpU, length: 4, index: 11); enc.setBytes(&dtU, length: 4, index: 12)
                    enc.setBuffer(flags, offset: 0, index: 13)
                    let tgs = min(1024, max(1, (2 * cnt * inter * gate.groups + 255) / 256))
                    enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    if let err = cb.error { throw QWAQRepacker.RepackError.repackFailed(name: gate.weight.name, message: err.localizedDescription) }
                    let refused = flagPtr.load(as: UInt32.self)
                    guard refused == 0 else { throw QWAQRepacker.RepackError.headersNotExact(name: gate.weight.name, count: Int(refused)) }
                }
            }
            e0 += cnt
        }
    }

    // MARK: - Arena Slice, S2 & Host Transform Helpers

    func allocateRawBytes(_ byteCount: Int, into arena: QWSubArena) throws -> QWTensorValue {
        try arena.allocate(QWTensorShape([max(1, (byteCount + 1) / 2)], .bf16))
    }

    func readSliceDirectIntoArena(_ slice: QWHFSafeTensorsIndex.TensorSlice, into arena: QWSubArena) throws -> QWTensorValue {
        let t = try allocateRawBytes(slice.byteLength, into: arena)
        let dst = t.region.pointer.advanced(by: t.offset)
        try withExtendedLifetime(t.region.buffer) { try readSlices([(slice, dst, 0)]) }
        return t
    }

    func interleave3DPairIntoArena(
        gate: QWHFSafeTensorsIndex.TensorSlice, up: QWHFSafeTensorsIndex.TensorSlice,
        experts: Int, into arena: QWSubArena
    ) throws -> QWTensorValue {
        let expB = gate.byteLength / experts
        let t = try allocateRawBytes(experts * 2 * expB, into: arena)
        let dst = t.region.pointer.advanced(by: t.offset)
        var reqs: [QWCoalescedShardReader.ReadRequest] = []
        reqs.reserveCapacity(experts * 2)
        for e in 0..<experts {
            reqs.append(.init(shardIndex: gate.shardIndex, fileOffset: gate.fileOffset + e * expB, byteLength: expB,
                              dstPtr: dst, dstOffset: e * 2 * expB))
            reqs.append(.init(shardIndex: up.shardIndex, fileOffset: up.fileOffset + e * expB, byteLength: expB,
                              dstPtr: dst, dstOffset: e * 2 * expB + expB))
        }
        try withExtendedLifetime(t.region.buffer) {
            try reader.readBatch(reqs, shardURLs: index.shardURLs, shardSizes: index.shardSizes)
        }
        return t
    }

    func allocateComputedS2(
        amax: QWHFSafeTensorsIndex.TensorSlice, denom: QWHFSafeTensorsIndex.TensorSlice,
        experts: Int, into arena: QWSubArena, hal: QWHal
    ) throws -> QWTensorValue {
        let aVals = try readSliceFloats(amax, hal: hal), dVals = try readSliceFloats(denom, hal: hal)
        guard !aVals.isEmpty, !dVals.isEmpty else {
            throw QWStreamingSourceError.invalidShape(name: amax.name, expected: "non-empty", actual: "0")
        }
        var s2 = [Float](repeating: 0, count: experts)
        for e in 0..<experts {
            let a = e < aVals.count ? aVals[e] : aVals[0], d = e < dVals.count ? dVals[e] : dVals[0]
            guard d != 0, a.isFinite, d.isFinite else {
                throw QWStreamingSourceError.invalidLayout(name: amax.name, reason: "invalid NVFP4 amax/denom")
            }
            let v = a / d
            guard v.isFinite else { throw QWStreamingSourceError.invalidLayout(name: amax.name, reason: "non-finite s2") }
            s2[e] = v
        }
        let t = try arena.allocate(QWTensorShape([experts], .f32))
        let dst = t.region.pointer.advanced(by: t.offset)
        withExtendedLifetime(t.region.buffer) {
            s2.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let b = raw.baseAddress { dst.copyMemory(from: b, byteCount: raw.count) }
            }
        }
        return t
    }

    func computeOptionalS2(
        s2: QWHFSafeTensorsIndex.TensorSlice?, amax: QWHFSafeTensorsIndex.TensorSlice?,
        denom: QWHFSafeTensorsIndex.TensorSlice?, name: String, hal: QWHal
    ) throws -> [Float]? {
        if let s2 { return try readSliceFloats(s2, hal: hal) }
        if let amax, let denom {
            let a = try readSliceFloats(amax, hal: hal), d = try readSliceFloats(denom, hal: hal)
            guard !a.isEmpty, !d.isEmpty else { return nil }
            return zip(a, d).map { av, dv in dv != 0 ? (av / dv) : Float.nan }
        }
        _ = name
        return nil
    }

    func tryDirectRawTensorCopy(
        plans: [(String, QWHFTensorCanonicalizer.ResolvedPlan)], dtype: QWDType, into arena: QWSubArena
    ) throws -> QWTensorValue? {
        var slices: [QWHFSafeTensorsIndex.TensorSlice] = []
        for (_, plan) in plans {
            switch plan {
            case .direct(let s): slices.append(s)
            case .concat(let list): slices.append(contentsOf: list)
            default: return nil
            }
        }
        let matchDType: QWSafeTensorsDType
        switch dtype {
        case .bf16: matchDType = .bf16
        case .f16: matchDType = .f16
        case .f32: matchDType = .f32
        case .i32: matchDType = .i32
        default: return nil
        }
        guard slices.allSatisfy({ $0.dtype == matchDType && detectQuantKind(for: $0) == nil }) else { return nil }
        let totalElems = slices.reduce(0) { $0 + ($1.elementCount ?? 0) }
        let dst = try arena.allocate(QWTensorShape([totalElems], dtype))
        let ptr = dst.region.pointer.advanced(by: dst.offset)
        var off = 0
        let reqs = slices.map { s -> (QWHFSafeTensorsIndex.TensorSlice, UnsafeMutableRawPointer, Int) in
            let item = (s, ptr, off); off += s.byteLength; return item
        }
        try withExtendedLifetime(dst.region.buffer) { try readSlices(reqs) }
        return dst
    }

    func loadInk2MessageQueriesBF16(
        cpq: QWHFSafeTensorsIndex.TensorSlice, cpkv: QWHFSafeTensorsIndex.TensorSlice, into arena: QWSubArena
    ) throws -> QWTensorValue {
        let qData = try readSliceData(cpq), kvData = try readSliceData(cpkv), n = cpq.shape.first ?? 0
        guard n > 0, n % 2 == 0, qData.count == kvData.count else {
            throw QWStreamingSourceError.invalidShape(name: cpq.name, expected: "even cross-pass shape", actual: "\(cpq.shape)")
        }
        let interleaved = QWHFTensorCanonicalizer.interleaveInk2MessageQueries(
            cpq: qData, cpkv: kvData, sliceCount: n, rowBytes: qData.count / n)
        let dst = try arena.allocate(QWTensorShape([interleaved.count / 2], .bf16))
        let ptr = dst.region.pointer.advanced(by: dst.offset)
        withExtendedLifetime(dst.region.buffer) {
            interleaved.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let b = raw.baseAddress { ptr.copyMemory(from: b, byteCount: raw.count) }
            }
        }
        return dst
    }

    func appendPlanFloats(
        name: String, plan: QWHFTensorCanonicalizer.ResolvedPlan, into out: inout [Float], hal: QWHal
    ) throws {
        switch plan {
        case .direct(let s): out.append(contentsOf: try readSliceFloats(s, hal: hal))
        case .concat(let list): for s in list { out.append(contentsOf: try readSliceFloats(s, hal: hal)) }
        case .zerosF32(let cnt): out.append(contentsOf: [Float](repeating: 0, count: cnt))
        case let .mhcBranchWeight(mp, aPre, aPost, aRes, streams, hidden, fixed):
            let raw = try readSliceFloats(mp, hal: hal)
            let p = try aPre.map { try readSliceFloats($0, hal: hal).first ?? 1.0 } ?? 1.0
            let q = try aPost.map { try readSliceFloats($0, hal: hal).first ?? 1.0 } ?? 1.0
            let r = try aRes.map { try readSliceFloats($0, hal: hal).first ?? 1.0 } ?? 1.0
            out.append(contentsOf: QWHFTensorCanonicalizer.foldMHCBranch(
                mappingProj: raw, projShape: mp.shape, alphaPre: p, alphaPost: q, alphaRes: r,
                streams: streams, hidden: hidden, fixedIdentity: fixed))
        case let .mhcContractWeight(fn, sc, streams, hidden):
            let raw = try readSliceFloats(fn, hal: hal)
            let scales = try sc.map { try readSliceFloats($0, hal: hal) } ?? [1.0]
            out.append(contentsOf: QWHFTensorCanonicalizer.foldMHCContract(
                fn: raw, fnShape: fn.shape, scales: scales, streams: streams, hidden: hidden))
        case let .vhaFold(u, v, qHeads):
            let rank = u.shape.count >= 2 ? u.shape[1] : (u.elementCount ?? 0) / max(1, qHeads)
            out.append(contentsOf: QWHFTensorCanonicalizer.foldVHAMix(
                u: try readSliceFloats(u, hal: hal), v: try readSliceFloats(v, hal: hal), qHeads: qHeads, rank: rank))
        case let .ink2MessageQueries(cpq, cpkv):
            let qData = try readSliceData(cpq), kvData = try readSliceData(cpkv), n = cpq.shape.first ?? 0
            let raw = QWHFTensorCanonicalizer.interleaveInk2MessageQueries(
                cpq: qData, cpkv: kvData, sliceCount: n, rowBytes: qData.count / max(1, n))
            Self.appendRawFloats(from: raw, dtype: cpq.dtype, into: &out)
        default:
            throw QWStreamingSourceError.invalidLayout(name: name, reason: "plan requires loadLinearView")
        }
    }

    func applyLinearTransform(
        _ transform: QWTensorTransform, name: String, dst: QWTensorValue,
        n: Int, k: Int, dtype: QWDType, hal: QWHal
    ) throws {
        switch transform.kind {
        case .none: return
        case let .deinterleaveMLAQ(qh, nopeD, ropeD):
            guard n == qh * (nopeD + ropeD), dtype == .bf16 else {
                throw QWStreamingSourceError.invalidShape(name: name, expected: "\(qh * (nopeD + ropeD)) bf16", actual: "\(n) \(dtype)")
            }
            guard let tmp = hal.device.makeBuffer(length: dst.bytes, options: .storageModeShared) else {
                throw QWStreamingSourceError.invalidLayout(name: name, reason: "deinterleave scratch alloc failed")
            }
            let srcP = dst.region.pointer.advanced(by: dst.offset), tmpP = tmp.contents()
            withExtendedLifetime((dst.region.buffer, tmp)) { tmpP.copyMemory(from: srcP, byteCount: dst.bytes) }
            let base = dst.region.base + dst.offset, nopeB = qh * nopeD * k * 2
            try encoder.deinterleaveMLAQBF16(name: name, src: tmp, srcOffset: 0,
                                             dstNope: dst.region.buffer, nopeOffset: base,
                                             dstRope: dst.region.buffer, ropeOffset: base + nopeB,
                                             qHeads: qh, nopeDim: nopeD, ropeDim: ropeD, inDim: k)
        case .addScalar(let d):
            let p = dst.region.pointer.advanced(by: dst.offset).assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime(dst.region.buffer) {
                for i in 0..<(n * k) {
                    let v = (dtype == .f16 ? Float(Float16(bitPattern: p[i])) : Float(bitPattern: UInt32(p[i]) << 16)) + d
                    p[i] = dtype == .f16 ? Float16(v).bitPattern : QWBF16.fromFloatRNE(v)
                }
            }
        case .scale(let f):
            let p = dst.region.pointer.advanced(by: dst.offset).assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime(dst.region.buffer) {
                for i in 0..<(n * k) {
                    let v = (dtype == .f16 ? Float(Float16(bitPattern: p[i])) : Float(bitPattern: UInt32(p[i]) << 16)) * f
                    p[i] = dtype == .f16 ? Float16(v).bitPattern : QWBF16.fromFloatRNE(v)
                }
            }
        default:
            throw QWStreamingSourceError.unsupportedTransform(name: name, transform: "\(transform.kind)")
        }
    }

    func applyHostTransform(_ transform: QWTensorTransform, to values: inout [Float], name: String) throws {
        switch transform.kind {
        case .none: return
        case .addScalar(let d): for i in values.indices { values[i] += d }
        case .scale(let f): for i in values.indices { values[i] *= f }
        case .fwht32Ortho: QWTensorTransform.applyFWHT32OrthoInPlace(&values)
        case .scaleThenFWHT32Ortho(let f):
            for i in values.indices { values[i] *= f }
            QWTensorTransform.applyFWHT32OrthoInPlace(&values)
        case let .transposeConv1D(ch, kern):
            guard values.count == ch * kern else {
                throw QWStreamingSourceError.invalidShape(name: name, expected: "\(ch)x\(kern)", actual: "\(values.count)")
            }
            var dst = [Float](repeating: 0, count: values.count)
            for c in 0..<ch { for j in 0..<kern { dst[j * ch + c] = values[c * kern + j] } }
            values = dst
        case let .deinterleaveMLAQ(qh, nopeD, ropeD):
            let hTot = nopeD + ropeD, inDim = (qh > 0 && hTot > 0) ? (values.count / (qh * hTot)) : 0
            guard qh > 0, inDim > 0, values.count == qh * hTot * inDim else {
                throw QWStreamingSourceError.invalidShape(name: name, expected: "\(qh)*\(hTot)*\(inDim)", actual: "\(values.count)")
            }
            var dst = [Float](repeating: 0, count: values.count)
            let ropeBase = qh * nopeD * inDim, nopeCnt = nopeD * inDim, ropeCnt = ropeD * inDim
            for h in 0..<qh {
                let s = h * hTot * inDim
                dst.replaceSubrange((h * nopeCnt)..<((h + 1) * nopeCnt), with: values[s..<(s + nopeCnt)])
                dst.replaceSubrange((ropeBase + h * ropeCnt)..<(ropeBase + (h + 1) * ropeCnt), with: values[(s + nopeCnt)..<(s + nopeCnt + ropeCnt)])
            }
            values = dst
        case .splitW13Interleaved:
            throw QWStreamingSourceError.unsupportedTransform(name: name, transform: "splitW13Interleaved")
        }
    }

    static func appendRawFloats(from data: Data, dtype: QWSafeTensorsDType, into out: inout [Float]) {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            switch dtype {
            case .f32: for i in 0..<(raw.count / 4) { out.append(Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)))) }
            case .f16: for i in 0..<(raw.count / 2) { out.append(Float(Float16(bitPattern: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))))) }
            case .bf16: for i in 0..<(raw.count / 2) { out.append(Float(bitPattern: UInt32(UInt16(littleEndian: base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))) << 16)) }
            case .i32: for i in 0..<(raw.count / 4) { out.append(Float(Int32(littleEndian: base.loadUnaligned(fromByteOffset: i * 4, as: Int32.self)))) }
            case .i64: for i in 0..<(raw.count / 8) { out.append(Float(Int64(littleEndian: base.loadUnaligned(fromByteOffset: i * 8, as: Int64.self)))) }
            default: break
            }
        }
    }

    static func writeCheckedFloats(_ values: [Float], as dtype: QWDType, into dst: UnsafeMutableRawPointer, name: String) throws {
        switch dtype {
        case .f32:
            for v in values where !v.isFinite {
                throw QWStreamingSourceError.invalidLayout(name: name, reason: "non-finite Float32 value")
            }
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let b = raw.baseAddress, raw.count > 0 { dst.copyMemory(from: b, byteCount: raw.count) }
            }
        case .bf16:
            let p = dst.assumingMemoryBound(to: UInt16.self)
            for i in values.indices {
                guard values[i].isFinite else { throw QWStreamingSourceError.invalidLayout(name: name, reason: "non-finite BF16 value") }
                p[i] = QWBF16.fromFloatRNE(values[i])
            }
        case .f16:
            let p = dst.assumingMemoryBound(to: UInt16.self)
            for i in values.indices {
                let v = values[i]
                guard v.isFinite, abs(v) <= 65504.0 else {
                    throw QWStreamingSourceError.invalidLayout(name: name, reason: "FP16 non-finite or >65504 overflow")
                }
                p[i] = Float16(v).bitPattern
            }
        case .i32:
            let p = dst.assumingMemoryBound(to: Int32.self)
            for i in values.indices { p[i] = Int32(values[i].rounded()) }
        default:
            throw QWStreamingSourceError.unsupportedDtype(name: name, dtype: dtype)
        }
    }

    static func validateNoUE8M0NaN(ptr: UnsafeRawPointer, count: Int, name: String) throws {
        if count > 0, Darwin.memchr(ptr, 0xFF, count) != nil {
            throw QWStreamingSourceError.invalidLayout(name: name, reason: "UE8M0 scale contains 0xFF NaN sentinel")
        }
    }

    static func validateNoE4M3NaN(ptr: UnsafeRawPointer, count: Int, name: String) throws {
        if count > 0, (Darwin.memchr(ptr, 0x7F, count) != nil || Darwin.memchr(ptr, 0xFF, count) != nil) {
            throw QWStreamingSourceError.invalidLayout(name: name, reason: "E4M3FN scale contains 0x7F/0xFF NaN sentinel")
        }
    }
}
