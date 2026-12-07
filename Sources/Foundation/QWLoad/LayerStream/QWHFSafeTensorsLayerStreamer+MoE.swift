// QWHFSafeTensorsLayerStreamer+MoE.swift — MoE expert bank loading across Ink2, 2D, and 3D layouts.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWQuant

extension QWHFSafeTensorsLayerStreamer {
    public func loadMoEExpertBanks(
        layer: Int, gateUpNames: [String], upNames: [String]?, downNames: [String],
        experts: Int, intermediate: Int, inDim: Int, outDim: Int,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWStagedMoEBanks {
        guard experts > 0, intermediate > 0, inDim > 0, outDim > 0 else {
            throw QWStreamingSourceError.invalidShape(name: "layer.\(layer).moe", expected: "positive dims",
                                                      actual: "E=\(experts),I=\(intermediate),K=\(inDim),O=\(outDim)")
        }
        let separateUp = (upNames?.isEmpty == false)
        // 1. Raw HF Inkling-2 (`model.llm.layers.{l}.mlp.experts.w13_weight` / `w2_weight`).
        if !separateUp,
           let w13 = index.slice("model.llm.layers.\(layer).mlp.experts.w13_weight"),
           let w2 = index.slice("model.llm.layers.\(layer).mlp.experts.w2_weight") {
            return try loadInk2W13Experts(w13: w13, w2: w2, experts: experts, inter: intermediate,
                                          inDim: inDim, outDim: outDim, into: arena, hal: hal)
        }
        // 2. MLX Affine `switch_mlp` or fused 3D `experts.gate_up_proj`.
        if isMLXCheckpoint, let banks = try tryLoadMLXAffineExperts(
            layer: layer, gateUpNames: gateUpNames, upNames: upNames, downNames: downNames,
            experts: experts, inter: intermediate, inDim: inDim, outDim: outDim, into: arena, hal: hal) {
            return banks
        }
        // 3. MLX Inkling-2 NVFP4 / MXFP8 `switch_mlp.{gate_proj,up_proj,down_proj}`.
        if !separateUp, let banks = try tryLoadSwitchFPExperts(
            layer: layer, experts: experts, inter: intermediate, inDim: inDim, outDim: outDim, into: arena, hal: hal) {
            return banks
        }
        // 4. Explicit 2D per-expert lists or auto-discovered 2D per-expert `0..<E` tensors.
        if let lists = resolve2DExpertSlices(layer: layer, gateUpNames: gateUpNames, upNames: upNames,
                                             downNames: downNames, experts: experts) {
            return try load2DExpertBanks(lists: lists, separateUp: separateUp, experts: experts,
                                         inter: intermediate, inDim: inDim, outDim: outDim, into: arena, hal: hal)
        }
        // 5. 3D fused (`experts.gate_up_proj` + `experts.down_proj`) or separate 3D (`switch_mlp.*`).
        return try load3DExpertBanks(gateUpNames: gateUpNames, upNames: upNames, downNames: downNames,
                                     experts: experts, inter: intermediate, inDim: inDim, outDim: outDim,
                                     into: arena, hal: hal)
    }

    func hasAnyExpertLayout(layer l: Int) -> Bool {
        if index.has("model.llm.layers.\(l).mlp.experts.w13_weight") { return true }
        let tails = [
            "layers.\(l).mlp.experts.gate_up_proj",
            "layers.\(l).mlp.switch_mlp.gate_proj.weight",
            "layers.\(l).mlp.experts.0.gate_proj.weight",
            "layers.\(l).block_sparse_moe.experts.0.w1.weight",
        ]
        return tails.contains { QWHFTensorCanonicalizer.resolveDirect($0, index: index, descriptor: descriptor) != nil }
    }

    // MARK: - Topology 1: Inkling-2 Raw HF `w13_weight` / `w2_weight`

    private func loadInk2W13Experts(
        w13: QWHFSafeTensorsIndex.TensorSlice, w2: QWHFSafeTensorsIndex.TensorSlice,
        experts: Int, inter: Int, inDim: Int, outDim: Int, into arena: QWSubArena, hal: QWHal
    ) throws -> QWStagedMoEBanks {
        let w13Sc = index.slice(w13.name + "_scale"), w2Sc = index.slice(w2.name + "_scale")
        let w13Amax = index.slice(w13.name + "_amax"), w13Den = index.slice(w13.name + "_outer_scale_denominator")
        let w2Amax = index.slice(w2.name + "_amax"), w2Den = index.slice(w2.name + "_outer_scale_denominator")

        if let w13Sc, let w2Sc, let w13Amax, let w13Den, let w2Amax, let w2Den {
            let guWRow = inDim / 2, guScRow = inDim / 16
            let guW = try allocateRawBytes(experts * 2 * inter * guWRow, into: arena)
            let guSc = try allocateRawBytes(experts * 2 * inter * guScRow, into: arena)
            try stageAndSplitW13(srcW: w13, srcSc: w13Sc, dstW: guW, dstSc: guSc, experts: experts, inter: inter,
                                 wRowBytes: guWRow, scRowBytes: guScRow, validateE4M3: true, validateUE8M0: false, hal: hal)
            let guS2 = try allocateComputedS2(amax: w13Amax, denom: w13Den, experts: experts, into: arena, hal: hal)
            let dnW = try readSliceDirectIntoArena(w2, into: arena)
            let dnSc = try readSliceDirectIntoArena(w2Sc, into: arena)
            let dnScPtr = dnSc.region.pointer.advanced(by: dnSc.offset)
            try withExtendedLifetime(dnSc.region.buffer) { try Self.validateNoE4M3NaN(ptr: dnScPtr, count: w2Sc.byteLength, name: w2Sc.name) }
            let dnS2 = try allocateComputedS2(amax: w2Amax, denom: w2Den, experts: experts, into: arena, hal: hal)
            return QWStagedMoEBanks(
                gateUp: .nvfp4(QWNVFP4Bank(weights: QWFPBufferSlice(guW), scales: QWFPBufferSlice(guSc), scales2: QWFPBufferSlice(guS2),
                                           experts: experts, rowsPerExpert: 2 * inter, k: inDim, splitGateUpScales2: false)),
                up: nil,
                down: .nvfp4(QWNVFP4Bank(weights: QWFPBufferSlice(dnW), scales: QWFPBufferSlice(dnSc), scales2: QWFPBufferSlice(dnS2),
                                         experts: experts, rowsPerExpert: outDim, k: inter, splitGateUpScales2: false)))
        }
        if let w13Sc, let w2Sc {
            let guWRow = inDim, guScRow = inDim / 32
            let guW = try allocateRawBytes(experts * 2 * inter * guWRow, into: arena)
            let guSc = try allocateRawBytes(experts * 2 * inter * guScRow, into: arena)
            try stageAndSplitW13(srcW: w13, srcSc: w13Sc, dstW: guW, dstSc: guSc, experts: experts, inter: inter,
                                 wRowBytes: guWRow, scRowBytes: guScRow, validateE4M3: false, validateUE8M0: true, hal: hal)
            let dnW = try readSliceDirectIntoArena(w2, into: arena)
            let dnSc = try readSliceDirectIntoArena(w2Sc, into: arena)
            let dnScPtr = dnSc.region.pointer.advanced(by: dnSc.offset)
            try withExtendedLifetime(dnSc.region.buffer) { try Self.validateNoUE8M0NaN(ptr: dnScPtr, count: w2Sc.byteLength, name: w2Sc.name) }
            return QWStagedMoEBanks(
                gateUp: .mxfp8(QWMXFP8Bank(weights: QWFPBufferSlice(guW), scales: QWFPBufferSlice(guSc),
                                           experts: experts, rowsPerExpert: 2 * inter, k: inDim)),
                up: nil,
                down: .mxfp8(QWMXFP8Bank(weights: QWFPBufferSlice(dnW), scales: QWFPBufferSlice(dnSc),
                                         experts: experts, rowsPerExpert: outDim, k: inter)))
        }
        let guW = try arena.allocate(QWTensorShape([experts * 2 * inter * inDim], .bf16))
        try stageAndSplitW13(srcW: w13, srcSc: nil, dstW: guW, dstSc: nil, experts: experts, inter: inter,
                             wRowBytes: inDim * 2, scRowBytes: 0, validateE4M3: false, validateUE8M0: false, hal: hal)
        let dnW = try arena.allocate(QWTensorShape([experts * outDim * inter], .bf16))
        let dnPtr = dnW.region.pointer.advanced(by: dnW.offset)
        try withExtendedLifetime(dnW.region.buffer) { try readSlices([(w2, dnPtr, 0)]) }
        return QWStagedMoEBanks(
            gateUp: .bf16(QWBF16MoEBank(weights: guW, experts: experts, rowsPerExpert: 2 * inter, k: inDim)),
            up: nil,
            down: .bf16(QWBF16MoEBank(weights: dnW, experts: experts, rowsPerExpert: outDim, k: inter)))
    }

    private func stageAndSplitW13(
        srcW: QWHFSafeTensorsIndex.TensorSlice, srcSc: QWHFSafeTensorsIndex.TensorSlice?,
        dstW: QWTensorValue, dstSc: QWTensorValue?, experts: Int, inter: Int,
        wRowBytes: Int, scRowBytes: Int, validateE4M3: Bool, validateUE8M0: Bool, hal: QWHal
    ) throws {
        let expWBytes = 2 * inter * wRowBytes, expScBytes = 2 * inter * scRowBytes
        let chunkE = max(1, min(experts, (Self.maxStagingBytes - 65536) / max(1, expWBytes + expScBytes)))
        var e0 = 0
        while e0 < experts {
            let cnt = min(chunkE, experts - e0)
            let wLen = cnt * expWBytes, scLen = cnt * expScBytes, scOff = qwAlignUp(wLen, 16)
            let wSub = QWHFSafeTensorsIndex.TensorSlice(name: srcW.name, shardIndex: srcW.shardIndex, dtype: srcW.dtype,
                                                        shape: [cnt, 2 * inter, wRowBytes],
                                                        fileOffset: srcW.fileOffset + e0 * expWBytes, byteLength: wLen)
            try withStagingBuffer(minBytes: scOff + scLen, hal: hal) { stg in
                let p = stg.contents()
                try withExtendedLifetime(stg) {
                    if let srcSc, scLen > 0 {
                        let sSub = QWHFSafeTensorsIndex.TensorSlice(name: srcSc.name, shardIndex: srcSc.shardIndex, dtype: srcSc.dtype,
                                                                    shape: [cnt, 2 * inter, scRowBytes],
                                                                    fileOffset: srcSc.fileOffset + e0 * expScBytes, byteLength: scLen)
                        if e0 == 0 && cnt == experts { try readSlices([(srcW, p, 0), (srcSc, p, scOff)]) }
                        else {
                            try reader.readBatch([.init(slice: wSub, dstPtr: p, dstOffset: 0), .init(slice: sSub, dstPtr: p, dstOffset: scOff)],
                                                 shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                        }
                        if validateE4M3 { try Self.validateNoE4M3NaN(ptr: p.advanced(by: scOff), count: scLen, name: srcSc.name) }
                        if validateUE8M0 { try Self.validateNoUE8M0NaN(ptr: p.advanced(by: scOff), count: scLen, name: srcSc.name) }
                    } else if e0 == 0 && cnt == experts {
                        try readSlices([(srcW, p, 0)])
                    } else {
                        try reader.readBatch([.init(slice: wSub, dstPtr: p, dstOffset: 0)],
                                             shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                    }
                }
                let dWOff = dstW.region.base + dstW.offset + e0 * expWBytes
                let dScBuf = dstSc?.region.buffer ?? dstW.region.buffer
                let dScOff = dstSc.map { $0.region.base + $0.offset + e0 * expScBytes } ?? dWOff
                try encoder.splitW13Interleaved(
                    name: srcW.name, srcW: stg, srcWOffset: 0, srcSc: stg, srcScOffset: scLen > 0 ? scOff : 0,
                    dstGateW: dstW.region.buffer, gateWOffset: dWOff, dstUpW: dstW.region.buffer, upWOffset: dWOff,
                    dstGateSc: dScBuf, gateScOffset: dScOff, dstUpSc: dScBuf, upScOffset: dScOff,
                    experts: cnt, intermediate: inter, wRowBytes: wRowBytes, scRowBytes: scRowBytes,
                    dstExpertRows: 2 * inter, upRowBase: inter)
            }
            e0 += cnt
        }
    }

    // MARK: - Topologies 3, 4 & 5: Switch FP, 2D Per-Expert 0..<E, and 3D Fused Experts

    private func tryLoadSwitchFPExperts(
        layer l: Int, experts: Int, inter: Int, inDim: Int, outDim: Int, into arena: QWSubArena, hal: QWHal
    ) throws -> QWStagedMoEBanks? {
        let pfx = "layers.\(l).mlp.switch_mlp."
        guard let gW = QWHFTensorCanonicalizer.resolveDirect(pfx + "gate_proj.weight", index: index, descriptor: descriptor),
              let uW = QWHFTensorCanonicalizer.resolveDirect(pfx + "up_proj.weight", index: index, descriptor: descriptor),
              let dW = QWHFTensorCanonicalizer.resolveDirect(pfx + "down_proj.weight", index: index, descriptor: descriptor),
              let gSc = QWHFTensorCanonicalizer.resolveDirect(pfx + "gate_proj.scales", index: index, descriptor: descriptor),
              let uSc = QWHFTensorCanonicalizer.resolveDirect(pfx + "up_proj.scales", index: index, descriptor: descriptor),
              let dSc = QWHFTensorCanonicalizer.resolveDirect(pfx + "down_proj.scales", index: index, descriptor: descriptor),
              QWHFTensorCanonicalizer.resolveDirect(pfx + "gate_proj.biases", index: index, descriptor: descriptor) == nil else {
            return nil
        }
        let gS2 = QWHFTensorCanonicalizer.resolveDirect(pfx + "gate_proj.weight_scale_2", index: index, descriptor: descriptor)
        let uS2 = QWHFTensorCanonicalizer.resolveDirect(pfx + "up_proj.weight_scale_2", index: index, descriptor: descriptor)
        let dS2 = QWHFTensorCanonicalizer.resolveDirect(pfx + "down_proj.weight_scale_2", index: index, descriptor: descriptor)
        let guW = try interleave3DPairIntoArena(gate: gW, up: uW, experts: experts, into: arena)
        let guSc = try interleave3DPairIntoArena(gate: gSc, up: uSc, experts: experts, into: arena)
        let dnW = try readSliceDirectIntoArena(dW, into: arena)
        let dnSc = try readSliceDirectIntoArena(dSc, into: arena)
        let guScPtr = guSc.region.pointer.advanced(by: guSc.offset), dnScPtr = dnSc.region.pointer.advanced(by: dnSc.offset)
        let guScBytes = gSc.byteLength + uSc.byteLength
        if let gS2, let uS2, let dS2 {
            try withExtendedLifetime((guSc.region.buffer, dnSc.region.buffer)) {
                try Self.validateNoE4M3NaN(ptr: guScPtr, count: guScBytes, name: gSc.name)
                try Self.validateNoE4M3NaN(ptr: dnScPtr, count: dSc.byteLength, name: dSc.name)
            }
            let s2T = try arena.allocate(QWTensorShape([2 * experts], .f32))
            let s2P = s2T.region.pointer.advanced(by: s2T.offset)
            try withExtendedLifetime(s2T.region.buffer) { try readSlices([(gS2, s2P, 0), (uS2, s2P, experts * 4)]) }
            let dS2T = try readSliceDirectIntoArena(dS2, into: arena)
            return QWStagedMoEBanks(
                gateUp: .nvfp4(QWNVFP4Bank(weights: QWFPBufferSlice(guW), scales: QWFPBufferSlice(guSc), scales2: QWFPBufferSlice(s2T),
                                           experts: experts, rowsPerExpert: 2 * inter, k: inDim, splitGateUpScales2: true)),
                up: nil,
                down: .nvfp4(QWNVFP4Bank(weights: QWFPBufferSlice(dnW), scales: QWFPBufferSlice(dnSc), scales2: QWFPBufferSlice(dS2T),
                                         experts: experts, rowsPerExpert: outDim, k: inter, splitGateUpScales2: false)))
        }
        try withExtendedLifetime((guSc.region.buffer, dnSc.region.buffer)) {
            try Self.validateNoUE8M0NaN(ptr: guScPtr, count: guScBytes, name: gSc.name)
            try Self.validateNoUE8M0NaN(ptr: dnScPtr, count: dSc.byteLength, name: dSc.name)
        }
        _ = hal
        if gW.byteLength == experts * inter * (inDim / 2) {
            return QWStagedMoEBanks(
                gateUp: .mxfp4(QWMXFP4Bank(weights: QWFPBufferSlice(guW), scales: QWFPBufferSlice(guSc),
                                           experts: experts, rowsPerExpert: 2 * inter, k: inDim)),
                up: nil,
                down: .mxfp4(QWMXFP4Bank(weights: QWFPBufferSlice(dnW), scales: QWFPBufferSlice(dnSc),
                                         experts: experts, rowsPerExpert: outDim, k: inter)))
        }
        return QWStagedMoEBanks(
            gateUp: .mxfp8(QWMXFP8Bank(weights: QWFPBufferSlice(guW), scales: QWFPBufferSlice(guSc),
                                       experts: experts, rowsPerExpert: 2 * inter, k: inDim)),
            up: nil,
            down: .mxfp8(QWMXFP8Bank(weights: QWFPBufferSlice(dnW), scales: QWFPBufferSlice(dnSc),
                                     experts: experts, rowsPerExpert: outDim, k: inter)))
    }

    struct Expert2DLists {
        let gate: [QWHFSafeTensorsIndex.TensorSlice]
        let up: [QWHFSafeTensorsIndex.TensorSlice]
        let down: [QWHFSafeTensorsIndex.TensorSlice]
    }

    func resolve2DExpertSlices(
        layer l: Int, gateUpNames: [String], upNames: [String]?, downNames: [String], experts: Int
    ) -> Expert2DLists? {
        func resolveAll(_ list: [String]) -> [QWHFSafeTensorsIndex.TensorSlice]? {
            let out = list.compactMap { QWHFTensorCanonicalizer.resolveDirect($0, index: index, descriptor: descriptor) }
            return out.count == list.count ? out : nil
        }
        if gateUpNames.count == experts, let upNames, upNames.count == experts, downNames.count == experts,
           let g = resolveAll(gateUpNames), let u = resolveAll(upNames), let d = resolveAll(downNames) {
            return Expert2DLists(gate: g, up: u, down: d)
        }
        if gateUpNames.count == 2 * experts, downNames.count == experts,
           let gu = resolveAll(gateUpNames), let d = resolveAll(downNames) {
            let g = stride(from: 0, to: 2 * experts, by: 2).map { gu[$0] }
            let u = stride(from: 1, to: 2 * experts, by: 2).map { gu[$0] }
            return Expert2DLists(gate: g, up: u, down: d)
        }
        let patterns: [(String, String, String, String)] = [
            ("layers.\(l).mlp.experts.", ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"),
            ("layers.\(l).block_sparse_moe.experts.", ".w1.weight", ".w3.weight", ".w2.weight"),
        ]
        for (pfx, gk, uk, dk) in patterns {
            guard QWHFTensorCanonicalizer.resolveDirect("\(pfx)0\(gk)", index: index, descriptor: descriptor) != nil else { continue }
            var g: [QWHFSafeTensorsIndex.TensorSlice] = [], u: [QWHFSafeTensorsIndex.TensorSlice] = [], d: [QWHFSafeTensorsIndex.TensorSlice] = []
            for e in 0..<experts {
                guard let gs = QWHFTensorCanonicalizer.resolveDirect("\(pfx)\(e)\(gk)", index: index, descriptor: descriptor),
                      let us = QWHFTensorCanonicalizer.resolveDirect("\(pfx)\(e)\(uk)", index: index, descriptor: descriptor),
                      let ds = QWHFTensorCanonicalizer.resolveDirect("\(pfx)\(e)\(dk)", index: index, descriptor: descriptor) else { return nil }
                g.append(gs); u.append(us); d.append(ds)
            }
            return Expert2DLists(gate: g, up: u, down: d)
        }
        return nil
    }

    private func load2DExpertBanks(
        lists: Expert2DLists, separateUp: Bool, experts: Int, inter: Int, inDim: Int, outDim: Int,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWStagedMoEBanks {
        let dBank = try load2DBank(slices: lists.down, sliceRows: outDim, experts: experts,
                                   rowsPerExpert: outDim, k: inter, into: arena, hal: hal)
        if separateUp {
            let gBank = try load2DBank(slices: lists.gate, sliceRows: inter, experts: experts,
                                       rowsPerExpert: inter, k: inDim, into: arena, hal: hal)
            let uBank = try load2DBank(slices: lists.up, sliceRows: inter, experts: experts,
                                       rowsPerExpert: inter, k: inDim, into: arena, hal: hal)
            return QWStagedMoEBanks(gateUp: gBank, up: uBank, down: dBank)
        }
        let interleaved = zip(lists.gate, lists.up).flatMap { [$0.0, $0.1] }
        let guBank = try load2DBank(slices: interleaved, sliceRows: inter, experts: experts,
                                    rowsPerExpert: 2 * inter, k: inDim, into: arena, hal: hal)
        return QWStagedMoEBanks(gateUp: guBank, up: nil, down: dBank)
    }

    private func load2DBank(
        slices: [QWHFSafeTensorsIndex.TensorSlice], sliceRows: Int, experts: Int, rowsPerExpert: Int,
        k: Int, into arena: QWSubArena, hal: QWHal
    ) throws -> QWMoEExpertBank {
        switch detectQuantKind(for: slices[0]) {
        case .mxfp4G32:
            let (wT, scT) = try read2DPackedQuantIntoArena(slices: slices, isUE8M0: true, into: arena)
            return .mxfp4(QWMXFP4Bank(weights: QWFPBufferSlice(wT), scales: QWFPBufferSlice(scT),
                                      experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        case .mxfp8G32:
            let (wT, scT) = try read2DPackedQuantIntoArena(slices: slices, isUE8M0: true, into: arena)
            return .mxfp8(QWMXFP8Bank(weights: QWFPBufferSlice(wT), scales: QWFPBufferSlice(scT),
                                      experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        case .fp8B128:
            let bf16T = try dequant2DFP8IntoArena(slices: slices, sliceRows: sliceRows, k: k, into: arena, hal: hal)
            return .bf16(QWBF16MoEBank(weights: bf16T, experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        default:
            let bf16T = try load2DRawBF16IntoArena(slices: slices, sliceRows: sliceRows, k: k, into: arena, hal: hal)
            return .bf16(QWBF16MoEBank(weights: bf16T, experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        }
    }

    private func read2DPackedQuantIntoArena(
        slices: [QWHFSafeTensorsIndex.TensorSlice], isUE8M0: Bool, into arena: QWSubArena
    ) throws -> (QWTensorValue, QWTensorValue) {
        let scSlices = try slices.map { s -> QWHFSafeTensorsIndex.TensorSlice in
            guard let sc = index.slice(s.name + "_scale_inv") ?? index.slice(s.name + "_scale") else {
                throw QWStreamingSourceError.missingTensor(s.name + "_scale_inv")
            }
            return sc
        }
        let wTotal = slices.reduce(0) { $0 + $1.byteLength }, scTotal = scSlices.reduce(0) { $0 + $1.byteLength }
        let wT = try allocateRawBytes(wTotal, into: arena)
        let scT = try allocateRawBytes(scTotal, into: arena)
        let wPtr = wT.region.pointer.advanced(by: wT.offset), scPtr = scT.region.pointer.advanced(by: scT.offset)
        var reqs: [(QWHFSafeTensorsIndex.TensorSlice, UnsafeMutableRawPointer, Int)] = []
        reqs.reserveCapacity(slices.count * 2)
        var wOff = 0, scOff = 0
        for (w, sc) in zip(slices, scSlices) {
            reqs.append((w, wPtr, wOff)); wOff += w.byteLength
            reqs.append((sc, scPtr, scOff)); scOff += sc.byteLength
        }
        try withExtendedLifetime((wT.region.buffer, scT.region.buffer)) {
            try readSlices(reqs)
            if isUE8M0 { try Self.validateNoUE8M0NaN(ptr: scPtr, count: scTotal, name: scSlices[0].name) }
        }
        return (wT, scT)
    }

    private func dequant2DFP8IntoArena(
        slices: [QWHFSafeTensorsIndex.TensorSlice], sliceRows: Int, k: Int,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWTensorValue {
        let scSlices = try slices.map { s -> QWHFSafeTensorsIndex.TensorSlice in
            guard let sc = index.slice(s.name + "_scale_inv") else {
                throw QWStreamingSourceError.missingTensor(s.name + "_scale_inv")
            }
            return sc
        }
        let sCode: UInt32 = (scSlices[0].dtype == .bf16) ? 1 : (scSlices[0].dtype == .f16 ? 2 : 0)
        let dst = try arena.allocate(QWTensorShape([slices.count * sliceRows * k], .bf16))
        let perW = slices[0].byteLength, perSc = scSlices[0].byteLength
        let chunkS = max(1, min(slices.count, (Self.maxStagingBytes - 65536) / max(1, perW + perSc)))
        var i0 = 0
        while i0 < slices.count {
            let cnt = min(chunkS, slices.count - i0)
            let wBytes = cnt * perW, scOff = qwAlignUp(wBytes, 16), scBytes = cnt * perSc
            try withStagingBuffer(minBytes: scOff + scBytes, hal: hal) { stg in
                let p = stg.contents()
                var reqs: [(QWHFSafeTensorsIndex.TensorSlice, UnsafeMutableRawPointer, Int)] = []
                reqs.reserveCapacity(cnt * 2)
                for j in 0..<cnt {
                    reqs.append((slices[i0 + j], p, j * perW))
                    reqs.append((scSlices[i0 + j], p, scOff + j * perSc))
                }
                try withExtendedLifetime(stg) { try readSlices(reqs) }
                try encoder.dequantFP8B128(
                    name: slices[i0].name, src: stg, srcOffset: 0, scaleInv: stg, scaleOffset: scOff,
                    dst: dst.region.buffer, dstOffset: dst.region.base + dst.offset + i0 * sliceRows * k * 2,
                    slices: cnt, n: sliceRows, k: k, blockN: index.fp8BlockN, blockK: index.fp8BlockK,
                    scaleDtype: sCode, outIsF16: false)
            }
            i0 += cnt
        }
        return dst
    }

    private func load2DRawBF16IntoArena(
        slices: [QWHFSafeTensorsIndex.TensorSlice], sliceRows: Int, k: Int,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWTensorValue {
        let dst = try arena.allocate(QWTensorShape([slices.count * sliceRows * k], .bf16))
        if slices.allSatisfy({ $0.dtype == .bf16 }) {
            let ptr = dst.region.pointer.advanced(by: dst.offset), stride = sliceRows * k * 2
            let reqs = slices.enumerated().map { ($0.element, ptr, $0.offset * stride) }
            try withExtendedLifetime(dst.region.buffer) { try readSlices(reqs) }
            return dst
        }
        for (idx, s) in slices.enumerated() {
            _ = try materializeMatrix2D(s, k: k, targetDtype: .bf16, dstBuf: dst.region.buffer,
                                        dstOffset: dst.region.base + dst.offset + idx * sliceRows * k * 2, hal: hal)
        }
        return dst
    }

    private func load3DExpertBanks(
        gateUpNames: [String], upNames: [String]?, downNames: [String],
        experts: Int, inter: Int, inDim: Int, outDim: Int, into arena: QWSubArena, hal: QWHal
    ) throws -> QWStagedMoEBanks {
        let separateUp = (upNames?.isEmpty == false), guRows = separateUp ? inter : (2 * inter)
        guard let guS = QWHFTensorCanonicalizer.resolveDirect(gateUpNames[0], index: index, descriptor: descriptor) else {
            throw QWStreamingSourceError.missingTensor(gateUpNames[0])
        }
        guard let dnS = QWHFTensorCanonicalizer.resolveDirect(downNames[0], index: index, descriptor: descriptor) else {
            throw QWStreamingSourceError.missingTensor(downNames[0])
        }
        let guBank = try load3DSingleBank(guS, experts: experts, rowsPerExpert: guRows, k: inDim, into: arena, hal: hal)
        let upBank: QWMoEExpertBank? = try separateUp ? {
            guard let uS = QWHFTensorCanonicalizer.resolveDirect(upNames![0], index: index, descriptor: descriptor) else {
                throw QWStreamingSourceError.missingTensor(upNames![0])
            }
            return try load3DSingleBank(uS, experts: experts, rowsPerExpert: inter, k: inDim, into: arena, hal: hal)
        }() : nil
        let dnBank = try load3DSingleBank(dnS, experts: experts, rowsPerExpert: outDim, k: inter, into: arena, hal: hal)
        return QWStagedMoEBanks(gateUp: guBank, up: upBank, down: dnBank)
    }

    private func load3DSingleBank(
        _ slice: QWHFSafeTensorsIndex.TensorSlice, experts: Int, rowsPerExpert: Int, k: Int,
        into arena: QWSubArena, hal: QWHal
    ) throws -> QWMoEExpertBank {
        switch detectQuantKind(for: slice) {
        case .nvfp4G16(let sc, let s2, let amax, let denom):
            let wT = try readSliceDirectIntoArena(slice, into: arena)
            let scT = try readSliceDirectIntoArena(sc, into: arena)
            let scPtr = scT.region.pointer.advanced(by: scT.offset)
            try withExtendedLifetime(scT.region.buffer) { try Self.validateNoE4M3NaN(ptr: scPtr, count: sc.byteLength, name: sc.name) }
            let s2T: QWTensorValue
            if let s2 {
                s2T = try readSliceDirectIntoArena(s2, into: arena)
            } else if let amax, let denom {
                s2T = try allocateComputedS2(amax: amax, denom: denom, experts: experts, into: arena, hal: hal)
            } else {
                let ones = try arena.allocate(QWTensorShape([experts], .f32))
                let p = ones.region.pointer.advanced(by: ones.offset).assumingMemoryBound(to: Float.self)
                withExtendedLifetime(ones.region.buffer) { for e in 0..<experts { p[e] = 1.0 } }
                s2T = ones
            }
            return .nvfp4(QWNVFP4Bank(weights: QWFPBufferSlice(wT), scales: QWFPBufferSlice(scT), scales2: QWFPBufferSlice(s2T),
                                      experts: experts, rowsPerExpert: rowsPerExpert, k: k, splitGateUpScales2: false))
        case .mxfp4G32(let sInv):
            let wT = try readSliceDirectIntoArena(slice, into: arena)
            let scT = try readSliceDirectIntoArena(sInv, into: arena)
            let scPtr = scT.region.pointer.advanced(by: scT.offset)
            try withExtendedLifetime(scT.region.buffer) { try Self.validateNoUE8M0NaN(ptr: scPtr, count: sInv.byteLength, name: sInv.name) }
            return .mxfp4(QWMXFP4Bank(weights: QWFPBufferSlice(wT), scales: QWFPBufferSlice(scT),
                                      experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        case .mxfp8G32(let sc):
            let wT = try readSliceDirectIntoArena(slice, into: arena)
            let scT = try readSliceDirectIntoArena(sc, into: arena)
            let scPtr = scT.region.pointer.advanced(by: scT.offset)
            try withExtendedLifetime(scT.region.buffer) { try Self.validateNoUE8M0NaN(ptr: scPtr, count: sc.byteLength, name: sc.name) }
            return .mxfp8(QWMXFP8Bank(weights: QWFPBufferSlice(wT), scales: QWFPBufferSlice(scT),
                                      experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        case .fp8B128(let sInv):
            let sCode: UInt32 = (sInv.dtype == .bf16) ? 1 : (sInv.dtype == .f16 ? 2 : 0)
            let dst = try arena.allocate(QWTensorShape([experts * rowsPerExpert * k], .bf16))
            let perW = slice.byteLength / experts, perSc = sInv.byteLength / experts
            let chunkE = max(1, min(experts, (Self.maxStagingBytes - 65536) / max(1, perW + perSc)))
            var e0 = 0
            while e0 < experts {
                let cnt = min(chunkE, experts - e0)
                let wLen = cnt * perW, scLen = cnt * perSc, scOff = qwAlignUp(wLen, 16)
                try withStagingBuffer(minBytes: scOff + scLen, hal: hal) { stg in
                    let p = stg.contents()
                    try withExtendedLifetime(stg) {
                        if e0 == 0 && cnt == experts { try readSlices([(slice, p, 0), (sInv, p, scOff)]) }
                        else {
                            try reader.readBatch([
                                .init(shardIndex: slice.shardIndex, fileOffset: slice.fileOffset + e0 * perW, byteLength: wLen, dstPtr: p, dstOffset: 0),
                                .init(shardIndex: sInv.shardIndex, fileOffset: sInv.fileOffset + e0 * perSc, byteLength: scLen, dstPtr: p, dstOffset: scOff),
                            ], shardURLs: index.shardURLs, shardSizes: index.shardSizes)
                        }
                    }
                    try encoder.dequantFP8B128(
                        name: slice.name, src: stg, srcOffset: 0, scaleInv: stg, scaleOffset: scOff,
                        dst: dst.region.buffer, dstOffset: dst.region.base + dst.offset + e0 * rowsPerExpert * k * 2,
                        slices: cnt, n: rowsPerExpert, k: k, blockN: index.fp8BlockN, blockK: index.fp8BlockK,
                        scaleDtype: sCode, outIsF16: false)
                }
                e0 += cnt
            }
            return .bf16(QWBF16MoEBank(weights: dst, experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        default:
            let dst = try arena.allocate(QWTensorShape([experts * rowsPerExpert * k], .bf16))
            _ = try materializeMatrix2D(slice, k: k, targetDtype: .bf16, dstBuf: dst.region.buffer,
                                        dstOffset: dst.region.base + dst.offset, hal: hal)
            return .bf16(QWBF16MoEBank(weights: dst, experts: experts, rowsPerExpert: rowsPerExpert, k: k))
        }
    }
}
