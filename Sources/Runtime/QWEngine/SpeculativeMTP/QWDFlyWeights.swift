// QWDFlyWeights.swift — Zero-copy QWP1 loader for DFly2.1 (`dfly.qwp`) and session index snapshots.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWLoad
import QWQuant

/// Per-session DFly2.1 index-share snapshots (`numLayers * blockSize * targetIndexTopK * 4` bytes).
final class QWDFlySessionSlot: @unchecked Sendable {
    let config: QWDFlyConfig
    let indexSnapshots: QWTensorValue
    let indexCounts: QWTensorValue
    let snapshotBytes: Int

    static func snapshotByteCount(config: QWDFlyConfig) -> Int {
        config.numLayers * config.blockSize * config.targetIndexTopK * MemoryLayout<Int32>.stride
    }

    init(device: any MTLDevice, config: QWDFlyConfig) throws {
        self.config = config
        let snapBytes = Self.snapshotByteCount(config: config)
        let cntBytes = config.numLayers * config.blockSize * MemoryLayout<Int32>.stride
        guard let snapBuf = device.makeBuffer(length: max(256, snapBytes), options: .storageModeShared),
              let cntBuf = device.makeBuffer(length: max(256, cntBytes), options: .storageModeShared) else {
            throw QWEngineDriverError.state("DFly2.1 session snapshot allocation failed (\(snapBytes) B)")
        }
        memset(snapBuf.contents(), 0, snapBytes)
        memset(cntBuf.contents(), 0, cntBytes)
        self.snapshotBytes = snapBytes
        self.indexSnapshots = QWTensorValue(
            region: QWMRegion(buffer: snapBuf, base: 0, length: snapBytes),
            offset: 0,
            shape: QWTensorShape([config.numLayers, config.blockSize, config.targetIndexTopK], .i32)
        )
        self.indexCounts = QWTensorValue(
            region: QWMRegion(buffer: cntBuf, base: 0, length: cntBytes),
            offset: 0,
            shape: QWTensorShape([config.numLayers, config.blockSize], .i32)
        )
    }

    func reset() {
        memset(indexSnapshots.region.pointer.advanced(by: indexSnapshots.offset), 0, indexSnapshots.bytes)
        memset(indexCounts.region.pointer.advanced(by: indexCounts.offset), 0, indexCounts.bytes)
    }

    func snapshotData() -> Data {
        let sPtr = indexSnapshots.region.pointer.advanced(by: indexSnapshots.offset)
        let cPtr = indexCounts.region.pointer.advanced(by: indexCounts.offset)
        var data = Data(capacity: indexSnapshots.bytes + indexCounts.bytes)
        data.append(sPtr.assumingMemoryBound(to: UInt8.self), count: indexSnapshots.bytes)
        data.append(cPtr.assumingMemoryBound(to: UInt8.self), count: indexCounts.bytes)
        return data
    }

    func restoreSnapshot(_ data: Data) -> Bool {
        let expected = indexSnapshots.bytes + indexCounts.bytes
        guard data.count == expected else { return false }
        let sDst = indexSnapshots.region.pointer.advanced(by: indexSnapshots.offset)
        let cDst = indexCounts.region.pointer.advanced(by: indexCounts.offset)
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            sDst.copyMemory(from: base, byteCount: indexSnapshots.bytes)
            cDst.copyMemory(from: base.advanced(by: indexSnapshots.bytes), byteCount: indexCounts.bytes)
        }
        return true
    }

    func layerSnapshotSlice(layer: Int, slot: Int = 0) -> QWTensorValue {
        let rowElems = config.targetIndexTopK
        let off = (layer * config.blockSize + slot) * rowElems * MemoryLayout<Int32>.stride
        return indexSnapshots.slice(byteOffset: off, count: (config.blockSize - slot) * rowElems, dtype: .i32)
    }

    func layerCountSlice(layer: Int, slot: Int = 0) -> QWTensorValue {
        let off = (layer * config.blockSize + slot) * MemoryLayout<Int32>.stride
        return indexCounts.slice(byteOffset: off, count: config.blockSize - slot, dtype: .i32)
    }
}

/// Zero-copy QWP1 weight store for DFly2.1 speculative drafter (`dfly.qwp`).
/// Norms are stored verbatim (`shift = 0`) so DFly kernels run with `hasUnitOffset: false`.
final class QWDFlyWeights: @unchecked Sendable {
    struct LayerWeights: Sendable {
        let ln1: QWTensorValue
        let ln2: QWTensorValue?
        let qAProj: QWWeightView
        let qANorm: QWTensorValue
        let qBProj: QWWeightView
        let kvAProj: QWWeightView?
        let kvANorm: QWTensorValue?
        let kvBProj: QWWeightView?
        let oProj: QWWeightView
        let linearGate: QWWeightView?
        let postProjNorm: QWTensorValue?
        let sinkParam: QWTensorValue?
        let mlpGate: QWWeightView?
        let mlpUp: QWWeightView?
        let mlpDown: QWWeightView?
        let mlpPostFC2Norm: QWTensorValue?
    }

    struct LogitCorrectionWeights: Sendable {
        let hiddenNorm: QWTensorValue
        let embedNorm: QWTensorValue
        let slotScale: QWTensorValue
        let gateProj: QWWeightView
        let upProj: QWWeightView
        let downProj: QWWeightView
        let outProj: QWWeightView
        let rank: Int
        let intermediate: Int
    }

    let config: QWDFlyConfig
    let packPath: String
    let hidden: Int
    let vocab: Int
    let qHeads: Int
    let ehProj: QWWeightView
    let enorm: QWTensorValue?
    let hnorm: QWTensorValue?
    let gate: QWTensorValue?
    let gate1: QWTensorValue?
    let gate2: QWTensorValue?
    let finalNorm: QWTensorValue?
    let lmHead: QWWeightView?
    let logitCorrection: LogitCorrectionWeights?
    let confidenceW: QWTensorValue?
    let confidenceB: QWTensorValue?
    let layers: [LayerWeights]
    let allBuffers: [any MTLBuffer]

    init(
        geometry: QWModelGeometry,
        hal: QWHal,
        config: QWDFlyConfig,
        packURL: URL
    ) throws {
        self.config = config
        self.packPath = packURL.path
        self.hidden = geometry.hidden
        self.vocab = geometry.vocab
        self.qHeads = geometry.qHeads

        let pack = try QWQuant.Pack(url: packURL, descriptor: geometry.descriptor, skipIdentityCheck: true)
        let io = PlaneIO(pack: pack, policy: LoadPolicy(descriptor: pack.descriptor))
        var buffers: [any MTLBuffer] = []
        let scratchAlloc = ChunkedMetalSlab(device: hal.device)

        func has(_ name: String) -> Bool { (try? pack.entry(name)) != nil }

        func readF32(_ name: String, expected: Int) throws -> [Float] {
            let e = try pack.entry(name)
            let count = e.shape.reduce(1, *)
            guard count == expected else {
                throw QWEngineDriverError.weightMissing(name, "shape count \(count) != \(expected)")
            }
            if PlaneLayout.resolve(e) == .hq4 { return try pack.dequantQ4g(name) }
            if e.kind == "f32" {
                let raw = try io.load(name, layout: .raw)
                return raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
                    Array(buf.bindMemory(to: Float.self))
                }
            }
            if e.kind == "f16" {
                let raw = try io.load(name, layout: .raw)
                return raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
                    let p16 = buf.bindMemory(to: UInt16.self)
                    return (0..<expected).map { Float(Float16(bitPattern: p16[$0])) }
                }
            }
            return try pack.rawBf16(name)
        }

        func loadF16(_ name: String, expected: Int) throws -> QWTensorValue {
            let vals = try readF32(name, expected: expected)
            var bits = [UInt16](repeating: 0, count: expected)
            for i in 0..<expected { bits[i] = QWQuant.f32tof16Bits(vals[i]) }
            return try bits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                try scratchAlloc.append(raw: raw, shape: QWTensorShape([expected], .f16))
            }
        }

        func loadF32(_ name: String, expected: Int) throws -> QWTensorValue {
            let vals = try readF32(name, expected: expected)
            return try vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                try scratchAlloc.append(raw: raw, shape: QWTensorShape([expected], .f32))
            }
        }

        func loadView(_ name: String, n: Int? = nil, k: Int? = nil) throws -> QWWeightView {
            let entry = try pack.entry(name)
            let rn = n ?? entry.shape[0]
            let rk = k ?? entry.shape[1]
            let layout = PlaneLayout.resolve(entry)
            if layout == .hq4, let off = layout?.offset(entry), let bytes = layout?.byteCount(entry), bytes > 0 {
                let bufT: QWTensorValue
                if let mapped = PlaneIO.mapZeroCopyRange(pack: pack, device: hal.device, offset: off, byteCount: bytes),
                   mapped.subOffset % 16 == 0 {
                    buffers.append(mapped.buffer)
                    bufT = QWTensorValue(region: QWMRegion(buffer: mapped.buffer, base: mapped.subOffset, length: bytes),
                                         offset: 0, shape: QWTensorShape([bytes / 2], .f16))
                } else {
                    guard let buf = hal.device.makeBuffer(length: max(256, bytes), options: .storageModeShared) else {
                        throw QWEngineDriverError.state("DFly buffer alloc failed for \(name)")
                    }
                    try io.load(name, layout: .hq4, into: buf.contents())
                    buffers.append(buf)
                    bufT = QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: bytes),
                                         offset: 0, shape: QWTensorShape([bytes / 2], .f16))
                }
                guard let kind = QWCheckpointTensorLoader.containerKind(from: entry),
                      let view = QWWeightView(blocks: bufT, n: rn, k: rk, containerKind: kind) else {
                    throw QWEngineDriverError.weightMissing(name, "invalid DFly QWWeightView [\(rn), \(rk)]")
                }
                return view
            }
            let rawT: QWTensorValue
            if let off = entry.rawOff, let bytes = PlaneLayout.raw.byteCount(entry), bytes > 0,
               (entry.kind == nil || entry.kind == "bf16"),
               let mapped = PlaneIO.mapZeroCopyRange(pack: pack, device: hal.device, offset: off, byteCount: bytes),
               mapped.subOffset % 16 == 0 {
                buffers.append(mapped.buffer)
                rawT = QWTensorValue(region: QWMRegion(buffer: mapped.buffer, base: mapped.subOffset, length: bytes),
                                     offset: 0, shape: QWTensorShape([rn, rk], .bf16))
            } else {
                rawT = try loadF16(name, expected: rn * rk)
            }
            let cKind: QWWeightView.ContainerKind = rawT.shape.dtype == .bf16 ? .bf16 : .f16
            guard let view = QWWeightView(blocks: rawT, n: rn, k: rk, containerKind: cKind) else {
                throw QWEngineDriverError.weightMissing(name, "invalid DFly raw QWWeightView [\(rn), \(rk)]")
            }
            return view
        }

        let H = geometry.hidden
        let V = geometry.vocab
        self.ehProj = try loadView("dfly.eh_proj.weight", n: H, k: 2 * H)
        self.enorm = has("dfly.enorm.weight") ? try loadF16("dfly.enorm.weight", expected: H) : nil
        self.hnorm = has("dfly.hnorm.weight") ? try loadF16("dfly.hnorm.weight", expected: H) : nil
        self.gate = has("dfly.gate") ? try loadF32("dfly.gate", expected: H) : nil
        self.gate1 = has("dfly.gate1") ? try loadF32("dfly.gate1", expected: H) : nil
        self.gate2 = has("dfly.gate2") ? try loadF32("dfly.gate2", expected: H) : nil
        self.finalNorm = has("dfly.norm.weight") ? try loadF16("dfly.norm.weight", expected: H) : nil
        self.lmHead = has("dfly.lm_head.weight") ? try loadView("dfly.lm_head.weight", n: V, k: H) : nil

        var builtLayers: [LayerWeights] = []
        builtLayers.reserveCapacity(config.numLayers)
        for l in 0..<config.numLayers {
            let ob = "dfly.layers.\(l)."
            let sa = "\(ob)self_attn."
            let qAN = try pack.entry("\(sa)q_a_layernorm.weight").shape.reduce(1, *)
            let kvAN = has("\(sa)kv_a_layernorm.weight")
                ? try pack.entry("\(sa)kv_a_layernorm.weight").shape.reduce(1, *) : 0
            let sinkCount = has("\(sa)learnable_sink_param")
                ? try pack.entry("\(sa)learnable_sink_param").shape.reduce(1, *) : 0
            builtLayers.append(LayerWeights(
                ln1: try loadF16("\(ob)input_layernorm.weight", expected: H),
                ln2: has("\(ob)post_attention_layernorm.weight")
                    ? try loadF16("\(ob)post_attention_layernorm.weight", expected: H) : nil,
                qAProj: try loadView("\(sa)q_a_proj.weight"),
                qANorm: try loadF16("\(sa)q_a_layernorm.weight", expected: qAN),
                qBProj: try loadView("\(sa)q_b_proj.weight"),
                kvAProj: has("\(sa)kv_a_proj_with_mqa.weight") ? try loadView("\(sa)kv_a_proj_with_mqa.weight") : nil,
                kvANorm: kvAN > 0 ? try loadF16("\(sa)kv_a_layernorm.weight", expected: kvAN) : nil,
                kvBProj: has("\(sa)kv_b_proj.weight") ? try loadView("\(sa)kv_b_proj.weight") : nil,
                oProj: try loadView("\(sa)o_proj.weight"),
                linearGate: has("\(sa)linear_gate.weight") ? try loadView("\(sa)linear_gate.weight") : nil,
                postProjNorm: has("\(sa)post_proj_norm.weight") ? try loadF16("\(sa)post_proj_norm.weight", expected: H) : nil,
                sinkParam: sinkCount > 0 ? try loadF32("\(sa)learnable_sink_param", expected: sinkCount) : nil,
                mlpGate: has("\(ob)mlp.gate_proj.weight") ? try loadView("\(ob)mlp.gate_proj.weight") : nil,
                mlpUp: has("\(ob)mlp.up_proj.weight") ? try loadView("\(ob)mlp.up_proj.weight") : nil,
                mlpDown: has("\(ob)mlp.down_proj.weight") ? try loadView("\(ob)mlp.down_proj.weight") : nil,
                mlpPostFC2Norm: has("\(ob)mlp.post_fc2_norm.weight")
                    ? try loadF16("\(ob)mlp.post_fc2_norm.weight", expected: H) : nil
            ))
        }
        self.layers = builtLayers

        let lcPfx = "dfly.logit_correction."
        if has("\(lcPfx)hidden_norm.weight") {
            let outEntry = try pack.entry("\(lcPfx)out_proj.weight")
            let rank = outEntry.shape[1]
            let gateEntry = try pack.entry("\(lcPfx)gate_proj.weight")
            let inter = gateEntry.shape[0]
            self.logitCorrection = LogitCorrectionWeights(
                hiddenNorm: try loadF16("\(lcPfx)hidden_norm.weight", expected: H),
                embedNorm: try loadF16("\(lcPfx)embed_norm.weight", expected: H),
                slotScale: try loadF32("\(lcPfx)slot_scale", expected: config.logitCorrectionNumSlots),
                gateProj: try loadView("\(lcPfx)gate_proj.weight", n: inter, k: 2 * H),
                upProj: try loadView("\(lcPfx)up_proj.weight", n: inter, k: 2 * H),
                downProj: try loadView("\(lcPfx)down_proj.weight", n: rank, k: inter),
                outProj: try loadView("\(lcPfx)out_proj.weight", n: V, k: rank),
                rank: rank,
                intermediate: inter
            )
        } else {
            self.logitCorrection = nil
        }

        if has("dfly.confidence_head.weight") {
            let cShape = try pack.entry("dfly.confidence_head.weight").shape
            let cElems = cShape.reduce(1, *)
            if let lc = self.logitCorrection {
                guard cElems == H + lc.rank else {
                    throw QWEngineDriverError.weightMissing(
                        "dfly.confidence_head.weight", "element count \(cElems) != expected \(H + lc.rank)")
                }
            }
            self.confidenceW = try loadF32("dfly.confidence_head.weight", expected: cElems)
            self.confidenceB = has("dfly.confidence_head.bias")
                ? try loadF32("dfly.confidence_head.bias", expected: 1) : nil
        } else {
            self.confidenceW = nil
            self.confidenceB = nil
        }
        buffers.append(contentsOf: scratchAlloc.buffers)
        self.allBuffers = buffers
        hal.makeResident(buffers)
    }
}
