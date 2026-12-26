// DriverWeightLoading+FlashIndexer.swift — Companion flashindexer.qwp weight loader for decoupled MLA.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWQuant

extension QWEngineDriver.WeightLoader {
    func loadFlashIndexerWeights(
        blk: String, ap: String, idxPfx: String, idxH: Int, hidden: Int
    ) throws -> (gate: QWTensorValue, bias: QWTensorValue)? {
        guard let containerURL = pk?.url ?? st?.url else { return nil }
        let fiURL = containerURL.deletingLastPathComponent().appendingPathComponent("flashindexer.qwp")
        guard FileManager.default.fileExists(atPath: fiURL.path) else { return nil }
        let fiPack = try QWQuant.Pack(url: fiURL, descriptor: geometry.descriptor, skipIdentityCheck: true)

        var prefixes = [idxPfx, ap + "indexer.", ap + "core_attention.indexer."]
        if let range = blk.range(of: "layers.") {
            let suffix = String(blk[range.lowerBound...])
            prefixes.append("model.\(suffix)self_attn.indexer.")
            prefixes.append("model.\(suffix)self_attn.core_attention.indexer.")
        }
        var matched: String?
        for prefix in prefixes where (try? fiPack.entry(prefix + "linear_gate.weight")) != nil
            && (try? fiPack.entry(prefix + "flashindexer_bias")) != nil {
            matched = prefix
            break
        }
        guard let pfx = matched else { return nil }

        let readPackFloats: (String, Int) throws -> [Float] = { name, expected in
            let entry = try fiPack.entry(name)
            let out = entry.rawOff != nil ? try fiPack.rawBf16(name) : try fiPack.dequantQ4g(name)
            guard out.count == expected else {
                throw QWEngineDriverError.weightMissing(name, "shape \(out.count) ≠ \(expected)")
            }
            return out
        }
        var gateFloats = try readPackFloats(pfx + "linear_gate.weight", idxH * hidden)
        if hl.weightBasis.rotatesActivations { Self.fwht32OrthoInPlace(&gateFloats) }
        let biasFloats = try readPackFloats(pfx + "flashindexer_bias", idxH)

        let gateBytes = max(256, (gateFloats.count * 2 + 255) & ~255)
        guard let gateBuf = hl.device.makeBuffer(length: gateBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "flashindexer-gate", asked: gateBytes, free: 0)
        }
        gateBuf.label = "flashindexer-gate-\(blk)"
        let gatePtr = gateBuf.contents().bindMemory(to: Float16.self, capacity: gateFloats.count)
        for i in 0..<gateFloats.count { gatePtr[i] = Float16(gateFloats[i]) }
        let gateTensor = QWTensorValue(region: QWMRegion(buffer: gateBuf, base: 0, length: gateBytes),
                                       offset: 0, shape: QWTensorShape([idxH, hidden], .f16))

        let biasBytes = max(256, (biasFloats.count * 4 + 255) & ~255)
        guard let biasBuf = hl.device.makeBuffer(length: biasBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "flashindexer-bias", asked: biasBytes, free: 0)
        }
        biasBuf.label = "flashindexer-bias-\(blk)"
        let biasDst = biasBuf.contents()
        withExtendedLifetime(biasBuf) {
            biasFloats.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress { biasDst.copyMemory(from: src, byteCount: biasFloats.count * 4) }
            }
        }
        let biasTensor = QWTensorValue(region: QWMRegion(buffer: biasBuf, base: 0, length: biasBytes),
                                       offset: 0, shape: QWTensorShape([idxH], .f32))
        return (gateTensor, biasTensor)
    }
}
