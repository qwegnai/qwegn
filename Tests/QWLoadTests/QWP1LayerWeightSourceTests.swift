// QWP1LayerWeightSourceTests.swift — Tests F_NOCACHE QWP1 streaming seam and O(1) arena reuse.
import Foundation
import Metal
import XCTest
@testable import QWLoad
import QWAlloc
import QWCore
import QWHAL
import QWQuant

final class QWP1LayerWeightSourceTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwp1-stream-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    private func makeTinyDescriptor() -> QWModelDescriptor {
        QWModelDescriptor(
            family: .qwen3Dense, modelType: "qwen3", capabilities: [.moe],
            hidden: 64, vocab: 128, denseIntermediate: 64, numLayers: 2,
            layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 256,
            qHeads: 2, kvHeads: 2, headDim: 32, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 10000.0,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: 2, expertsPerTok: 1, moeIntermediate: 32,
            sharedExpertIntermediate: nil, expertGateType: "softmax",
            hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
        )
    }

    private func writeSyntheticQWP(
        desc: QWModelDescriptor,
        entries: [(name: String, shape: [Int], layout: PlaneLayout, kind: String?, experts: Int?, eHq4: Int?, bytes: Data)]
    ) throws -> URL {
        var payload = Data(QWQuant.magic.utf8)
        payload.append(Data(repeating: 0, count: 8)) // placeholder hdrLen
        var tensorMeta: [String: Any] = [:]
        for e in entries {
            let alignedOff = qwAlignUp(payload.count, 64)
            if alignedOff > payload.count { payload.append(Data(repeating: 0, count: alignedOff - payload.count)) }
            payload.append(e.bytes)
            var meta: [String: Any] = ["shape": e.shape]
            if e.layout == .hq4 {
                meta["hq4_off"] = alignedOff
                if let exp = e.experts { meta["experts"] = exp }
                if let per = e.eHq4 { meta["e_hq4"] = per }
            } else {
                meta["raw_off"] = alignedOff
                if let k = e.kind { meta["kind"] = k }
            }
            tensorMeta[e.name] = meta
        }
        let hdrObj: [String: Any] = [
            "provenance": [
                "model_id": desc.family.rawValue,
                "geometry_digest": desc.geometryDigestV3Hex,
            ],
            "tensors": tensorMeta,
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj)
        let hdrLenBytes = withUnsafeBytes(of: UInt64(hdrData.count).littleEndian) {
            (raw: UnsafeRawBufferPointer) in Array(raw)
        }
        payload.replaceSubrange(4..<12, with: hdrLenBytes)
        payload.append(hdrData)
        let url = dir.appendingPathComponent("tiny.qwp")
        try payload.write(to: url)
        return url
    }

    private func makePatternData(count: Int, seed: Int = 0, mask: Int = 0xFF) -> Data {
        var bytes = [UInt8](repeating: 0, count: count)
        for i in 0..<count { bytes[i] = UInt8((i + seed) & mask) }
        return Data(bytes)
    }

    func testQWP1LayerWeightSourceStreamsDirectlyIntoCallerArenaWithoutZeroCopyResidency() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let desc = makeTinyDescriptor()
        let qBytes = makePatternData(count: 16 * 2 * 20, seed: 0)
        let kBytes = makePatternData(count: 8 * 2 * 20, seed: 7)
        let guBytes = makePatternData(count: 2 * 64 * 2 * 20, seed: 13)
        let dnBytes = makePatternData(count: 2 * 64 * 1 * 20, seed: 29)
        let normFloats: [Float] = (0..<64).map { Float($0) * 0.25 + 1.0 }
        let normBF16 = normFloats.map(QWBF16.fromFloatRNE)
        let normData = normBF16.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
        let rawLinData = makePatternData(count: 4 * 64 * 2, seed: 0, mask: 0x7F)

        let url = try writeSyntheticQWP(desc: desc, entries: [
            ("model.layers.0.self_attn.q_proj.weight", [16, 64], .hq4, nil, nil, nil, qBytes),
            ("model.layers.0.self_attn.k_proj.weight", [8, 64], .hq4, nil, nil, nil, kBytes),
            ("model.layers.0.input_layernorm.weight", [64], .raw, "bf16", nil, nil, normData),
            ("model.layers.0.mlp.experts.gate_up_proj", [2, 64, 64], .hq4, nil, 2, 64 * 2 * 20, guBytes),
            ("model.layers.0.mlp.experts.down_proj", [2, 64, 32], .hq4, nil, 2, 64 * 1 * 20, dnBytes),
            ("model.layers.1.self_attn.q_proj.weight", [4, 64], .raw, "bf16", nil, nil, rawLinData),
            ("model.norm.weight", [64], .raw, "bf16", nil, nil, normData),
        ])

        let pack = try QWQuant.Pack(url: url, descriptor: desc)
        let src = QWP1LayerWeightSource(pack: pack)
        XCTAssertEqual(src.sourceKind, QWCheckpointSourceKind.qwp)
        XCTAssertEqual(src.weightBasis, QWWeightBasis.rotated)
        XCTAssertGreaterThan(src.maxLayerSlabBytes, 0)
        XCTAssertGreaterThan(src.epilogueSlabBytes, 0)
        XCTAssertTrue(src.hasTensor("model.language_model.layers.0.self_attn.q_proj.weight"))
        XCTAssertEqual(src.tensorShape("model.language_model.layers.0.self_attn.q_proj.weight"), [16, 64])
        XCTAssertNil(src.tensorShape("model.layers.99.missing"))
        XCTAssertFalse(src.hasTensor("model.layers.99.missing"))

        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .rotated)
        guard let slabBuf = hal.device.makeBuffer(length: src.maxLayerSlabBytes, options: .storageModeShared) else {
            XCTFail("makeBuffer failed"); return
        }
        let arena = QWSubArena(region: QWMRegion(buffer: slabBuf, base: 0, length: slabBuf.length))

        let qkView = try src.loadLinearView(
            names: ["model.language_model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight"],
            n: 24, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertEqual(qkView.containerKind, QWWeightView.ContainerKind.incumbentHQ4G32)
        XCTAssertTrue(qkView.blocks.region.buffer === slabBuf)
        XCTAssertEqual(qkView.n, 24)
        XCTAssertEqual(qkView.k, 64)
        let qkRead = Data(bytes: qkView.blocks.region.pointer.advanced(by: qkView.blocks.offset), count: qBytes.count + kBytes.count)
        XCTAssertEqual(qkRead, qBytes + kBytes)

        let normT = try src.loadTensor(
            names: ["model.layers.0.input_layernorm.weight"], dtype: .f32,
            transform: .addScalar(-1.0), into: arena, hal: hal)
        XCTAssertTrue(normT.region.buffer === slabBuf)
        let normPtr = normT.region.pointer.advanced(by: normT.offset).assumingMemoryBound(to: Float.self)
        XCTAssertEqual(normPtr[0], 0.0, accuracy: 1e-3)
        XCTAssertEqual(normPtr[4], 1.0, accuracy: 1e-2)

        let moe = try src.loadMoEExpertBanks(
            layer: 0, gateUpNames: ["model.layers.0.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.0.mlp.experts.down_proj"],
            experts: 2, intermediate: 32, inDim: 64, outDim: 64, into: arena, hal: hal)
        XCTAssertEqual(moe.gateUp.weightView?.n, 128)
        XCTAssertEqual(moe.down.weightView?.n, 128)
        XCTAssertTrue(moe.gateUp.weightView?.blocks.region.buffer === slabBuf)
        XCTAssertTrue(moe.down.weightView?.blocks.region.buffer === slabBuf)
        XCTAssertNil(moe.up)

        // Reset arena and stream layer 1 raw BF16 linear weight into the exact same slab.
        XCTAssertGreaterThan(arena.usedBytes, 0)
        src.resetArena(arena)
        XCTAssertEqual(arena.usedBytes, 0)
        let rawView = try src.loadLinearView(
            names: ["model.layers.1.self_attn.q_proj.weight"],
            n: 4, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertEqual(rawView.containerKind, QWWeightView.ContainerKind.bf16)
        XCTAssertTrue(rawView.blocks.region.buffer === slabBuf)
        let rawRead = Data(bytes: rawView.blocks.region.pointer.advanced(by: rawView.blocks.offset), count: rawLinData.count)
        XCTAssertEqual(rawRead, rawLinData)

        let f16View = try src.loadLinearView(
            names: ["model.layers.1.self_attn.q_proj.weight"],
            n: 4, k: 64, dtype: .f16, transform: .scale(1.0), into: arena, hal: hal)
        XCTAssertEqual(f16View.containerKind, QWWeightView.ContainerKind.f16)
        XCTAssertTrue(f16View.blocks.region.buffer === slabBuf)

        let dequantQ = try src.loadTensor(
            names: ["model.layers.0.self_attn.q_proj.weight"], dtype: .f32,
            transform: .none, into: arena, hal: hal)
        XCTAssertEqual(dequantQ.shape.dims, [16 * 64])
        XCTAssertTrue(dequantQ.region.buffer === slabBuf)
    }
}
