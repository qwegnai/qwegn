// QWLoadSafetyHardeningTests.swift — CPU regression tests for PlaneLayout, PlaneIO, and AQRepacker.
import Foundation
import Metal
import XCTest
@testable import QWLoad
import QWAlloc
import QWQuant
import QWCore

private extension PlaneLayout {
    static func isRawDecisionPlaneName(_ name: String) -> Bool {
        let tokens = [
            ".conv.", ".short_conv.", "decision_head", "classifier",
            "score_head", "pointer_head", "marker_head", "type_emb", "type_embedding",
        ]
        return tokens.contains { name.contains($0) }
    }
}

final class QWLoadSafetyHardeningTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwload-sec-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func testPlaneLayoutGuardsZeroGroupNegativeDimsAndOverflow() {
        let zeroGroup = QWQTensorEntry(shape: [4, 64], hq4Off: 0, hq: QWHQFormat(bits: 4, group: 0))
        XCTAssertNil(PlaneLayout.hq4.byteCount(zeroGroup))

        let badBits = QWQTensorEntry(shape: [4, 64], hq4Off: 0, hq: QWHQFormat(bits: 7, group: 32))
        XCTAssertNil(PlaneLayout.hq4.byteCount(badBits))

        let negDim = QWQTensorEntry(shape: [-4, 64], rawOff: 0)
        XCTAssertNil(PlaneLayout.raw.byteCount(negDim))

        let overflow = QWQTensorEntry(shape: [Int.max / 2, 8], rawOff: 0)
        XCTAssertNil(PlaneLayout.raw.byteCount(overflow))
    }

    func testPlaneIOZeroByteRawLoadAndLoadRawOverflowGuard() throws {
        let hdrObj: [String: Any] = [
            "provenance": [
                "model_id": QWModelDescriptor.qwen38_27b.family.rawValue,
                "geometry_digest": QWModelDescriptor.qwen38_27b.geometryDigestV3Hex,
            ],
            "tensors": [
                "empty_raw": ["shape": [0, 8], "raw_off": 12],
            ],
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj)
        var out = Data(QWQuant.magic.utf8)
        out.append(contentsOf: withUnsafeBytes(of: UInt64(hdrData.count).littleEndian) {
            (raw: UnsafeRawBufferPointer) in Array(raw)
        })
        out.append(Data(repeating: 0, count: 16))
        out.append(hdrData)
        let packURL = dir.appendingPathComponent("empty.qwp")
        try out.write(to: packURL)

        let pack = try QWQuant.Pack(url: packURL, descriptor: .qwen38_27b)
        let io = PlaneIO(pack: pack, policy: LoadPolicy(descriptor: .qwen38_27b, env: ["QW_PLANE_BUFFERED": "1"]))
        let emptyData = try io.load("empty_raw", layout: .raw)
        XCTAssertTrue(emptyData.isEmpty)

        let scratch = UnsafeMutableRawPointer.allocate(byteCount: 8, alignment: 1)
        defer { scratch.deallocate() }
        XCTAssertThrowsError(try io.loadRaw("empty_raw", elemOffset: -1, elems: 2, into: scratch))
        XCTAssertThrowsError(try io.loadRaw("empty_raw", elemOffset: 0, elems: Int.max, into: scratch))
    }

    func testAQRepackerLayoutGuardsZeroColsWithoutDivideByZero() throws {
        let header: [String: Any] = [
            "w.weight": ["dtype": "U32", "shape": [2, 4], "data_offsets": [0, 32]],
            "w.scales": ["dtype": "F16", "shape": [2, 1], "data_offsets": [32, 36]],
            "w.biases": ["dtype": "F16", "shape": [2, 1], "data_offsets": [36, 40]],
        ]
        let hdrJSON = try JSONSerialization.data(withJSONObject: header)
        var file = Data()
        file.append(contentsOf: withUnsafeBytes(of: UInt64(hdrJSON.count).littleEndian) {
            (raw: UnsafeRawBufferPointer) in Array(raw)
        })
        file.append(hdrJSON)
        file.append(Data(repeating: 0, count: 40))
        let url = dir.appendingPathComponent("model.safetensors")
        try file.write(to: url)
        let st = try QWSafeTensorsContainer(url: url)

        XCTAssertThrowsError(try QWAQRepacker.layout(container: st, name: "w.weight", rows: 2, cols: 0))
        XCTAssertThrowsError(try QWAQRepacker.layout(container: st, name: "w.weight", rows: 0, cols: 32))
    }

    func testNormGammaShiftLaw() {
        XCTAssertEqual(QWCheckpointTensorLoader.normGammaShift(normGammaIsPlusOne: true, isMLXCheckpoint: false), 0.0)
        XCTAssertEqual(QWCheckpointTensorLoader.normGammaShift(normGammaIsPlusOne: true, isMLXCheckpoint: true), 1.0)
        XCTAssertEqual(QWCheckpointTensorLoader.normGammaShift(normGammaIsPlusOne: false, isMLXCheckpoint: false), 1.0)
        XCTAssertEqual(QWCheckpointTensorLoader.normGammaShift(normGammaIsPlusOne: false, isMLXCheckpoint: true), 1.0)
    }

    func testPreserveBF16DecisionWeightsPolicyAndPlaneNames() {
        let decCfg = QWDecisionModelConfig.synthesizedVerbalizer(vocabSize: 32000)
        var smallCaps = QWModelDescriptor.qwen38_27b.capabilities
        smallCaps.insert(.decision)
        let smallDesc = QWModelDescriptor(
            family: QWModelDescriptor.qwen38_27b.family,
            modelType: "lfm3_vl",
            capabilities: smallCaps,
            hidden: 1024, vocab: 32000, denseIntermediate: 2816, numLayers: 16,
            layerTypes: Array(repeating: "full_attention", count: 16),
            fullAttentionInterval: 1, rmsEps: 1e-6, maxPositionEmbeddings: 4096,
            qHeads: 8, kvHeads: 4, headDim: 128, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 10000,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil,
            sharedExpertIntermediate: nil, expertGateType: nil,
            hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            decisionConfig: decCfg
        )
        let smallPolicy = LoadPolicy(descriptor: smallDesc, env: [:])
        XCTAssertTrue(smallPolicy.preserveBF16DecisionWeights)

        let forcedHQ4 = LoadPolicy(descriptor: smallDesc, env: ["QW_DECISION_FORCE_HQ4": "1"])
        XCTAssertFalse(forcedHQ4.preserveBF16DecisionWeights)

        let nonDecision = LoadPolicy(descriptor: .qwen38_27b, env: [:])
        XCTAssertFalse(nonDecision.preserveBF16DecisionWeights)

        XCTAssertTrue(PlaneLayout.isRawDecisionPlaneName("model.layers.0.short_conv.conv.weight"))
        XCTAssertTrue(PlaneLayout.isRawDecisionPlaneName("marker_head.mlp.0.weight"))
        XCTAssertTrue(PlaneLayout.isRawDecisionPlaneName("classifier.weight"))
        XCTAssertFalse(PlaneLayout.isRawDecisionPlaneName("model.layers.0.self_attn.q_proj.weight"))
    }

    func testPlaneLayoutPrecedenceAndSpanRejectsRaw() throws {
        let both = QWQTensorEntry(shape: [4, 64], hq4Off: 128, rawOff: 0)
        XCTAssertEqual(PlaneLayout.resolve(both), .raw)

        let hdrObj: [String: Any] = [
            "provenance": [
                "model_id": QWModelDescriptor.qwen38_27b.family.rawValue,
                "geometry_digest": QWModelDescriptor.qwen38_27b.geometryDigestV3Hex,
            ],
            "tensors": [
                "raw_and_hq4": ["shape": [4, 64], "raw_off": 0, "hq4_off": 128],
            ],
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj)
        var out = Data(QWQuant.magic.utf8)
        out.append(contentsOf: withUnsafeBytes(of: UInt64(hdrData.count).littleEndian) {
            (raw: UnsafeRawBufferPointer) in Array(raw)
        })
        out.append(Data(repeating: 0, count: 16))
        out.append(hdrData)
        let packURL = dir.appendingPathComponent("precedence.qwp")
        try out.write(to: packURL)

        let pack = try QWQuant.Pack(url: packURL, descriptor: .qwen38_27b)
        XCTAssertThrowsError(try QWCheckpointTensorLoader.span(pack, "raw_and_hq4"))
    }

    func testSpanRejectsDeprecatedPlanarHQ8WithExplicitError() throws {
        let hdrObj: [String: Any] = [
            "provenance": [
                "model_id": QWModelDescriptor.qwen38_27b.family.rawValue,
                "geometry_digest": QWModelDescriptor.qwen38_27b.geometryDigestV3Hex,
            ],
            "tensors": [
                "planar_hq8": ["shape": [64, 256], "hq8_off": 256, "hq8_s_off": 16640],
            ],
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj)
        var out = Data(QWQuant.magic.utf8)
        out.append(contentsOf: withUnsafeBytes(of: UInt64(hdrData.count).littleEndian) {
            (raw: UnsafeRawBufferPointer) in Array(raw)
        })
        out.append(Data(repeating: 0, count: 16896))
        out.append(hdrData)
        let packURL = dir.appendingPathComponent("planar_hq8.qwp")
        try out.write(to: packURL)

        let pack = try QWQuant.Pack(url: packURL, descriptor: .qwen38_27b)
        XCTAssertThrowsError(try QWCheckpointTensorLoader.span(pack, "planar_hq8")) { error in
            XCTAssertEqual(error as? QWCheckpointLoaderError, .unsupportedLegacyPlanarHQ8("planar_hq8"))
        }
    }

    func testContainerKindMappingCoversAllFormats() {
        let inc = QWQTensorEntry(shape: [64, 64], hq4Off: 0, hq: nil)
        XCTAssertEqual(QWCheckpointTensorLoader.containerKind(from: inc), .incumbentHQ4G32)

        let shvq = QWQTensorEntry(shape: [64, 64], hq4Off: 0, hq: QWHQFormat(bits: 4, group: 32, vq: "shvq1"))
        XCTAssertEqual(QWCheckpointTensorLoader.containerKind(from: shvq), .shvq(bits: 4, group: 32))

        let rotHQ8 = QWQTensorEntry(shape: [64, 64], hq4Off: 0, hq: QWHQFormat(bits: 8, group: 32))
        XCTAssertEqual(QWCheckpointTensorLoader.containerKind(from: rotHQ8), .rotatedHQ(bits: 8, group: 32))

        let aq4 = QWQTensorEntry(shape: [64, 64], hq4Off: 0, hq: QWHQFormat(bits: 4, group: 64, vq: "aq"))
        XCTAssertEqual(QWCheckpointTensorLoader.containerKind(from: aq4), .nativeAffine(bits: 4, group: 64))

        let raw = QWQTensorEntry(shape: [64, 64], rawOff: 0, kind: "bf16")
        XCTAssertNil(QWCheckpointTensorLoader.containerKind(from: raw))

        let legacyPlanar = QWQTensorEntry(shape: [64, 64], hq8Off: 0, hq8SOff: 128)
        XCTAssertNil(QWCheckpointTensorLoader.containerKind(from: legacyPlanar))
    }

    func testMapCoalescedZeroCopyPlanCoalescesContiguousAndRespectsGapsAndAlignment() throws {
        let isCI = ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
        try XCTSkipIf(isCI, "Metal bytesNoCopy test skipped on CI virtualized runners")
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device")
        }
        let page = PlaneIO.pageSize
        let aOff = page
        let aLen = 256
        let bOff = page + 256
        let bLen = 512
        let gapOff = page + (4 << 20)
        let gapLen = 256
        let unalignedOff = page + 128
        let payloadEnd = gapOff + gapLen + page

        var bytes = Data(count: payloadEnd)
        bytes.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for i in 0..<payloadEnd { base[i] = UInt8(i & 0xFF) }
        }
        let hdrObj: [String: Any] = [
            "provenance": [
                "model_id": QWModelDescriptor.qwen38_27b.family.rawValue,
                "geometry_digest": QWModelDescriptor.qwen38_27b.geometryDigestV3Hex,
            ],
            "tensors": [
                "a": ["shape": [1, aLen / 2], "raw_off": aOff],
                "b": ["shape": [1, bLen / 2], "raw_off": bOff],
                "c_after_gap": ["shape": [1, gapLen / 2], "raw_off": gapOff],
                "unaligned": ["shape": [1, 64], "raw_off": unalignedOff],
            ],
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj)
        var file = Data(QWQuant.magic.utf8)
        file.append(contentsOf: withUnsafeBytes(of: UInt64(hdrData.count).littleEndian) {
            (raw: UnsafeRawBufferPointer) in Array(raw)
        })
        if file.count < bytes.count {
            bytes.replaceSubrange(0..<file.count, with: file)
        }
        bytes.append(hdrData)
        let packURL = dir.appendingPathComponent("coalesce.qwp")
        try bytes.write(to: packURL)

        let pack = try QWQuant.Pack(url: packURL, descriptor: .qwen38_27b)
        let plan = PlaneIO.mapCoalescedZeroCopyPlan(
            pack: pack,
            device: device,
            tensors: [
                (name: "a", offset: aOff, byteCount: aLen),
                (name: "b", offset: bOff, byteCount: bLen),
                (name: "c_after_gap", offset: gapOff, byteCount: gapLen),
                (name: "unaligned", offset: unalignedOff, byteCount: 128),
            ],
            maxWindowBytes: 8 << 20,
            maxGapBytes: 1 << 20,
            requiredAlignment: 256
        )
        XCTAssertEqual(plan.buffers.count, 2)
        XCTAssertNil(plan.slices["unaligned"])
        let sa = try XCTUnwrap(plan.slices["a"])
        let sb = try XCTUnwrap(plan.slices["b"])
        let sc = try XCTUnwrap(plan.slices["c_after_gap"])
        XCTAssertTrue(sa.buffer === sb.buffer)
        XCTAssertFalse(sa.buffer === sc.buffer)
        XCTAssertEqual(sa.length, aLen)
        XCTAssertEqual(sb.length, bLen)
        XCTAssertEqual(sc.length, gapLen)

        let checkSlice: (PlaneIO.ZeroCopySlice, Int, Int) -> Void = { slice, off, len in
            let ptr = slice.buffer.contents().advanced(by: slice.offset)
            let got = withExtendedLifetime(slice.buffer) { Data(bytes: ptr, count: len) }
            XCTAssertEqual(got, bytes.subdata(in: off..<(off + len)))
        }
        checkSlice(sa, aOff, aLen)
        checkSlice(sb, bOff, bLen)
        checkSlice(sc, gapOff, gapLen)
    }
}
