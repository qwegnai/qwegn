// QWWave3MZFGeneralizationTests.swift — Exhaustive 27-family MZF policy, MH-Direct Polar-LM4 + QLSADLT3,
// LSA Ward-512/e-means NAX & MMA, 256d QSA e-means NAX, HCA & sMQA 8-TG 0-ULP Top-K + >64K e-means,
// and MBSA rows<=8 40-core batch-shared selector parity tests.

import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWKV
import QWQuant
import QWRope

final class QWWave3MZFGeneralizationTests: XCTestCase {
    private static func readI32(_ ptr: UnsafeMutableRawPointer, byteOffset: Int, count: Int) -> [Int32] {
        let base = ptr.advanced(by: byteOffset).assumingMemoryBound(to: Int32.self)
        return Array(UnsafeBufferPointer(start: base, count: count))
    }

    private static func prng(_ idx: Int, scale: Float = 0.45) -> Float {
        var z = UInt64(bitPattern: Int64(idx)) &+ 0x9e37_79b9_7f4a_7c15
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        z = z ^ (z >> 31)
        let s = Int32(bitPattern: UInt32(truncatingIfNeeded: z >> 32))
        return (Float(s) / Float(Int32.max)) * scale
    }

    private static func makeRepresentativeDescriptor(for family: QWModelDescriptor.Family) throws -> QWModelDescriptor {
        let json: String
        switch family {
        case .lfm2Encoder:
            json = #"{"model_type":"lfm2_encoder","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"vocab_size":1024,"max_position_embeddings":8192,"norm_eps":1e-5,"partial_rotary_factor":1.0,"eos_token_id":2,"layer_types":["conv","full_attention"]}"#
        case .modernBert:
            json = #"{"model_type":"modernbert","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":1024,"max_position_embeddings":8192,"layer_norm_eps":1e-5,"eos_token_id":2}"#
        case .qwen38FlashNext, .qwen4MoE:
            let idxD = (family == .qwen38FlashNext) ? 256 : 128
            return QWModelDescriptor(
                family: family, modelType: family.rawValue, capabilities: [.moe, .qsaIndexer, .hyperConnections],
                hidden: 1024, vocab: 4096, denseIntermediate: nil, numLayers: 4,
                layerTypes: ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                fullAttentionInterval: 4, rmsEps: 1e-6, maxPositionEmbeddings: 65536,
                qHeads: 8, kvHeads: 2, headDim: 256, attnOutputGate: true, partialRotaryFactor: 0.25, ropeTheta: 1000000.0,
                indexerHeads: 4, indexerKvHeads: 1, indexerHeadDim: idxD, indexerBudget: 2048, indexerCompressRatio: 4,
                numExperts: 8, expertsPerTok: 2, moeIntermediate: 512, sharedExpertIntermediate: 512, expertGateType: "sigmoid",
                hcCount: 4, hcLowrank: 64, gdnQKHeads: 8, gdnVHeads: 16, gdnHeadDim: 64, gdnQKVChannels: 2048, gdnZChannels: 1024, gdnConvKernel: 4,
                pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil, ngramSize: nil, headsPerNgram: nil,
                ngramVocabSizeBase: nil, makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
                mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
            )
        case .glm5Next:
            json = #"{"model_type":"glm5_next","hidden_size":512,"moe_intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":16,"vocab_size":1024,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"eos_token_id":2,"layer_types":["full_attention","full_attention"],"n_routed_experts":4,"num_experts_per_tok":2,"q_lora_rank":128,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"index_n_heads":32,"index_head_dim":128,"index_topk":64}"#
        case .gigachat4:
            json = #"{"model_type":"gigachat4","hidden_size":512,"moe_intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":16,"vocab_size":1024,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"eos_token_id":2,"layer_types":["full_attention","full_attention"],"n_routed_experts":4,"num_experts_per_tok":2,"q_lora_rank":128,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"index_n_heads":32,"index_head_dim":128,"index_topk":64}"#
        case .ernie55MoE:
            json = #"{"model_type":"ernie5_5_moe","vocab_size":1024,"hidden_size":128,"intermediate_size":128,"num_hidden_layers":2,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"eos_token_id":2,"num_attention_heads":16,"num_key_value_heads":1,"head_dim":512,"compress_ratios":[4,-2],"default_compress_ratio":4,"q_lora_rank":128,"kv_lora_rank":512,"compress_qk_nope_head_dim":448,"compress_qk_rope_head_dim":64,"compress_v_head_dim":512,"o_groups":2,"o_lora_rank":128,"sliding_window":4,"hybrid_mla_attention":"mqa_dsa","hybrid_mla_num_attention_heads":16,"hybrid_mla_num_key_value_heads":16,"hybrid_mla_q_lora_rank":64,"hybrid_mla_kv_lora_rank":512,"hybrid_mla_qk_nope_head_dim":192,"hybrid_mla_qk_rope_head_dim":64,"hybrid_mla_v_head_dim":256,"mqa_split_kv_b_proj":true,"index_n_heads":8,"index_head_dim":128,"index_topk":16}"#
        case .maxwellMoE:
            json = #"{"model_type":"maxwell_moe","hidden_size":512,"intermediate_size":1024,"vocab_size":1024,"num_hidden_layers":2,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"eos_token_id":2,"num_experts":0,"num_attention_heads":16,"num_key_value_heads":4,"attention_head_size":128,"attention_variant":"block_sparse_gqa","block_sparse_gqa_indexer_n_heads":4,"block_sparse_gqa_indexer_head_dim":128,"block_sparse_gqa_block_size":128,"block_sparse_gqa_prefix_window_size":256,"block_sparse_gqa_local_window_size":256,"block_sparse_gqa_num_remote_blocks":8}"#
        case .bailingMoeV3:
            json = #"{"model_type":"bailing_moe_v3","hidden_size":512,"moe_intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":16,"vocab_size":1024,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"eos_token_id":2,"layer_types":["full_attention","full_attention"],"num_experts":4,"num_experts_per_tok":2,"q_lora_rank":128,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128}"#
        case .mistralLarge5:
            json = #"{"model_type":"mistral_large5","hidden_size":512,"vocab_size":1024,"num_hidden_layers":5,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention","linear_attention"],"ffn_layer_types":["dense","dense","none","moe","moe"],"intermediate_size":1024,"num_attention_heads":16,"num_key_value_heads":1,"head_dim":256,"rms_norm_eps":1e-5,"rope_theta":10000.0,"partial_rotary_factor":1.0,"eos_token_id":2,"max_position_embeddings":1048576,"num_residual_streams":3,"linear_num_key_heads":8,"linear_num_value_heads":8,"linear_key_head_dim":128,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"linear_num_householder":3,"index_topk":2048,"index_n_heads":4,"index_head_dim":128,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":256,"shared_expert_intermediate_size":256,"moe_latent_size":256}"#
        case .deepseekV41:
            json = #"{"model_type":"deepseek_v41","bos_token_id":0,"eos_token_id":1,"text_config":{"model_type":"deepseek_v41_text","hidden_size":512,"moe_intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":1,"head_dim":512,"kv_lora_rank":512,"vocab_size":1024,"max_position_embeddings":163840,"rms_norm_eps":1e-6,"eos_token_id":1,"q_lora_rank":128,"qk_nope_head_dim":448,"qk_rope_head_dim":64,"v_head_dim":512,"o_lora_rank":128,"o_groups":4,"n_routed_experts":4,"num_experts_per_tok":2,"sliding_window":128,"compress_ratios":[2,2],"kv_source_layer_ids":[0],"index_source_layer_ids":[0,1],"index_n_heads":32,"index_head_dim":128,"index_topk":64,"candidate_source_layer_id":0,"candidate_topk_blocks":16,"candidate_block_size":8}}"#
        case .hyV4Flash:
            json = #"{"model_type":"hy_v4_flash","hidden_size":512,"moe_intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":16,"vocab_size":1024,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"partial_rotary_factor":1.0,"eos_token_id":2,"layer_types":["full_attention","full_attention"],"num_experts":4,"moe_topk":2,"q_lora_rank":128,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"index_n_heads":16,"index_head_dim":128,"index_topk":64,"index_compress_ratio":4}"#
        case .inkling2Loop:
            json = #"{"model_type":"inkling2_loop","hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,"vocab_size":1024,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"partial_rotary_factor":1.0,"eos_token_id":2,"layer_types":["full_attention","full_attention"]}"#
        case .museGlimmer:
            json = #"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","bos_token_id":1,"eos_token_id":2,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"vocab_size":1024,"max_position_embeddings":131072,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,"partial_rotary_factor":1.0,"sliding_window":2048,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}}"#
        case .lfm2:
            json = #"{"model_type":"lfm2","hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":8,"vocab_size":1024,"max_position_embeddings":65536,"norm_eps":1e-5,"rms_norm_eps":1e-5,"partial_rotary_factor":1.0,"eos_token_id":2,"layer_types":["conv","full_attention"]}"#
        case .lfm3:
            json = #"{"model_type":"lfm3","hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":8,"vocab_size":1024,"max_position_embeddings":65536,"norm_eps":1e-5,"rms_norm_eps":1e-5,"partial_rotary_factor":1.0,"eos_token_id":2,"layer_types":["conv","full_attention"]}"#
        case .senseNovaLoop:
            json = #"{"model_type":"sensenova_loop","hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":1024,"max_position_embeddings":65536,"rms_norm_eps":1e-6,"partial_rotary_factor":1.0,"eos_token_id":2,"layer_types":["full_attention","full_attention"]}"#
        case .qwen38Dense, .qwen38MoE, .qwen4Dense, .qwen3Dense, .qwen3MoE, .qwen2Dense, .llamaDense, .mistralDense, .nanbeige, .ministral3:
            return QWModelDescriptor(
                family: family, modelType: family.rawValue, capabilities: [],
                hidden: 1024, vocab: 4096, denseIntermediate: 2048, numLayers: 2,
                layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
                rmsEps: 1e-6, maxPositionEmbeddings: 65536, qHeads: 32, kvHeads: 8, headDim: 128,
                attnOutputGate: false, partialRotaryFactor: 1.0, ropeTheta: 1000000.0,
                indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil, indexerBudget: nil, indexerCompressRatio: nil,
                numExperts: nil, expertsPerTok: nil, moeIntermediate: nil, sharedExpertIntermediate: nil, expertGateType: nil,
                hcCount: nil, hcLowrank: nil, gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
                pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil, ngramSize: nil, headsPerNgram: nil,
                ngramVocabSizeBase: nil, makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
                mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
            )
        }
        return try QWModelDescriptor.decode(configJSON: Data(json.utf8))
    }

    func testAll27FamiliesMZFPolicyCoverageAndM1M4Promotion() throws {
        var causalCount = 0
        var encoderCount = 0
        for family in QWModelDescriptor.Family.allCases {
            let desc = try Self.makeRepresentativeDescriptor(for: family)
            let isNonKVEncoder = (family == .lfm2Encoder || family == .modernBert)
            if isNonKVEncoder {
                encoderCount += 1
                XCTAssertFalse(QWMZFPolicy.supportsAnyMZF(descriptor: desc), "Encoder \(family) must not advertise MZF-KV")
                XCTAssertEqual(QWMZFPolicy.resolvedMode(
                    descriptor: desc, requested: .auto,
                    isMetal4TensorCapable: true, supportsSimdgroupMMA: true), .off)
            } else {
                causalCount += 1
                XCTAssertTrue(QWMZFPolicy.supportsAnyMZF(descriptor: desc), "Causal family \(family) must support MZF-KV")
                let a10 = QWMZFPolicy.resolvedMode(
                    descriptor: desc, requested: .auto,
                    isMetal4TensorCapable: true, supportsSimdgroupMMA: true, maxContext: 65_536, environment: [:])
                XCTAssertEqual(a10, .polarNAX, "Apple10 auto MZF must resolve to .polarNAX on \(family)")
                let m4Fit = QWMZFPolicy.resolvedMode(
                    descriptor: desc, requested: .auto,
                    isMetal4TensorCapable: false, supportsSimdgroupMMA: true, m1m4UMAPromote: false, maxContext: 65_536, environment: [:])
                let m4Tight = QWMZFPolicy.resolvedMode(
                    descriptor: desc, requested: .auto,
                    isMetal4TensorCapable: false, supportsSimdgroupMMA: true, m1m4UMAPromote: true, maxContext: 65_536, environment: [:])
                XCTAssertEqual(m4Fit, .off, "M1-M4 fitting UMA must stay .off on \(family)")
                XCTAssertEqual(m4Tight, .polarNAX, "M1-M4 UMA-tight must auto-promote to .polarNAX on \(family)")
            }
        }
        XCTAssertEqual(causalCount, 25)
        XCTAssertEqual(encoderCount, 2)

        let wrJSON = #"{"model_type":"nemotron_h","hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":1,"head_dim":256,"vocab_size":1024,"wide_residual_streams":2,"hybrid_override_pattern":"M*","index_n_heads":4,"index_head_dim":128,"index_topk":64}"#
        if let wrDesc = try? QWModelDescriptor.decode(configJSON: Data(wrJSON.utf8)), wrDesc.wideResidualConfig != nil {
            XCTAssertTrue(QWMZFPolicy.supportsAnyMZF(descriptor: wrDesc))
        }
    }

    func testMHDirectPolarLM4NAXMMAScalarAndQLSADLT3SnapshotParity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil)
        for sliceDim in [64, 128] {
            let desc = QWModelDescriptor(
                family: .llamaDense, modelType: "llama", capabilities: [],
                hidden: 1024, vocab: 4096, denseIntermediate: 2048, numLayers: 1,
                layerTypes: ["full_attention"], fullAttentionInterval: 1,
                rmsEps: 1e-6, maxPositionEmbeddings: 65536, qHeads: 16, kvHeads: 8, headDim: sliceDim,
                attnOutputGate: false, partialRotaryFactor: 1.0, ropeTheta: 500000.0,
                indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil, indexerBudget: nil, indexerCompressRatio: nil,
                numExperts: nil, expertsPerTok: nil, moeIntermediate: nil, sharedExpertIntermediate: nil, expertGateType: nil,
                hcCount: nil, hcLowrank: nil, gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
                pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil, ngramSize: nil, headsPerNgram: nil,
                ngramVocabSizeBase: nil, makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
                mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
            )
            let geo = QWModelGeometry(descriptor: desc)
            let hal = try QWHal(geometry: geo)
            try hal.prewarm(specs: QWLSAOperator.requiredPipelineSpecs(halCaps: hal.caps))
            hal.freezePipelines()
            let cfgOff = QWLSAConfig(mode: .auto, budget: 256, mzfMode: .off)
            let cfgPol = QWLSAConfig(mode: .auto, budget: 256, mzfMode: .polarNAX)
            let lw = [QWLSAOperator.LayerWeights(physicalLayer: 0, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true)]
            let opOff = try QWLSAOperator(hal: hal, geometry: geo, config: cfgOff, indexDim: 64,
                                          layerWeights: lw, maxContext: 8192, maxPrefillChunk: 256, isMultiHeadDirect: true, mzfMode: .off)
            let opPol = try QWLSAOperator(hal: hal, geometry: geo, config: cfgPol, indexDim: 64,
                                          layerWeights: lw, maxContext: 8192, maxPrefillChunk: 256, isMultiHeadDirect: true, mzfMode: .polarNAX)
            XCTAssertEqual(hal.postFreezeMissCount, 0)
            XCTAssertTrue(opPol.usesPolarMHKeys)
            XCTAssertLessThan(opPol.region.length, opOff.region.length, "Polar MH-Direct <=64K must save coarse-pool RAM")

            let totalTok = 1540, needleBlk = 91
            var qBits = [UInt16](repeating: 0, count: totalTok * geo.qProjOut)
            var kBits = [UInt16](repeating: 0, count: totalTok * geo.kvChannels)
            for t in 0..<totalTok {
                let isNeedle = (t / 4) == needleBlk
                let isQuery = (t >= totalTok - 4)
                for h in 0..<geo.kvHeads {
                    for d in 0..<sliceDim {
                        let v: Float = isNeedle ? ((d & 1 == 0 ? 1.8 : -1.5) * Float(1 + (d % 3))) : Self.prng(t * 97 + h * 13 + d, scale: 0.2)
                        kBits[t * geo.kvChannels + h * sliceDim + d] = Float16(v).bitPattern
                    }
                }
                for h in 0..<geo.qHeads {
                    for d in 0..<sliceDim {
                        let v: Float = isQuery ? ((d & 1 == 0 ? 1.8 : -1.5) * Float(1 + (d % 3))) : Self.prng(t * 53 + h * 7 + d, scale: 0.2)
                        qBits[t * geo.qProjOut + h * sliceDim + d] = Float16(v).bitPattern
                    }
                }
            }
            let qBuf = hal.device.makeBuffer(bytes: qBits, length: qBits.count * 2, options: .storageModeShared)!
            let kBuf = hal.device.makeBuffer(bytes: kBits, length: kBits.count * 2, options: .storageModeShared)!
            let qTV = QWTensorValue(region: QWMRegion(buffer: qBuf, base: 0, length: qBuf.length), offset: 0, shape: QWTensorShape([qBits.count], .f16))
            let kTV = QWTensorValue(region: QWMRegion(buffer: kBuf, base: 0, length: kBuf.length), offset: 0, shape: QWTensorShape([kBits.count], .f16))
            for s in stride(from: 0, to: totalTok, by: 256) {
                let n = min(256, totalTok - s)
                let (cb, enc) = try XCTUnwrap(hal.begin())
                opPol.encodeIndexAndCluster(enc, qgate: qTV.slice(byteOffset: s * geo.qProjOut * 2, count: n * geo.qProjOut),
                                            kIn: kTV.slice(byteOffset: s * geo.kvChannels * 2, count: n * geo.kvChannels),
                                            fullAttnLayer: 0, pos0: s, rows: n)
                hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
            }
            let runSelect = { (scalar: Bool) throws -> [Int32] in
                opPol.forceScalarMHScoring = scalar
                let (cb, enc) = try XCTUnwrap(hal.begin())
                opPol.encodeSelectBlocks(enc, fullAttnLayer: 0, pos0: totalTok - 4, rows: 4)
                hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
                let cnt = Int(opPol.region.pointer.advanced(by: opPol.blockCountScratch.offset).assumingMemoryBound(to: UInt32.self)[3])
                return Self.readI32(opPol.region.pointer, byteOffset: opPol.blockListScratch.offset + 3 * opPol.listStride * 4, count: cnt)
            }
            let fastList = try runSelect(false)
            let scalarList = try runSelect(true)
            XCTAssertTrue(fastList.contains(Int32(needleBlk)))
            XCTAssertTrue(scalarList.contains(Int32(needleBlk)))
            let overlap = Set(fastList).intersection(Set(scalarList)).count
            XCTAssertGreaterThanOrEqual(Double(overlap) / Double(max(1, fastList.count)), 0.95)

            let baseSnap = opPol.captureIndexerState(position: 1030, forceFull: true)
            opPol.setPinnedBaseState(baseSnap, position: 1030)
            let deltaSnap = opPol.captureIndexerState(position: totalTok)
            XCTAssertFalse(opOff.restoreIndexerState(baseSnap, position: 1030))
            let opClone = try QWLSAOperator(hal: hal, geometry: geo, config: cfgPol, indexDim: 64,
                                            layerWeights: lw, maxContext: 8192, maxPrefillChunk: 256, isMultiHeadDirect: true, mzfMode: .polarNAX)
            opClone.setPinnedBaseState(baseSnap, position: 1030)
            XCTAssertTrue(opClone.restoreIndexerState(deltaSnap, position: totalTok))
            XCTAssertEqual(opClone.captureIndexerState(position: totalTok, forceFull: true),
                           opPol.captureIndexerState(position: totalTok, forceFull: true))
        }
    }

    func testLSAWard512AndEmeansMultiRowNAXAndMMAParity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil)
        let desc = try Self.makeRepresentativeDescriptor(for: .museGlimmer)
        let geo = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geo)
        let totalRows = 4608, needlePool = 173, evalRows = 16
        for (dim, clusterBlk) in [(64, 512), (128, 512), (64, 4096), (128, 4096)] {
            let basis = QWLSASidecar.synthesizeDeterministicOrthogonalBasis(inDim: geo.lsaInputDim, indexDim: dim, seed: 0x5151)
            let lw = [QWLSAOperator.LayerWeights(physicalLayer: 3, wqIdxF16: basis, wkIdxF16: basis)]
            let cfg = QWLSAConfig(mode: .svd, budget: 256, clusterBlock: clusterBlk, mzfMode: .polarNAX)
            let op = try QWLSAOperator(hal: hal, geometry: geo, config: cfg, indexDim: dim,
                                       layerWeights: lw, maxContext: 8192, maxPrefillChunk: 512, mzfMode: .polarNAX)
            var qBits = [UInt16](repeating: 0, count: totalRows * geo.qProjOut)
            var kBits = [UInt16](repeating: 0, count: totalRows * geo.kvChannels)
            for t in 0..<totalRows {
                let isNeedle = (t / 4) == needlePool
                let isEval = (t >= totalRows - evalRows)
                for c in 0..<geo.kvChannels {
                    let v: Float = isNeedle ? (c & 1 == 0 ? 2.2 : -1.9) : Self.prng(t * 61 + c, scale: 0.18)
                    kBits[t * geo.kvChannels + c] = Float16(v).bitPattern
                }
                for c in 0..<geo.qProjOut {
                    let v: Float = isEval ? (c & 1 == 0 ? 2.2 : -1.9) : Self.prng(t * 43 + c, scale: 0.18)
                    qBits[t * geo.qProjOut + c] = Float16(v).bitPattern
                }
            }
            let qBuf = hal.device.makeBuffer(bytes: qBits, length: qBits.count * 2, options: .storageModeShared)!
            let kBuf = hal.device.makeBuffer(bytes: kBits, length: kBits.count * 2, options: .storageModeShared)!
            let qTV = QWTensorValue(region: QWMRegion(buffer: qBuf, base: 0, length: qBuf.length), offset: 0, shape: QWTensorShape([qBits.count], .f16))
            let kTV = QWTensorValue(region: QWMRegion(buffer: kBuf, base: 0, length: kBuf.length), offset: 0, shape: QWTensorShape([kBits.count], .f16))
            for s in stride(from: 0, to: totalRows - evalRows, by: 512) {
                let n = min(512, (totalRows - evalRows) - s)
                let (cb, enc) = try XCTUnwrap(hal.begin())
                op.encodeIndexAndCluster(enc, qgate: qTV.slice(byteOffset: s * geo.qProjOut * 2, count: n * geo.qProjOut),
                                         kIn: kTV.slice(byteOffset: s * geo.kvChannels * 2, count: n * geo.kvChannels),
                                         fullAttnLayer: 0, pos0: s, rows: n)
                hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
            }
            let p0 = totalRows - evalRows
            let (cb1, enc1) = try XCTUnwrap(hal.begin())
            op.encodeIndexAndCluster(enc1, qgate: qTV.slice(byteOffset: p0 * geo.qProjOut * 2, count: evalRows * geo.qProjOut),
                                     kIn: kTV.slice(byteOffset: p0 * geo.kvChannels * 2, count: evalRows * geo.kvChannels),
                                     fullAttnLayer: 0, pos0: p0, rows: evalRows)
            enc1.memoryBarrier(scope: .buffers)
            op.encodeSelectBlocks(enc1, fullAttnLayer: 0, pos0: p0, rows: evalRows)
            hal.end(cb1, enc1); cb1.waitUntilCompleted(); XCTAssertNil(cb1.error)
            let cntBatch = Int(op.region.pointer.advanced(by: op.blockCountScratch.offset).assumingMemoryBound(to: UInt32.self)[evalRows - 1])
            let lastOff = op.blockListScratch.offset + (evalRows - 1) * op.listStride * 4
            let listBatch = Self.readI32(op.region.pointer, byteOffset: lastOff, count: cntBatch)

            // Compare against T=1 single-row scalar path at the final row!
            let (cb2, enc2) = try XCTUnwrap(hal.begin())
            op.encodeIndexAndCluster(enc2, qgate: qTV.slice(byteOffset: (totalRows - 1) * geo.qProjOut * 2, count: geo.qProjOut),
                                     kIn: kTV.slice(byteOffset: (totalRows - 1) * geo.kvChannels * 2, count: geo.kvChannels),
                                     fullAttnLayer: 0, pos0: totalRows - 1, rows: 1)
            enc2.memoryBarrier(scope: .buffers)
            op.encodeSelectBlocks(enc2, fullAttnLayer: 0, pos0: totalRows - 1, rows: 1)
            hal.end(cb2, enc2); cb2.waitUntilCompleted(); XCTAssertNil(cb2.error)
            let cntT1 = Int(op.region.pointer.advanced(by: op.blockCountScratch.offset).assumingMemoryBound(to: UInt32.self)[0])
            let listT1 = Self.readI32(op.region.pointer, byteOffset: op.blockListScratch.offset, count: cntT1)
            XCTAssertTrue(listBatch.contains(Int32(needlePool)), "Missed needle at dim=\(dim) cluster=\(clusterBlk)")
            XCTAssertTrue(listT1.contains(Int32(needlePool)))
            let overlap = Set(listBatch).intersection(Set(listT1)).count
            XCTAssertGreaterThanOrEqual(Double(overlap) / Double(max(1, listT1.count)), 0.96)
        }
    }

    func test256dQSAEmeansNAXCoarseAndCandsParity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || QWDeviceCaps.current?.isMetal4TensorCapable != true)
        let desc = try Self.makeRepresentativeDescriptor(for: .qwen38FlashNext)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        let pCoarseRef = try hal.pipeline("qwg_emeans_qsa_score_coarse")
        let pCoarseNAX = try hal.pipeline("qwg_emeans_qsa_score_coarse_nax")
        let pCandsRef = try hal.pipeline("qwg_emeans_qsa_score_cands")
        let pCandsNAX = try hal.pipeline("qwg_emeans_qsa_score_cands_nax")
        let di = 256, T = 4, numClusters = 192, nCand = 140
        for ni in [4, 16] {
            let qVals = (0..<(T * ni * di)).map { Self.prng($0 + 17, scale: 0.5) }
            let centVals = (0..<(numClusters * di)).map { Float16(Self.prng($0 + 901, scale: 0.5)).bitPattern }
            let spans = (0..<numClusters).flatMap { [UInt16($0 * 2), UInt16(4)] }
            let qBuf = hal.device.makeBuffer(bytes: qVals, length: qVals.count * 4, options: .storageModeShared)!
            let centBuf = hal.device.makeBuffer(bytes: centVals, length: centVals.count * 2, options: .storageModeShared)!
            let spanBuf = hal.device.makeBuffer(bytes: spans, length: spans.count * 2, options: .storageModeShared)!
            let csRef = hal.device.makeBuffer(length: T * numClusters * 4, options: .storageModeShared)!
            let csNAX = hal.device.makeBuffer(length: T * numClusters * 4, options: .storageModeShared)!
            let hRef = hal.device.makeBuffer(length: T * 512 * 4, options: .storageModeShared)!
            let hNAX = hal.device.makeBuffer(length: T * 512 * 4, options: .storageModeShared)!
            memset(hRef.contents(), 0, hRef.length); memset(hNAX.contents(), 0, hNAX.length)

            let rmsOff = ((nCand * 128 + 255) & ~255)
            let poolBuf = hal.device.makeBuffer(length: rmsOff + nCand * 2 + 256, options: .storageModeShared)!
            for i in 0..<(nCand * 128) { poolBuf.contents().storeBytes(of: UInt8((i * 19 + 3) & 0xFF), toByteOffset: i, as: UInt8.self) }
            for i in 0..<nCand { poolBuf.contents().storeBytes(of: Float16(0.4 + 0.05 * Float(i % 7)).bitPattern, toByteOffset: rmsOff + i * 2, as: UInt16.self) }
            let candPoolsVals = (0..<(T * nCand)).map { UInt32($0 % nCand) }
            let candStateVals: [UInt32] = (0..<T).flatMap { _ in [UInt32(nCand), UInt32(0)] }
            let cpBuf = hal.device.makeBuffer(bytes: candPoolsVals, length: candPoolsVals.count * 4, options: .storageModeShared)!
            let cstBuf = hal.device.makeBuffer(bytes: candStateVals, length: candStateVals.count * 4, options: .storageModeShared)!
            let cuRef = hal.device.makeBuffer(length: T * nCand * 4, options: .storageModeShared)!
            let cuNAX = hal.device.makeBuffer(length: T * nCand * 4, options: .storageModeShared)!

            var prm = QWCoarsePoolIndex.SelectParams(
                T: T, pos0: 16384, indexDim: di, budgetBlocks: 512, windowBlocks: 32,
                hasSink: false, writeCount: false, listStride: 640, rowStep: 1, maxRow: T,
                clusterStride: numClusters, probeClusters: 32, candCap: nCand,
                qChannels: 0, idxHeads: ni, poolShift: 2, polarRmsByteOff: rmsOff
            )
            let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(pCoarseRef)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(centBuf, offset: 0, index: 1)
            enc.setBuffer(spanBuf, offset: 0, index: 2); enc.setBuffer(csRef, offset: 0, index: 3)
            enc.setBuffer(hRef, offset: 0, index: 4); enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pCoarseNAX)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(centBuf, offset: 0, index: 1)
            enc.setBuffer(spanBuf, offset: 0, index: 2); enc.setBuffer(csNAX, offset: 0, index: 3)
            enc.setBuffer(hNAX, offset: 0, index: 4); enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (numClusters + 63) / 64, height: (T + 7) / 8, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pCandsRef)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(poolBuf, offset: 0, index: 1)
            enc.setBuffer(cstBuf, offset: 0, index: 2); enc.setBuffer(cpBuf, offset: 0, index: 3)
            enc.setBuffer(cuRef, offset: 0, index: 4); enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pCandsNAX)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(poolBuf, offset: 0, index: 1)
            enc.setBuffer(cstBuf, offset: 0, index: 2); enc.setBuffer(cpBuf, offset: 0, index: 3)
            enc.setBuffer(cuNAX, offset: 0, index: 4); enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (nCand + 63) / 64, height: T, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: ni == 4 ? 64 : 128, height: 1, depth: 1))
            hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)

            let u32ToF = { (u: UInt32) -> Float in
                let b = (u & 0x80000000) != 0 ? (u & 0x7FFFFFFF) : ~u
                return Float(bitPattern: b)
            }
            let cR = csRef.contents().assumingMemoryBound(to: UInt32.self)
            let cN = csNAX.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<(T * numClusters) { XCTAssertLessThan(abs(u32ToF(cR[i]) - u32ToF(cN[i])), 2e-2) }
            let uR = cuRef.contents().assumingMemoryBound(to: UInt32.self)
            let uN = cuNAX.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<(T * nCand) { XCTAssertLessThan(abs(u32ToF(uR[i]) - u32ToF(uN[i])), 2e-2) }
        }
    }

    func testHCA8TGTopKZeroULPAndSublinearOver64KScratchCap() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil)
        let desc = try Self.makeRepresentativeDescriptor(for: .deepseekV41)
        let geo = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        try hal.prewarm(specs: QWHCAAttnOperator.requiredPipelineSpecs(
            halCaps: hal.caps, hasSub2SHVQ: false, hasLearnedIndexer: true, effKVMode: .q4))
        hal.freezePipelines()
        let op140K = try QWHCAAttnOperator(
            hal: hal, geometry: geo, numHcaLayers: 2,
            maxContext: 140_000, maxPrefillChunk: 32, hcaLayers: [0, 1], kvMode: .q4, mzfMode: .polarNAX)
        XCTAssertEqual(hal.postFreezeMissCount, 0)
        XCTAssertEqual(op140K.idxScoreStride, QWHCAAttnOperator.hcaFlatScoreCap, "140K HCA must cap flat score stride at 65,536")
        XCTAssertNotNil(op140K.layers[0].coarseCSR, "KV-source HCA layer >64K slots must allocate coarseCSR")

        let pRef = try hal.pipeline("qwg_hca_idx_topk")
        let pPart = try hal.pipeline("qwg_hca_idx_topk_part")
        let pMerge = try hal.pipeline("qwg_hca_idx_topk_merge")
        let T = 3, strideCols = 6400, topK = 64
        var scores = [Float](repeating: 0, count: T * strideCols)
        for i in 0..<scores.count {
            scores[i] = (i % 19 == 0) ? 1.25 : max(0, Self.prng(i + 33, scale: 2.0)) // deliberate exact ties!
        }
        let sBuf = hal.device.makeBuffer(bytes: scores, length: scores.count * 4, options: .storageModeShared)!
        let candBlks = (0..<(T * 64)).map { Int32(($0 % 64) * 2) }
        let candCnts = [Int32](repeating: 48, count: T)
        let cbBuf = hal.device.makeBuffer(bytes: candBlks, length: candBlks.count * 4, options: .storageModeShared)!
        let ccBuf = hal.device.makeBuffer(bytes: candCnts, length: candCnts.count * 4, options: .storageModeShared)!
        let partS = hal.device.makeBuffer(length: T * 8 * topK * 4, options: .storageModeShared)!
        let partI = hal.device.makeBuffer(length: T * 8 * topK * 4, options: .storageModeShared)!
        let outRef = hal.device.makeBuffer(length: T * 128 * 4, options: .storageModeShared)!
        let outNew = hal.device.makeBuffer(length: T * 128 * 4, options: .storageModeShared)!
        let cntRef = hal.device.makeBuffer(length: T * 4, options: .storageModeShared)!
        let cntNew = hal.device.makeBuffer(length: T * 4, options: .storageModeShared)!

        for mode: UInt32 in [0, 1, 2] {
            var prm = QWHCAAttnOperator.IdxTopKParams(
                batchRows: UInt32(T), rowOffset: 0, pos0: 12_000, compressRatio: 2,
                scoreStride: UInt32(strideCols), outStride: 128, candStride: 64,
                topK: UInt32(topK), blockSize: 8, mode: mode
            )
            let plen = MemoryLayout<QWHCAAttnOperator.IdxTopKParams>.stride
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(pRef)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
            enc.setBuffer(ccBuf, offset: 0, index: 2); enc.setBuffer(outRef, offset: 0, index: 3)
            enc.setBuffer(cntRef, offset: 0, index: 4); enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pPart)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(ccBuf, offset: 0, index: 1)
            enc.setBuffer(partS, offset: 0, index: 2); enc.setBuffer(partI, offset: 0, index: 3)
            enc.setBytes(&prm, length: plen, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pMerge)
            enc.setBuffer(partS, offset: 0, index: 0); enc.setBuffer(partI, offset: 0, index: 1)
            enc.setBuffer(cbBuf, offset: 0, index: 2); enc.setBuffer(outNew, offset: 0, index: 3)
            enc.setBuffer(cntNew, offset: 0, index: 4); enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)

            let cR = Array(UnsafeBufferPointer(start: cntRef.contents().assumingMemoryBound(to: Int32.self), count: T))
            let cN = Array(UnsafeBufferPointer(start: cntNew.contents().assumingMemoryBound(to: Int32.self), count: T))
            XCTAssertEqual(cR, cN, "HCA 8-TG Top-K count mismatch at mode=\(mode)")
            for r in 0..<T {
                let k = Int(cR[r])
                let lR = Array(UnsafeBufferPointer(start: outRef.contents().assumingMemoryBound(to: Int32.self).advanced(by: r * 128), count: k))
                let lN = Array(UnsafeBufferPointer(start: outNew.contents().assumingMemoryBound(to: Int32.self).advanced(by: r * 128), count: k))
                XCTAssertEqual(lR, lN, "HCA 8-TG Top-K 0-ULP index mismatch at mode=\(mode) row=\(r)")
            }
        }
    }

    func testSMQA8TGTopKZeroULPAndPagedEmeansRecall() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeRepresentativeDescriptor(for: .qwen3Dense)))
        let pRef = try hal.pipeline("qwg_smqa_indexer_select")
        let pPart = try hal.pipeline("qwg_smqa_mzf_topk_part")
        let pMerge = try hal.pipeline("qwg_smqa_mzf_topk_merge")
        let T = 3, N = 18_000, topK = 128, listStride = 256
        var scores = [Float](repeating: 0, count: T * N)
        for i in 0..<scores.count { scores[i] = (i % 23 == 0) ? 0.875 : max(0, Self.prng(i + 71, scale: 1.5)) }
        let sBuf = hal.device.makeBuffer(bytes: scores, length: scores.count * 4, options: .storageModeShared)!
        let partS = hal.device.makeBuffer(length: T * 8 * topK * 4, options: .storageModeShared)!
        let partI = hal.device.makeBuffer(length: T * 8 * topK * 4, options: .storageModeShared)!
        let outRef = hal.device.makeBuffer(length: T * listStride * 4, options: .storageModeShared)!
        let outNew = hal.device.makeBuffer(length: T * listStride * 4, options: .storageModeShared)!
        let cntRef = hal.device.makeBuffer(length: T * 4, options: .storageModeShared)!
        let cntNew = hal.device.makeBuffer(length: T * 4, options: .storageModeShared)!
        struct SMQASelPrm { var T, pos0, idxDim, idxHeads, topK, scoreStride, listStride: UInt32 }
        var prm = SMQASelPrm(T: UInt32(T), pos0: UInt32(N - T), idxDim: 128, idxHeads: 4,
                             topK: UInt32(topK), scoreStride: UInt32(N), listStride: UInt32(listStride))
        let plen = MemoryLayout<SMQASelPrm>.stride
        let (cb, enc) = try XCTUnwrap(hal.begin())
        enc.setComputePipelineState(pRef)
        enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(outRef, offset: 0, index: 1)
        enc.setBuffer(cntRef, offset: 0, index: 2); enc.setBytes(&prm, length: plen, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pPart)
        enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(partS, offset: 0, index: 1)
        enc.setBuffer(partI, offset: 0, index: 2); enc.setBytes(&prm, length: plen, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 8, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(pMerge)
        enc.setBuffer(partS, offset: 0, index: 0); enc.setBuffer(partI, offset: 0, index: 1)
        enc.setBuffer(outNew, offset: 0, index: 2); enc.setBuffer(cntNew, offset: 0, index: 3)
        enc.setBytes(&prm, length: plen, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
        for r in 0..<T {
            let kR = Int(cntRef.contents().assumingMemoryBound(to: Int32.self)[r])
            let kN = Int(cntNew.contents().assumingMemoryBound(to: Int32.self)[r])
            XCTAssertEqual(kR, kN)
            let lR = Array(UnsafeBufferPointer(start: outRef.contents().assumingMemoryBound(to: Int32.self).advanced(by: r * listStride), count: kR))
            let lN = Array(UnsafeBufferPointer(start: outNew.contents().assumingMemoryBound(to: Int32.self).advanced(by: r * listStride), count: kN))
            XCTAssertEqual(lR, lN, "sMQA 8-TG Top-K must match single-TG 0-ULP at row \(r)")
        }
    }

    func testMBSASmallBatch40CoreSelectPartAndMergeZeroULP() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil)
        let desc = try Self.makeRepresentativeDescriptor(for: .maxwellMoE)
        let geo = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let pRef = try hal.pipeline("qwg_mbsa_select_blocks")
        let pPart = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_mbsa_select_part_nax")
            : try hal.pipeline("qwg_mbsa_select_part_mma")
        let pMerge = try hal.pipeline("qwg_mbsa_select_merge")
        let maxKeys = 4608, idxH = 4, kvH = 4, d = 128, listStride = 20
        let rmsOff = ((maxKeys * 64 + 255) & ~255)
        let kPolar = hal.device.makeBuffer(length: rmsOff + maxKeys * 2 + 256, options: .storageModeShared)!
        for i in 0..<(maxKeys * 64) { kPolar.contents().storeBytes(of: UInt8((i * 29 + 7) & 0xFF), toByteOffset: i, as: UInt8.self) }
        for i in 0..<maxKeys { kPolar.contents().storeBytes(of: Float16(0.35 + 0.04 * Float(i % 9)).bitPattern, toByteOffset: rmsOff + i * 2, as: UInt16.self) }
        for rows in [1, 2, 5, 8] {
            let pos0 = 4200
            let qVals = (0..<(rows * idxH * d)).map { Float16(Self.prng($0 + rows * 313, scale: 0.6)).bitPattern }
            let qBuf = hal.device.makeBuffer(bytes: qVals, length: qVals.count * 2, options: .storageModeShared)!
            let outRef = hal.device.makeBuffer(length: rows * kvH * listStride * 4, options: .storageModeShared)!
            let outNew = hal.device.makeBuffer(length: rows * kvH * listStride * 4, options: .storageModeShared)!
            let cntRef = hal.device.makeBuffer(length: rows * kvH * 4, options: .storageModeShared)!
            let cntNew = hal.device.makeBuffer(length: rows * kvH * 4, options: .storageModeShared)!
            let partS = hal.device.makeBuffer(length: rows * kvH * 64 * 32 * 4, options: .storageModeShared)!
            let partI = hal.device.makeBuffer(length: rows * kvH * 64 * 32 * 4, options: .storageModeShared)!
            let totalBlocks = (pos0 + rows + 127) / 128
            let numParts = min(64, max(2, (totalBlocks + 3) / 4))
            let packedHeads = UInt32(kvH) | (UInt32(idxH) << 16)
            let packedDim = UInt32(d) | (UInt32(rmsOff >> 8) << 9)
            var p0Ref: (UInt32, UInt32, UInt32, UInt32) = (UInt32(pos0), packedHeads, packedDim, 128)
            var p1Ref: (UInt32, UInt32, UInt32, UInt32) = (2, 2, 8, UInt32(listStride))
            var fp = QWMBSAAttnOperator.SelectFastParams(
                pos0: UInt32(pos0), rows: UInt32(rows), kvHeads: UInt32(kvH), idxHeads: UInt32(idxH),
                blockSize: 128, prefixBlks: 2, localBlks: 2, remoteBlks: 8,
                listStride: UInt32(listStride), numParts: UInt32(numParts),
                polarRmsByteOff: UInt32(rmsOff), pad: 0
            )
            let fplen = MemoryLayout<QWMBSAAttnOperator.SelectFastParams>.stride
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(pRef)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kPolar, offset: 0, index: 1)
            enc.setBuffer(outRef, offset: 0, index: 2); enc.setBuffer(cntRef, offset: 0, index: 3)
            enc.setBytes(&p0Ref, length: 16, index: 4); enc.setBytes(&p1Ref, length: 16, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: kvH, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pPart)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kPolar, offset: 0, index: 1)
            enc.setBuffer(partS, offset: 0, index: 2); enc.setBuffer(partI, offset: 0, index: 3)
            enc.setBytes(&fp, length: fplen, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: kvH, height: numParts, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pMerge)
            enc.setBuffer(partS, offset: 0, index: 0); enc.setBuffer(partI, offset: 0, index: 1)
            enc.setBuffer(outNew, offset: 0, index: 2); enc.setBuffer(cntNew, offset: 0, index: 3)
            enc.setBytes(&fp, length: fplen, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: kvH, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)

            for rc in 0..<(rows * kvH) {
                let cR = Int(cntRef.contents().assumingMemoryBound(to: Int32.self)[rc])
                let cN = Int(cntNew.contents().assumingMemoryBound(to: Int32.self)[rc])
                XCTAssertEqual(cR, cN, "MBSA rows=\(rows) count mismatch at rc=\(rc)")
                let lR = Array(UnsafeBufferPointer(start: outRef.contents().assumingMemoryBound(to: Int32.self).advanced(by: rc * listStride), count: cR))
                let lN = Array(UnsafeBufferPointer(start: outNew.contents().assumingMemoryBound(to: Int32.self).advanced(by: rc * listStride), count: cN))
                XCTAssertEqual(lR, lN, "MBSA rows=\(rows) 0-ULP block list mismatch at rc=\(rc)")
            }
        }
    }

    func testSMQAPagedEmeansStageClusterAndSelectRecall() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeRepresentativeDescriptor(for: .qwen3Dense)))
        let pPack = try hal.pipeline("qwg_smqa_mzf_indexer_knorm_pack")
        let pStage = try hal.pipeline("qwg_smqa_emeans_stage_macros")
        let pCoarse = try hal.pipeline("qwg_smqa_emeans_score_coarse")
        let pCands = try hal.pipeline("qwg_smqa_emeans_score_cands")
        let pFallback = try hal.pipeline("qwg_smqa_emeans_flat_fallback")
        let pipes = try QWCoarsePoolIndex.Pipelines(hal: hal)

        let nMacros = 6, totalTok = nMacros * 1024, nPages = totalTok / 256, needleTok = 2317, topK = 128, listStride = 256
        let pageTable = (0..<nPages).map { Int32((nPages - 1) - $0) } // reversed physical page IDs verify paged indirection!
        let ptBuf = hal.device.makeBuffer(bytes: pageTable, length: pageTable.count * 4, options: .storageModeShared)!
        let idxKPool = hal.device.makeBuffer(length: nPages * 16_896, options: .storageModeShared)!
        let stagedBuf = hal.device.makeBuffer(length: nMacros * 1024 * 128 * 2, options: .storageModeShared)!

        let f32ToBF16 = { (f: Float) -> UInt16 in UInt16(truncatingIfNeeded: (f.bitPattern &+ 0x7FFF) >> 16) }
        var rawK = [UInt16](repeating: 0, count: totalTok * 128)
        for t in 0..<totalTok {
            for d in 0..<128 {
                let v: Float = (t == needleTok) ? (d & 1 == 0 ? 3.0 : -2.6) : Self.prng(t * 79 + d, scale: 0.25)
                rawK[t * 128 + d] = f32ToBF16(v)
            }
        }
        let rawKBuf = hal.device.makeBuffer(bytes: rawK, length: rawK.count * 2, options: .storageModeShared)!
        let rawWBuf = hal.device.makeBuffer(bytes: [UInt16](repeating: f32ToBF16(1.0), count: totalTok * 4), length: totalTok * 8, options: .storageModeShared)!
        let kNormW = hal.device.makeBuffer(bytes: [UInt16](repeating: f32ToBF16(1.0), count: 128), length: 256, options: .storageModeShared)!
        let kNormB = hal.device.makeBuffer(bytes: [UInt16](repeating: 0, count: 128), length: 256, options: .storageModeShared)!
        let wScaledOut = hal.device.makeBuffer(length: totalTok * 16, options: .storageModeShared)!
        struct KNormPrm { var T, pos0, idxDim, idxHeads, kStride, wStride: UInt32; var eps, weightsScale: Float }
        var kp = KNormPrm(T: UInt32(totalTok), pos0: 0, idxDim: 128, idxHeads: 4, kStride: 128, wStride: 4, eps: 1e-5, weightsScale: 1.0)

        let centBuf = hal.device.makeBuffer(length: nMacros * 64 * 128 * 2, options: .storageModeShared)!
        let memBuf = hal.device.makeBuffer(length: nMacros * 1024 * 2, options: .storageModeShared)!
        let spanBuf = hal.device.makeBuffer(length: nMacros * 64 * 4, options: .storageModeShared)!
        let qIdxVals: [UInt16] = (0..<(4 * 128)).map { f32ToBF16(($0 % 128) & 1 == 0 ? 3.0 : -2.6) }
        let qIdxBuf = hal.device.makeBuffer(bytes: qIdxVals, length: qIdxVals.count * 2, options: .storageModeShared)!
        let wQueryBuf = hal.device.makeBuffer(bytes: [Float](repeating: 0.25, count: 4), length: 16, options: .storageModeShared)!
        let scSizes = QWCoarsePoolIndex.scratchByteSizes(maxBatchRows: 1, maxClusters: nMacros * 64, candCap: 4096)
        let cScoreB = hal.device.makeBuffer(length: scSizes.cScore, options: .storageModeShared)!
        let uHistB = hal.device.makeBuffer(length: scSizes.uHist, options: .storageModeShared)!
        let cStateB = hal.device.makeBuffer(length: scSizes.candState, options: .storageModeShared)!
        let cPoolsB = hal.device.makeBuffer(length: scSizes.candPools, options: .storageModeShared)!
        let cUB = hal.device.makeBuffer(length: scSizes.candU, options: .storageModeShared)!
        memset(uHistB.contents(), 0, uHistB.length); memset(cStateB.contents(), 0, cStateB.length)
        let outList = hal.device.makeBuffer(length: listStride * 4, options: .storageModeShared)!
        let outCnt = hal.device.makeBuffer(length: 4, options: .storageModeShared)!

        let (cb, enc) = try XCTUnwrap(hal.begin())
        enc.setComputePipelineState(pPack)
        enc.setBuffer(rawKBuf, offset: 0, index: 0); enc.setBuffer(rawWBuf, offset: 0, index: 1)
        enc.setBuffer(kNormW, offset: 0, index: 2); enc.setBuffer(kNormB, offset: 0, index: 3)
        enc.setBuffer(idxKPool, offset: 0, index: 4); enc.setBuffer(ptBuf, offset: 0, index: 5)
        enc.setBuffer(wScaledOut, offset: 0, index: 6); enc.setBytes(&kp, length: MemoryLayout<KNormPrm>.stride, index: 7)
        enc.setBuffer(qIdxBuf, offset: 0, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: totalTok, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        var stPrm = SIMD4<UInt32>(0, UInt32(nMacros), 1, 128)
        enc.setComputePipelineState(pStage)
        enc.setBuffer(idxKPool, offset: 0, index: 0); enc.setBuffer(ptBuf, offset: 0, index: 1)
        enc.setBuffer(stagedBuf, offset: 0, index: 2); enc.setBytes(&stPrm, length: 16, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: nMacros, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        var zeroU: UInt32 = 0; var cntU = UInt32(nMacros); var dimU: UInt32 = 128
        enc.setComputePipelineState(pipes.cluster1024)
        enc.setBuffer(stagedBuf, offset: 0, index: 0); enc.setBuffer(centBuf, offset: 0, index: 1)
        enc.setBuffer(memBuf, offset: 0, index: 2); enc.setBuffer(spanBuf, offset: 0, index: 3)
        enc.setBytes(&zeroU, length: 4, index: 4); enc.setBytes(&cntU, length: 4, index: 5); enc.setBytes(&dimU, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: nMacros, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        var sp = QWCoarsePoolIndex.SelectParams(
            T: 1, pos0: totalTok - 1, indexDim: 128, budgetBlocks: topK, windowBlocks: 0,
            hasSink: false, writeCount: true, listStride: listStride, rowStep: 1, maxRow: 1,
            clusterStride: nMacros * 64, probeClusters: 48, candCap: 4096,
            qChannels: 0, idxHeads: 4, poolShift: 0, flags: 0x80
        )
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
        let tpg = MTLSize(width: 256, height: 1, depth: 1)
        enc.setComputePipelineState(pCoarse)
        enc.setBuffer(qIdxBuf, offset: 0, index: 0); enc.setBuffer(wQueryBuf, offset: 0, index: 1)
        enc.setBuffer(centBuf, offset: 0, index: 2); enc.setBuffer(spanBuf, offset: 0, index: 3)
        enc.setBuffer(cScoreB, offset: 0, index: 4); enc.setBuffer(uHistB, offset: 0, index: 5)
        enc.setBytes(&sp, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (nMacros * 64 + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: tpg)
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pipes.collect)
        enc.setBuffer(cScoreB, offset: 0, index: 0); enc.setBuffer(uHistB, offset: 0, index: 1)
        enc.setBuffer(spanBuf, offset: 0, index: 2); enc.setBuffer(memBuf, offset: 0, index: 3)
        enc.setBuffer(cStateB, offset: 0, index: 4); enc.setBuffer(cPoolsB, offset: 0, index: 5)
        enc.setBytes(&sp, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: tpg)
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pCands)
        enc.setBuffer(qIdxBuf, offset: 0, index: 0); enc.setBuffer(wQueryBuf, offset: 0, index: 1)
        enc.setBuffer(idxKPool, offset: 0, index: 2); enc.setBuffer(ptBuf, offset: 0, index: 3)
        enc.setBuffer(cStateB, offset: 0, index: 4); enc.setBuffer(cPoolsB, offset: 0, index: 5)
        enc.setBuffer(cUB, offset: 0, index: 6); enc.setBytes(&sp, length: plen, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 4096 / 8, height: 1, depth: 1), threadsPerThreadgroup: tpg)
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pipes.finalize)
        enc.setBuffer(cStateB, offset: 0, index: 0); enc.setBuffer(cPoolsB, offset: 0, index: 1)
        enc.setBuffer(cUB, offset: 0, index: 2); enc.setBuffer(outList, offset: 0, index: 3)
        enc.setBuffer(outCnt, offset: 0, index: 4); enc.setBytes(&sp, length: plen, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: tpg)
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pFallback)
        enc.setBuffer(qIdxBuf, offset: 0, index: 0); enc.setBuffer(wQueryBuf, offset: 0, index: 1)
        enc.setBuffer(idxKPool, offset: 0, index: 2); enc.setBuffer(ptBuf, offset: 0, index: 3)
        enc.setBuffer(cStateB, offset: 0, index: 4); enc.setBuffer(outList, offset: 0, index: 5)
        enc.setBuffer(outCnt, offset: 0, index: 6); enc.setBytes(&sp, length: plen, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: tpg)
        hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)

        let gotCnt = Int(outCnt.contents().assumingMemoryBound(to: Int32.self)[0])
        XCTAssertEqual(gotCnt, topK)
        let gotList = Array(UnsafeBufferPointer(start: outList.contents().assumingMemoryBound(to: Int32.self), count: gotCnt))
        XCTAssertTrue(gotList.contains(Int32(needleTok)), "sMQA paged Polar-LM4 e-means must recall planted needle \(needleTok)")
    }
}
