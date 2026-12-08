// QWMoETreeDraftBuilderTests.swift — Unit tests for QWMoETreeDraftBuilder (ES-Tree).

import Foundation
import XCTest
@testable import QWMTP
import QWCore

final class QWMoETreeDraftBuilderTests: XCTestCase {
    private func makeInkling2MoEPolicy() throws -> QWMoECostDraftPolicy {
        let cfg: [String: Any] = [
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "vocab_size": 131_072,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "max_position_embeddings": 1_048_576,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 768,
            "eos_token_id": 2,
        ]
        let data = try JSONSerialization.data(withJSONObject: cfg)
        let geom = QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
        return QWMoECostDraftPolicy(geometry: geom, effectiveLayerVisits: 24)
    }

    func testEmptyDraftsReturnsRootOnly() throws {
        let policy = try makeInkling2MoEPolicy()
        let plan = QWMoETreeDraftBuilder.build(
            anchorToken: 42, linearDrafts: [], policy: policy
        ) { _, _ in [] }
        XCTAssertEqual(plan.tokens, [42])
        XCTAssertEqual(plan.parents, [-1])
        XCTAssertFalse(plan.isBranching)
    }

    func testHighConfidenceLinearSpineStaysLinear() throws {
        let policy = try makeInkling2MoEPolicy()
        let drafts = [10, 20, 30, 40, 50]
        let plan = QWMoETreeDraftBuilder.build(
            anchorToken: 1,
            linearDrafts: drafts,
            policy: policy,
            maxNodes: 8,
            treeOverheadMultiplier: 0.98
        ) { depth, _ in
            [(drafts[depth], Float(0.95)), (900 + depth, Float(0.02))]
        }
        XCTAssertFalse(plan.isBranching)
        XCTAssertEqual(plan.tokens.first, 1)
        XCTAssertEqual(plan.parents, Array((-1)..<(plan.tokens.count - 1)))
    }

    func testBimodalDepthZeroSelectsSiblingBranchAndSpineFirstOrdering() throws {
        let policy = try makeInkling2MoEPolicy()
        let drafts = [100, 101, 102, 103]
        let plan = QWMoETreeDraftBuilder.build(
            anchorToken: 1,
            linearDrafts: drafts,
            policy: policy,
            maxNodes: 8,
            maxChildrenPerNode: 4,
            treeOverheadMultiplier: 0.98
        ) { depth, parentTok in
            if depth == 0 && parentTok == 1 {
                return [(100, 0.49), (200, 0.44), (300, 0.03)]
            }
            if depth == 1 && parentTok == 100 {
                return [(101, 0.85), (201, 0.05)]
            }
            if depth == 1 && parentTok == 200 {
                return [(210, 0.80), (211, 0.08)]
            }
            return [(drafts[min(depth, drafts.count - 1)], 0.25), (900 + depth, 0.05)]
        }
        XCTAssertTrue(plan.isBranching, "High-mass alternative branch should beat deep uncertain tail")
        XCTAssertLessThanOrEqual(plan.tokens.count, 8)
        XCTAssertEqual(plan.parents[0], -1)
        XCTAssertTrue(plan.tokens.contains(200))

        // Verify topological order (parent < node) and primary-spine-first contiguous prefix.
        for u in 1..<plan.tokens.count {
            XCTAssertGreaterThanOrEqual(plan.parents[u], 0)
            XCTAssertLessThan(plan.parents[u], u)
        }
        XCTAssertEqual(plan.tokens[1], 100)
        XCTAssertEqual(plan.parents[1], 0)
        if plan.tokens.contains(101) {
            XCTAssertEqual(plan.tokens[2], 101)
            XCTAssertEqual(plan.parents[2], 1)
        }
    }

    func testDeduplicatesRepeatedSiblingTokens() throws {
        let policy = try makeInkling2MoEPolicy()
        let plan = QWMoETreeDraftBuilder.build(
            anchorToken: 7,
            linearDrafts: [50, 51],
            policy: policy,
            maxNodes: 8,
            treeOverheadMultiplier: 0.98
        ) { depth, _ in
            if depth == 0 {
                return [(50, 0.45), (50, 0.44), (60, 0.40)]
            }
            return [(51, 0.20)]
        }
        var childrenByParent: [Int: [Int]] = [:]
        for u in 1..<plan.tokens.count {
            childrenByParent[plan.parents[u], default: []].append(plan.tokens[u])
        }
        for (_, siblings) in childrenByParent {
            XCTAssertEqual(Set(siblings).count, siblings.count, "Duplicate sibling tokens must be filtered")
        }
    }
}
