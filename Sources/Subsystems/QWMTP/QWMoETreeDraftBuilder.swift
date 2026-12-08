// QWMoETreeDraftBuilder.swift — Submodular utility-per-byte ES-Tree builder over DFlash proposals.

import Foundation

/// Entropy-shaped sparse tree (`ES-Tree`) builder for MoE verify cost equalization (`ADR-026`).
public enum QWMoETreeDraftBuilder {
    public struct Plan: Sendable, Equatable {
        public let tokens: [Int]
        public let parents: [Int]
        public let isBranching: Bool
        public let expectedEmittedTokens: Double
        public let rootBranchProbSum: Float
        public let linearUtility: Double
        public let treeUtility: Double
        public let optimalLinearCount: Int
    }

    private struct RawNode {
        let token: Int
        let parent: Int
        let depth: Int
        let reachProb: Double
        let onPrimarySpine: Bool
    }

    private struct FrontierEntry {
        let parent: Int
        let token: Int
        let depth: Int
        let reachProb: Double
        let onPrimarySpine: Bool
    }

    /// Builds either a branching tree plan or optimal linear chain `[anchor] + linearDrafts.prefix(kOpt)`.
    public static func build(
        anchorToken: Int,
        linearDrafts: [Int],
        policy: QWMoECostDraftPolicy,
        maxNodes: Int = 8,
        maxChildrenPerNode: Int = 4,
        treeOverheadMultiplier: Double = 1.015,
        candidatesProvider: (_ depthIndex: Int, _ parentToken: Int) -> [(token: Int, prob: Float)]
    ) -> Plan {
        let maxD = linearDrafts.count
        let clampedMaxNodes = min(16, max(2, maxNodes))
        guard maxD > 0 else {
            return Plan(
                tokens: [anchorToken], parents: [-1], isBranching: false,
                expectedEmittedTokens: 1.0, rootBranchProbSum: 0.0,
                linearUtility: 0.0, treeUtility: 0.0, optimalLinearCount: 0
            )
        }

        let baseOverhead = policy.draftOverheadBytes
        let calibration = policy.confidenceCalibration

        var candCache: [(depth: Int, parent: Int, cands: [(token: Int, prob: Float)])] = []
        candCache.reserveCapacity(clampedMaxNodes)
        func cachedCandidates(depth: Int, parentToken: Int) -> [(token: Int, prob: Float)] {
            for entry in candCache where entry.depth == depth && entry.parent == parentToken {
                return entry.cands
            }
            let fresh = candidatesProvider(depth, parentToken)
            candCache.append((depth, parentToken, fresh))
            return fresh
        }

        // Evaluate linear spine & expand tree candidates in parallel.
        var nodes: [RawNode] = [
            RawNode(token: anchorToken, parent: -1, depth: 0, reachProb: 1.0, onPrimarySpine: true)
        ]
        nodes.reserveCapacity(clampedMaxNodes)
        var frontier: [FrontierEntry] = []
        frontier.reserveCapacity(clampedMaxNodes * maxChildrenPerNode)

        func enqueueChildren(ofNode idx: Int) {
            let parent = nodes[idx]
            guard parent.depth < maxD else { return }
            let spineToken = parent.onPrimarySpine ? linearDrafts[parent.depth] : nil
            let cands = cachedCandidates(depth: parent.depth, parentToken: parent.token)
            var added = 0
            var massBudget = 0.995
            var seenTokens: [Int] = []
            seenTokens.reserveCapacity(maxChildrenPerNode)

            func pushChild(token: Int, rawProb: Double, isSpine: Bool) {
                guard added < maxChildrenPerNode, !seenTokens.contains(token), massBudget > 0.0 else { return }
                let clampedRaw = rawProb.isFinite ? min(0.995, max(0.005, rawProb)) : 0.005
                let calProb = min(massBudget, min(0.995, clampedRaw * calibration))
                guard calProb > 0.0 else { return }
                seenTokens.append(token)
                massBudget -= calProb
                frontier.append(FrontierEntry(
                    parent: idx, token: token, depth: parent.depth + 1,
                    reachProb: parent.reachProb * calProb, onPrimarySpine: isSpine
                ))
                added += 1
            }

            if let sTok = spineToken {
                let sProb = cands.first(where: { $0.token == sTok }).map { Double($0.prob) } ?? 0.5
                pushChild(token: sTok, rawProb: sProb, isSpine: true)
            }
            for cand in cands {
                if added >= maxChildrenPerNode { break }
                if let sTok = spineToken, cand.token == sTok { continue }
                pushChild(token: cand.token, rawProb: Double(cand.prob), isSpine: false)
            }
        }

        // First compute exact optimal linear chain baseline across depths 1...min(maxD, clampedMaxNodes - 1).
        var linearBestK = 1
        var linearBestU = -1.0
        var linearExpect = 1.0
        var linearProbs: [Float] = []
        linearProbs.reserveCapacity(maxD)

        enqueueChildren(ofNode: 0)
        // Walk pure primary spine frontier mass up to min(maxD, clampedMaxNodes - 1) without losing linear baseline.
        var linSurv = 1.0
        var linExp = 1.0
        var spineProbAtDepth = [Double](repeating: 0.5, count: maxD)
        var spineIdx = 0
        while spineIdx < min(maxD, clampedMaxNodes - 1) {
            let targetTok = linearDrafts[spineIdx]
            let cands = (spineIdx == 0)
                ? cachedCandidates(depth: 0, parentToken: anchorToken)
                : cachedCandidates(depth: spineIdx, parentToken: linearDrafts[spineIdx - 1])
            let rawP = cands.first(where: { $0.token == targetTok }).map { Double($0.prob) } ?? 0.5
            let clamped = rawP.isFinite ? rawP : 0.5
            let cal = min(0.995, max(0.005, clamped * calibration))
            spineProbAtDepth[spineIdx] = cal
            linearProbs.append(Float(min(0.99, max(0.01, clamped))))
            linSurv *= cal
            linExp += linSurv
            let k = spineIdx + 1
            let cost = max(1.0, baseOverhead + policy.verifyCostBytes(verifyRows: 1 + k))
            let score = linExp / cost
            if score > linearBestU {
                linearBestU = score
                linearBestK = k
                linearExpect = linExp
            }
            spineIdx += 1
        }

        func makeLinearFallback() -> Plan {
            var toks = [anchorToken]
            var pars = [-1]
            toks.reserveCapacity(1 + linearBestK)
            pars.reserveCapacity(1 + linearBestK)
            for i in 0..<linearBestK {
                toks.append(linearDrafts[i])
                pars.append(i)
            }
            return Plan(
                tokens: toks, parents: pars, isBranching: false,
                expectedEmittedTokens: linearExpect,
                rootBranchProbSum: Float(spineProbAtDepth[0]),
                linearUtility: linearBestU, treeUtility: linearBestU,
                optimalLinearCount: linearBestK
            )
        }

        // Greedy submodular expansion up to clampedMaxNodes, tracking utility at every prefix M = 2...clampedMaxNodes.
        var cumSumProb = 0.0
        var bestPrefixM = 2
        var bestTreeU = -1.0
        var bestExpect = 1.0

        while nodes.count < clampedMaxNodes, !frontier.isEmpty {
            var bestFrontierIdx = 0
            var bestReach = frontier[0].reachProb
            for i in 1..<frontier.count where frontier[i].reachProb > bestReach {
                bestReach = frontier[i].reachProb
                bestFrontierIdx = i
            }
            let picked = frontier.remove(at: bestFrontierIdx)
            let newIdx = nodes.count
            nodes.append(RawNode(
                token: picked.token, parent: picked.parent, depth: picked.depth,
                reachProb: picked.reachProb, onPrimarySpine: picked.onPrimarySpine
            ))
            cumSumProb += picked.reachProb
            let cost = max(1.0, baseOverhead + policy.verifyCostBytes(verifyRows: nodes.count))
            let util = (1.0 + cumSumProb) / cost
            if util > bestTreeU {
                bestTreeU = util
                bestPrefixM = nodes.count
                bestExpect = 1.0 + cumSumProb
            }
            if nodes.count < clampedMaxNodes {
                enqueueChildren(ofNode: newIdx)
            }
        }

        let chosen = Array(nodes.prefix(bestPrefixM))
        let hasBranching = chosen.contains { !$0.onPrimarySpine }
        guard hasBranching, chosen.count >= 3, bestTreeU > linearBestU * treeOverheadMultiplier else {
            return makeLinearFallback()
        }

        return relabelSpineFirst(
            chosen: chosen,
            expectedEmittedTokens: bestExpect,
            linearUtility: linearBestU,
            treeUtility: bestTreeU,
            optimalLinearCount: linearBestK
        )
    }

    /// Relabels tree nodes so primary spine occupies `0...L` (`keptNodes == 0..<k` fast-path on spine hits).
    private static func relabelSpineFirst(
        chosen: [RawNode],
        expectedEmittedTokens: Double,
        linearUtility: Double,
        treeUtility: Double,
        optimalLinearCount: Int
    ) -> Plan {
        var order: [Int] = []
        order.reserveCapacity(chosen.count)
        let spineIndices = chosen.indices.filter { chosen[$0].onPrimarySpine }.sorted { chosen[$0].depth < chosen[$1].depth }
        order.append(contentsOf: spineIndices)
        let sideIndices = chosen.indices.filter { !chosen[$0].onPrimarySpine }.sorted {
            if chosen[$0].depth != chosen[$1].depth { return chosen[$0].depth < chosen[$1].depth }
            return $0 < $1
        }
        order.append(contentsOf: sideIndices)

        var newIdOf = [Int](repeating: -1, count: chosen.count)
        for (newIdx, oldIdx) in order.enumerated() {
            newIdOf[oldIdx] = newIdx
        }

        var tokens = [Int]()
        var parents = [Int]()
        tokens.reserveCapacity(chosen.count)
        parents.reserveCapacity(chosen.count)
        var rootChildSum = 0.0
        for (newIdx, oldIdx) in order.enumerated() {
            let n = chosen[oldIdx]
            let newParent = n.parent < 0 ? -1 : newIdOf[n.parent]
            assert(newParent < newIdx, "Topological invariant violated")
            tokens.append(n.token)
            parents.append(newParent)
            if newParent == 0 {
                rootChildSum += n.reachProb
            }
        }
        return Plan(
            tokens: tokens,
            parents: parents,
            isBranching: true,
            expectedEmittedTokens: expectedEmittedTokens,
            rootBranchProbSum: Float(min(0.99, max(0.01, rootChildSum))),
            linearUtility: linearUtility,
            treeUtility: treeUtility,
            optimalLinearCount: optimalLinearCount
        )
    }
}
