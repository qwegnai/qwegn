// QWRadixPrefixTreeTests.swift — Unit tests for 256-token QWRadixPrefixTree and retain checkpoints.

import Foundation
import Testing
@testable import QWCore

@Suite("QWRadixPrefixTree & Retain Points")
struct QWRadixPrefixTreeTests {
    @Test("Page-chunked Radix tree resolves longest ancestor checkpoint, salted base, and page donors")
    func testRadixLookupAndRemoval() {
        let tree = QWRadixPrefixTree<String>(pageTokens: 256)
        let base512 = (0..<512).map { ($0 * 7 + 3) % 251 }
        let ext768 = base512 + (0..<256).map { ($0 * 11 + 5) % 251 }
        let siblingA = ext768 + (0..<80).map { 100 + ($0 % 50) }
        let siblingB = ext768 + (0..<95).map { 150 + ($0 % 50) }

        tree.insert(key: "base_512", tokens: base512, mode: "chunked", allowsSuffix: true, isSharedBase: true)
        tree.insert(key: "sib_a_848", tokens: siblingA, mode: "chunked|salt=u1", allowsSuffix: true, isSharedBase: false)

        // Salted query falls back to unsalted shared base when no checkpoint exists at 768 yet.
        let hitBefore768 = tree.lookupLongestCheckpoint(
            tokens: siblingB, mode: "chunked|salt=u1", fallbackSharedBaseMode: "chunked", allowExact: true
        )
        #expect(hitBefore768?.key == "base_512")
        #expect(hitBefore768?.matchedTokens == 512)
        #expect(hitBefore768?.isSharedBase == true)

        // Pure-attention donor lookup finds the 768-token (3-page) shared boundary from sib_a_848!
        let donorHit = tree.lookupDeepestSharedPage(
            tokens: siblingB, mode: "chunked|salt=u1", fallbackSharedBaseMode: "chunked", minExclusiveTokens: 512
        )
        #expect(donorHit?.donorKey == "sib_a_848")
        #expect(donorHit?.pageAlignedTokens == 768)

        // Branch prefix length detects exact fork at 768 tokens.
        let branchLen = tree.longestBranchPrefixLength(tokens: siblingB, mode: "chunked|salt=u1", minTokens: 128)
        #expect(branchLen == 768)

        // Inserting explicit 768 checkpoint upgrades checkpoint lookup to 768.
        tree.insert(key: "cp_768", tokens: ext768, mode: "chunked|salt=u1", allowsSuffix: true, isSharedBase: false)
        let hitAfter768 = tree.lookupLongestCheckpoint(
            tokens: siblingB, mode: "chunked|salt=u1", fallbackSharedBaseMode: "chunked", allowExact: true
        )
        #expect(hitAfter768?.key == "cp_768")
        #expect(hitAfter768?.matchedTokens == 768)

        // Removing cp_768 and sib_a_848 cleans up subtree cleanly and falls back to base_512.
        tree.remove(key: "cp_768")
        tree.remove(key: "sib_a_848")
        let donorAfterRemove = tree.lookupDeepestSharedPage(
            tokens: siblingB, mode: "chunked|salt=u1", minExclusiveTokens: 512
        )
        #expect(donorAfterRemove == nil)
        let fallbackHit = tree.lookupLongestCheckpoint(
            tokens: siblingB, mode: "chunked|salt=u1", fallbackSharedBaseMode: "chunked", allowExact: true
        )
        #expect(fallbackHit?.key == "base_512")
    }

    @Test("computeRetainPoints preserves sharedBranchPrefixLength, wave prefix, and 4K periodic checkpoints")
    func testComputeRetainPointsOrderingAndPeriodic() {
        let pts = QWTwoTierPrefixCache.computeRetainPoints(
            explicitRetainLength: 1024,
            matchedTokens: 512,
            firstVisualTokenOffset: 10_000,
            promptCount: 10_000,
            sharedBranchPrefixLength: 2300,
            commonWavePrefixLength: 6000,
            periodicCheckpointInterval: 4096
        )
        // Must include 1024 (explicit), 2300 (branch), 4096 (periodic), 6000 (wave), 8192 (periodic), and 9996 (auto).
        #expect(pts == [1024, 2300, 4096, 6000, 8192, 9996])
    }

    @Test("planRetainPoints places 64-aligned near-tail anchor and separates ephemeral periodic points")
    func testPlanRetainPointsNearTailAndBudgetedPeriodic() {
        let stateBytes = 152 << 20
        let full1M = 20 << 30
        let strideTight = QWTwoTierPrefixCache.budgetedPeriodicInterval(
            uncachedTokens: 65_536, stateBytes: stateBytes, fullBytes: 3900 << 20, warmByteLimit: 4096 << 20
        )
        #expect(strideTight == 0)
        let strideRoomy = QWTwoTierPrefixCache.budgetedPeriodicInterval(
            uncachedTokens: 1_024_000, stateBytes: stateBytes, fullBytes: full1M, warmByteLimit: 28 << 30
        )
        #expect(strideRoomy == 258_048)

        let plan = QWTwoTierPrefixCache.planRetainPoints(
            explicitRetainLength: nil,
            matchedTokens: 0,
            firstVisualTokenOffset: 10_570,
            promptCount: 10_570,
            sharedBranchPrefixLength: nil,
            periodicCheckpointInterval: 4096,
            includeTrailingAutoRetain: false,
            includeNearTailCheckpoint: true
        )
        #expect(plan.points == [4096, 8192, 10_368])
        #expect(plan.periodicPoints == Set([4096, 8192]))
        #expect(!plan.periodicPoints.contains(10_368))

        // 8,241 -> 8,208 ceiling edge case: periodic 8,192 is only 49 tokens from tail (< 128) and must NOT
        // suppress the -192 near-tail anchor (8,000), so an 8,208-token follow-up hits 8,000 (97.5%).
        let plan8k = QWTwoTierPrefixCache.planRetainPoints(
            explicitRetainLength: nil,
            matchedTokens: 0,
            firstVisualTokenOffset: 8_241,
            promptCount: 8_241,
            sharedBranchPrefixLength: nil,
            periodicCheckpointInterval: 4096,
            includeTrailingAutoRetain: false,
            includeNearTailCheckpoint: true
        )
        #expect(plan8k.points == [4096, 8_000])
        #expect(plan8k.periodicPoints == Set([4096]))
        #expect(!plan8k.periodicPoints.contains(8_000))

        // 10,569 -> 10,573 lineage survival under warm-RAM pressure: inserting the full 10,569 prompt must
        // evict unrelated stale slots before evicting its own just-saved 10,368 near-tail branch checkpoint.
        let pressureStore = QWSlotPinnedLRUStore<String, Int>(
            byteLimit: 1000, entryLimit: 16, maxSlots: 4, rootPrefixTokenCount: 64
        )
        let oldHist = (0..<512).map { Int64(1000 + $0) }
        #expect(QWTwoTierPrefixCache.storeWithSlotPinning(
            in: pressureStore, key: "stale_slot", value: 512, charge: 400, tokenCount: 512,
            allowsSuffix: true, rootHash: 0xDEAD, history: oldHist, isSharedBase: false
        ) { _, _ in false })
        let hist10569 = (0..<10_569).map(Int64.init)
        #expect(pressureStore.store(
            key: "tail_10368", value: 10_368, charge: 300, tokenCount: 10_368, slot: nil,
            rootHash: 0xBEEF, history: Array(hist10569.prefix(10_368)),
            isSharedBase: false, isBranchCheckpoint: true
        ))
        // Pre-eviction protecting current lineage evicts stale_slot before tail_10368.
        #expect(pressureStore.evictOldest(protecting: { $0 == "tail_10368" || $0 == "full_10569" }))
        #expect(!pressureStore.contains("stale_slot"))
        #expect(pressureStore.contains("tail_10368"))
        #expect(QWTwoTierPrefixCache.storeWithSlotPinning(
            in: pressureStore, key: "full_10569", value: 10_569, charge: 500, tokenCount: 10_569,
            allowsSuffix: true, rootHash: 0xBEEF, history: hist10569, isSharedBase: false
        ) { key, _ in key == "tail_10368" })
        #expect(pressureStore.contains("tail_10368"))
        #expect(pressureStore.contains("full_10569"))

        // Verify lineage coalescing: ephemeral periodic checkpoints (isBranchCheckpoint: false) are freed
        // when the full prompt pins into the slot, while the near-tail branch checkpoint survives.
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 4096, entryLimit: 16, maxSlots: 4, rootPrefixTokenCount: 64)
        let hist10k = (0..<10_570).map(Int64.init)
        let rootHash: UInt64 = 0x1234_5678
        #expect(store.store(key: "p4k", value: 4096, charge: 200, tokenCount: 4096, slot: nil, rootHash: rootHash,
                            history: Array(hist10k.prefix(4096)), isSharedBase: false, isBranchCheckpoint: false))
        #expect(store.store(key: "p8k", value: 8192, charge: 200, tokenCount: 8192, slot: nil, rootHash: rootHash,
                            history: Array(hist10k.prefix(8192)), isSharedBase: false, isBranchCheckpoint: false))
        #expect(store.store(key: "tail", value: 10_368, charge: 200, tokenCount: 10_368, slot: nil, rootHash: rootHash,
                            history: Array(hist10k.prefix(10_368)), isSharedBase: false, isBranchCheckpoint: true))
        let storedFull = QWTwoTierPrefixCache.storeWithSlotPinning(
            in: store, key: "full", value: 10_570, charge: 400, tokenCount: 10_570,
            allowsSuffix: true, rootHash: rootHash, history: hist10k, isSharedBase: false
        ) { _, tok in tok < 10_570 }
        #expect(storedFull)
        #expect(!store.contains("p4k"))
        #expect(!store.contains("p8k"))
        #expect(store.contains("tail"))
        #expect(store.contains("full"))
        #expect(store.chargedBytes == 600)

        // Power-of-2 prompt + short query: periodic 131072 sits inside [tailLow, tailHigh) and must be
        // promoted out of periodicPoints so it survives as a persistent near-tail anchor.
        let pow2Plan = QWTwoTierPrefixCache.planRetainPoints(
            explicitRetainLength: nil,
            matchedTokens: 0,
            firstVisualTokenOffset: 131_200,
            promptCount: 131_200,
            sharedBranchPrefixLength: nil,
            periodicCheckpointInterval: 32_768,
            includeTrailingAutoRetain: false,
            includeNearTailCheckpoint: true
        )
        #expect(pow2Plan.points.contains(131_072))
        #expect(!pow2Plan.periodicPoints.contains(131_072))
        #expect(pow2Plan.periodicPoints.contains(98_304))

        // evictOldest must evict unpinned non-branch ephemeral entries before persistent branch checkpoints.
        let prioStore = QWSlotPinnedLRUStore<String, Int>(byteLimit: 2048, entryLimit: 16, maxSlots: 4, rootPrefixTokenCount: 64)
        #expect(prioStore.store(key: "branch_tail", value: 1, charge: 200, tokenCount: 1000, slot: nil,
                                rootHash: 0xAA, history: nil, isSharedBase: false, isBranchCheckpoint: true))
        #expect(prioStore.store(key: "ephemeral_mid", value: 2, charge: 200, tokenCount: 500, slot: nil,
                                rootHash: 0xAA, history: nil, isSharedBase: false, isBranchCheckpoint: false))
        #expect(prioStore.evictOldest())
        #expect(!prioStore.contains("ephemeral_mid"))
        #expect(prioStore.contains("branch_tail"))

        // prepareSlotForStore evicts unrelated entries BEFORE touching the active slot's keepBaseKey,
        // and store(isBranchCheckpoint: true, protectingBranch:) protects current-lineage ancestors.
        let ancStore = QWSlotPinnedLRUStore<String, Int>(byteLimit: 900, entryLimit: 16, maxSlots: 4, rootPrefixTokenCount: 4)
        let docHist: [Int64] = Array(1...500)
        let otherHist: [Int64] = Array(10_001...10_500)
        #expect(ancStore.store(key: "other_old", value: 1, charge: 300, tokenCount: 400, slot: 1,
                               rootHash: 0x01, history: Array(otherHist.prefix(400)), isSharedBase: false))
        #expect(ancStore.store(key: "other_branch", value: 2, charge: 300, tokenCount: 300, slot: nil,
                               rootHash: 0x01, history: Array(otherHist.prefix(300)), isSharedBase: false, isBranchCheckpoint: true))
        #expect(ancStore.store(key: "doc_base", value: 3, charge: 300, tokenCount: 492, slot: 0,
                               rootHash: 0x02, history: Array(docHist.prefix(492)), isSharedBase: false))
        // Storing an intermediate branch checkpoint on docHist under 900B pressure evicts other_branch, keeping doc_base.
        #expect(ancStore.store(key: "doc_tail", value: 4, charge: 300, tokenCount: 450, slot: nil,
                               rootHash: 0x02, history: Array(docHist.prefix(450)), isSharedBase: false,
                               isBranchCheckpoint: true, protectingBranch: { $0 == "doc_base" }))
        #expect(ancStore.contains("doc_base"))
        #expect(ancStore.contains("doc_tail"))
        #expect(!ancStore.contains("other_branch"))
        // Now prepareSlotForStore for full docHist (300B) must evict other_old first and preserve keepBaseKey (doc_base) & doc_tail.
        ancStore.prepareSlotForStore(slot: 0, history: docHist, incomingBytes: 300, allowSameTurnTailBase: true) { k, _ in
            k == "doc_base" || k == "doc_tail"
        }
        #expect(ancStore.contains("doc_base"))
        #expect(ancStore.contains("doc_tail"))
        #expect(!ancStore.contains("other_old"))
    }

    @Test("Multi-page zero-alloc lookup, page-aligned donor resolution, and bottom-up node pruning")
    func testMultiPageZeroAllocLookupAndPrune() {
        let tree = QWRadixPrefixTree<String>(pageTokens: 16)
        let pageA = (0..<16).map { 100 + $0 }
        let pageB1 = (0..<16).map { 200 + $0 }
        let pageB2 = (0..<16).map { 300 + $0 }
        let pageC = (0..<16).map { 400 + $0 }

        let seq1 = pageA + pageB1 + pageC + [999, 1000]
        let seq2 = pageA + pageB2 + pageC + [888]
        tree.insert(key: "base_a", tokens: pageA, mode: "kv", allowsSuffix: true, isSharedBase: true)
        tree.insert(key: "branch1", tokens: seq1, mode: "kv", allowsSuffix: true, isSharedBase: false)
        tree.insert(key: "branch2", tokens: seq2, mode: "kv", allowsSuffix: true, isSharedBase: false)

        let query1 = pageA + pageB1 + pageC + [777]
        let cpHit = tree.lookupLongestCheckpoint(tokens: query1, mode: "kv", allowExact: true)
        #expect(cpHit?.key == "base_a")
        #expect(cpHit?.matchedTokens == 16)

        let donor = tree.lookupDeepestSharedPage(tokens: query1, mode: "kv", minExclusiveTokens: 16)
        #expect(donor?.donorKey == "branch1")
        #expect(donor?.pageAlignedTokens == 48)

        tree.remove(key: "branch1")
        let missingBranch = tree.lookupDeepestSharedPage(tokens: query1, mode: "kv", minExclusiveTokens: 16)
        #expect(missingBranch == nil)
        let stillBranch2 = tree.lookupDeepestSharedPage(tokens: pageA + pageB2 + pageC + [1], mode: "kv", minExclusiveTokens: 16)
        #expect(stillBranch2?.donorKey == "branch2")
        #expect(stillBranch2?.pageAlignedTokens == 48)
    }
}
