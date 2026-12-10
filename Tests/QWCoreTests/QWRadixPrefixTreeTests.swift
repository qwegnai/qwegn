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
