// QWCrossModelCompositeStateTests.swift — Tests composite QHMS v1/v2 sparse+engram
// prefix-cache framing symmetry across non-Hy4.1 architectures.

import Foundation
import Testing
@testable import QWEngine

@Suite("Cross-Model Composite Sparse State Framing")
struct QWCrossModelCompositeStateTests {

    @Test("QHMS v1 packs and unpacks sub + hca payloads losslessly")
    func testCompositeV1RoundTrip() {
        let sub = Data([1, 2, 3, 4, 5])
        let hca = Data([9, 8, 7])
        let packed = QWEngineDriver.packCompositeSparseState(sub: sub, hca: hca)
        let unpacked = QWEngineDriver.unpackCompositeSparseState(packed)
        #expect(unpacked != nil)
        #expect(unpacked?.sub == sub)
        #expect(unpacked?.hca == hca)
        #expect(unpacked?.engram == nil)
    }

    @Test("QHMS v2 packs and unpacks sub + hca + engram payloads losslessly")
    func testCompositeV2RoundTrip() {
        let sub = Data([10, 20, 30, 40])
        let hca = Data()
        let engram = Data([101, 102, 103, 104, 105, 106, 107, 108])
        let packed = QWEngineDriver.packCompositeSparseState(sub: sub, hca: hca, engram: engram)
        let unpacked = QWEngineDriver.unpackCompositeSparseState(packed)
        #expect(unpacked != nil)
        #expect(unpacked?.sub == sub)
        #expect(unpacked?.hca == hca)
        #expect(unpacked?.engram == engram)
    }

    @Test("QHMS unpack rejects truncated and corrupted frames")
    func testCompositeRejectsTruncated() {
        let packed = QWEngineDriver.packCompositeSparseState(
            sub: Data([1, 2, 3, 4]), hca: Data([5, 6]), engram: Data([7, 8, 9, 10])
        )
        #expect(QWEngineDriver.unpackCompositeSparseState(packed.dropLast(1)) == nil)
        #expect(QWEngineDriver.unpackCompositeSparseState(Data([0, 1, 2, 3])) == nil)
    }
}
