// QWMoEWeightFreeDraftGuardTests.swift — Tests that MoE weight-free PLD requires
// >= 6-gram / >= 6-repeat matches and emits zero bigram tokenRecycler drafts.

import Foundation
import QWCore
@testable import QWEngine
import QWMTP
import XCTest

final class QWMoEWeightFreeDraftGuardTests: XCTestCase {
    func testMoEEmitsNilOnShortMatchPeriodicAndBigramRecyclerHistory() {
        let recycler = QWTokenRecycler()
        // Populate bigram recycler with repeated (10, 20) -> 30 transitions.
        let history = [10, 20, 30, 40, 10, 20, 30, 50, 10, 20, 30, 60, 1, 2, 3, 4, 10, 20]
        recycler.ingestSequence(history)

        // On MoE: 2-gram / 4-gram match and recycler-only history MUST return nil (zero expert union inflation).
        let moeBigram = QWEngineDriver.selectWeightFreeDrafts(
            history: history, extraPending: nil, previousToken: 10, pending: 20,
            count: 3, isMoE: true, strategy: .ngram, recycler: recycler
        )
        XCTAssertNil(moeBigram)

        // On Dense: same history yields recycler/ngram drafts.
        let denseBigram = QWEngineDriver.selectWeightFreeDrafts(
            history: history, extraPending: nil, previousToken: 10, pending: 20,
            count: 3, isMoE: false, strategy: .ngram, recycler: recycler
        )
        XCTAssertNotNil(denseBigram)

        // Short 4-token repeat (4 repeats < 6) rejected on MoE, accepted on Dense.
        let shortRepeat = [99, 99, 99, 99]
        XCTAssertNil(QWEngineDriver.selectWeightFreeDrafts(
            history: shortRepeat, extraPending: nil, previousToken: 99, pending: 99,
            count: 3, isMoE: true, strategy: .ngram, recycler: recycler
        ))
        XCTAssertNotNil(QWEngineDriver.selectWeightFreeDrafts(
            history: shortRepeat, extraPending: nil, previousToken: 99, pending: 99,
            count: 3, isMoE: false, strategy: .ngram, recycler: recycler
        ))

        // Exact >= 6-gram suffix match succeeds on MoE with zero recycler tail padding.
        let longMatchHistory = [100, 101, 102, 103, 104, 105, 777, 10, 20, 30, 100, 101, 102, 103, 104, 105]
        let moeLong = QWEngineDriver.selectWeightFreeDrafts(
            history: longMatchHistory, extraPending: nil, previousToken: 104, pending: 105,
            count: 3, isMoE: true, strategy: .ngram, recycler: recycler
        )
        // Exact match has 1 continuation token (777) followed by 10, 20; verify returned tokens come strictly from match.
        XCTAssertEqual(moeLong, [777, 10, 20])
    }
}
