// QWRank1ProvenanceTests.swift — Tests for QWRank1AdapterProvenance decoding and effort gating.
import XCTest
@testable import QWQuant

final class QWRank1ProvenanceTests: XCTestCase {
    func testDecodesProvenanceAndComputesAlphaOverRank() throws {
        let json = """
        {
          "name": "thinkingless",
          "source": "Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless",
          "source_revision": "325052c2",
          "alpha": 2.0,
          "rank": 1,
          "default_efforts": ["high", "xhigh"]
        }
        """.data(using: .utf8)!
        let prov = try JSONDecoder().decode(QWRank1AdapterProvenance.self, from: json)
        XCTAssertEqual(prov.name, "thinkingless")
        XCTAssertEqual(prov.sourceRevision, "325052c2")
        XCTAssertEqual(prov.alphaOverRank, 2.0)
        XCTAssertEqual(prov.defaultEfforts, ["high", "xhigh"])
    }

    func testEffortGatingAndSystemPromptOverride() {
        let prov = QWRank1AdapterProvenance(
            name: "thinkingless", alpha: 1.0, rank: 1, defaultEfforts: ["high", "xhigh"]
        )
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: "high"), 1.0)
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: "xhigh"), 1.0)
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: "medium"), 0.0)
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: "low"), 0.0)
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: "off"), 0.0)
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: "none"), 0.0)
        XCTAssertEqual(prov.defaultScale(forReasoningEffort: nil), 0.0)
        XCTAssertEqual(
            prov.defaultScale(forReasoningEffort: "high", systemPrompt: "Reasoning strength: 32."),
            0.0
        )
        XCTAssertEqual(
            prov.defaultScale(forReasoningEffort: "medium", systemPrompt: "Reasoning strength: 256."),
            1.0
        )
        let xhighOnly = QWRank1AdapterProvenance(
            name: "thinkingless", alpha: 1.0, rank: 1, defaultEfforts: ["xhigh"]
        )
        XCTAssertEqual(xhighOnly.defaultScale(forReasoningEffort: "low", systemPrompt: "Reasoning strength: 512."), 1.0)
        XCTAssertEqual(xhighOnly.defaultScale(forReasoningEffort: "xhigh", systemPrompt: "Reasoning strength: 256."), 0.0)
        let alwaysOn = QWRank1AdapterProvenance(name: "static", alpha: 1.0, rank: 1, defaultEfforts: [])
        XCTAssertEqual(alwaysOn.defaultScale(forReasoningEffort: "low"), 1.0)
    }
}
