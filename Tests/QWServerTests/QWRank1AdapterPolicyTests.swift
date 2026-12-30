// QWRank1AdapterPolicyTests.swift — Server request decoding tests for adapter_scale.
import XCTest
@testable import QWServer

final class QWRank1AdapterPolicyTests: XCTestCase {
    func testChatCompletionRequestDecodesAdapterScale() throws {
        let withScale = """
        {"messages":[{"role":"user","content":"hi"}],"adapter_scale":0.0}
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ChatCompletionRequest.self, from: withScale)
        XCTAssertEqual(decoded.adapterScale, 0.0)

        let withoutScale = """
        {"messages":[{"role":"user","content":"hi"}]}
        """.data(using: .utf8)!
        let omitted = try JSONDecoder().decode(ChatCompletionRequest.self, from: withoutScale)
        XCTAssertNil(omitted.adapterScale)
    }
}
