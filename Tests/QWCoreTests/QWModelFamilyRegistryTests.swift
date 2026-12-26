import XCTest
import Foundation
@testable import QWCore

/// The registry is where a `model_type` becomes a family. The standard
/// families are registered so their configs decode, and they are NOT
/// officially supported until a module serves them.
final class QWModelFamilyRegistryTests: XCTestCase {
    func testHybridDigestIsUnchangedByTheNewFamilies() {
        let spec = QWModelFamilyRegistry.shared.spec(forModelType: "qwen3_5")!
        XCTAssertEqual(spec.family, .qwen38Dense)
        XCTAssertEqual(spec.defaultAttnOutputGate, true)
    }

    func testTheStandardDenseFamiliesAreOfficiallySupported() {
        // The standard path runs its own writer, decode and paged prefill
        // (4.3b, 4.3c, 4.3d), so the dense standard families are served.
        for type in ["qwen2", "llama"] {
            XCTAssertTrue(QWModelFamilyRegistry.shared.isSupported(modelType: type), type)
        }
        XCTAssertTrue(QWModelFamilyRegistry.shared.isSupported(modelType: "qwen3_5"))
        XCTAssertTrue(QWModelFamilyRegistry.shared.isSupported(modelType: "qwen4_exp"))
    }

    func testMistralIsOfficiallySupported() {
        XCTAssertTrue(QWModelFamilyRegistry.shared.isSupported(modelType: "mistral"))
    }

    func testTheQwen3FamiliesAreOfficiallySupported() {
        // Task 4.4 served the MoE path, Task 4.5a the dense one, and
        // Task 4.5b checked every published checkpoint of both families
        // against the decoder's refusals before the gate opened.
        for type in ["qwen3", "qwen3_moe"] {
            XCTAssertTrue(QWModelFamilyRegistry.shared.isSupported(modelType: type), type)
        }
    }

    func testNoStandardFamilyPacksAnAttentionOutputGate() {
        for type in ["qwen3", "qwen3_moe", "qwen2", "llama", "mistral"] {
            let spec = QWModelFamilyRegistry.shared.spec(forModelType: type)!
            XCTAssertFalse(spec.defaultAttnOutputGate, type)
        }
    }

    func testAllTwelveFamiliesHaveZeroOverloadSpecs() {
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen3_5")?.family, .qwen38Dense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen3_5_text")?.family, .qwen38Dense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen3_5_moe")?.family, .qwen38MoE)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen4_exp")?.family, .qwen38FlashNext)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen4_exp_text")?.family, .qwen38FlashNext)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen4")?.family, .qwen4Dense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen4_text")?.family, .qwen4Dense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen4_moe")?.family, .qwen4MoE)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen4_moe_text")?.family, .qwen4MoE)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "sensenova_loop")?.family, .senseNovaLoop)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "glm5_next")?.family, .glm5Next)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "glm5_next_text")?.family, .glm5Next)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "ernie5_5_moe")?.family, .ernie55MoE)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "maxwell_moe")?.family, .maxwellMoE)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen3")?.family, .qwen3Dense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen3_moe")?.family, .qwen3MoE)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "qwen2")?.family, .qwen2Dense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "llama")?.family, .llamaDense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "mistral")?.family, .mistralDense)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "inkling2_loop")?.family, .inkling2Loop)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "inkling2_loop_text")?.family, .inkling2Loop)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "bailing_moe_v3")?.family, .bailingMoeV3)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "bailing_moe_v3_vl")?.family, .bailingMoeV3)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "bailing_moe_v3_text")?.family, .bailingMoeV3)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "lfm2")?.family, .lfm2)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "lfm2_vl")?.family, .lfm2)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "lfm3")?.family, .lfm3)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "lfm3_vl")?.family, .lfm3)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "d1_omni")?.family, .lfm2Encoder)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "lfm2_encoder")?.family, .lfm2Encoder)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "modernbert")?.family, .modernBert)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "gigachat4")?.family, .gigachat4)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "nanbeige")?.family, .nanbeige)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "ministral3")?.family, .ministral3)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "mistral_large5")?.family, .mistralLarge5)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "muse_glimmer")?.family, .museGlimmer)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "muse_glimmer_text")?.family, .museGlimmer)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "deepseek_v41")?.family, .deepseekV41)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "deepseek_v41_text")?.family, .deepseekV41)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "hy_v4_flash")?.family, .hyV4Flash)
        XCTAssertEqual(QWModelFamilyRegistry.shared.spec(forModelType: "hy_v4_flash_text")?.family, .hyV4Flash)

        let expected: Set<QWModelDescriptor.Family> = [
            .qwen38Dense, .qwen38MoE, .qwen38FlashNext, .qwen4Dense, .qwen4MoE, .senseNovaLoop, .glm5Next,
            .ernie55MoE, .maxwellMoE, .qwen3Dense, .qwen3MoE, .qwen2Dense, .llamaDense, .mistralDense, .ministral3,
            .inkling2Loop, .bailingMoeV3, .lfm2, .lfm3, .lfm2Encoder, .modernBert, .gigachat4, .nanbeige, .mistralLarge5,
            .museGlimmer, .deepseekV41, .hyV4Flash,
        ]
        XCTAssertEqual(Set(QWModelDescriptor.Family.allCases), expected)
    }
}
