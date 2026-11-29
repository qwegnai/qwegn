// QWActivationTracerTests.swift — Unit tests for QW_TRACE_ACTIVATIONS config,
// f16/bf16/f32 tensor fingerprinting, top-5 logit selection, and line formatting.
import Foundation
import Metal
import os
import QWCore
@testable import QWEngine
import QWHAL
import XCTest

final class QWActivationTracerTests: XCTestCase {
    func testConfigParsingDefaultsAndFilters() {
        let disabled = QWActivationTraceConfig.parse(environment: [:])
        XCTAssertFalse(disabled.enabled)
        XCTAssertFalse(disabled.isStepActive(0))
        XCTAssertFalse(disabled.isActive(step: 0, layer: 0))

        let off = QWActivationTraceConfig.parse(environment: ["QW_TRACE_ACTIVATIONS": "0"])
        XCTAssertFalse(off.enabled)

        let basic = QWActivationTraceConfig.parse(environment: ["QW_TRACE_ACTIVATIONS": "1"])
        XCTAssertTrue(basic.enabled)
        XCTAssertEqual(basic.maxSteps, 2)
        XCTAssertTrue(basic.isStepActive(0))
        XCTAssertTrue(basic.isStepActive(1))
        XCTAssertFalse(basic.isStepActive(2))
        XCTAssertTrue(basic.isActive(step: 1, layer: 39))

        let custom = QWActivationTraceConfig.parse(environment: [
            "QW_TRACE_ACTIVATIONS": "1",
            "QW_TRACE_ACTIVATIONS_STEPS": "4",
            "QW_TRACE_ACTIVATIONS_LAYERS": "0-2, 7",
        ])
        XCTAssertTrue(custom.enabled)
        XCTAssertEqual(custom.maxSteps, 4)
        XCTAssertTrue(custom.isActive(step: 3, layer: 0))
        XCTAssertTrue(custom.isActive(step: 3, layer: 2))
        XCTAssertFalse(custom.isActive(step: 3, layer: 3))
        XCTAssertTrue(custom.isActive(step: 3, layer: 7))
        XCTAssertFalse(custom.isActive(step: 4, layer: 0))

        let all = QWActivationTraceConfig.parse(environment: ["QW_TRACE_ACTIVATIONS": "all"])
        XCTAssertTrue(all.enabled)
        XCTAssertNil(all.maxSteps)
        XCTAssertTrue(all.isStepActive(999))
    }

    func testF32StatsNaNInfAndDeterministicHash() {
        var values: [Float] = [3.0, -4.0, .nan, .infinity, 0.0, 2.0]
        let statsA = values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            QWActivationTracer.computeStats(basePointer: raw.baseAddress!, count: values.count, dtype: .f32)
        }
        let statsB = values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            QWActivationTracer.computeStats(basePointer: raw.baseAddress!, count: values.count, dtype: .f32)
        }
        XCTAssertEqual(statsA.sha256Prefix, statsB.sha256Prefix)
        XCTAssertEqual(statsA.l2, statsB.l2)
        XCTAssertEqual(statsA.min, statsB.min)
        XCTAssertEqual(statsA.max, statsB.max)
        XCTAssertEqual(statsA.nanCount, statsB.nanCount)
        XCTAssertEqual(statsA.infCount, statsB.infCount)
        XCTAssertTrue(statsA.first4[2].isNaN)
        XCTAssertTrue(statsA.first4[3].isInfinite)
        XCTAssertEqual(statsA.dtype, "f32")
        XCTAssertEqual(statsA.count, 6)
        XCTAssertEqual(statsA.l2, sqrt(29.0), accuracy: 1e-6)
        XCTAssertEqual(statsA.min, -4.0, accuracy: 1e-6)
        XCTAssertEqual(statsA.max, 3.0, accuracy: 1e-6)
        XCTAssertEqual(statsA.nanCount, 1)
        XCTAssertEqual(statsA.infCount, 1)
        XCTAssertEqual(statsA.sha256Prefix.count, 16)
        XCTAssertEqual(statsA.first4.count, 4)

        values[5] = 2.0001
        let statsChanged = values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            QWActivationTracer.computeStats(basePointer: raw.baseAddress!, count: values.count, dtype: .f32)
        }
        XCTAssertNotEqual(statsA.sha256Prefix, statsChanged.sha256Prefix)
    }

    func testF16AndBF16ConversionAndStats() {
        // IEEE-754 binary16: 1.0 (0x3C00), -2.0 (0xC000), 0.5 (0x3800), NaN (0x7E00)
        let f16Bits: [UInt16] = [0x3C00, 0xC000, 0x3800, 0x7E00]
        let f16Stats = f16Bits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            QWActivationTracer.computeStats(basePointer: raw.baseAddress!, count: f16Bits.count, dtype: .f16)
        }
        XCTAssertEqual(f16Stats.dtype, "f16")
        XCTAssertEqual(f16Stats.l2, sqrt(5.25), accuracy: 1e-5)
        XCTAssertEqual(f16Stats.min, -2.0, accuracy: 1e-5)
        XCTAssertEqual(f16Stats.max, 1.0, accuracy: 1e-5)
        XCTAssertEqual(f16Stats.nanCount, 1)
        XCTAssertEqual(f16Stats.infCount, 0)

        // BF16: 1.5 (0x3FC0), -0.5 (0xBF00), +Inf (0x7F80), 2.0 (0x4000)
        let bf16Bits: [UInt16] = [0x3FC0, 0xBF00, 0x7F80, 0x4000]
        let bf16Stats = bf16Bits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            QWActivationTracer.computeStats(basePointer: raw.baseAddress!, count: bf16Bits.count, dtype: .bf16)
        }
        XCTAssertEqual(bf16Stats.dtype, "bf16")
        XCTAssertEqual(bf16Stats.l2, sqrt(6.5), accuracy: 1e-5)
        XCTAssertEqual(bf16Stats.min, -0.5, accuracy: 1e-5)
        XCTAssertEqual(bf16Stats.max, 2.0, accuracy: 1e-5)
        XCTAssertEqual(bf16Stats.nanCount, 0)
        XCTAssertEqual(bf16Stats.infCount, 1)
    }

    func testTopKLogitsTieBreakAndFormatting() {
        let logits: [Float] = [1.0, 5.0, .nan, 5.0, 2.5, -1.0, 4.0, 3.0]
        let top = logits.withUnsafeBufferPointer { buf in
            QWActivationTracer.topKLogits(from: buf.baseAddress!, count: buf.count, k: 5)
        }
        XCTAssertEqual(top.map(\.id), [1, 3, 6, 7, 4])
        XCTAssertEqual(top[0].logit, 5.0)
        XCTAssertEqual(top[1].logit, 5.0)

        let line = QWActivationTracer.formatTopLogitsLine(
            step: 1, phase: "decode", pos: 12, vocab: logits.count, selected: 1, top: top
        )
        XCTAssertTrue(line.hasPrefix("[qwg-act] step=1 phase=decode pos=12 stage=logits_top5 "))
        XCTAssertTrue(line.contains("selected=1 top5=[1:5.0000,3:5.0000,6:4.0000,7:3.0000,4:2.5000]"))

        let captured = OSAllocatedUnfairLock<[String]>(initialState: [])
        let tracer = QWActivationTracer(
            config: QWActivationTraceConfig(enabled: true, maxSteps: 2, layerFilter: nil),
            sink: { line in captured.withLock { $0.append(line) } }
        )
        let stats = QWActivationStats(
            count: 4, dtype: "f16", l2: 1.5, min: -0.5, max: 1.0,
            nanCount: 0, infCount: 0, sha256Prefix: "0123456789abcdef", first4: [0.5, -0.5, 1.0, 0.0]
        )
        tracer.emit(QWActivationTracer.formatStageLine(
            step: 0, phase: "prefill", pos: 11, layer: 2, physicalLayer: 2, stage: "attn", stats: stats
        ))
        let lines = captured.withLock { $0 }
        XCTAssertEqual(lines.count, 1)
        XCTAssertTrue(lines[0].contains("layer=2 stage=attn dtype=f16 n=4"))
        XCTAssertTrue(lines[0].contains("sha256=0123456789abcdef"))
    }
}
