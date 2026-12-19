// QWWideResidualStageProfiler.swift — Zero-overhead gated GPU stage profiler for WideResidual.
import Foundation
import Metal
import QWHAL

final class QWWideResidualStageProfiler: @unchecked Sendable {
    static let decodeEnabled = ProcessInfo.processInfo.environment["QW_DECODE_PROFILE"] == "1"
    static let prefillEnabled = ProcessInfo.processInfo.environment["QW_PREFILL_PROFILE"] == "1"

    private let profiler: QWGPUStageProfiler<String>
    private var prefillTotalsUs: [String: Double] = [:]
    private var decodeTotalsUs: [String: Double] = [:]
    private var mtpDraftTotalsUs: [String: Double] = [:]
    private var prefillChunks = 0
    private var decodeSteps = 0
    private var mtpDraftSteps = 0

    init?(device: any MTLDevice) {
        guard (Self.decodeEnabled || Self.prefillEnabled),
              QWGPUStageProfiler<String>.isSupported(on: device),
              let prof = try? QWGPUStageProfiler<String>(device: device, segmentCapacity: 1024) else {
            return nil
        }
        self.profiler = prof
    }

    func beginCB(cb: any MTLCommandBuffer, stage: String, hal: QWHal) throws -> any MTLComputeCommandEncoder {
        profiler.reset()
        return try resumeEncoder(cb: cb, stage: stage, hal: hal)
    }

    func resumeEncoder(cb: any MTLCommandBuffer, stage: String, hal: QWHal) throws -> any MTLComputeCommandEncoder {
        let enc = try profiler.makeEncoder(commandBuffer: cb, stage: stage)
        hal.touchKeepAlive(enc)
        return enc
    }

    func switchStage(_ stage: String, cb: any MTLCommandBuffer, enc: inout any MTLComputeCommandEncoder, hal: QWHal) {
        guard profiler.hasSegmentCapacity else { return }
        enc.endEncoding()
        if let next = try? profiler.makeEncoder(commandBuffer: cb, stage: stage) {
            hal.touchKeepAlive(next)
            enc = next
        }
    }

    func recordCompletedCB(tokens: Int, isMTPDraft: Bool) {
        guard let pairs = try? profiler.resolveByStage() else { profiler.reset(); return }
        profiler.reset()
        var stepMap: [String: Double] = [:]
        for (k, us) in pairs { stepMap[k, default: 0] += us }

        if isMTPDraft {
            mtpDraftSteps += 1
            for (k, us) in stepMap { mtpDraftTotalsUs[k, default: 0] += us }
            if Self.decodeEnabled && mtpDraftSteps % 32 == 0 {
                dumpSummary(label: "wr-mtp-profile", steps: mtpDraftSteps, totals: mtpDraftTotalsUs)
            }
            return
        }
        if tokens > 8 {
            prefillChunks += 1
            for (k, us) in stepMap { prefillTotalsUs[k, default: 0] += us }
            if Self.prefillEnabled {
                dumpSummary(label: "wr-prefill-profile T=\(tokens)", steps: prefillChunks, totals: prefillTotalsUs)
            }
            return
        }
        decodeSteps += 1
        for (k, us) in stepMap { decodeTotalsUs[k, default: 0] += us }
        if Self.decodeEnabled && decodeSteps % 16 == 0 {
            dumpSummary(label: "wr-decode-profile T=\(tokens)", steps: decodeSteps, totals: decodeTotalsUs)
        }
    }

    func flushRemaining() {
        if Self.prefillEnabled && prefillChunks > 0 {
            dumpSummary(label: "wr-prefill-final", steps: prefillChunks, totals: prefillTotalsUs)
        }
        if Self.decodeEnabled && decodeSteps > 0 {
            dumpSummary(label: "wr-decode-final", steps: decodeSteps, totals: decodeTotalsUs)
        }
        if Self.decodeEnabled && mtpDraftSteps > 0 {
            dumpSummary(label: "wr-mtp-final", steps: mtpDraftSteps, totals: mtpDraftTotalsUs)
        }
    }

    private func dumpSummary(label: String, steps: Int, totals: [String: Double]) {
        let denom = Double(max(1, steps))
        let totalUs = totals.values.reduce(0, +) / denom
        guard totalUs > 0 else { return }
        var out = String(format: "[%@] steps=%d gpu=%.2fms/step\n", label, steps, totalUs / 1000.0)
        for (k, v) in totals.sorted(by: { $0.value > $1.value }) {
            let ms = v / denom / 1000.0
            let pct = 100.0 * (v / denom) / totalUs
            out += String(format: "[%@]   %-22@ %7.3f ms  %5.1f%%\n", label, k as NSString, ms, pct)
        }
        FileHandle.standardError.write(Data(out.utf8))
    }
}
