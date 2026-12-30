// FNGPUPrefillProfiler.swift — Zero-overhead gated Metal stage-boundary GPU profiler for HyperStream prefill.
import Foundation
import Metal
import QWHAL

final class FNGPUPrefillProfiler: @unchecked Sendable {
    static let prefillEnabled = ProcessInfo.processInfo.environment["QW_PREFILL_PROFILE"] == "1"

    private var cbProfilers: [QWGPUStageProfiler<String>] = []
    private var activeIndex: Int = -1
    private var activeEncoder: (any MTLComputeCommandEncoder)?
    private var activeStage: String?
    private var atFreshBegin: Bool = false
    private let device: any MTLDevice

    init?(device: any MTLDevice, hasColdExperts: Bool = false, forceEnable: Bool = false) {
        let enabled = forceEnable || Self.prefillEnabled
        guard enabled else { return nil }
        if hasColdExperts {
            FileHandle.standardError.write(
                Data("[fn-prefill-profile] skipped: cold-expert CB splitting is active\n".utf8))
            return nil
        }
        guard QWGPUStageProfiler<String>.isSupported(on: device) else { return nil }
        self.device = device
    }

    func beginCB(cb: any MTLCommandBuffer, stage: String, hal: QWHal) throws -> any MTLComputeCommandEncoder {
        let prof = try QWGPUStageProfiler<String>(device: device, segmentCapacity: 2048)
        cbProfilers.append(prof)
        activeIndex = cbProfilers.count - 1
        let enc = try prof.makeEncoder(commandBuffer: cb, stage: stage)
        hal.touchKeepAlive(enc)
        activeEncoder = enc
        activeStage = stage
        atFreshBegin = true
        return enc
    }

    func switchStage(
        _ stage: String,
        cb: any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder,
        hal: QWHal
    ) throws {
        guard activeIndex >= 0, activeIndex < cbProfilers.count else { return }
        if atFreshBegin && activeStage == stage {
            atFreshBegin = false
            return
        }
        let prof = cbProfilers[activeIndex]
        atFreshBegin = false
        guard prof.hasSegmentCapacity else {
            // Preserve AGX encoder-boundary rotation (required for indirect MoE dispatches) even if samples cap out.
            activeStage = nil
            activeEncoder = nil
            try hal.rotateEncoder(cb, &enc)
            activeEncoder = enc
            return
        }
        activeStage = stage
        activeEncoder = nil
        enc.endEncoding()
        let next = try prof.makeEncoder(commandBuffer: cb, stage: stage)
        hal.touchKeepAlive(next)
        enc = next
        activeEncoder = next
    }

    func markCommitted() {
        activeEncoder = nil
        activeStage = nil
        atFreshBegin = false
    }

    func endActiveIfOpen() {
        activeEncoder?.endEncoding()
        activeEncoder = nil
        activeStage = nil
        atFreshBegin = false
    }

    func resolveStageMicros() -> [String: Double] {
        var totalsUs: [String: Double] = [:]
        for (idx, prof) in cbProfilers.enumerated() {
            do {
                let pairs = try prof.resolveByStage()
                for (k, us) in pairs { totalsUs[k, default: 0] += us }
            } catch {
                FileHandle.standardError.write(
                    Data("[fn-prefill-profile] warn: cb[\(idx)] stage timestamp resolution failed: \(error)\n".utf8))
            }
        }
        return totalsUs
    }

    func dumpCompletedChunk(position: Int, rows: Int) {
        let totalsUs = resolveStageMicros()
        let totalUs = totalsUs.values.reduce(0, +)
        guard totalUs > 0 else { return }
        var out = String(format: "[fn-prefill-profile pos=%d T=%d] gpu=%.2fms (%.1f tok/s)\n",
                         position, rows, totalUs / 1000.0, Double(rows) / (totalUs / 1_000_000.0))
        for (k, us) in totalsUs.sorted(by: { $0.value > $1.value }) {
            let ms = us / 1000.0
            let pct = 100.0 * us / totalUs
            out += String(format: "[fn-prefill-profile]   %-22@ %7.3f ms  %5.1f%%\n", k as NSString, ms, pct)
        }
        FileHandle.standardError.write(Data(out.utf8))
    }
}
