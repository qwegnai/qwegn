// QWHal+DispatchGuard.swift — Runtime threadgroup ceiling simulation,
// safe SIMD/power-of-two clamping, and fail-loud checked Metal dispatches.
import Foundation
import Metal

/// Process-wide and task-local threadgroup ceiling simulation for QWHAL.
public enum QWHalSimulation {
    @TaskLocal public static var maxThreadsPerThreadgroup: Int?

    public static let envMaxThreadsPerThreadgroup: Int? = parsePositiveInt(
        ProcessInfo.processInfo.environment["QW_SIMULATE_MAX_TPTG"]
    )

    static func parsePositiveInt(_ raw: String?) -> Int? {
        guard let raw, let parsed = Int(raw), parsed > 0 else { return nil }
        return parsed
    }
}

public extension MTLComputePipelineState {
    /// Effective `maxTotalThreadsPerThreadgroup` honoring `QW_SIMULATE_MAX_TPTG` and task overrides.
    var effectiveMaxThreadsPerThreadgroup: Int {
        effectiveMaxThreadsPerThreadgroup(simulatedMax: nil)
    }

    /// Effective `maxTotalThreadsPerThreadgroup` with an optional explicit simulated ceiling.
    func effectiveMaxThreadsPerThreadgroup(simulatedMax: Int?) -> Int {
        let override = simulatedMax
            ?? QWHalSimulation.maxThreadsPerThreadgroup
            ?? QWHalSimulation.envMaxThreadsPerThreadgroup
        if let override {
            return min(maxTotalThreadsPerThreadgroup, max(1, override))
        }
        return maxTotalThreadsPerThreadgroup
    }

    /// Clamps `desired` to this pipeline's effective SIMD-aligned threadgroup ceiling in `1...eff`.
    func clampedSimdThreads(_ desired: Int, simulatedMax: Int? = nil) -> Int {
        let eff = effectiveMaxThreadsPerThreadgroup(simulatedMax: simulatedMax)
        let w = max(1, threadExecutionWidth)
        let clampedDesired = max(1, desired)
        if eff < w {
            return min(clampedDesired, eff)
        }
        let alignedCap = (eff / w) * w
        return max(1, min(clampedDesired, alignedCap))
    }

    /// Returns the largest `unit * (1 << k)` fitting `min(max(unit, desired), eff)` with `eff >= unit`.
    func clampedPowerOfTwoThreads(_ desired: Int, unit: Int, simulatedMax: Int? = nil) -> Int {
        precondition(unit > 0, "QWHAL: unit (\(unit)) must be > 0")
        let eff = effectiveMaxThreadsPerThreadgroup(simulatedMax: simulatedMax)
        precondition(
            eff >= unit,
            "QWHAL: effectiveMaxThreadsPerThreadgroup (\(eff)) < kernel unit (\(unit))"
        )
        let cap = min(max(unit, desired), eff)
        var width = unit
        while width <= cap / 2 {
            width <<= 1
        }
        return width
    }
}

public extension MTLComputeCommandEncoder {
    /// Dispatches threadgroups after verifying `tg` fits `pso.effectiveMaxThreadsPerThreadgroup`.
    func dispatchCheckedThreadgroups(
        _ grid: MTLSize,
        threadsPerThreadgroup tg: MTLSize,
        pipeline pso: any MTLComputePipelineState,
        simulatedMax: Int? = nil
    ) {
        let total = tg.width * tg.height * tg.depth
        let limit = pso.effectiveMaxThreadsPerThreadgroup(simulatedMax: simulatedMax)
        precondition(
            tg.width > 0 && tg.height > 0 && tg.depth > 0 && total > 0 && total <= limit,
            "QWHAL: threadgroup size (\(tg.width)x\(tg.height)x\(tg.depth)=\(total)) exceeds PSO limit \(limit)"
        )
        dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
    }

    /// Dispatches an indirect threadgroup grid after verifying `tg` fits `pso.effectiveMaxThreadsPerThreadgroup`.
    func dispatchCheckedThreadgroups(
        indirectBuffer: any MTLBuffer,
        indirectBufferOffset: Int,
        threadsPerThreadgroup tg: MTLSize,
        pipeline pso: any MTLComputePipelineState,
        simulatedMax: Int? = nil
    ) {
        let total = tg.width * tg.height * tg.depth
        let limit = pso.effectiveMaxThreadsPerThreadgroup(simulatedMax: simulatedMax)
        precondition(
            tg.width > 0 && tg.height > 0 && tg.depth > 0 && total > 0 && total <= limit,
            "QWHAL: indirect threadgroup size (\(tg.width)x\(tg.height)x\(tg.depth)=\(total)) exceeds PSO limit \(limit)"
        )
        dispatchThreadgroups(
            indirectBuffer: indirectBuffer,
            indirectBufferOffset: indirectBufferOffset,
            threadsPerThreadgroup: tg
        )
    }

    /// Dispatches a non-uniform thread grid after verifying `tg` fits `pso.effectiveMaxThreadsPerThreadgroup`.
    func dispatchCheckedThreads(
        _ grid: MTLSize,
        threadsPerThreadgroup tg: MTLSize,
        pipeline pso: any MTLComputePipelineState,
        simulatedMax: Int? = nil
    ) {
        let total = tg.width * tg.height * tg.depth
        let limit = pso.effectiveMaxThreadsPerThreadgroup(simulatedMax: simulatedMax)
        precondition(
            tg.width > 0 && tg.height > 0 && tg.depth > 0 && total > 0 && total <= limit,
            "QWHAL: threadgroup size (\(tg.width)x\(tg.height)x\(tg.depth)=\(total)) exceeds PSO limit \(limit)"
        )
        dispatchThreads(grid, threadsPerThreadgroup: tg)
    }
}
