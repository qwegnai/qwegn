// DriverDiagnostics.swift — QWEngineDriver DriverDiagnostics family (split from QWEngineDriver.swift; same-module extension).
import Foundation
import Darwin
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWNorm
import QWRope
import QWKV
import QWAttn
import QWGDN
import QWMLP
import QWHead
import QWMTP
import QWQuant

extension QWEngineDriver {
    /// Steady-state allocator counters (the soak gate's data feed).
    public var steadyAllocs: Int {
        trunkExecutor.steadyStateAllocations
    }

    var standardSteadyStateAllocations: Int {
        arena.weightsRegion().steadyStateAllocs + arena.activationsRegion().steadyStateAllocs
            + arena.gdnRegion().steadyStateAllocs
    }

    /// Purges the prefill activation scratchpad from physical RAM using madvise (MADV_DONTNEED).
    /// Safe to call once prompt prefill completes. Single-token decode scratchpad (sc)
    /// is kept intact.
    public func evictPrefillScratch() {
        guard standardState != nil, pscByteLength > 0 else { return }
        let ptr = pscBuffer.contents().advanced(by: pscByteOffset)
        _ = madvise(ptr, pscByteLength, MADV_DONTNEED)
    }

    /// Recovers the Metal command queue after a command-buffer fault and drops transient scratch.
    func recoverFromCommandQueueFaultIfNeeded(_ error: any Error) {
        guard QWHal.isCommandQueuePoisonError(error) else { return }
        _ = hal.recoverCommandQueue(after: error)
        evictPrefillScratch()
    }

    func commitFailureError(
        for session: QWEngineSession,
        cb: (any MTLCommandBuffer)? = nil,
        context: String
    ) -> any Error {
        if let cb, cb.error != nil || cb.status == .error {
            return hal.annotatedCommandBufferError(cb, context: context)
        }
        if let err = session.lastCommitError {
            return err
        }
        return QWEngineDriverError.state(context)
    }

    // MARK: - session lifecycle ──────────────────────────────────────────────

    /// Admit a sequence: KV handle + a pre-carved, ZEROED GDN slot (both
    /// full slabs — 151 MB memset is ~5 ms on the M5's unified bandwidth,
    /// at ADMISSION only; never per step).
}
