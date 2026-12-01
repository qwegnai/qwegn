// EngineTestExtensions.swift — Local test-inspection helpers moved out of Sources/Runtime/QWEngine/.
import Foundation
import Metal
@testable import QWEngine

extension QWBatchScheduler {
    var peakCoalescedWaveSize: Int {
        lock.withLock { recordedMaxWaveSize }
    }
}

extension QWInkling2Session {
    func commitVerifyConvStates(kept: Int) {
        guard kept > 0 else { return }
        commitVerifyConvStates(keptNodes: Array(0..<kept))
    }

    func commitVerifyConvStates(keptNodes: [Int]) {
        let kept = keptNodes.count
        guard kept > 0,
              let preBuf = convPreVerifyBuf,
              let vInBuf = convVerifyInputsBuf else { return }
        let preBase = preBuf.contents()
        let slabBase = convStatesSlab.contents()
        let inBase = vInBuf.contents()
        for (cIdx, stOff) in convStateOffsets.enumerated() {
            let ch = convVerifyChannels[cIdx]
            let pre = preBase.advanced(by: stOff).assumingMemoryBound(to: Float.self)
            let xIn = inBase.advanced(by: convVerifyOffsets[cIdx]).assumingMemoryBound(to: UInt16.self)
            let dst = slabBase.advanced(by: stOff).assumingMemoryBound(to: Float.self)
            @inline(__always) func xAt(_ r: Int, _ c: Int) -> Float {
                Float(bitPattern: UInt32(xIn[r * ch + c]) << 16)
            }
            if kept >= 3 {
                let r0 = keptNodes[kept - 3], r1 = keptNodes[kept - 2], r2 = keptNodes[kept - 1]
                for c in 0..<ch {
                    dst[c] = xAt(r0, c)
                    dst[ch + c] = xAt(r1, c)
                    dst[2 * ch + c] = xAt(r2, c)
                }
            } else if kept == 2 {
                let r0 = keptNodes[0], r1 = keptNodes[1]
                for c in 0..<ch {
                    dst[c] = pre[2 * ch + c]
                    dst[ch + c] = xAt(r0, c)
                    dst[2 * ch + c] = xAt(r1, c)
                }
            } else {
                let r0 = keptNodes[0]
                for c in 0..<ch {
                    dst[c] = pre[ch + c]
                    dst[ch + c] = pre[2 * ch + c]
                    dst[2 * ch + c] = xAt(r0, c)
                }
            }
        }
    }
}
