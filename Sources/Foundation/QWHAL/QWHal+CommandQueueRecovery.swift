// QWHal+CommandQueueRecovery.swift — Command-buffer fault attribution and poisoned MTLCommandQueue recovery.
import Foundation
import Metal
import QWCore

public extension QWHal {
    private static let ioGpuQueueErrorDomain = "IOGPUCommandQueueErrorDomain"

    /// Whether encoder-execution fault diagnostics and retained debug command buffers are enabled.
    var commandBufferDiagnosticsEnabled: Bool {
        queueState.withLock { $0.diagnosticsActive }
    }

    func makeCommandBuffer(retained: Bool = true) -> (any MTLCommandBuffer)? {
        let (q, diag) = queueState.withLock { ($0.queue, $0.diagnosticsActive) }
        if !diag {
            return (retained || prefersRetainedCommandBuffers)
                ? q.makeCommandBuffer()
                : q.makeCommandBufferWithUnretainedReferences()
        }
        let desc = MTLCommandBufferDescriptor()
        desc.retainedReferences = true
        desc.errorOptions = .encoderExecutionStatus
        return q.makeCommandBuffer(descriptor: desc) ?? q.makeCommandBuffer()
    }

    /// Returns true if `error` (or its underlying chain) came from Metal command-buffer / IOGPU queue failure.
    static func isCommandQueuePoisonError(_ error: any Error) -> Bool {
        var current: NSError? = error as NSError
        for _ in 0..<4 {
            guard let nsErr = current else { return false }
            if nsErr.domain == MTLCommandBufferErrorDomain || nsErr.domain == Self.ioGpuQueueErrorDomain {
                return true
            }
            current = nsErr.userInfo[NSUnderlyingErrorKey] as? NSError
        }
        return false
    }

    /// Formats a Metal command-buffer error preserving its domain/code and appending encoder status details.
    func annotatedCommandBufferError(_ cb: any MTLCommandBuffer, context: String) -> NSError {
        let baseErr = (cb.error as NSError?) ?? NSError(
            domain: MTLCommandBufferErrorDomain,
            code: Int(MTLCommandBufferError.internal.rawValue),
            userInfo: [NSLocalizedDescriptionKey: "command buffer failed (status=\(cb.status.rawValue))"]
        )
        let infos = baseErr.userInfo[MTLCommandBufferEncoderInfoErrorKey] as? [any MTLCommandBufferEncoderInfo]
        let encoderSummary: String
        if let infos, !infos.isEmpty {
            encoderSummary = infos.map { info in
                let signposts = info.debugSignposts.joined(separator: ",")
                let spSuffix = signposts.isEmpty ? "" : "[\(signposts)]"
                return "\(info.label)(\(Self.encoderStateLabel(info.errorState))\(spSuffix))"
            }.joined(separator: ", ")
        } else {
            encoderSummary = ""
        }
        var userInfo = baseErr.userInfo
        let desc = encoderSummary.isEmpty
            ? "\(context): \(baseErr.localizedDescription)"
            : "\(context): \(baseErr.localizedDescription) [encoders: \(encoderSummary)]"
        userInfo[NSLocalizedDescriptionKey] = desc
        return NSError(domain: baseErr.domain, code: baseErr.code, userInfo: userInfo)
    }

    /// Replaces a poisoned `MTLCommandQueue`, enables encoder diagnostics, and re-wires resident buffers.
    @discardableResult
    func recoverCommandQueue(after error: any Error) -> Bool {
        guard Self.isCommandQueuePoisonError(error) else { return false }
        guard let freshQueue = device.makeCommandQueue(maxCommandBufferCount: 256) else {
            return false
        }
        let recoveryNumber = queueState.withLock { state -> Int in
            state.queue = freshQueue
            state.recoveryCount += 1
            state.diagnosticsActive = true
            return state.recoveryCount
        }
        let msg = "[qwg-hal] GPU command queue fault (\(error.localizedDescription)); "
            + "recreated MTLCommandQueue #\(recoveryNumber) with encoder diagnostics enabled\n"
        FileHandle.standardError.write(Data(msg.utf8))
        primeResidency()
        return true
    }

    private static func encoderStateLabel(_ state: MTLCommandEncoderErrorState) -> String {
        switch state {
        case .unknown: return "unknown"
        case .completed: return "completed"
        case .affected: return "affected"
        case .pending: return "pending"
        case .faulted: return "faulted"
        @unknown default: return "state(\(state.rawValue))"
        }
    }
}
