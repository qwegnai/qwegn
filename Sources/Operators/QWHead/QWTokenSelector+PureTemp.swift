// QWTokenSelector+PureTemp.swift — GPU pure-temperature LC verifier and loop repetition mask helpers.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public struct QWDeviceRepetitionSource: Sendable {
    public let baseHistory: [Int]
    public let draftTokens: QWTensorValue
    public let draftOffset: Int

    public init(baseHistory: [Int], draftTokens: QWTensorValue, draftOffset: Int = 0) {
        self.baseHistory = baseHistory
        self.draftTokens = draftTokens
        self.draftOffset = draftOffset
    }
}

extension QWTokenSelector {
    private func stageRecentHistoryToScratch(_ history: [Int]) -> Int {
        let cap = Self.maxRepetitionTokens
        let start = max(0, history.count - cap)
        let count = history.count - start
        guard count > 0 else { return 0 }
        let buf = repTokens.region.buffer
        let ptr = repTokens.region.pointer.advanced(by: repTokens.offset)
            .assumingMemoryBound(to: UInt32.self)
            .advanced(by: maxRows * cap)
        withExtendedLifetime(buf) {
            for i in 0..<count {
                let tok = history[start + i]
                ptr[i] = tok >= 0 ? UInt32(tok) : 0xFFFF_FFFF
            }
        }
        return count
    }

    func encodeDeviceRepetitionRows(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        source: QWDeviceRepetitionSource,
        draftCount: Int,
        slotBase: Int
    ) throws -> UInt32 {
        guard source.draftOffset >= 0,
              source.draftOffset + draftCount <= source.draftTokens.shape.elementCount,
              source.draftTokens.shape.dtype == .i32,
              Self.hasValidWordExtent(source.draftTokens) else {
            throw QWHeadError.badShape("device repetition source exceeds capacity or has invalid extent")
        }
        let baseCount = stageRecentHistoryToScratch(source.baseHistory)
        let pso = try hal.pipeline("qwg_spec_build_loop_rep_rows")
        enc.setComputePipelineState(pso)
        enc.bindTensors(repTokens, repCounts, source.draftTokens, startIndex: 0)
        enc.setUInt32s(baseCount, draftCount, vocabulary, slotBase, source.draftOffset, maxRows, startIndex: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        return 1
    }

    func encodeDeviceRepetitionSingleSlot(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        baseHistory: [Int],
        draftTokens: QWTensorValue,
        draftOffset: Int,
        draftCount: Int,
        targetSlot: Int
    ) throws -> UInt32 {
        guard draftOffset >= 0,
              draftOffset + draftCount <= draftTokens.shape.elementCount,
              draftTokens.shape.dtype == .i32,
              Self.hasValidWordExtent(draftTokens) else {
            throw QWHeadError.badShape("device repetition step exceeds capacity or has invalid extent")
        }
        let baseCount = draftCount == 0
            ? stageRecentHistoryToScratch(baseHistory)
            : min(baseHistory.count, Self.maxRepetitionTokens)
        let pso = try hal.pipeline("qwg_spec_build_loop_rep_rows")
        enc.setComputePipelineState(pso)
        enc.bindTensors(repTokens, repCounts, draftTokens, startIndex: 0)
        var dOff = UInt32(draftOffset) | 0x8000_0000
        enc.setUInt32s(baseCount, draftCount, vocabulary, targetSlot, startIndex: 3)
        enc.setBytes(&dOff, length: 4, index: 7)
        enc.setUInt32s(maxRows, startIndex: 8)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        return 1
    }

    func encodePureTempVerifyLC(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        logits: QWTensorValue,
        draftProposals: QWSparseProposalBuffers,
        draftCount: Int,
        params: QWStochasticSelectionParams,
        hasRep: UInt32,
        draftProposalSlotBase: Int
    ) throws {
        let psoAccept = try hal.pipeline("qwg_spec_verify_lc_pure_accept")
        let psoMass = try hal.pipeline("qwg_spec_verify_lc_pure_mass")
        let psoSample = try hal.pipeline("qwg_spec_verify_lc_pure_sample")
        var temp = params.temperature, invT = 1.0 / params.temperature, repPen = params.repetitionPenalty

        enc.setComputePipelineState(psoAccept)
        enc.bindTensors(logits, repTokens, repCounts, proposalHeaders,
                        draftProposals.proposalHeaders, draftProposals.proposalIds,
                        draftProposals.proposalProbs, verifyResolvedTokens, verifyMeta, startIndex: 0)
        enc.setUInt32s(draftCount, vocabulary, startIndex: 9)
        enc.setBytes(&temp, length: 4, index: 11)
        enc.setBytes(&repPen, length: 4, index: 12)
        enc.setUInt32s(Int(hasRep), startIndex: 13)
        bindPhilox(enc, params: params, startIndex: 14)
        enc.setUInt32s(draftProposalSlotBase, startIndex: 18)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(psoMass)
        enc.bindTensors(logits, repTokens, repCounts, proposalHeaders,
                        draftProposals.proposalHeaders, draftProposals.proposalIds,
                        draftProposals.proposalProbs, verifyMeta, tgSum, startIndex: 0)
        enc.setUInt32s(vocabulary, startIndex: 9)
        enc.setBytes(&invT, length: 4, index: 10)
        enc.setBytes(&repPen, length: 4, index: 11)
        enc.setUInt32s(Int(hasRep), startIndex: 12)
        enc.dispatchThreadgroups(MTLSize(width: Self.statsThreadgroups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(psoSample)
        enc.bindTensors(logits, repTokens, repCounts, proposalHeaders,
                        draftProposals.proposalHeaders, draftProposals.proposalIds,
                        draftProposals.proposalProbs, tgSum, verifyResolvedTokens, verifyMeta, startIndex: 0)
        enc.setUInt32s(draftCount, vocabulary, startIndex: 10)
        enc.setBytes(&invT, length: 4, index: 12)
        enc.setBytes(&repPen, length: 4, index: 13)
        enc.setUInt32s(Int(hasRep), startIndex: 14)
        bindPhilox(enc, params: params, startIndex: 15)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}
