// EngineSession.swift — per-sequence session state (pre-carved slots,
// zero steady-state allocations; split from QWEngineDriver.swift).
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
import QWHyperPLE
import QWHead
import QWMTP
import QWQuant

/// THE PER-LAYER STATE LAW (C23 fix — the single-slot version conflated
public final class QWEngineSession: @unchecked Sendable {
    public static let repetitionPenaltyWindow = 256
    public internal(set) var position: Int = 0        // next token's absolute position
    public internal(set) var promptTokenCount: Int = 0
    public internal(set) var generated: Int = 0
    public var rank1AdapterScale: Float = 0.0
    public internal(set) var roundRecord: QWRoundRecord
    public var tokenHistory: [Int] = []
    public let tokenRecycler = QWTokenRecycler()
    public let suffixCopyIndex = QWSuffixCopyIndex()
    public let engramState = QWEngramSessionState()
    let kv: QWKVHandle
    let mtpKV: QWKVHandle?
    var rec: [QWTensorValue]                  // [gdnLayer] → [48·128·128] f32 (zeroed)
    let ring: [QWTensorValue]                 // [gdnLayer] → [3·10240] f16 (zeroed)
    let recSlab: QWTensorValue                // whole slab (memset at admission)
    let ringSlab: QWTensorValue
    let shortConvRingSlab: QWTensorValue?
    let shortConvRing: [QWTensorValue]
    let trunkHidden: QWTensorValue?
    let dflashSlot: QWDFlashSessionSlot?
    public internal(set) var dflashCacheOffset: Int = 0
    var dflashPolicy: QWAdaptiveDraftPolicy
    var dflashRoundStartNs: UInt64?
    var moeCostPolicy: QWMoECostDraftPolicy?
    var moeDraftProbs: [Float] = []
    var neuralDraftBackoff: QWSpeculationBackoff? = nil
    let dsparkSlot: QWDSparkDrafter.SessionSlot?
    let dflySlot: QWDFlySessionSlot?
    public internal(set) var dsparkCacheOffset: Int = 0
    var dsparkRoundStartNs: UInt64?
    var trunkHiddenValid = false
    /// finishSession idempotence witness (static-analysis H1): the driver
    /// checks-and-sets it under the flight lock, so a double finish can
    /// never push one GDN slot into the free list twice.
    var sessionFinished = false
    /// MLA indexer pools captured while another session owned the operator.
    var mlaIndexerStash: (data: Data, position: Int)?
    var mlaLiveStash: (data: Data, trunkPosition: Int, mtpPosition: Int)?
    var mlaBatchState: QWMLAAttnOperator.SessionState?
    var lsaBatchState: QWLSAOperator.SessionState?
    var lsaWasSparseDecode = false
    var lsaWasSparseVerifyMask: UInt32 = 0
    var batchedDecodeTouched = false

    func lsaWasSparseVerify(rows: Int) -> Bool {
        guard (1...31).contains(rows) else { return false }
        return (lsaWasSparseVerifyMask & (UInt32(1) << UInt32(rows))) != 0
    }

    func setLSAWasSparseVerify(_ active: Bool, rows: Int) {
        guard (1...31).contains(rows) else { return }
        let bit = UInt32(1) << UInt32(rows)
        if active { lsaWasSparseVerifyMask |= bit } else { lsaWasSparseVerifyMask &= ~bit }
    }
    var stateFailed = false
    var lastCommitError: (any Error)? = nil
    var verificationPending = false
    var lastCommitCB: (any MTLCommandBuffer)?
    var stochastic: QWStochasticSession?
    var attnKVViews: [(k: QWKVLayerView, v: QWKVLayerView)] = []
    var mtpKVViews: [(k: QWKVLayerView, v: QWKVLayerView)] = []
    var mropeTurnPositions: [Int32]?
    var mropeTurnTableBuffer: (any MTLBuffer)?
    var mropeTurnStartPos: Int = 0
    var mropeTurnTokenCount: Int = 0
    public var mtpPhysicalRows: Int { roundRecord.mtpPhysicalRows }

    func clearTurnMRoPE() {
        mropeTurnPositions = nil
        mropeTurnTableBuffer = nil
        mropeTurnStartPos = 0
        mropeTurnTokenCount = 0
    }

    func mropeTurnTableSlice(pos: Int, count: Int, rotaryDims: Int) -> QWTensorValue? {
        guard let buf = mropeTurnTableBuffer, mropeTurnTokenCount > 0, count > 0, rotaryDims > 0,
              pos >= mropeTurnStartPos, pos + count <= mropeTurnStartPos + mropeTurnTokenCount else {
            return nil
        }
        let byteOffset = (pos - mropeTurnStartPos) * rotaryDims * MemoryLayout<Float>.stride
        let byteCount = count * rotaryDims * MemoryLayout<Float>.stride
        guard byteOffset >= 0, byteOffset + byteCount <= buf.length else { return nil }
        return QWTensorValue(
            region: QWMRegion(buffer: buf, base: 0, length: buf.length),
            offset: byteOffset,
            shape: QWTensorShape([count, rotaryDims], .f32)
        )
    }

    func mropeSlice(pos: Int, count: Int, mropeLayout: QWModelDescriptor.MRoPELayout) -> [Int32]? {
        guard mropeLayout != .none1D, count > 0 else { return nil }
        if let buf = mropeTurnPositions, mropeTurnTokenCount > 0,
           pos >= mropeTurnStartPos, pos + count <= mropeTurnStartPos + mropeTurnTokenCount {
            let total = mropeTurnTokenCount
            let off = pos - mropeTurnStartPos
            var out = [Int32]()
            out.reserveCapacity(3 * count)
            out.append(contentsOf: buf[off..<(off + count)])
            out.append(contentsOf: buf[(total + off)..<(total + off + count)])
            out.append(contentsOf: buf[(2 * total + off)..<(2 * total + off + count)])
            return out
        }
        let delta = roundRecord.mropeDelta
        guard delta != 0 else { return nil }
        var out = [Int32](repeating: 0, count: 3 * count)
        for i in 0..<count {
            let p = Int32(pos + delta + i)
            out[i] = p
            out[count + i] = p
            out[2 * count + i] = p
        }
        return out
    }

    init(kv: QWKVHandle, mtpKV: QWKVHandle? = nil, rec: [QWTensorValue],
         ring: [QWTensorValue], recSlab: QWTensorValue, ringSlab: QWTensorValue,
         trunkHidden: QWTensorValue? = nil, dflashSlot: QWDFlashSessionSlot? = nil,
         dsparkSlot: QWDSparkDrafter.SessionSlot? = nil,
         dflySlot: QWDFlySessionSlot? = nil,
         shortConvRingSlab: QWTensorValue? = nil,
         shortConvRing: [QWTensorValue] = [],
         isSparseMoE: Bool = false,
         geometry: QWModelGeometry? = nil,
         drafterWeightBytes: Double? = nil,
         flatNAXTile16: Bool = false,
         denseMaxPairRows: Int = 16,
         headBits: Double? = nil,
         headMaxPairRows: Int? = nil) {
        self.kv = kv; self.mtpKV = mtpKV; self.rec = rec; self.ring = ring
        self.recSlab = recSlab; self.ringSlab = ringSlab
        self.shortConvRingSlab = shortConvRingSlab
        self.shortConvRing = shortConvRing
        self.trunkHidden = trunkHidden
        self.dflashSlot = dflashSlot
        self.dsparkSlot = dsparkSlot
        self.dflySlot = dflySlot
        self.dflashPolicy = geometry.map {
            QWAdaptiveDraftPolicy(
                mode: .blockDiffusion(isSparseMoE: isSparseMoE), geometry: $0,
                drafterWeightBytes: drafterWeightBytes,
                flatNAXTile16: flatNAXTile16 && !isSparseMoE,
                denseMaxPairRows: denseMaxPairRows,
                headBits: headBits,
                headMaxPairRows: headMaxPairRows
            )
        } ?? QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: isSparseMoE),
                                   flatNAXTile16: flatNAXTile16 && !isSparseMoE)
        self.moeCostPolicy = geometry.map {
            QWMoECostDraftPolicy(
                geometry: $0,
                headBits: headBits,
                draftOverheadBytes: drafterWeightBytes ?? 320_000_000.0,
                denseMaxPairRows: denseMaxPairRows,
                headMaxPairRows: headMaxPairRows
            )
        }
        self.moeDraftProbs.reserveCapacity(16)
        self.roundRecord = QWRoundRecord()
    }

    @discardableResult
    func ensureMoECostPolicy(
        geometry: QWModelGeometry,
        denseBits: Double = 4.5,
        expertBits: Double = 3.5,
        headBits: Double? = nil,
        drafterWeightBytes: Double? = nil,
        denseMaxPairRows: Int = 16,
        residentExpertsPerLayer: Int? = nil,
        coldStagingSlots: Int? = nil
    ) -> Bool {
        let clampedCap = max(1, denseMaxPairRows)
        let normRes: Int? = residentExpertsPerLayer.flatMap {
            ($0 >= 0 && geometry.numExperts > 0 && $0 < geometry.numExperts) ? $0 : nil
        }
        let normSlots: Int? = (normRes != nil) ? coldStagingSlots.flatMap({ $0 > 0 ? $0 : nil }) : nil
        if let existing = moeCostPolicy {
            let newBytes = drafterWeightBytes.map { max(0.0, $0) } ?? existing.draftOverheadBytes
            let resolvedHead = headBits ?? denseBits
            if abs(existing.draftOverheadBytes - newBytes) > 1.0
                || abs(existing.denseBits - max(1.0, denseBits)) > 1e-3
                || abs(existing.expertBits - max(1.0, expertBits)) > 1e-3
                || abs(existing.headBits - max(1.0, resolvedHead)) > 1e-3
                || existing.denseMaxPairRows != clampedCap
                || existing.residentExpertsPerLayer != normRes
                || existing.coldStagingSlots != normSlots {
                moeCostPolicy = existing.withDraftOverheadBytes(
                    newBytes, denseBits: denseBits, expertBits: expertBits, headBits: resolvedHead,
                    denseMaxPairRows: clampedCap,
                    residentExpertsPerLayer: normRes, coldStagingSlots: normSlots,
                    clearResidency: normRes == nil)
            }
        } else {
            moeCostPolicy = QWMoECostDraftPolicy(
                geometry: geometry,
                denseBits: denseBits,
                expertBits: expertBits,
                headBits: headBits,
                draftOverheadBytes: drafterWeightBytes ?? 320_000_000.0,
                denseMaxPairRows: clampedCap,
                residentExpertsPerLayer: normRes,
                coldStagingSlots: normSlots
            )
        }
        return moeCostPolicy?.isApplicable ?? false
    }

    func resetMoECostState() {
        moeCostPolicy?.reset()
        moeDraftProbs.removeAll(keepingCapacity: true)
    }

    public func snapshot(using driver: QWEngineDriver) throws -> QWEngineSessionSnapshot {
        try driver.snapshotSession(self)
    }

    public func rollback(using driver: QWEngineDriver, to snapshot: QWEngineSessionSnapshot) throws {
        try driver.rollbackSession(self, to: snapshot)
    }

    /// Identifies active repetition-loop tokens in a trailing generated window.
    public static func loopRepetitionTokens(in window: [Int]) -> [Int] {
        QWSampler.loopRepetitionTokens(in: window)
    }

    /// Returns the trailing `repetitionPenaltyWindow` current-turn generated tokens.
    public func recentGeneratedHistory() -> [Int] {
        let baseStart = min(max(0, promptTokenCount), tokenHistory.count)
        let generatedCount = tokenHistory.count - baseStart
        guard generatedCount > 0 else { return [] }
        let start = max(baseStart, tokenHistory.count - Self.repetitionPenaltyWindow)
        return Array(tokenHistory[start..<tokenHistory.count])
    }

    /// Returns loop-targeted tokens from the trailing `repetitionPenaltyWindow` current-turn generated tokens.
    public func activeRepetitionHistory(extraTokens: [Int] = []) -> [Int] {
        let baseStart = min(max(0, promptTokenCount), tokenHistory.count)
        let generatedCount = (tokenHistory.count - baseStart) + extraTokens.count
        guard generatedCount >= 2 else { return [] }
        let dropCount = max(0, generatedCount - Self.repetitionPenaltyWindow)
        let histStart = min(tokenHistory.count, baseStart + dropCount)
        let extraStart = max(0, dropCount - (tokenHistory.count - baseStart))
        var out: [Int] = []
        out.reserveCapacity(min(generatedCount, Self.repetitionPenaltyWindow))
        if histStart < tokenHistory.count {
            out.append(contentsOf: tokenHistory[histStart..<tokenHistory.count])
        }
        if extraStart < extraTokens.count {
            out.append(contentsOf: extraTokens[extraStart..<extraTokens.count])
        }
        return Self.loopRepetitionTokens(in: out)
    }
}
