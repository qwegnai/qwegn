// FNGPUSession.swift — One Flash-Next session's mutable state.
// The engine owns the numerics; this owns the request. The module seam hands
// one of these to the engine per session, so the engine never has to guess
// whose prompt it is running.

import Foundation
import QWAlloc
import QWCore
import QWGDN
import QWHead
import QWHyperPLE
import QWMTP
import QWAttn

/// A Flash-Next session: the prompt so far, the shared sampler, and the
/// cursors the prefill walks with.
public struct FNGPUSessionData {
    /// The token history the model has seen.
    public var history: [Int64]
    /// The shared sampler. Its draw counter lives here, so the sequence is
    /// the session's own.
    public var sampler: QWSampler
    /// How far the prefill has consumed the prompt.
    public var prefillPos: Int = 0
    /// Balanced prefill chunk size locked once per prompt so outer slices do not create small tail slivers.
    public var prefillStepChunk: Int = 0
    /// The head's token for the last prefill row.
    public var lastArgmax: Int = 0
    /// The rows the last prefill chunk ran.
    public var lastRows: Int = 1
    /// The PLE parity the next chunk needs.
    public var pleParity: Int = 0
    /// Whether the PLE for the next chunk is already computed.
    public var plePrecomputed: Bool = false
    /// Number of rows staged in `pleParity` when `plePrecomputed` is true.
    var plePrecomputedRows: Int = 0
    /// The MTP draft the last prefill chunk produced.
    public var mtpDraft: Int = 0
    /// Chained MTP drafts `[d1, d2, ...]` and the history length they are valid for.
    public var mtpChain: [Int] = []
    public var mtpChainPos: Int = -1
    /// How many leading drafts of the current round came from the MTP head or its chain.
    /// Only these rows use variational acceptance; context-copy drafts verify exactly.
    var mtpSourcedDrafts: Int = 0
    /// The current drafts continue a detected period; they verify by exact argmax.
    var periodicDrafts: Bool = false
    /// Online cost/acceptance model that picks the MTP chain depth each round.
    var chainPolicy = QWAdaptiveDraftPolicy(mode: .autoregressiveChain)
    /// Persistent random stream state for stochastic native MTP rounds.
    var mtpStreamState: QWMTPRandomStream.State? = nil
    /// Cached sparse draft proposals matching `[mtpDraft]` / `mtpChain`.
    var mtpProposals: [QWSparseProposalBuffer] = []
    /// Whether the shared `mtpHead.selector` GPU proposal buffer still belongs to this session.
    var mtpGPUProposalsValidOnSlot: Bool = true
    /// Full-vocab draft logits when slot 0 overflowed sparse candidate capacity.
    var mtpOverflowLogits: [Float]? = nil
    /// Whether the session runs the speculative path.
    public var useSpec: Bool
    /// The first generated token, sampled once and kept. The prefill is
    /// chunked, and the token must not be drawn twice.
    public var firstToken: Int = 0
    /// Whether the first token has been drawn.
    public var hasFirstToken: Bool = false
    /// The GPU seconds the prefill spent.
    public var prefillGPUSec: Double = 0
    /// Tokens a speculative round already committed but has not handed back
    /// yet. The round fed them to the model; the caller still has to see
    /// them, so they wait here instead of being drawn twice.
    public var pendingTokens: [Int] = []
    /// What `head.token` holds on the device. The gather reads it, so the
    /// session tracks it instead of re-reading the device every step.
    public var headToken: Int = 0
    /// Whether the context-copy drafter has taken the wheel from the MTP.
    public var mtpActive: Bool = true
    /// Which drafter the session runs: "hybrid", "ngram" or the MTP itself.
    public var draftMode: QWDraftStrategy = .hybrid
    /// Maximum draft tokens per speculative verification round (`1...draftCapacity`).
    public var maxDrafts: Int = FNGPUSessionData.defaultMTPDrafts
    /// Verify-window ceiling: the 8-slot GDN state ring holds the verified row plus
    /// up to seven drafts for dynamic wide context-copy (PLD) rounds.
    public static let draftCapacity = 7
    /// Default neural MTP draft ceiling on novel text (`1...defaultMTPDrafts`).
    public static let defaultMTPDrafts = 3
    /// Variational MTP relaxed acceptance log-logit margin in nats (`0` disables relaxation).
    public var relaxedMargin: Float = 0
    /// Variational MTP relaxed acceptance floor: a non-argmax draft also needs `p_target(draft) >= relaxedMinProb` (`0` disables the floor).
    public var relaxedMinProb: Float = 0
    /// Whether verified hidden states seed the MTP on all-accept rounds.
    public var quadraticSeeding: Bool = true
    /// Whether the prefix cache has been consulted for this prompt.
    public var restoreDone: Bool = false
    /// Whether the prefix cache served this prompt.
    public var prefixCacheHit: Bool = false
    /// How many tokens the restore reused.
    public var prefixCacheMatchedTokens: Int = 0
    /// The tier that served the prefix: the RAM or the disk. Absent
    /// when no prefix was served.
    public var prefixCacheTier: FNPrefixCacheTier? = nil
    /// The wall time, in milliseconds, the engine attributes to the token
    /// the last step produced. A speculative round splits its time across
    /// the tokens it committed, so no token is reported as free.
    public var stepMs: Double = 0
    /// The GPU time, in milliseconds, of this session's last step. It
    /// belongs to the session: another session's step has its own.
    public var lastStepGPUMillis: Double = 0
    /// Tokens committed per speculative verification round in this session.
    public var roundTokenCounts: [Int] = []
    /// Window size (trailing generated tokens) used for repetition-penalty tracking.
    public static let repetitionPenaltyWindow = QWTrunkRuntimeSupport.repetitionPenaltyWindow
    /// Trailing generated token IDs used to populate `seenTokens` and `seenTokenList`.
    public var recentGeneratedTokens: [Int] = []
    /// Unique valid token IDs seen in recent generated tokens, maintained incrementally
    /// so repetition-penalty sampling is O(unique) instead of O(history.count) per step.
    public var seenTokens: Set<Int> = []
    /// Deterministic insertion-ordered unique token IDs matching `seenTokens`
    /// so `Array(seenTokens)` heap allocations and Set hash iteration variance are avoided.
    public var seenTokenList: [Int] = []
    /// Total speculative draft proposals in this session.
    public var specProposals: Int = 0
    /// Total accepted speculative draft tokens in this session.
    public var specAccepted: Int = 0
    /// Whether the prefix cache snapshot from prefill is pending persistence after first-token emission.
    public var pendingPrefixSave: Bool = false
    /// Mutable pre-decode prefix snapshot awaiting post-response immutable KV assembly.
    var deferredPrefixSave: FNDeferredPrefixSave? = nil
    /// Whether per-token log-probabilities are collected for this session.
    public var collectLogprobs: Bool
    /// Number of top candidate logprobs (`0..20`) to collect per token when `collectLogprobs` is true.
    public var topLogprobsCount: Int
    /// Collected per-token log-probabilities in generation order.
    public var tokenLogprobs: [QWTokenLogprob] = []
    /// Request-local token constraint verified row-by-row on speculative and serial steps.
    public var constraint: (any QWTokenConstraint)?
    /// Deferred `constraint.accept` count for speculative trailing tokens queued in `pendingTokens`.
    var pendingConstraintAcceptCount: Int = 0
    /// Optional shared base prefix length (e.g. system prompt + tool definitions)
    /// to checkpoint into the prefix cache before branching into the session turn.
    public var retainPrefixLength: Int?
    /// Merged visual feature spans sorted by `tokenOffset` in the expanded prompt.
    public var visualSpans: [QWVisualSpan]
    /// Controls per-request prefix-cache lookup and saving (`cache_prompt: false` disables both).
    public var usePrefixCache: Bool
    /// Optional per-request prefix-cache isolation namespace (`prompt_cache_key` / `cache_salt`).
    public var cacheSalt: String?
    /// Optional prefill progress callback invoked with `(completedComputedTokens, totalComputedTokens)`.
    public var onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    /// Starting prefill position after prefix-cache restoration so progress excludes reused tokens.
    public var prefillProgressBasePos: Int = 0
    /// One-shot planned intermediate retain offsets anchored to the post-restore prefix position.
    var plannedRetainPoints: [Int] = []
    /// Subset of `plannedRetainPoints` that are suffix-only periodic checkpoints (skip LM-head/MTP projection).
    var plannedPeriodicPoints: Set<Int> = []
    /// Whether at least one active prefix-cache tier can hold the full prompt descendant for KV slicing.
    var plannedHasFullDescendant: Bool = false
    /// Online DFlash adaptive window selector (geometry-calibrated on first step).
    var dflashPolicy = QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: true))
    var dflashPolicySeeded: Bool = false
    /// Lossless MoE expert-union cost-aware draft truncation policy.
    var moeCostPolicy: QWMoECostDraftPolicy? = nil
    /// Reusable top-1 draft probability scratch for MoE cost-aware truncation.
    var moeDraftProbs: [Float] = []
    /// Committed token position cached in the DFlash drafter's sliding-window KV.
    public var dflashCacheOffset: Int = 0
    /// Deferred verify-row context update position (`vStack` captured into `targetHidden`).
    var dflashPendingCtxPos: Int = 0
    /// Deferred verify-row context update count (`1 + accepted`).
    var dflashPendingCtxCount: Int = 0
    /// Generation ticket matching pre-projected `dflash` context scratch from the previous verify round.
    var dflashPreprojGen: UInt64 = 0
    /// Persistent random stream state for stochastic DFlash Gumbel coupling rounds.
    var dflashStreamState: QWMTPRandomStream.State? = nil
    /// Online bigram/trigram recycler used alongside PLD context-copy bypass.
    let tokenRecycler = QWTokenRecycler()
    /// Committed-only intrusive 4-gram hash-chain for O(1) 64K-2M+ PLD lookup.
    let suffixCopyIndex = QWSuffixCopyIndex()

    public init(history: [Int64], sampler: QWSampler, useSpec: Bool = false,
                collectLogprobs: Bool = false, topLogprobsCount: Int = 0,
                constraint: (any QWTokenConstraint)? = nil,
                retainPrefixLength: Int? = nil,
                visualSpans: [QWVisualSpan] = [],
                usePrefixCache: Bool = true,
                cacheSalt: String? = nil,
                onPrefillProgress: (@Sendable (Int, Int) -> Void)? = nil) {
        self.history = history
        self.sampler = sampler
        self.constraint = constraint
        self.retainPrefixLength = retainPrefixLength
        self.visualSpans = visualSpans.sorted { $0.tokenOffset < $1.tokenOffset }
        self.usePrefixCache = usePrefixCache
        self.cacheSalt = cacheSalt
        self.onPrefillProgress = onPrefillProgress
        self.useSpec = useSpec && !collectLogprobs && (constraint?.allowsSpeculation ?? true)
        self.collectLogprobs = collectLogprobs
        self.topLogprobsCount = topLogprobsCount
        self.moeDraftProbs.reserveCapacity(16)
    }

    mutating func ensureDFlashPolicyGeometry(
        geometry: QWModelGeometry,
        drafterWeightBytes: Double? = nil,
        denseMaxPairRows: Int = 16,
        headBits: Double? = nil,
        headMaxPairRows: Int? = nil
    ) {
        guard !dflashPolicySeeded else { return }
        dflashPolicySeeded = true
        dflashPolicy = QWAdaptiveDraftPolicy(
            mode: .blockDiffusion(isSparseMoE: geometry.numExperts > 1),
            geometry: geometry,
            drafterWeightBytes: drafterWeightBytes,
            denseMaxPairRows: denseMaxPairRows,
            headBits: headBits,
            headMaxPairRows: headMaxPairRows
        )
    }

    @discardableResult
    mutating func ensureMoECostPolicy(
        geometry: QWModelGeometry,
        denseBits: Double = 4.5,
        expertBits: Double = 3.5,
        headBits: Double? = nil,
        drafterWeightBytes: Double? = nil,
        denseMaxPairRows: Int = 16,
        headMaxPairRows: Int? = nil,
        residentExpertsPerLayer: Int? = nil,
        coldStagingSlots: Int? = nil
    ) -> Bool {
        let clampedCap = max(1, denseMaxPairRows)
        let clampedHeadCap = headMaxPairRows.map { max(1, $0) }
        let normRes: Int? = residentExpertsPerLayer.flatMap {
            ($0 >= 0 && geometry.numExperts > 0 && $0 < geometry.numExperts) ? $0 : nil
        }
        let normSlots: Int? = (normRes != nil) ? coldStagingSlots.flatMap({ $0 > 0 ? $0 : nil }) : nil
        if let existing = moeCostPolicy {
            let newBytes = drafterWeightBytes.map { max(0.0, $0) } ?? existing.draftOverheadBytes
            let resolvedHead = headBits ?? denseBits
            let headCapChanged = clampedHeadCap.map { $0 != existing.headMaxPairRows } ?? false
            if abs(existing.draftOverheadBytes - newBytes) > 1.0
                || abs(existing.denseBits - max(1.0, denseBits)) > 1e-3
                || abs(existing.expertBits - max(1.0, expertBits)) > 1e-3
                || abs(existing.headBits - max(1.0, resolvedHead)) > 1e-3
                || existing.denseMaxPairRows != clampedCap
                || headCapChanged
                || existing.residentExpertsPerLayer != normRes
                || existing.coldStagingSlots != normSlots {
                moeCostPolicy = existing.withDraftOverheadBytes(
                    newBytes, denseBits: denseBits, expertBits: expertBits, headBits: resolvedHead,
                    denseMaxPairRows: clampedCap, headMaxPairRows: clampedHeadCap,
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
                headMaxPairRows: clampedHeadCap,
                residentExpertsPerLayer: normRes,
                coldStagingSlots: normSlots
            )
        }
        return moeCostPolicy?.isApplicable ?? false
    }

    mutating func resetMoECostState() {
        moeCostPolicy?.reset()
        moeDraftProbs.removeAll(keepingCapacity: true)
    }

    mutating func ensureDFlashStreamState() throws -> QWMTPRandomStream.State {
        if let state = dflashStreamState { return state }
        let seed = sampler.config.hasExplicitSeed ? sampler.config.seed : UInt64.random(in: 1...UInt64.max)
        let state = try QWMTPRandomStream(seed: seed, drawIndex: 0).frozenState()
        dflashStreamState = state
        return state
    }

    mutating func ensureMTPStreamState() throws -> QWMTPRandomStream.State {
        if let state = mtpStreamState { return state }
        let seed = sampler.config.hasExplicitSeed ? sampler.config.seed : UInt64.random(in: 1...UInt64.max)
        let state = try QWMTPRandomStream(seed: seed, drawIndex: 0).frozenState()
        mtpStreamState = state
        return state
    }

    /// Emits incremental prefill progress relative to `prefillProgressBasePos`.
    public func reportPrefillProgress() {
        let total = max(0, history.count - prefillProgressBasePos)
        let done = min(total, max(0, prefillPos - prefillProgressBasePos))
        onPrefillProgress?(done, total)
    }

    /// The number of tokens the session has consumed.
    public var activeTokens: Int { history.count }

    /// Identifies active repetition-loop tokens in a trailing generated window.
    public static func loopRepetitionTokens(in window: [Int]) -> [Int] {
        QWSampler.loopRepetitionTokens(in: window)
    }

    /// Records a generated token in the trailing `repetitionPenaltyWindow` and refreshes active loop tokens.
    public mutating func recordSeenToken(_ token: Int, vocab: Int) {
        guard token >= 0, token < vocab else { return }
        QWTrunkRuntimeSupport.recordGeneratedTokenForPenalty(
            token,
            vocab: vocab,
            window: Self.repetitionPenaltyWindow,
            recentGenerated: &recentGeneratedTokens,
            activeLoopTokens: &seenTokenList
        )
        seenTokens.removeAll(keepingCapacity: true)
        for tok in seenTokenList { seenTokens.insert(tok) }
    }
}

// MARK: - The session's state wipe

extension QWHyperStreamRuntime {
    @inline(__always)
    static func resetRecurrentSlice(_ buffers: [QWTensorValue], parity: inout Int, arena: QWArena) {
        if let first = buffers.first {
            memset(arena.cpuPointer(of: first), 0, first.bytes)
        }
        parity = 0
    }

    static func wipeRecurrentLayer(gdn: FNGPUGDNMixer?, ple: FNGPUPLE?, arena: QWArena) {
        if let g = gdn {
            resetRecurrentSlice(g.states, parity: &g.stateParity, arena: arena)
            resetRecurrentSlice(g.convState, parity: &g.convParity, arena: arena)
            g.clearDeferredReplay()
        }
        if let p = ple {
            resetRecurrentSlice(p.history, parity: &p.parity, arena: arena)
        }
    }

    /// Materializes any deferred GDN replay logs onto `g.states[g.stateParity]` before host reads or slot swaps.
    func materializeDeferredGDNStates() {
        let pending = layerRecords.compactMap { rec -> FNGPUGDNMixer? in
            guard let g = rec.gdn, g.pendingReplayCount > 0, g.replayLog != nil else { return nil }
            return g
        }
        guard !pending.isEmpty, let (cb, enc) = ctx.hal.begin() else { return }
        for g in pending {
            guard let replayLog = g.replayLog else { continue }
            let inSlot = g.deferredBaseSlot & QWFourSlotRollbackRing.ringMask
            let outSlot = inSlot == 0 ? 1 : 0
            try? QWGDNF32.encodeRecurrentRowsF32(
                enc, hal: ctx.hal, y: g.convState[0], betas: g.aLog, glog: g.dtBias,
                state: g.states[inSlot], z: g.convState[0], zStride: g.vHeads * g.vDim,
                normWeight: g.normWeight, out: g.convState[0], rows: 0,
                deferred: .init(stateEnd: g.states[outSlot], replayLog: replayLog,
                                replayCount: g.pendingReplayCount, readBank: g.replayBank))
            g.stateParity = outSlot
            g.clearDeferredReplay()
        }
        ctx.hal.end(cb, enc)
        cb.waitUntilCompleted()
    }

    @inline(__always)
    static func zeroAttentionTail(_ a: FNGPUAttnDecodeState, from startPos: Int, to endPos: Int,
                                  blockStart: Int, arena: QWArena) {
        a.zeroIndexCacheTail(arena: arena, from: startPos, to: endPos, blockStart: blockStart)
    }

    /// Wipes the recurrent state this session used: the GDN states, the PLE
    /// history, the attention KV rows above the water mark and the MTP's
    /// positions. The wipe belongs to the session, not to the engine.
    func wipeSessionState(overwriteTokens: Int = 0) {
        let activeCap = activeCapacity
        let used = min(activeCap, highWaterPos)
        let skipIdx = min(used, max(0, overwriteTokens))
        let skipBlocks = skipIdx / 4
        DispatchQueue.concurrentPerform(iterations: layerRecords.count) { idx in
            let rec = layerRecords[idx]
            // Recurrent/conv/PLE state at parity 0 must always clear even when highWaterPos == 0.
            Self.wipeRecurrentLayer(gdn: rec.gdn, ple: rec.weights.ple, arena: arena)
            if used > 0, let a = rec.attnState {
                Self.zeroAttentionTail(a, from: skipIdx, to: used, blockStart: skipBlocks, arena: arena)
            }
        }
        if used > 0 {
            if skipIdx > 0 {
                mtp?.resetStateTail(from: max(0, skipIdx - 1), usedPositions: used)
            } else {
                mtp?.resetState(usedPositions: used)
            }
        }
        highWaterPos = 0
        residentKVHistory.removeAll(keepingCapacity: true)
        dflash?.invalidatePreprojectedContext()
    }

    /// Zeroes only the attention indexK and pooled block tail from `startPos` up to `highWaterPos`,
    /// preserving the already-resident KV and index prefix in `0..<startPos`.
    func wipeSessionTail(from startPos: Int) {
        dflash?.invalidatePreprojectedContext()
        let activeCap = activeCapacity
        let used = min(activeCap, highWaterPos)
        let s = min(activeCap, max(0, startPos))
        let e = max(s, used)
        guard e > s || (e + 3) / 4 > s / 4 else { return }
        DispatchQueue.concurrentPerform(iterations: layerRecords.count) { idx in
            if let a = layerRecords[idx].attnState {
                Self.zeroAttentionTail(a, from: s, to: e, blockStart: s / 4, arena: arena)
            }
        }
        mtp?.resetStateTail(from: s, usedPositions: e)
    }

    /// Draws the first generated token once and keeps it: the prefill is
    /// chunked, and the token must not be drawn twice.
    func drawFirstToken(_ session: inout FNGPUSessionData) throws -> Int {
        session.hasFirstToken = true
        let drafterBytes = dflash.map { df in
            df.invalidatePreprojectedContext()
            return df.streamedProposalBytes(
                headWeight: head.weight,
                draftVocab: FNGPUDFlash.resolveDraftVocab(dflash: df, fullVocab: vocab)
            )
        }
        session.dflashPreprojGen = 0
        let bpws = FNGPUDFlash.loadedCostBPWs(for: self)
        let headCap = dflashHeadStorage?.singlePassMaxRows(vocab: vocab)
        session.ensureMoECostPolicy(
            geometry: geometry,
            denseBits: bpws.dense,
            expertBits: bpws.expert,
            headBits: bpws.head,
            drafterWeightBytes: drafterBytes,
            denseMaxPairRows: FNGPUDFlash.denseMaxPairRows(for: self),
            headMaxPairRows: headCap
        )
        session.resetMoECostState()
        session.tokenRecycler.reset()
        session.suffixCopyIndex.reset()
        if dflash != nil, !session.history.isEmpty {
            session.tokenRecycler.ingestSequence(session.history)
            session.suffixCopyIndex.ingestCommitted(session.history)
        }
        let tok = try sampleFromHead(argmaxToken: session.lastArgmax,
                                     seenTokens: session.seenTokens,
                                     seenTokenList: session.seenTokenList,
                                     sampler: session.sampler,
                                     constraint: session.constraint)
        session.firstToken = tok
        if session.sampler.config.repetitionPenalty != 1.0 {
            session.recordSeenToken(tok, vocab: vocab)
        }
        if session.collectLogprobs {
            recordTokenLogprob(&session, token: tok, row: 0)
        }
        reportFirstTokenLogits(selected: tok, pos: max(0, session.history.count - 1))
        return tok
    }

    /// Records the full-vocabulary log-probability of `token` from row `row` of `head.logits`.
    func recordTokenLogprob(_ session: inout FNGPUSessionData, token: Int, row: Int = 0) {
        let n = vocab
        let rawLogits = arena.cpuPointer(of: head.logits)
            .assumingMemoryBound(to: Float.self)
            .advanced(by: row * n)
        let rowBuf = UnsafeBufferPointer(start: rawLogits, count: n)
        let lp = session.sampler.computeTokenLogprob(
            logits: rowBuf,
            chosenToken: token,
            topK: session.topLogprobsCount
        )
        session.tokenLogprobs.append(lp)
    }

    /// Prints top logits of the first generated token when `QWG_DEBUG_TOPK` or `QW_TRACE_ACTIVATIONS=1` is set.
    func reportFirstTokenLogits(selected: Int, pos: Int) {
        let traceActive = QWActivationTracer.shared.config.isStepActive(0)
        let topkActive = ProcessInfo.processInfo.environment["QWG_DEBUG_TOPK"] != nil
        guard traceActive || topkActive else { return }
        let logits = head.readLogits()
        if topkActive {
            let top = logits.indices.sorted { logits[$0] > logits[$1] }.prefix(10)
            let line = top.map { "\($0):\(String(format: "%.4f", logits[$0]))" }.joined(separator: " ")
            FileHandle.standardError.write(("TOPK " + line + "\n").data(using: .utf8)!)
        }
        if traceActive {
            let top5 = logits.withUnsafeBufferPointer { buf -> [QWLogitTopEntry] in
                guard let base = buf.baseAddress else { return [] }
                return QWActivationTracer.topKLogits(from: base, count: buf.count, k: 5)
            }
            QWActivationTracer.shared.emit(QWActivationTracer.formatTopLogitsLine(
                step: 0, phase: "prefill", pos: pos, vocab: logits.count,
                selected: selected, top: top5
            ))
        }
    }

    /// Samples one token from the head's logit row with the SHARED sampler.
    /// Both families go through `QWSampler`, so the same seed and the same
    /// logits pick the same token on either engine.
    func sampleFromHead(argmaxToken: Int, seenTokens: Set<Int>, seenTokenList: [Int],
                        sampler: QWSampler, row: Int = 0,
                        constraint: (any QWTokenConstraint)? = nil,
                        draftToken: Int? = nil,
                        relaxedMargin: Float = 0,
                        relaxedMinProb: Float = 0) throws -> Int {
        guard let constraint else {
            return try unconstrainedSample(argmaxToken: argmaxToken, seenTokens: seenTokens,
                                           seenTokenList: seenTokenList,
                                           sampler: sampler, row: row)
        }
        let token: Int
        if try constraint.writeAllowedTokens(into: &sampler.allowedScratch) {
            let repList = sampler.config.repetitionPenalty == 1.0 ? [] : seenTokenList
            let rawLogits = arena.cpuPointer(of: head.logits)
                .assumingMemoryBound(to: Float.self)
                .advanced(by: row * vocab)
            let rowBuf = UnsafeBufferPointer(start: rawLogits, count: vocab)
            let strictToken: Int
            if sampler.config.isGreedy && repList.isEmpty
                && QWTokenMaskScratch.sortedTokens(sampler.allowedScratch, contains: argmaxToken) {
                strictToken = argmaxToken
            } else {
                strictToken = try sampler.constrainedTokenFromScratch(
                    logits: rowBuf, repetitionHistory: repList)
            }
            if sampler.config.isGreedy, let draftTok = draftToken, draftTok != strictToken, relaxedMargin > 0,
               sampler.clearsConstrainedVariationalGateFromScratch(
                   logits: rowBuf, draftToken: draftTok, targetToken: strictToken,
                   repetitionHistory: repList, margin: relaxedMargin, minProbability: relaxedMinProb) {
                token = draftTok
            } else {
                token = strictToken
            }
        } else {
            token = try unconstrainedSample(argmaxToken: argmaxToken, seenTokens: seenTokens,
                                            seenTokenList: seenTokenList,
                                            sampler: sampler, row: row)
        }
        try constraint.accept(token)
        return token
    }

    private func unconstrainedSample(argmaxToken: Int, seenTokens: Set<Int>, seenTokenList: [Int],
                                     sampler: QWSampler, row: Int) throws -> Int {
        let config = sampler.config
        if config.isGreedy && config.repetitionPenalty == 1.0 {
            return argmaxToken
        }
        let n = vocab
        let rawLogits = arena.cpuPointer(of: head.logits)
            .assumingMemoryBound(to: Float.self)
            .advanced(by: row * n)
        let rowBuf = UnsafeBufferPointer(start: rawLogits, count: n)
        if config.isGreedy {
            return try sampler.penalisedGreedyToken(logits: rowBuf, repetitionHistory: seenTokenList)
        }
        return try sampler.sampleToken(
            logits: rowBuf,
            repetitionHistory: config.repetitionPenalty == 1.0 ? [] : seenTokenList
        )
    }
}
