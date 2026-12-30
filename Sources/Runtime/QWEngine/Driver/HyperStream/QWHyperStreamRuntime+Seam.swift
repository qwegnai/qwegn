// QWHyperStreamRuntime+Seam.swift — Prefill stack residency and module seam on QWHyperStreamRuntime.

import Foundation
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWQuant
import QWAttn
import QWHyperPLE
import QWLoad
import QWMTP

extension QWHyperStreamRuntime {
    /// Geometry-derived prefill activation arena budget for up to `maxRows` tokens.
    static func prefillActivationBytes(
        descriptor: QWModelDescriptor, maxRows: Int, capacity: Int = 4096,
        capQSAScoresForEmeans: Bool = false
    ) -> Int {
        FNGPUScratch.MemoryBudget.prefillActivationBytes(
            descriptor: descriptor, maxRows: maxRows, capacity: capacity,
            capQSAScoresForEmeans: capQSAScoresForEmeans
        )
    }

    var hasEmeansQSA: Bool { layerRecords.contains { $0.attnState?.lsaClusters?.isEmeans == true } }

    /// Allocates QSA `e-means-4096` CSR above `262K` (decoupling native-indexer `e-means` from synthetic GQA `--lsa-mode` when MZF-KV is active).
    static func shouldAllocateQSAClusters(
        descriptor d: QWModelDescriptor, lsaConfig: QWLSAConfig, mzfMode: QWMZFMode, kvCap: Int
    ) -> Bool {
        let idxD = d.indexerHeadDim ?? 0, idxH = d.indexerHeads ?? 0
        guard idxH > 0, idxD > 0, idxD <= 256, idxD % 4 == 0 else { return false }
        if ProcessInfo.processInfo.environment["QW_QSA_EMEANS"]?.lowercased() == "0" { return false }
        if lsaConfig.mode == .qsaCluster { return true }
        return (mzfMode != .off || lsaConfig.mode == .auto) && kvCap > QWLSAConfig.qsaAutoDecodeClusterThresholdTokens
    }

    /// Resolves HyperStream startup MZF mode with full scratch/PLE/safety-aware M1-M4 `.auto -> .polarNAX` promotion.
    static func resolveStartupMZFMode(
        descriptor desc: QWModelDescriptor, halCaps: QWDeviceCaps, lsaConfig: QWLSAConfig,
        subSampledQSABudget: Bool, resolvedKVMode: FNKVStorageMode, useDFlash: Bool,
        hasNativeMTPCandidate: Bool,
        dflashFootprint: (nativeMTPWeightBytes: Int, dflashWeightBytes: Int, dflashScratchBytes: Int),
        estCap: Int, prefillRows: Int, resolvedMaxSessions: Int,
        rawWeightsEstimate: Int, rawPackDiskBytes: Int, isTightMemoryHost: Bool, admitAvailBytes: Int
    ) -> (mode: QWMZFMode, perTokBytes: Int, minKVBytes: Int) {
        var mode = FNGPUAttnDecodeState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: halCaps.isMetal4TensorCapable,
            supportsSimdgroupMMA: halCaps.supportsSimdgroupMMA,
            explicit: lsaConfig.mzfMode, subSampledBudget: subSampledQSABudget)
        var perTok = FNGPUDFlash.adjustedPerTokenKVBytes(
            resolvedKVMode.perTokenBytes(descriptor: desc, mzfMode: mode), usesDFlash: useDFlash, descriptor: desc)
        var minKV = estCap * perTok
        if mode == .off, !halCaps.isMetal4TensorCapable, halCaps.supportsSimdgroupMMA,
           !lsaConfig.mzfMode.isExplicitOverride, admitAvailBytes > 0 {
            let prelimWeights = useDFlash
                ? max(512 << 20, rawWeightsEstimate - dflashFootprint.nativeMTPWeightBytes + dflashFootprint.dflashWeightBytes)
                : rawWeightsEstimate
            let prelimDisk = (useDFlash && rawPackDiskBytes > 0)
                ? max(512 << 20, rawPackDiskBytes - dflashFootprint.nativeMTPWeightBytes + dflashFootprint.dflashWeightBytes)
                : rawPackDiskBytes
            let weightsFloor = max(prelimWeights, prelimDisk)
            let slots = min(FNGPUBatchScheduler.maxSlots, resolvedMaxSessions)
            let baseScratch = fixedRuntimeScratchBytes(
                descriptor: desc, hasMTP: hasNativeMTPCandidate, hasDFlash: useDFlash,
                dflashScratchBytes: dflashFootprint.dflashScratchBytes, capacity: estCap,
                maxSlots: slots, hasVerifyStack: useDFlash || hasNativeMTPCandidate, mzfMode: .off)
            let capEmeans = shouldAllocateQSAClusters(
                descriptor: desc, lsaConfig: lsaConfig, mzfMode: .off, kvCap: estCap)
            let prefillCap = prefillActivationBytes(
                descriptor: desc, maxRows: prefillRows, capacity: estCap, capQSAScoresForEmeans: capEmeans)
            let ngramOverhead = desc.pleModuleIndices.isEmpty ? 0 : QWHyperStreamRuntime.ngramRowCacheBytes
            let safetyBytes = isTightMemoryHost ? (1536 << 20) : (256 << 20)
            var mzfTotal: Int = weightsFloor + baseScratch + prefillCap
            mzfTotal += ngramOverhead + safetyBytes + minKV
            if mzfTotal > admitAvailBytes {
                let promoted = FNGPUAttnDecodeState.effectiveRuntimeMZFMode(
                    descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true,
                    explicit: nil, subSampledBudget: subSampledQSABudget, m1m4UMAPromote: true)
                if promoted.usesPolarSidecars {
                    mode = promoted
                    perTok = FNGPUDFlash.adjustedPerTokenKVBytes(
                        resolvedKVMode.perTokenBytes(descriptor: desc, mzfMode: mode), usesDFlash: useDFlash, descriptor: desc)
                    minKV = estCap * perTok
                }
            }
        }
        return (mode, perTok, minKV)
    }

    /// Selects the NVMe-optimal cold-MoE prefill chunk and matching `FNGPUColdPlanning.Plan` on HyperStream trunks.
    static func resolveColdPrefillChunkAndPlan(
        descriptor desc: QWModelDescriptor, fused3D: FNGPUColdPlanning.Fused3DInfo?, prelimNeedsCold: Bool,
        requestedChunk: Int, estCap: Int, fullWeightsAdjusted: Int, fnFixedScratchEstimate: Int,
        capEmeansEst: Bool, requestedResidentExperts: Int?, admitAvailBytes: Int, minKVBytes: Int,
        isTightMemoryHost: Bool
    ) -> (chunk: Int, maxPrefillCapBytes: Int, coldPlan: FNGPUColdPlanning.Plan?) {
        let ngramOverhead = desc.pleModuleIndices.isEmpty ? 0 : QWHyperStreamRuntime.ngramRowCacheBytes
        let safetyBytes = isTightMemoryHost ? (1536 << 20) : (256 << 20)
        func makeColdPlan(forChunk rows: Int, resOverride: Int?) -> (Int, FNGPUColdPlanning.Plan?) {
            let capBytes = prefillActivationBytes(
                descriptor: desc, maxRows: rows, capacity: estCap, capQSAScoresForEmeans: capEmeansEst)
            let plan = fused3D.map { info in
                FNGPUColdPlanning.plan(
                    totalWeightsBytes: fullWeightsAdjusted, totalExpertBytes: info.totalExpertBytes,
                    perExpertBytes: info.perExpertBytes, moeLayers: info.moeLayers,
                    totalExperts: info.totalExperts, topK: info.topK,
                    requestedResidentExperts: resOverride, availableBytes: admitAvailBytes,
                    fixedOverheadBytes: fnFixedScratchEstimate + ngramOverhead + capBytes,
                    minKVBytes: minKVBytes, safetyMarginBytes: safetyBytes)
            }
            return (capBytes, plan)
        }
        guard prelimNeedsCold, let info = fused3D else {
            let (capBytes, plan) = makeColdPlan(forChunk: requestedChunk, resOverride: requestedResidentExperts)
            return (requestedChunk, capBytes, plan)
        }
        if let opt = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: requestedChunk, maxTokens: estCap,
            totalExperts: info.totalExperts, topK: info.topK, minResidentExperts: info.topK,
            residentExpertsForChunk: { candChunk in
                let (capB, plan) = makeColdPlan(forChunk: candChunk, resOverride: requestedResidentExperts)
                guard let plan else { return nil }
                var totalNeed: Int = plan.effectiveWeightsBytes + fnFixedScratchEstimate + ngramOverhead
                totalNeed += capB + minKVBytes + safetyBytes
                let fits = admitAvailBytes <= 0 || (totalNeed <= admitAvailBytes)
                return fits ? plan.residentExperts : nil
            }
        ) {
            let (capBytes, plan) = makeColdPlan(forChunk: opt.chunk, resOverride: opt.residentExperts)
            return (opt.chunk, capBytes, plan)
        }
        let fallback = min(requestedChunk, 512)
        let (capBytes, plan) = makeColdPlan(forChunk: fallback, resOverride: requestedResidentExperts)
        return (fallback, capBytes, plan)
    }

    /// Geometry-derived total fixed non-KV scratch bytes for HyperStream UMA admission planning.
    static func fixedRuntimeScratchBytes(
        descriptor: QWModelDescriptor, hasMTP: Bool, hasDFlash: Bool,
        dflashScratchBytes: Int, capacity: Int, maxSlots: Int = 4,
        hasVerifyStack: Bool? = nil, mzfMode: QWMZFMode = .off,
        speculativeRings: Bool = false
    ) -> Int {
        FNGPUScratch.MemoryBudget.fixedRuntimeScratchBytes(
            descriptor: descriptor, hasMTP: hasMTP, hasDFlash: hasDFlash,
            dflashScratchBytes: dflashScratchBytes, capacity: capacity,
            maxSlots: maxSlots, hasVerifyStack: hasVerifyStack, mzfMode: mzfMode,
            speculativeRings: speculativeRings)
    }

    /// Computes actual resident GPU weight bytes from the checkpoint rather than a static placeholder.
    /// Excludes on-demand vision tower tensors (`visual.*`), which `QWHyperStreamRuntime` does not wire.
    static func estimateWeightBytes(loader: FNPackLoader, useStandardBasis: Bool) -> Int {
        if let pack = loader.pack {
            var total = 0
            for (name, entry) in pack.tensors {
                if name.hasPrefix("visual.") || name.contains(".visual.") { continue }
                if let bytes = PlaneLayout.resolve(entry)?.byteCount(entry) {
                    total += max(0, bytes)
                }
            }
            return max(64 << 20, total)
        }
        let minEstimate = 2_384 << 20
        if let st = loader.st {
            var total = 0
            for t in st.tensors.values where !t.name.contains("ple_embed_tokens")
                && !t.name.hasPrefix("visual.") && !t.name.contains(".visual.") {
                total += (!useStandardBasis && t.dtype == .bf16 && t.shape.count >= 2) ? (t.byteLength * 20) / 64 : t.byteLength
            }
            return max(64 << 20, total)
        }
        return minEstimate
    }

    /// Computes `arena.weightsSub` reservation from actual pack copy needs (including non-contiguous dense gate+up).
    static func weightsArenaBytes(
        loader: FNPackLoader,
        descriptor d: QWModelDescriptor,
        useStandardBasis: Bool,
        useDFlash: Bool,
        isColdStreaming: Bool = false,
        maxBufferLength: Int
    ) -> Int {
        guard let pack = loader.pack else {
            let est = estimateWeightBytes(loader: loader, useStandardBasis: useStandardBasis)
            return min(maxBufferLength, max(6 << 30, est + (2 << 30)))
        }
        if isColdStreaming {
            // Zero-copy mmap handles standalone 2D tensors and lm_head; only non-expert copies land in weightsSub.
            var copyBytes = 0
            for (name, entry) in pack.tensors {
                if name.hasPrefix("visual.") || name.contains(".visual.")
                    || name.hasPrefix("mtp.") || name.contains("mlp.experts.")
                    || name.hasSuffix("lm_head.weight") || name.hasSuffix("embed_tokens.weight") {
                    continue
                }
                if let b = PlaneLayout.resolve(entry)?.byteCount(entry) {
                    // Routers/norms convert to bf16/f32 (up to 2x raw bf16); concats copy once.
                    let mult = entry.rawOff != nil ? 2 : 1
                    copyBytes += max(0, b) * mult
                }
            }
            let padded = max(256 << 20, ((copyBytes + (192 << 20) - 1) / (64 << 20)) * (64 << 20) + (128 << 20))
            return min(maxBufferLength, padded)
        }
        let hasHiBitDense = pack.tensors.values.contains(where: { $0.shape.count == 2 && $0.hqBits > 4 })
        let base = (useDFlash ? (hasHiBitDense ? 3328 : 2304) : (hasHiBitDense ? 3584 : 2560)) << 20
        guard d.numExperts == nil else { return min(maxBufferLength, base) }
        var extraDenseCopy = 0
        var mlpPrefixes = (0..<d.numLayers).map { loader.layerPrefix($0) + "mlp." }
        if d.mtpLayers > 0 { mlpPrefixes.append("mtp.layers.0.mlp.") }
        for mp in mlpPrefixes {
            if let g = try? FNGPULoader.span(pack, mp + "gate_proj.weight"),
               let u = try? FNGPULoader.span(pack, mp + "up_proj.weight") {
                let contiguous = (g.off + g.bytes == u.off) && g.bits == u.bits && g.group == u.group
                    && g.isIncumbent == u.isIncumbent && g.isSHVQ == u.isSHVQ
                if !contiguous { extraDenseCopy += g.bytes + u.bytes + 512 }
            }
        }
        let needed = (extraDenseCopy > 0) ? (base + extraDenseCopy + (256 << 20)) : base
        return min(maxBufferLength, needed)
    }

    private func buildPrefillStack(arena: QWArena, rows: Int) throws -> FNGPUPrefillStack {
        let firstRec = layerRecords[0]
        let sharedAttn = layerRecords.compactMap(\.attn).first
        let sharedGDN = layerRecords.compactMap(\.gdn).first
        let hasEmeansQSA = layerRecords.contains { $0.attnState?.lsaClusters?.isEmeans == true }
        let pscr = try FNGPUScratch(arena: arena, T: rows, hidden: hidden, hc: hc, lowrank: firstRec.lowrank,
                                    ffn: firstRec.weights.ffn, ple: firstRec.weights.ple,
                                    gdn: sharedGDN, attn: sharedAttn, extraEmbedDim: maxPLEDim, maxCapacity: capacity,
                                    capQSAScoresForEmeans: hasEmeansQSA)
        var prefillSlots: [FNGPUPrefillStack.Slot] = []
        for rec in layerRecords {
            let pleBuf = try rec.weights.ple.map { try arena.activationsRegion().allocate(QWTensorShape([rows * $0.embedDim], .f32)) }
            let pleBufAlt = try (gpuPLETable == nil ? rec.weights.ple : nil).map {
                try arena.activationsRegion().allocate(QWTensorShape([rows * $0.embedDim], .f32))
            }
            prefillSlots.append(.init(weights: rec.weights, attn: rec.attnState, ple: rec.ple,
                                      pleEmbed: pleBuf, pleEmbedAlt: pleBufAlt, scratch: pscr))
        }
        return try FNGPUPrefillStack(arena: arena, ctx: ctx, slots: prefillSlots, hidden: hidden, hc: hc,
                                     gpuPLETable: gpuPLETable)
    }

    /// Dynamic prefill ceiling: respects configured `maxPrefillRows` and partitioned `indexK` ring bounds.
    var dynamicMaxPrefillRows: Int {
        let base = max(32, maxPrefillRows)
        if currentPartitionTotalSlots > 1 && mzfMode.usesPolarSidecars
            && capacity > QWQSACacheState.mzfMaxRingRows {
            return min(base, 2_048)
        }
        return base
    }

    func ensurePrefillStack(rows: Int, allowShrink: Bool = true) throws -> FNGPUPrefillStack {
        let cap = dynamicMaxPrefillRows
        let allocRows = max(32, min(cap, ((rows + 31) / 32) * 32))
        if let cached = cachedPrefill, rows <= cached.stack.maxRows,
           !(evictPrefillScratch && allowShrink && cached.rows > 1024 && allocRows <= 512) {
            cached.stack.setActiveRows(rows)
            return cached.stack
        }
        let capEmeans = hasEmeansQSA
        let neededBytes = Self.prefillActivationBytes(
            descriptor: descriptor, maxRows: allocRows, capacity: capacity, capQSAScoresForEmeans: capEmeans)
        let pArena: QWArena
        if let existing = prefillArena, existing.regionSizes.act >= neededBytes,
           !(evictPrefillScratch && allowShrink
             && existing.regionSizes.act > Self.prefillActivationBytes(
                 descriptor: descriptor, maxRows: 1024, capacity: capacity, capQSAScoresForEmeans: capEmeans)
             && allocRows <= 512) {
            existing.activationsSub.reset()
            pArena = existing
        } else {
            cachedPrefill = nil; prefillArena = nil
            let arenaRows = !evictPrefillScratch ? cap : allocRows
            let arenaBytes = Self.prefillActivationBytes(
                descriptor: descriptor, maxRows: arenaRows, capacity: capacity, capQSAScoresForEmeans: capEmeans)
            let created = try QWArena(hal: hal, weights: 0, activations: arenaBytes, kv: 0, gdnStates: 0, keepAlive: false)
            created.prefault()
            prefillArena = created; pArena = created
        }
        let stk = try buildPrefillStack(arena: pArena, rows: allocRows)
        stk.setActiveRows(rows)
        cachedPrefill = (rows: allocRows, stack: stk)
        lastPrefillStackRows = allocRows
        return stk
    }

    /// Releases the temporary prefill scratch arena once prefill has completed when scratch eviction is enabled.
    public func evictPrefillScratchIfNeeded() {
        guard evictPrefillScratch else { return }
        cachedPrefill = nil; prefillArena = nil
    }

    /// Replaces a poisoned `MTLCommandQueue` and invalidates live recurrent/KV/scratch state so later requests recover.
    func recoverFromCommandQueueFault(_ error: any Error) {
        guard hal.recoverCommandQueue(after: error) else { return }
        cachedPrefill = nil
        prefillArena = nil
        highWaterPos = activeCapacity
        wipeSessionState()
        residentKVHistoryBySlot.removeAll(keepingCapacity: true)
        residentKVWatermark.hasMTPBySlot.removeAll(keepingCapacity: true)
    }

    /// Runs ONE prefill chunk and advances the session's cursor. The head
    /// runs on the last chunk, and its token is the first generated one.
    private func prefillChunk(_ session: inout FNGPUSessionData, history: [Int64], cacheHistory: [Int64],
                              chunkSize: Int, targetEnd: Int? = nil, skipCheckpointHead: Bool = false,
                              nextChunkLimitPos: Int? = nil, nextChunkSize: Int? = nil,
                              gpuSec: inout Double) throws {
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        let pos = session.prefillPos
        let limitPos = FNGPUDFlash.prefillWindowEnd(historyCount: history.count, targetEnd: targetEnd)
        let subchunk = FNGPUPrefillStack.resolveSubchunk(pos: pos, limitPos: limitPos, chunkSize: chunkSize,
                                                         hidden: hidden, hc: hc, visualSpans: session.visualSpans)
        let rows = subchunk.rows
        let isLast = (pos + rows == history.count)
        let isCheckpointEnd = (targetEnd != nil && pos + rows == limitPos && limitPos < history.count)
        let runHeadNow = isLast || (isCheckpointEnd && !skipCheckpointHead)
        let runMTP = (session.useSpec || (hasPrefixCacheTier && session.usePrefixCache)) && mtp != nil
        let runDFlash = canUseDFlashOnCurrentSlot
            && (session.useSpec || (isSingleStreamDFlashSlot && hasPrefixCacheTier && session.usePrefixCache)) && dflash != nil
        session.lastRows = rows
        if rows == 1 {
            // Same single-row staging: the id goes into head.token, the gather runs on-device.
            arena.write(head.token, from: [Int32(history[pos])])
            session.headToken = Int(history[pos])
            let prefix = Array(history.prefix(pos + 1))
            let df = runDFlash ? dflash : nil
            let dfSlot = df != nil ? activeDFlashSlot : nil
            if let streamIn = subchunk.visualStreamIn {
                session.lastArgmax = try decodeStack.forwardToken(
                    history: prefix, streamIn: streamIn, head: head, readStream: false,
                    dflash: df, dflashSlot: dfSlot
                ).token
            } else {
                session.lastArgmax = try decodeStack.forwardToken(
                    history: prefix, embedTable: embedTable, head: head, readStream: false,
                    dflash: df, dflashSlot: dfSlot
                ).token
            }
            if df != nil {
                session.dflashCacheOffset = pos + 1
                session.dflashPendingCtxCount = 0
            }
            session.headToken = session.lastArgmax
            gpuSec += decodeStack.lastGPUMillis / 1000.0
            if runMTP, let mtp {
                let nextTok = isLast ? Int32(session.lastArgmax) : Int32(history[pos + 1])
                let preInj = decodeStack.slots.last.map { ($0.scratch.h2, $0.scratch.moeOut, $0.scratch.injB) }
                session.mtpDraft = try mtp.forwardPrefill(streamBuf: decodeStack.lastStreamTensor, preInject: preInj,
                                                          nextTokens: [nextTok], startPos: pos,
                                                          prefillScratch: mtp.scratch1, projectLastRow: runHeadNow)
                gpuSec += mtp.lastGPUMillis / 1000.0
            }
            session.prefillPos += 1
            session.plePrecomputed = false
            session.plePrecomputedRows = 0
            if residentKVHistory.count == pos {
                residentKVHistory.append(cacheHistory[pos])
            }
            highWaterPos = max(highWaterPos, session.prefillPos)
            session.reportPrefillProgress()
            return
        }
        let rebuiltStack = (cachedPrefill == nil || rows > cachedPrefill!.stack.maxRows)
        let prefillStack = try ensurePrefillStack(rows: rows, allowShrink: pos == 0 && session.visualSpans.isEmpty)
        if rebuiltStack || prefillStack.maxRows != lastPrefillStackRows {
            session.plePrecomputed = false
            session.plePrecomputedRows = 0
            session.pleParity = 0
        }
        let canUseStagedPLE = session.plePrecomputed && rows <= session.plePrecomputedRows
        let lookaheadLimit = isCheckpointEnd ? (nextChunkLimitPos ?? limitPos) : limitPos
        let lookaheadChunk = isCheckpointEnd ? (nextChunkSize ?? chunkSize) : chunkSize
        let nextRows = FNGPUPrefillStack.resolveSubchunk(pos: pos + rows, limitPos: lookaheadLimit, chunkSize: lookaheadChunk,
                                                         hidden: hidden, hc: hc, visualSpans: session.visualSpans).rows
        let nextChunkPos: Int? = (nextRows > 1 && nextRows <= prefillStack.maxRows) ? (pos + rows) : nil
        let fusedMTP = runMTP ? mtp : nil
        let fusedDFlash = runDFlash ? dflash : nil
        let fusedDFlashSlot = fusedDFlash != nil ? activeDFlashSlot : nil
        if let streamIn = subchunk.visualStreamIn {
            session.lastArgmax = try prefillStack.forward(history: history, streamIn: streamIn, head: head,
                                                          startPos: pos, readStream: false, runHead: runHeadNow,
                                                          mtp: fusedMTP, projectMTP: runHeadNow,
                                                          dflash: fusedDFlash, dflashSlot: fusedDFlashSlot,
                                                          dflashWindowEnd: limitPos,
                                                          pleParity: session.pleParity,
                                                          plePrecomputed: canUseStagedPLE,
                                                          nextChunkStartPos: nextChunkPos,
                                                          nextChunkCount: nextRows).token
        } else {
            session.lastArgmax = try prefillStack.forward(history: history, embedTable: embedTable, head: head,
                                                          startPos: pos, readStream: false, runHead: runHeadNow,
                                                          mtp: fusedMTP, projectMTP: runHeadNow,
                                                          dflash: fusedDFlash, dflashSlot: fusedDFlashSlot,
                                                          dflashWindowEnd: limitPos,
                                                          pleParity: session.pleParity,
                                                          plePrecomputed: canUseStagedPLE,
                                                          nextChunkStartPos: nextChunkPos,
                                                          nextChunkCount: nextRows).token
        }
        if fusedDFlash != nil {
            session.dflashCacheOffset = pos + rows
            session.dflashPendingCtxCount = 0
        }
        // The head wrote its argmax into `head.token`; the next step gathers
        // from it, so the session tracks what is on the device.
        if runHeadNow { session.headToken = session.lastArgmax }
        gpuSec += prefillStack.lastGPUMillis / 1000.0
        if fusedMTP != nil && runHeadNow {
            session.mtpDraft = prefillStack.lastMTPDraft
        }
        if nextChunkPos != nil && gpuPLETable == nil {
            session.pleParity = 1 - session.pleParity
            session.plePrecomputed = true
            session.plePrecomputedRows = nextRows
        } else {
            session.pleParity = 0
            session.plePrecomputed = false
            session.plePrecomputedRows = 0
        }
        session.prefillPos += rows
        if residentKVHistory.count == pos {
            residentKVHistory.append(contentsOf: cacheHistory[pos..<(pos + rows)])
        }
        highWaterPos = max(highWaterPos, session.prefillPos)
        session.reportPrefillProgress()
    }

    // MARK: - The module seam

    /// Computes the context-adaptive, 64-row-aligned prefill chunk size for a prompt of `totalTokens` tokens.
    /// Scales up to 8K (`QWPrefillLimits.maxRows = 8192`) on large contexts and balances chunk sizes evenly.
    public func dynamicPrefillChunkRows(forTotalTokens totalTokens: Int) -> Int {
        QWPrefillLimits.balancedChunkRows(forTotalTokens: totalTokens, maxChunkRows: dynamicMaxPrefillRows)
    }

    /// Prepares the prefill stack for a prompt of `count` tokens, so the
    /// allocation lands before the measured prefill and not inside it.
    public func preparePrefill(forTokenCount count: Int) throws {
        guard count > 1 else { return }
        let chunkRows = dynamicPrefillChunkRows(forTotalTokens: count)
        _ = try ensurePrefillStack(rows: min(chunkRows, count))
    }

    /// Starts a session: sizes the arena and prepares repetition-penalty tracking.
    public func beginSession(_ session: inout FNGPUSessionData, maxNew: Int) {
        _ = maxNew
        session.prefillStepChunk = 0
        session.recentGeneratedTokens.removeAll(keepingCapacity: true)
        session.seenTokens.removeAll(keepingCapacity: true)
        session.seenTokenList.removeAll(keepingCapacity: true)
        let activeScale = max(0.35, min(1.5, Double(layerRecords.count * hidden) / Double(48 * 2560)))
        if activeScale < 0.85 {
            session.chainPolicy = QWAdaptiveDraftPolicy(
                mode: .autoregressiveChain,
                initialPassMs: 0.88,
                initialRowMs: [0, 7.8, 10.0, 13.0, 15.7, 18.4, 21.1, 23.8, 26.5]
            )
        }
    }

    /// Flushes a deferred prefix cache save after the first token has been emitted to the caller.
    public func flushPendingPrefixCache(_ session: inout FNGPUSessionData, deferKVCopy: Bool = false) {
        guard session.pendingPrefixSave else { evictPrefillScratchIfNeeded(); return }
        session.pendingPrefixSave = false
        if hasPrefixCacheTier && session.usePrefixCache {
            let cacheHistory = QWVisualSpan.saltedCacheHistory(
                history: session.history, visualSpans: session.visualSpans, cacheSalt: session.cacheSalt
            )
            if deferKVCopy {
                session.deferredPrefixSave = captureDeferredPrefixSave(
                    history: cacheHistory, lastChunkRows: session.lastRows, useSpec: session.useSpec,
                    lastArgmax: session.lastArgmax, mtpDraft: session.mtpDraft, cacheDir: prefixCacheDirectory
                )
            } else {
                savePrefixCache(history: cacheHistory, lastChunkRows: session.lastRows, useSpec: session.useSpec,
                                lastArgmax: session.lastArgmax, mtpDraft: session.mtpDraft, cacheDir: prefixCacheDirectory)
            }
        }
        evictPrefillScratchIfNeeded()
    }

    /// Persists a clean single-stream post-EOS snapshot (`skipLogits: true`) so follow-up turns reuse assistant tokens.
    public func savePostDecodePrefixCache(_ session: inout FNGPUSessionData) {
        guard mtp == nil,
              hasPrefixCacheTier,
              session.usePrefixCache,
              !session.pendingPrefixSave,
              session.pendingTokens.isEmpty,
              session.visualSpans.isEmpty,
              session.history.count >= 256 else { return }
        if isSingleStreamDFlashSlot, let dflash, let slot = dflash.sessionSlots.first {
            guard session.dflashCacheOffset == session.history.count else { return }
            if let pending = FNGPUDFlash.consumePendingContextUpdate(&session, slot: slot, dflash: dflash) {
                guard let pair = ctx.hal.beginUnretained(.concurrent) else { return }
                let (cb, enc) = pair
                do {
                    try dflash.encodeContextUpdate(enc, slot: pending.slot,
                                                   startPosition: pending.startPosition,
                                                   totalCount: pending.totalCount)
                    ctx.hal.end(cb, enc)
                    cb.waitUntilCompleted()
                    guard cb.error == nil && cb.status != .error else { return }
                } catch {
                    ctx.hal.end(cb, enc)
                    cb.waitUntilCompleted()
                    return
                }
            }
        }
        let cacheHistory = QWVisualSpan.saltedCacheHistory(
            history: session.history, visualSpans: session.visualSpans, cacheSalt: session.cacheSalt
        )
        savePrefixCache(history: cacheHistory, lastChunkRows: 1, useSpec: session.useSpec,
                        lastArgmax: session.lastArgmax, mtpDraft: session.mtpDraft,
                        cacheDir: prefixCacheDirectory, skipLogits: true)
    }

    private func restoreOrWipeSessionIfNeeded(
        _ session: inout FNGPUSessionData, history: [Int64], cacheHistory: [Int64],
        canUsePrefixCache: Bool, activeCap: Int, gpuSec: inout Double
    ) throws {
        session.restoreDone = true
        let prevWater = highWaterPos
        if canUsePrefixCache, !cacheHistory.isEmpty,
           let restored = try lookupAndRestorePrefixCache(history: cacheHistory, rawHistory: history,
                                                          useSpec: session.useSpec,
                                                          cacheDir: prefixCacheDirectory, gpuSec: &gpuSec,
                                                          allowExact: true) {
            session.prefixCacheHit = true; session.prefixCacheMatchedTokens = restored.matched
            session.prefixCacheTier = restored.tier; session.prefillPos = restored.matched
            session.lastArgmax = restored.lastArgmax; session.headToken = restored.lastArgmax
            session.mtpDraft = restored.mtpDraft
            session.dflashCacheOffset = restored.dflashCacheOffset
            session.dflashPendingCtxPos = 0
            session.dflashPendingCtxCount = 0
            if !cacheHistory.isEmpty, residentKVHistory.count == restored.matched,
               residentKVHistory[0] != cacheHistory[0] {
                residentKVHistory[0] = cacheHistory[0]
            }
        } else {
            highWaterPos = max(highWaterPos, prevWater)
            wipeSessionState(overwriteTokens: history.count)
            activeDFlashSlot?.validStart = 0
            session.dflashCacheOffset = 0
            session.dflashPendingCtxPos = 0
            session.dflashPendingCtxCount = 0
            residentKVHasMTP = (session.useSpec || canUsePrefixCache)
                && (mtp != nil || (canUseDFlashOnCurrentSlot && dflash != nil))
        }
        session.prefillProgressBasePos = session.prefillPos
        let firstVis = session.visualSpans.map(\.tokenOffset).min() ?? history.count
        if canUsePrefixCache {
            let plan = computeHyperStreamRetainPlan(
                explicitRetainLength: session.retainPrefixLength,
                matchedTokens: session.prefillPos,
                firstVisualTokenOffset: firstVis,
                promptCount: history.count,
                cacheHistory: cacheHistory,
                useSpec: session.useSpec
            )
            session.plannedRetainPoints = plan.points
            session.plannedPeriodicPoints = plan.periodicPoints
            session.plannedHasFullDescendant = plan.canHoldFullDescendant
        } else {
            session.plannedRetainPoints = []
            session.plannedPeriodicPoints = []
            session.plannedHasFullDescendant = false
        }
        highWaterPos = max(highWaterPos, min(activeCap, history.count + 8))
        session.reportPrefillProgress()
    }

    private func prefillPendingRetainPoints(
        _ session: inout FNGPUSessionData, history: [Int64], cacheHistory: [Int64],
        limit: Int, runsHead: Bool, stepChunk: Int, gpuSec: inout Double
    ) throws {
        let points = session.plannedRetainPoints
        guard !points.isEmpty else { return }
        let hasMTP = (session.useSpec || (hasPrefixCacheTier && session.usePrefixCache)) && mtp != nil
        for (idx, retainLen) in points.enumerated() where session.prefillPos < retainLen {
            let baseSlice = cacheHistory.prefix(retainLen)
            let baseHash = Self.fnPrefixHash(tokens: baseSlice, kvMode: kvMode, hasMTP: hasMTP,
                                              dflashMarker: activeEffectivePrefixMarker)
            let baseName = String(format: "fn_entry_%016llx_%d.qwcache", baseHash, retainLen)
            guard !hasPrefixCacheEntry(named: baseName, cacheDir: prefixCacheDirectory) else { continue }
            let baseLimit = min(limit, retainLen)
            let isPeriodic = session.plannedPeriodicPoints.contains(retainLen)
            let nextPoint = (idx + 1 < points.count) ? points[idx + 1] : history.count
            let nextLimit = runsHead ? nextPoint : min(limit, nextPoint)
            while session.prefillPos < baseLimit {
                let sliceChunk = runsHead ? stepChunk : min(stepChunk, max(1, baseLimit - session.prefillPos))
                guard sliceChunk > 0 else { break }
                try prefillChunk(&session, history: history, cacheHistory: cacheHistory,
                                 chunkSize: sliceChunk, targetEnd: retainLen,
                                 skipCheckpointHead: isPeriodic,
                                 nextChunkLimitPos: nextLimit, nextChunkSize: stepChunk,
                                 gpuSec: &gpuSec)
            }
            if session.prefillPos == retainLen {
                savePrefixCache(history: Array(baseSlice), lastChunkRows: session.lastRows, useSpec: session.useSpec,
                                lastArgmax: session.lastArgmax, mtpDraft: session.mtpDraft,
                                cacheDir: prefixCacheDirectory, isSharedBase: false, isIntermediate: true,
                                hasFullDescendantCapacity: session.plannedHasFullDescendant,
                                skipLogits: isPeriodic, forceRecurrentOnly: isPeriodic)
            }
            if session.prefillPos >= limit { break }
        }
    }

    /// Runs the prefill up to the core's chunk and returns the first generated token.
    public func encodePrefillChunk(_ session: inout FNGPUSessionData,
                                    chunk: Range<Int>, runsHead: Bool,
                                    strictSliceLimit: Bool = false) throws -> Int {
        let history = session.history
        let cacheHistory = QWVisualSpan.saltedCacheHistory(
            history: history, visualSpans: session.visualSpans, cacheSalt: session.cacheSalt
        )
        let activeCap = activeCapacity
        guard history.count < activeCap else {
            throw FNGPUError.contextDoesNotFit(requested: history.count + 1,
                                                maxFitting: FNGPUDFlash.maxFittingContext(activeCapacity: activeCap))
        }
        var gpuSec = session.prefillGPUSec
        let canUsePrefixCache = hasPrefixCacheTier && session.usePrefixCache
        if !session.restoreDone {
            try restoreOrWipeSessionIfNeeded(&session, history: history, cacheHistory: cacheHistory,
                                             canUsePrefixCache: canUsePrefixCache, activeCap: activeCap, gpuSec: &gpuSec)
        }
        if session.prefillStepChunk <= 0 {
            let matched = session.prefixCacheHit ? session.prefixCacheMatchedTokens : 0
            let uncached = max(1, history.count - max(session.prefillPos, matched))
            let baseChunk = dynamicPrefillChunkRows(forTotalTokens: uncached)
            session.prefillStepChunk = session.prefixCacheHit
                ? min(cachedPrefill?.stack.maxRows ?? dynamicMaxPrefillRows, baseChunk) : baseChunk
        }
        let limit = runsHead ? history.count : min(chunk.upperBound, history.count)
        let stepChunk = session.prefillStepChunk
        if canUsePrefixCache && !session.plannedRetainPoints.isEmpty {
            try prefillPendingRetainPoints(&session, history: history, cacheHistory: cacheHistory,
                                           limit: limit, runsHead: runsHead, stepChunk: stepChunk, gpuSec: &gpuSec)
        }
        if strictSliceLimit && !runsHead {
            while session.prefillPos < limit {
                let sliceChunk = min(stepChunk, max(1, limit - session.prefillPos))
                try prefillChunk(
                    &session, history: history, cacheHistory: cacheHistory,
                    chunkSize: sliceChunk, nextChunkLimitPos: limit, nextChunkSize: sliceChunk, gpuSec: &gpuSec
                )
            }
        } else {
            while session.prefillPos < limit {
                guard FNGPUPrefillStack.deferredSubchunkRows(
                    pos: session.prefillPos, limit: limit, runsHead: runsHead, totalCount: history.count,
                    stepChunk: stepChunk, hidden: hidden, hc: hc, visualSpans: session.visualSpans
                ) != nil else { break }
                try prefillChunk(&session, history: history, cacheHistory: cacheHistory, chunkSize: stepChunk, gpuSec: &gpuSec)
            }
        }
        if runsHead && session.prefillPos >= history.count && !session.hasFirstToken {
            session.prefillGPUSec = gpuSec
            let firstTok = try drawFirstToken(&session)
            if canUsePrefixCache { session.pendingPrefixSave = true } else { evictPrefillScratchIfNeeded() }
            return firstTok
        }
        session.prefillGPUSec = gpuSec
        return session.hasFirstToken ? session.firstToken : session.lastArgmax
    }

    /// Runs one decode step and returns the token the model produced (using `sampler: QWSampler`).
    public func encodeDecodeToken(_ session: inout FNGPUSessionData, token: Int,
                                   position: Int, stopIDs: Set<Int> = [],
                                   remainingMaxNew: Int = .max) throws -> Int {
        if session.pendingPrefixSave { flushPendingPrefixCache(&session) }
        // A speculative round that committed two tokens already fed both to
        // the model. The second one is handed back now, without a GPU round.
        if !session.pendingTokens.isEmpty {
            if !session.roundTokenCounts.isEmpty {
                session.roundTokenCounts[session.roundTokenCounts.count - 1] += 1
            }
            let queued = session.pendingTokens.removeFirst()
            if session.pendingConstraintAcceptCount > 0 {
                session.pendingConstraintAcceptCount -= 1
                try session.constraint?.accept(queued)
            }
            return queued
        }
        let activeCap = activeCapacity
        guard session.history.count + 1 < activeCap else {
            // The context is full: the request cannot be served in full, and
            // a truncated answer is not an answer the caller asked for.
            throw FNGPUError.contextDoesNotFit(requested: session.history.count + 1,
                                                maxFitting: FNGPUDFlash.maxFittingContext(activeCapacity: activeCap))
        }
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        let canSpecConstraint = session.constraint.map {
            $0.isUnconstrainedNow || (QWConstrainedSpeculationGate.isEnabled && $0.allowsSpeculation)
        } ?? true
        if session.useSpec, remainingMaxNew > 1, let vStack = verifyStack,
           canSpecConstraint,
           session.history.count + 8 < activeCap {
            if let mtp {
                return try speculativeStep(
                    &session, token: token, vStack: vStack, mtp: mtp,
                    stopIDs: stopIDs, remainingMaxNew: remainingMaxNew)
            }
            if canUseDFlashOnCurrentSlot, let dflash {
                return try FNGPUDFlash.step(
                    self, session: &session, token: token, vStack: vStack, dflash: dflash,
                    stopIDs: stopIDs, remainingMaxNew: remainingMaxNew)
            }
        }
        let dflashContiguous = session.dflashCacheOffset == session.history.count
        let activeDFlash = (canUseDFlashOnCurrentSlot && dflashContiguous) ? dflash : nil
        let dflashSlot = activeDFlash != nil ? activeDFlashSlot : nil
        let preContextUpdate = FNGPUDFlash.consumePendingContextUpdate(&session, slot: dflashSlot, dflash: activeDFlash)
        // The gather reads the token from the device, so the token to feed is
        // staged before the step runs.
        if session.headToken != token {
            arena.write(head.token, from: [Int32(token)])
            session.headToken = token
        }
        let prevCount = session.history.count
        session.history.append(Int64(token))
        if residentKVHistory.count == prevCount { residentKVHistory.append(Int64(token)) }
        highWaterPos = max(highWaterPos, session.history.count)
        let samplerCfg = session.sampler.config
        let env = ProcessInfo.processInfo.environment
        let debugLogits = env["QWG_DEBUG_TOPK"] != nil || env["QW_TRACE_ACTIVATIONS"] != nil
        let skipGreedyLogits = samplerCfg.isGreedy && session.constraint == nil
            && samplerCfg.repetitionPenalty == 1.0 && !session.collectLogprobs && !debugLogits
        let canGPUStochastic = !samplerCfg.isGreedy && !samplerCfg.hasExplicitSeed
            && session.constraint == nil && samplerCfg.uniformVersion == .upper24 && !debugLogits
            && (samplerCfg.repetitionPenalty == 1.0 || session.seenTokenList.count <= QWTokenSelector.maxRepetitionTokens)
        let gpuDraftReq: FNGPUStochasticDraftRequest? = canGPUStochastic
            ? FNGPUStochasticDraftRequest(
                params: QWStochasticSelectionParams(
                    config: samplerCfg, vocab: vocab, seed: samplerCfg.seed,
                    philoxOffsetBase: session.sampler.drawsConsumed),
                repetitionHistoryByRow: samplerCfg.repetitionPenalty == 1.0 ? [] : [session.seenTokenList])
            : nil
        let stepT0 = Date()
        let r = try decodeStack.forwardToken(history: session.history, embedTable: embedTable,
                                              head: head, readStream: false,
                                              dflash: activeDFlash, dflashSlot: dflashSlot,
                                              preContextUpdate: preContextUpdate,
                                              stochasticDraft: gpuDraftReq,
                                              skipGreedyLogits: skipGreedyLogits)
        if activeDFlash != nil {
            session.dflashCacheOffset = session.history.count
        }
        session.stepMs = Date().timeIntervalSince(stepT0) * 1000.0
        session.lastStepGPUMillis = decodeStack.lastGPUMillis
        session.headToken = r.token
        let next: Int
        if gpuDraftReq != nil,
           let hdr = try? head.selector.proposalBuffers.readSparseProposal(row: 0, vocabulary: vocab).header,
           hdr.isFinite, !hdr.overflow {
            session.sampler.advanceDraws(by: 1)
            next = hdr.token
        } else {
            next = try sampleFromHead(argmaxToken: r.token, seenTokens: session.seenTokens,
                                      seenTokenList: session.seenTokenList,
                                      sampler: session.sampler, constraint: session.constraint)
        }
        if session.sampler.config.repetitionPenalty != 1.0 { session.recordSeenToken(next, vocab: vocab) }
        if session.collectLogprobs { recordTokenLogprob(&session, token: next, row: 0) }
        if next != r.token {
            arena.write(head.token, from: [Int32(next)])
            session.headToken = next
        }
        return next
    }
}
