// FNGPUScratch+Budget.swift — Geometry-derived scratch and arena budgets for QWHyperStreamRuntime.

import Foundation
import QWAlloc
import QWCore
import QWAttn
import QWGEMM
import QWHead

extension FNGPUScratch {
    /// Deterministic, geometry-derived memory budgets replacing legacy HyperStream constants.
    public enum MemoryBudget {
        private static let mib = 1 << 20

        private static func roundUpMiB(_ bytes: Int) -> Int {
            ((max(0, bytes) + mib - 1) / mib) * mib
        }

        private static func attnMetrics(for d: QWModelDescriptor) -> (
            heads: Int, kvHeads: Int, headDim: Int,
            hasQSA: Bool, idxHeads: Int, idxKVHeads: Int, idxDim: Int,
            compress: Int, topK: Int, bankRows: Int
        ) {
            let nh = max(1, d.qHeads), nkv = max(1, d.kvHeads), da = max(1, d.headDim)
            let hasQSA = (d.indexerHeads ?? 0) > 0 && (d.indexerHeadDim ?? 0) > 0
            let ih = hasQSA ? max(1, d.indexerHeads ?? 1) : 0
            let ikv = hasQSA ? max(1, d.indexerKvHeads ?? 1) : 0
            let id = hasQSA ? max(1, d.indexerHeadDim ?? 1) : 0
            let comp = max(1, d.indexerCompressRatio ?? 4)
            let topK = hasQSA ? max(1, (d.indexerBudget ?? 2048) / comp) : 0
            let bankRows = 2 * nh * da + 2 * nkv * da + (ih + ikv) * id
            return (nh, nkv, da, hasQSA, ih, ikv, id, comp, topK, bankRows)
        }

        /// Estimates byte footprint of one `FNGPUScratch` instance for `rows` tokens.
        public static func scratchBytes(
            descriptor d: QWModelDescriptor, rows: Int, capacity: Int,
            capQSAScoresForEmeans: Bool = false
        ) -> Int {
            let t = max(1, rows), isPrefill = t > 8
            let h = max(1, d.hidden), c = max(1, d.hcCount ?? 1), w = c * h
            let r = max(1, d.hcLowrank ?? 1), e = max(1, d.pleEmbedDim ?? 0)
            let vh = max(1, d.gdnVHeads), vd = max(1, d.gdnHeadDim)
            let valDim = vh * vd, convDim = max(1, d.gdnQKVChannels)
            let a = attnMetrics(for: d)
            let attnP = isPrefill ? t * a.heads * a.headDim : 1
            let maxBlocks = a.hasQSA ? (max(t, max(a.compress, capacity)) / max(1, a.compress)) : 1
            let scoreBlocks = capQSAScoresForEmeans ? min(maxBlocks, 65_536) : maxBlocks
            let scoreElems = (isPrefill && a.hasQSA)
                ? max(min(t, FNGPUScratch.defaultQSAScoreTileRows) * scoreBlocks, min(t, 4096) * 2048) : 1
            let isMoE = d.numExperts != nil
            let ne = max(1, d.numExperts ?? 1), tk = max(1, d.expertsPerTok ?? 1)
            let inter = max(1, isMoE ? (d.moeIntermediate ?? 1) : (d.denseIntermediate ?? 1))
            let isShared = max(1, d.sharedExpertIntermediate ?? 0)
            let latentDim = max(0, d.moeLatentSize ?? 0)
            let ngEst = latentDim > 0 ? 32 : 0
            let maxRoutes = max(tk, ngEst), r1Rows = min(t, 8) * tk
            let pairP = isPrefill ? max(t * maxRoutes, 8 * tk) : 1
            let maxProjW = isMoE ? w : max(w, inter)

            if isPrefill {
                var persistentF32: Int = e + 8 * w + 5 * h
                persistentF32 += 2 * c + max(h, e) + 1
                if ngEst > 0 { persistentF32 += ngEst }
                let persistentBytes: Int = t * persistentF32 * 4 + t * maxProjW * 2 + 4096
                let hcPhaseBytes: Int = t * (3 * w + r) * 4
                let gdnPhaseBytes: Int = t * (2 * convDim + 2 * valDim + 4 * vh) * 4
                var attnElems: Int = 3 * attnP + t * a.bankRows + t * a.idxHeads * a.idxDim
                attnElems += t * a.topK + scoreElems
                if a.hasQSA { attnElems += t * a.heads * 2 }
                let attnPhaseBytes: Int = attnElems * 4
                let tcInts: Int = isMoE ? max(4096, t * maxRoutes) : 1
                let latentPlanInts: Int
                if isMoE && ngEst > 0 {
                    let s1 = QWGemm.MoETilePlan(experts: ngEst, pairs: t * ngEst, gateUpRows: latentDim, downRows: 64).scratchInts
                    let s4 = QWGemm.MoETilePlan(experts: ngEst, pairs: t * ngEst, gateUpRows: h, downRows: 64).scratchInts
                    latentPlanInts = 2 * (ngEst + 1 + 5 * t * ngEst) + s1 + s4
                } else {
                    latentPlanInts = 0
                }
                let ffnPhaseBytes: Int
                if isMoE {
                    var f32: Int = t * (ne + 2 * tk + h)
                    f32 += t * (1 + 3 * isShared) + 3 * r1Rows * inter
                    f32 += max((t * maxRoutes * h + 1) / 2, r1Rows * h)
                    if ngEst > 0 { f32 += (t * ngEst + t * tk) * latentDim }
                    var f16: Int = t * tk * 3 * inter
                    if ngEst > 0 { f16 += t * ngEst * latentDim }
                    var i32: Int = 2 * ne + 65 + 5 * pairP
                    i32 += tcInts + latentPlanInts
                    if ngEst > 0 { i32 += t * ngEst }
                    ffnPhaseBytes = (f32 + i32) * 4 + f16 * 2 + 8192
                } else {
                    ffnPhaseBytes = (3 * t * inter) * 4 + (t * inter) * 2 + 4096
                }
                let rawBytes: Int = persistentBytes + max(max(hcPhaseBytes, gdnPhaseBytes), max(attnPhaseBytes, ffnPhaseBytes))
                return roundUpMiB((rawBytes * 115) / 100 + mib)
            }

            var plePerRow: Int = e + 8 * w + 5 * h
            plePerRow += r + 2 * c + max(h, e)
            let pleStreamF32: Int = t * plePerRow + 4
            let gdnF32: Int = t * (2 * convDim + 2 * valDim + 4 * vh)
            let qsaF32: Int = 2
            let moeF32: Int
            if isMoE {
                let perRow: Int = ne + 2 * tk + h
                moeF32 = t * (perRow + 1 + 3 * isShared) + 3 * r1Rows * inter
            } else {
                moeF32 = 3 * t * inter
            }
            let latentF32: Int = (isMoE && ngEst > 0) ? (t * ngEst * latentDim + max(t, 8) * ngEst * latentDim) : 0
            let f16Elems: Int = 4
            let compactMoEF32: Int = isMoE ? (t * tk * h) : 0
            let compactMoEI32: Int
            if isMoE {
                let indInts = max(QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4, 1)
                compactMoEI32 = 2 * ne + 1 + 2 * max(t * tk, 8 * tk) + indInts
            } else {
                compactMoEI32 = 0
            }
            var i32Elems: Int = (isMoE ? t * tk : 1) + 9 + scoreElems
            i32Elems += (isMoE ? t * ngEst : 0) + compactMoEI32
            var totalF32I32: Int = pleStreamF32 + gdnF32 + qsaF32
            totalF32I32 += moeF32 + latentF32 + compactMoEF32
            totalF32I32 += i32Elems
            let rawBytes: Int = totalF32I32 * 4 + f16Elems * 2
            return roundUpMiB((rawBytes * 115) / 100 + mib)
        }

        /// Estimates `prefillArena` activation bytes for `maxRows` prefill tokens and `capacity`.
        public static func prefillActivationBytes(
            descriptor d: QWModelDescriptor, maxRows: Int, capacity: Int = 4096,
            capQSAScoresForEmeans: Bool = false
        ) -> Int {
            let t = max(32, maxRows)
            let h = max(1, d.hidden), c = max(1, d.hcCount ?? 1), w = c * h
            let e = max(1, d.pleEmbedDim ?? 0), pleCount = d.pleModuleIndices.count
            let ngramHeads = max(1, d.headsPerNgram ?? 1)
            let stackBytes = (2 * t * w + t + 2 * pleCount * t * e + pleCount * t * ngramHeads) * 4
            let total = scratchBytes(
                descriptor: d, rows: t, capacity: capacity,
                capQSAScoresForEmeans: capQSAScoresForEmeans
            ) + stackBytes
            return roundUpMiB((total * 110) / 100 + 32 * mib)
        }

        private static func qsaScratchBytes(descriptor d: QWModelDescriptor, rows: Int, capacity: Int,
                                            includeRoPETables: Bool, includeSharedScores: Bool) -> Int {
            let a = attnMetrics(for: d), h = max(1, d.hidden)
            let blocks = a.hasQSA ? max(1, capacity / a.compress) : 1, splitRows = min(rows, 8)
            var floats = rows * (h + a.bankRows + 3 * a.heads * a.headDim + a.idxHeads * a.idxDim)
            floats += splitRows * a.heads * QWQSACacheState.defaultMaxSplits * (a.headDim + 2)
            if includeRoPETables {
                floats += (2 * capacity + (a.hasQSA ? 2 * blocks : 0)) * max(1, d.rotaryDims)
            }
            let ints = a.hasQSA ? (rows * a.topK + splitRows * 8192 + (includeSharedScores ? (rows * blocks) : 0)) : 4
            return (floats + ints) * 4
        }

        /// Estimates persistent non-KV allocations placed in `arena.activationsRegion()` by `QWHyperStreamRuntime.init`.
        public static func arenaBaseScratchBytes(
            descriptor d: QWModelDescriptor, hasMTP: Bool, hasDFlash: Bool = false,
            hasVerifyStack: Bool? = nil, capacity: Int, mzfMode: QWMZFMode = .off
        ) -> Int {
            let h = max(1, d.hidden), c = max(1, d.hcCount ?? 1), w = c * h, r = max(1, d.hcLowrank ?? 1)
            let gdnCount = d.linearAttentionLayers.count
            let attnCount = max(0, d.numLayers - gdnCount)
            let pleCount = d.pleModuleIndices.count
            let convHistRows = max(1, d.gdnConvKernel - 1)
            let replayRowElems = (max(1, d.gdnQKHeads) + max(1, d.gdnVHeads)) * max(1, d.gdnHeadDim) + max(1, d.gdnVHeads)
            let gdnBytes = gdnCount * (8 * (convHistRows * max(1, d.gdnQKVChannels)
                + max(1, d.gdnVHeads) * max(1, d.gdnHeadDim) * max(1, d.gdnHeadDim))
                + 24 * replayRowElems) * 4
            let pleHistRows = max(1, (d.pleConvKernel ?? 4) - 1) * max(1, d.ngramSize ?? 3)
            let pleHistBytes = pleCount * 8 * pleHistRows * w * 4
            let qsaTotalLayers = attnCount + (hasMTP ? 1 : 0)
            let verifyEnabled = hasVerifyStack ?? (hasMTP || hasDFlash || d.mtpLayers > 0)
            let qsaVerifyLayers = verifyEnabled ? qsaTotalLayers : 0
            let usePolar = mzfMode.usesPolarSidecars && (d.indexerHeadDim ?? 0) > 0
            let mzfRingBytes = (usePolar && capacity > QWQSACacheState.mzfMaxRingRows)
                ? qsaTotalLayers * QWQSACacheState.mzfMaxRingRows * max(1, d.indexerHeadDim ?? 128) * 2
                : 0
            let blockRopeBytes = (!usePolar && d.rotaryDims > 0)
                ? 2 * max(1, capacity / attnMetrics(for: d).compress) * d.rotaryDims * 4
                : 0
            let qsaBytes = qsaTotalLayers * qsaScratchBytes(descriptor: d, rows: 1, capacity: capacity,
                                                          includeRoPETables: false, includeSharedScores: false)
                + qsaVerifyLayers * qsaScratchBytes(descriptor: d, rows: 8, capacity: capacity,
                                                    includeRoPETables: false, includeSharedScores: false)
                + (qsaTotalLayers > 0 ? 9 * max(1, capacity / attnMetrics(for: d).compress) * 4 : 0)
                + blockRopeBytes + mzfRingBytes
            let stackSlots = 1 + pleCount
            let decodeStackBytes = stackSlots * scratchBytes(descriptor: d, rows: 1, capacity: capacity) + (2 * w + 16) * 4
            let verifyStackBytes = verifyEnabled
                ? (stackSlots * scratchBytes(descriptor: d, rows: 8, capacity: capacity) + (16 * w + 32) * 4) : 0
            let vocab = max(1, d.vocab), headRows = 8
            let headBytes = headRows * (vocab + 2 * w + 2 * h + r + QWGemm.blockArgmaxSlots(vocab) * 2) * 4
                + headRows * h * 2
                + QWTokenSelector.allocationBytes(vocabLimit: vocab, vocabulary: vocab, maxRows: headRows)
            let mtpBytes = hasMTP ? (
                scratchBytes(descriptor: d, rows: 1, capacity: capacity)
                + scratchBytes(descriptor: d, rows: 8, capacity: capacity)
                + headBytes + (QWPrefillLimits.maxRows + 32) * 4
            ) : 0
            let raw = gdnBytes + pleHistBytes + qsaBytes + decodeStackBytes + verifyStackBytes + headBytes + mtpBytes
            return max(192 * mib, roundUpMiB((raw * 120) / 100 + 128 * mib))
        }

        /// Estimates `FNGPUBatchScheduler` multi-slot activation arena bytes from model geometry.
        public static func batchArenaBytes(
            descriptor d: QWModelDescriptor, maxSlots: Int = 4, capacity: Int,
            speculativeRings: Bool = false
        ) -> Int {
            guard maxSlots > 1 else { return 0 }
            let slots = max(1, maxSlots), extraSlots = max(0, slots - 1)
            let w = max(1, d.hcCount ?? 1) * max(1, d.hidden)
            let gdnCount = d.linearAttentionLayers.count
            let attnCount = max(0, d.numLayers - gdnCount)
            let pleCount = d.pleModuleIndices.count
            let stateRingMult = speculativeRings ? 8 : 1
            let convRingMult = speculativeRings ? 8 : 4
            let pleRingMult = speculativeRings ? 8 : 2
            let gdnPerExtraSlot = gdnCount * (stateRingMult * max(1, d.gdnVHeads) * max(1, d.gdnHeadDim) * max(1, d.gdnHeadDim)
                + convRingMult * max(1, d.gdnConvKernel - 1) * max(1, d.gdnQKVChannels)) * 4
            let pleHistRows = max(1, (d.pleConvKernel ?? 4) - 1) * max(1, d.ngramSize ?? 3)
            let plePerExtraSlot = pleCount * pleRingMult * pleHistRows * w * 4
            let qsaBatchBytes = attnCount * qsaScratchBytes(descriptor: d, rows: slots, capacity: capacity,
                                                            includeRoPETables: false, includeSharedScores: false)
                + (attnCount > 0 ? slots * max(1, capacity / attnMetrics(for: d).compress) * 4 : 0)
            let batchStackBytes = (1 + pleCount) * scratchBytes(descriptor: d, rows: slots, capacity: capacity)
                + (2 * slots * w + slots * max(1, d.hcCount ?? 1)) * 4
            let raw = extraSlots * (gdnPerExtraSlot + plePerExtraSlot) + qsaBatchBytes + batchStackBytes
            return max(64 * mib, roundUpMiB((raw * 120) / 100 + 64 * mib))
        }

        /// Total fixed non-KV scratch bytes used during HyperStream UMA admission planning.
        public static func fixedRuntimeScratchBytes(
            descriptor d: QWModelDescriptor, hasMTP: Bool, hasDFlash: Bool,
            dflashScratchBytes: Int, capacity: Int, maxSlots: Int = 4,
            hasVerifyStack: Bool? = nil, mzfMode: QWMZFMode = .off,
            speculativeRings: Bool = false
        ) -> Int {
            arenaBaseScratchBytes(descriptor: d, hasMTP: hasMTP, hasDFlash: hasDFlash,
                                  hasVerifyStack: hasVerifyStack, capacity: capacity, mzfMode: mzfMode)
                + batchArenaBytes(descriptor: d, maxSlots: maxSlots, capacity: capacity, speculativeRings: speculativeRings)
                + (hasDFlash ? max(0, dflashScratchBytes) : 0)
        }
    }
}
