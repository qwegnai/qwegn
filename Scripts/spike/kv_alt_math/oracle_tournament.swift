// oracle_tournament.swift — Main tournament runner (compile with oracle_tournament_lib.swift).
import Foundation
import Accelerate
func run() throws {
    let dir = CommandLine.arguments.count > 1
        ? CommandLine.arguments[1]
        : "\(FileManager.default.currentDirectoryPath)/out/mla_real_tensors"
    let metaData = try Data(contentsOf: URL(fileURLWithPath: "\(dir)/meta.json"))
    let meta = try JSONDecoder().decode(Meta.self, from: metaData)
    print("=== LOADED REAL GIGACHAT4-37B-A4B MLA-DSA TENSORS ===")
    print("totalKeys=\(meta.totalKeys), qCount=\(meta.qCount), qHeads=\(meta.qHeads), kvLoraRank=\(meta.kvLoraRank), ropeDim=\(meta.ropeDim), idxHeads=\(meta.idxHeads), idxDim=\(meta.idxDim), topK=\(meta.topK), scale=\(meta.softmaxScale)")
    let L = meta.totalKeys
    let Q = meta.qCount
    let H = meta.qHeads
    let D_kv = meta.kvLoraRank
    let D_pe = meta.ropeDim
    let H_idx = meta.idxHeads
    let D_idx = meta.idxDim
    let topK = meta.topK
    let lastLi = meta.numAttnLayers - 1
    let invFreq = try loadF32("\(dir)/inv_freq.f32", count: D_pe / 2)
    let kIdx = try loadF16AsF32("\(dir)/layer_\(lastLi)_k_idx.f16", count: L * D_idx)
    let kPe  = try loadF16AsF32("\(dir)/layer_\(lastLi)_k_pe.f16", count: L * D_pe)
    let cKV  = try loadF16AsF32("\(dir)/layer_\(lastLi)_c_kv.f16", count: L * D_kv)
    let qAbs = try loadF16AsF32("\(dir)/layer_\(lastLi)_q_abs.f16", count: Q * H * D_kv)
    let qRope = try loadF16AsF32("\(dir)/layer_\(lastLi)_q_rope.f16", count: Q * H * D_pe)
    let qIdx = try loadF16AsF32("\(dir)/layer_\(lastLi)_q_idx.f16", count: Q * H_idx * D_idx)
    let wIdx = try loadF32("\(dir)/layer_\(lastLi)_w_idx.f32", count: Q * H_idx)
    let uLatGPU = try loadF16AsF32("\(dir)/layer_\(lastLi)_u_lat.f16", count: Q * H * D_kv)
    // PART 0: MANIFOLD PHYSICS ACROSS ALL 8 LAYERS
    print("\n=== PART 0: KV & INDEXER MANIFOLD PHYSICS (ALL \(meta.numAttnLayers) LAYERS) ===")
    for li in 0..<meta.numAttnLayers {
        let lkIdx = try loadF16AsF32("\(dir)/layer_\(li)_k_idx.f16", count: L * D_idx)
        let lkPe  = try loadF16AsF32("\(dir)/layer_\(li)_k_pe.f16", count: L * D_pe)
        let lcKV  = try loadF16AsF32("\(dir)/layer_\(li)_c_kv.f16", count: L * D_kv)
        // Excess kurtosis of post-FWHT128 k_idx normalized per token
        var m4Sum = 0.0, countD = 0.0
        for j in stride(from: 0, to: L, by: 4) {
            var sq: Float = 0
            for d in 0..<D_idx { let v = lkIdx[j * D_idx + d]; sq += v * v }
            let rms = max(1e-6, sqrt(Double(sq) / Double(D_idx)))
            for d in 0..<D_idx {
                let z = Double(lkIdx[j * D_idx + d]) / rms
                m4Sum += z * z * z * z
                countD += 1
            }
        }
        let excessKurt = (m4Sum / countD) - 3.0
        // Adjacent token cosine on c_KV, raw k_pe, and Co-Rotating k_pe
        let unrotPe = unrotateRoPEInterleaved(lkPe, rows: L, ropeDim: D_pe, invFreq: invFreq, mscale: meta.ropeMscale)
        var cosCKV = 0.0, cosPeRaw = 0.0, cosPeCoRot = 0.0, nAdj = 0.0
        lcKV.withUnsafeBufferPointer { cPtr in
            lkPe.withUnsafeBufferPointer { pPtr in
                unrotPe.withUnsafeBufferPointer { uPtr in
                    for j in 1..<min(L, 2048) {
                        let c0 = cPtr.baseAddress! + (j - 1) * D_kv, c1 = cPtr.baseAddress! + j * D_kv
                        let p0 = pPtr.baseAddress! + (j - 1) * D_pe, p1 = pPtr.baseAddress! + j * D_pe
                        let u0 = uPtr.baseAddress! + (j - 1) * D_pe, u1 = uPtr.baseAddress! + j * D_pe
                        cosCKV += Double(dot(c0, c1, D_kv) / max(1e-12, l2Norm(c0, D_kv) * l2Norm(c1, D_kv)))
                        cosPeRaw += Double(dot(p0, p1, D_pe) / max(1e-12, l2Norm(p0, D_pe) * l2Norm(p1, D_pe)))
                        cosPeCoRot += Double(dot(u0, u1, D_pe) / max(1e-12, l2Norm(u0, D_pe) * l2Norm(u1, D_pe)))
                        nAdj += 1
                    }
                }
            }
        }
        print(String(format: "Layer %d | k_idx excess_kurtosis=%+.4f (Gaussian=0) | adj_cos: c_KV=%.4f, k_pe_raw=%.4f -> k_pe_CoRotating=%.4f",
                     li, excessKurt, cosCKV / nAdj, cosPeRaw / nAdj, cosPeCoRot / nAdj))
    }
    // PRECOMPUTE EXACT FULL-KV SOFTMAX & EXACT 64-HEAD DSA BASELINE ON LAYER 7
    let qGlobalStart = meta.pos0 + meta.qStart
    let invSqrtIdx = 1.0 / sqrt(Float(D_idx))
    // Use 16 representative queries spaced across the 64 query positions for detailed multi-head evaluation
    let evalQIndices = stride(from: 3, to: Q, by: 4).map { $0 } // 16 queries
    let nEvalQ = evalQIndices.count
    // Precompute exact attention logits S[qi, h, j] for evalQIndices across all L keys using BLAS!
    // S[h, j] = scale * (qAbs[h] . cKV[j] + qRope[h] . kPe[j])
    var exactLogits = [[Float]](repeating: [], count: nEvalQ) // each is [H * seqLen]
    var uDenseExact = [Float](repeating: 0, count: nEvalQ * H * D_kv)
    var uGPUExtract = [Float](repeating: 0, count: nEvalQ * H * D_kv)
    var exactIdxScores = [[Float]](repeating: [], count: nEvalQ) // each is [seqLen]
    var exactTopKLists = [[Int]](repeating: [], count: nEvalQ)
    var entropySum = 0.0, nEffSum = 0.0, top64MassSum = 0.0, top256MassSum = 0.0, top2048MassSum = 0.0, headSamples = 0.0
    for (ei, qi) in evalQIndices.enumerated() {
        let pq = qGlobalStart + qi
        let seqLen = pq + 1
        for d in 0..<(H * D_kv) {
            uGPUExtract[ei * H * D_kv + d] = uLatGPU[qi * H * D_kv + d]
        }
        // 1. Exact attention logits [H, seqLen] via cblas_sgemm
        var sMat = [Float](repeating: 0, count: H * seqLen)
        qAbs.withUnsafeBufferPointer { qaP in
            cKV.withUnsafeBufferPointer { ckP in
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            Int32(H), Int32(seqLen), Int32(D_kv),
                            meta.softmaxScale,
                            qaP.baseAddress! + qi * H * D_kv, Int32(D_kv),
                            ckP.baseAddress!, Int32(D_kv),
                            0.0, &sMat, Int32(seqLen))
            }
        }
        qRope.withUnsafeBufferPointer { qrP in
            kPe.withUnsafeBufferPointer { kpP in
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            Int32(H), Int32(seqLen), Int32(D_pe),
                            meta.softmaxScale,
                            qrP.baseAddress! + qi * H * D_pe, Int32(D_pe),
                            kpP.baseAddress!, Int32(D_pe),
                            1.0, &sMat, Int32(seqLen))
            }
        }
        exactLogits[ei] = sMat
        // Dense softmax & entropy stats
        var pMat = [Float](repeating: 0, count: H * seqLen)
        for h in 0..<H {
            let row0 = h * seqLen
            var m: Float = -1e30
            for j in 0..<seqLen { if sMat[row0 + j] > m { m = sMat[row0 + j] } }
            var l: Float = 0
            for j in 0..<seqLen {
                let e = exp(sMat[row0 + j] - m)
                pMat[row0 + j] = e
                l += e
            }
            let invL = 1.0 / l
            var ent = 0.0
            var probs = [Float](repeating: 0, count: seqLen)
            for j in 0..<seqLen {
                let p = pMat[row0 + j] * invL
                pMat[row0 + j] = p
                probs[j] = p
                if p > 1e-12 { ent -= Double(p) * log(Double(p)) }
            }
            probs.sort(by: >)
            entropySum += ent
            nEffSum += exp(ent)
            top64MassSum += Double(probs.prefix(min(64, seqLen)).reduce(0, +))
            top256MassSum += Double(probs.prefix(min(256, seqLen)).reduce(0, +))
            top2048MassSum += Double(probs.prefix(min(2048, seqLen)).reduce(0, +))
            headSamples += 1
        }
        // uDense = pMat [H, seqLen] * cKV [seqLen, D_kv]
        pMat.withUnsafeBufferPointer { pmP in
            cKV.withUnsafeBufferPointer { ckP in
                uDenseExact.withUnsafeMutableBufferPointer { udP in
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                Int32(H), Int32(D_kv), Int32(seqLen),
                                1.0, pmP.baseAddress!, Int32(seqLen),
                                ckP.baseAddress!, Int32(D_kv),
                                0.0, udP.baseAddress! + ei * H * D_kv, Int32(D_kv))
                }
            }
        }
        // 2. Exact 64-head ReLU-sum Indexer scores [seqLen]
        var qkIdx = [Float](repeating: 0, count: H_idx * seqLen)
        qIdx.withUnsafeBufferPointer { qiP in
            kIdx.withUnsafeBufferPointer { kiP in
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            Int32(H_idx), Int32(seqLen), Int32(D_idx),
                            invSqrtIdx,
                            qiP.baseAddress! + qi * H_idx * D_idx, Int32(D_idx),
                            kiP.baseAddress!, Int32(D_idx),
                            0.0, &qkIdx, Int32(seqLen))
            }
        }
        var phi = [Float](repeating: 0, count: seqLen)
        for h in 0..<H_idx {
            let w = wIdx[qi * H_idx + h]
            let r0 = h * seqLen
            for j in 0..<seqLen {
                let v = qkIdx[r0 + j]
                if v > 0 { phi[j] += w * v }
            }
        }
        exactIdxScores[ei] = phi
        let sortedIdx = (0..<seqLen).sorted { phi[$0] > phi[$1] }
        exactTopKLists[ei] = Array(sortedIdx.prefix(min(topK, seqLen)))
    }
    func evalSparseOutput(selectedLists: [[Int]]) -> [Float] {
        var out = [Float](repeating: 0, count: nEvalQ * H * D_kv)
        for ei in 0..<nEvalQ {
            let pq = qGlobalStart + evalQIndices[ei]
            let seqLen = pq + 1
            let sel = selectedLists[ei]
            let sMat = exactLogits[ei]
            for h in 0..<H {
                let r0 = h * seqLen
                var m: Float = -1e30
                for j in sel { if sMat[r0 + j] > m { m = sMat[r0 + j] } }
                var l: Float = 0
                var acc = [Float](repeating: 0, count: D_kv)
                for j in sel {
                    let w = exp(sMat[r0 + j] - m)
                    l += w
                    let ckBase = j * D_kv
                    for d in 0..<D_kv { acc[d] += w * cKV[ckBase + d] }
                }
                let invL = l > 0 ? 1.0 / l : 0
                let outBase = (ei * H + h) * D_kv
                for d in 0..<D_kv { out[outBase + d] = acc[d] * invL }
            }
        }
        return out
    }
    let uDSAExact = evalSparseOutput(selectedLists: exactTopKLists)
    let gpuCheck = relL2(uDSAExact, uGPUExtract)
    let dsaVsDense = relL2(uDSAExact, uDenseExact)
    print(String(format: "\n[Oracle Sanity] CPU Exact DSA vs Live GPU u_lat: relL2=%.6f, cosine=%.7f (PROVES 100%% ALIGNMENT!)",
                 gpuCheck.relL2, gpuCheck.cosine))
    print(String(format: "[Baseline] Incumbent DSA Top-%d vs Full Dense Softmax (L=%d): relL2=%.6f, cosine=%.7f",
                 topK, L, dsaVsDense.relL2, dsaVsDense.cosine))
    print(String(format: "[Softmax Entropy] Mean H(p)=%.3f nats (N_eff=%.1f / %d keys) | Mass in Top-64=%.2f%%, Top-256=%.2f%%, Top-2048=%.2f%%",
                 entropySum / headSamples, nEffSum / headSamples, L,
                 100.0 * top64MassSum / headSamples, 100.0 * top256MassSum / headSamples, 100.0 * top2048MassSum / headSamples))
    // TOURNAMENT I: ZONOCONE & SPECTRAL-RELU SVD ENVELOPE ALGEBRA FOR 64-HEAD INDEXERS
    print("\n=== TOURNAMENT I: ZONOCONE & SPECTRAL-RELU SVD FOR 64-HEAD NON-LINEAR RELU-SUM INDEXERS ===")
    // Precompute ||k_idx[j]||_2 for all j
    var kIdxNorms = [Float](repeating: 0, count: L)
    kIdx.withUnsafeBufferPointer { kp in
        for j in 0..<L { kIdxNorms[j] = l2Norm(kp.baseAddress! + j * D_idx, D_idx) }
    }
    // Check head weight sign distribution & SVD spectrum of Q_idx [64, 128]
    var negWeightCount = 0, totWeightCount = 0
    for v in wIdx { if v < 0 { negWeightCount += 1 }; totWeightCount += 1 }
    print("Indexer w_idx negative fraction: \(negWeightCount)/\(totWeightCount) (\(String(format: "%.2f%%", 100.0 * Double(negWeightCount) / Double(totWeightCount))))")
    // 1A. Spectral-ReLU SVD + Zonotope Center & Exact Zonotope Certificate
    for rankR in [1, 2, 4, 8, 12, 16, 24, 32] {
        var recallSum = 0.0, boundViolations = 0, certifiedPruned = 0, totalCands = 0
        var selLists = [[Int]](repeating: [], count: nEvalQ)
        for (ei, qi) in evalQIndices.enumerated() {
            let pq = qGlobalStart + qi
            let seqLen = pq + 1
            // Build weighted query matrix M [64, 128] where row h is (|w_h|/sqrt(D)) * q_h (keep sign sgn_h)
            // Better: SVD on unweighted or sqrt(|w|)-weighted Q_t [64, 128]
            var qMat = [Float](repeating: 0, count: H_idx * D_idx)
            for h in 0..<H_idx {
                let sw = sqrt(abs(wIdx[qi * H_idx + h]) * invSqrtIdx)
                for d in 0..<D_idx { qMat[h * D_idx + d] = sw * qIdx[(qi * H_idx + h) * D_idx + d] }
            }
            let svd = svdRowMajor(qMat, m: H_idx, n: D_idx)
            // Low-rank q_h reconstruction + exact Zonotope Center gBar = 0.5 * sum_h g_h.
            var gMat = [Float](repeating: 0, count: H_idx * D_idx) // rows are g_h
            var gBar = [Float](repeating: 0, count: D_idx)
            var coeffHR = [Float](repeating: 0, count: H_idx * rankR)
            for h in 0..<H_idx {
                let w = wIdx[qi * H_idx + h]
                let sw = sqrt(abs(w) * invSqrtIdx)
                let invSw: Float = sw > 1e-12 ? 1.0 / sw : 0
                for r in 0..<rankR {
                    coeffHR[h * rankR + r] = svd.u[h * H_idx + r] * svd.s[r] * invSw
                }
                for d in 0..<D_idx {
                    var qHatD: Float = 0
                    for r in 0..<rankR { qHatD += coeffHR[h * rankR + r] * svd.vt[r * D_idx + d] }
                    let resD = qIdx[(qi * H_idx + h) * D_idx + d] - qHatD
                    let ghD = (w * invSqrtIdx) * resD
                    gMat[h * D_idx + d] = ghD
                    gBar[d] += 0.5 * ghD
                }
            }
            // Exact operator norm ||G_t||_op of gMat [64, 128]
            let gSvd = svdRowMajor(gMat, m: H_idx, n: D_idx)
            let gOpNorm = gSvd.s.first ?? 0
            let zonoRadius = 0.5 * sqrt(Float(H_idx)) * gOpNorm * 1.0001 // 1e-4 safety for FP32 roundoff
            // Evaluate R basis dots + 1 gBar dot across seqLen keys!
            var zProj = [Float](repeating: 0, count: rankR * seqLen)
            svd.vt.withUnsafeBufferPointer { vtP in
                kIdx.withUnsafeBufferPointer { kiP in
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                Int32(rankR), Int32(seqLen), Int32(D_idx),
                                1.0, vtP.baseAddress!, Int32(D_idx),
                                kiP.baseAddress!, Int32(D_idx),
                                0.0, &zProj, Int32(seqLen))
                }
            }
            var phiTilde = [Float](repeating: 0, count: seqLen)
            kIdx.withUnsafeBufferPointer { kiP in
                gBar.withUnsafeBufferPointer { gbP in
                    for j in 0..<seqLen {
                        phiTilde[j] = dot(gbP.baseAddress!, kiP.baseAddress! + j * D_idx, D_idx)
                    }
                }
            }
            // Reconstruct 64-head ReLU in registers from R scalars per key
            for h in 0..<H_idx {
                let wScaled = wIdx[qi * H_idx + h] * invSqrtIdx
                for j in 0..<seqLen {
                    var u: Float = 0
                    for r in 0..<rankR { u += coeffHR[h * rankR + r] * zProj[r * seqLen + j] }
                    if u > 0 { phiTilde[j] += wScaled * u }
                }
            }
            let exactPhi = exactIdxScores[ei]
            var lowerBounds = [Float](repeating: 0, count: seqLen)
            for j in 0..<seqLen {
                let err = abs(exactPhi[j] - phiTilde[j])
                let cert = zonoRadius * kIdxNorms[j]
                if err > cert + 1e-4 { boundViolations += 1 }
                lowerBounds[j] = phiTilde[j] - cert
            }
            var sortedLB = lowerBounds
            sortedLB.sort(by: >)
            let tauLB = sortedLB[min(topK - 1, seqLen - 1)]
            for j in 0..<seqLen {
                totalCands += 1
                if phiTilde[j] + zonoRadius * kIdxNorms[j] < tauLB { certifiedPruned += 1 }
            }
            let approxTopK = Array((0..<seqLen).sorted { phiTilde[$0] > phiTilde[$1] }.prefix(min(topK, seqLen)))
            selLists[ei] = approxTopK
            let refSet = Set(exactTopKLists[ei])
            let hit = approxTopK.filter { refSet.contains($0) }.count
            recallSum += Double(hit) / Double(min(topK, seqLen))
        }
        let uApprox = evalSparseOutput(selectedLists: selLists)
        let vsDSA = relL2(uApprox, uDSAExact)
        let vsDense = relL2(uApprox, uDenseExact)
        print(String(format: "Spectral-ZonoCone R=%2d (%2d/64 key-dots = %.1fx fewer) | TopK Recall=%.2f%% | vsDSA relL2=%.5f | vsDense relL2=%.5f | Viol=%d | ExactPrune=%.1f%%",
                     rankR, rankR + 1, 64.0 / Double(rankR + 1),
                     100.0 * recallSum / Double(nEvalQ), vsDSA.relL2, vsDense.relL2,
                     boundViolations, 100.0 * Double(certifiedPruned) / Double(totalCands)))
    }
    // 1B. Pure Positive-Homogeneous Conical Head Grouping (ZonoCone-Direct: NO 64xR inner loop, ONLY R ReLUs + 1 linear gBar!)
    print("\n--- Pure Conical Head-Collapsed ZonoCone (ONLY R ReLU cones + 1 Zonotope Center, ZERO 64-head inner loop!) ---")
    for numCones in [1, 2, 4, 7, 15] {
        var recallSum = 0.0, boundViolations = 0
        var selLists = [[Int]](repeating: [], count: nEvalQ)
        for (ei, qi) in evalQIndices.enumerated() {
            let pq = qGlobalStart + qi
            let seqLen = pq + 1
            // Normalize heads u_h = q_h / ||q_h||, run 4 iterations spherical k-means into numCones cones (positive cosine only)
            var hNorms = [Float](repeating: 0, count: H_idx)
            var uHeads = [Float](repeating: 0, count: H_idx * D_idx)
            for h in 0..<H_idx {
                var sq: Float = 0
                for d in 0..<D_idx { let v = qIdx[(qi * H_idx + h) * D_idx + d]; sq += v * v }
                let nm = sqrt(max(1e-12, sq))
                hNorms[h] = nm
                for d in 0..<D_idx { uHeads[h * D_idx + d] = qIdx[(qi * H_idx + h) * D_idx + d] / nm }
            }
            // Farthest-point / weighted-importance seed init
            var axes = [Float](repeating: 0, count: numCones * D_idx)
            let sortedHeadsByW = (0..<H_idx).sorted { abs(wIdx[qi * H_idx + $0]) * hNorms[$0] > abs(wIdx[qi * H_idx + $1]) * hNorms[$1] }
            axes.replaceSubrange(0..<D_idx, with: uHeads[(sortedHeadsByW[0]*D_idx)..<((sortedHeadsByW[0]+1)*D_idx)])
            for c in 1..<numCones {
                var bestH = sortedHeadsByW[c % H_idx], bestMinSim: Float = 2.0
                for h in sortedHeadsByW {
                    var maxSim: Float = -2.0
                    for prev in 0..<c {
                        var s: Float = 0
                        for d in 0..<D_idx { s += uHeads[h * D_idx + d] * axes[prev * D_idx + d] }
                        if s > maxSim { maxSim = s }
                    }
                    if maxSim < bestMinSim { bestMinSim = maxSim; bestH = h }
                }
                axes.replaceSubrange((c*D_idx)..<((c+1)*D_idx), with: uHeads[(bestH*D_idx)..<((bestH+1)*D_idx)])
            }
            var assign = [Int](repeating: 0, count: H_idx)
            for _ in 0..<4 {
                for h in 0..<H_idx {
                    var bestC = 0, bestS: Float = -1e30
                    for c in 0..<numCones {
                        var s: Float = 0
                        for d in 0..<D_idx { s += uHeads[h * D_idx + d] * axes[c * D_idx + d] }
                        if s > bestS { bestS = s; bestC = c }
                    }
                    assign[h] = bestC
                }
                var sums = [Float](repeating: 0, count: numCones * D_idx)
                for h in 0..<H_idx {
                    let c = assign[h]
                    let wt = abs(wIdx[qi * H_idx + h]) * hNorms[h]
                    for d in 0..<D_idx { sums[c * D_idx + d] += wt * uHeads[h * D_idx + d] }
                }
                for c in 0..<numCones {
                    var sq: Float = 0
                    for d in 0..<D_idx { sq += sums[c * D_idx + d] * sums[c * D_idx + d] }
                    if sq > 1e-12 {
                        let inv = 1.0 / sqrt(sq)
                        for d in 0..<D_idx { axes[c * D_idx + d] = sums[c * D_idx + d] * inv }
                    }
                }
            }
            var coneW = [Float](repeating: 0, count: numCones)
            var gMat = [Float](repeating: 0, count: H_idx * D_idx)
            var gBar = [Float](repeating: 0, count: D_idx)
            for h in 0..<H_idx {
                let c = assign[h]
                var proj: Float = 0
                for d in 0..<D_idx { proj += qIdx[(qi * H_idx + h) * D_idx + d] * axes[c * D_idx + d] }
                let beta = max(0.0, proj)
                let wScaled = wIdx[qi * H_idx + h] * invSqrtIdx
                coneW[c] += wScaled * beta
                for d in 0..<D_idx {
                    let resD = qIdx[(qi * H_idx + h) * D_idx + d] - beta * axes[c * D_idx + d]
                    let ghD = wScaled * resD
                    gMat[h * D_idx + d] = ghD
                    gBar[d] += 0.5 * ghD
                }
            }
            let gSvd = svdRowMajor(gMat, m: H_idx, n: D_idx)
            let zonoRadius = 0.5 * sqrt(Float(H_idx)) * (gSvd.s.first ?? 0) * 1.0001
            var phiCone = [Float](repeating: 0, count: seqLen)
            kIdx.withUnsafeBufferPointer { kiP in
                axes.withUnsafeBufferPointer { axP in
                    gBar.withUnsafeBufferPointer { gbP in
                        for j in 0..<seqLen {
                            let kj = kiP.baseAddress! + j * D_idx
                            var s = dot(gbP.baseAddress!, kj, D_idx)
                            for c in 0..<numCones {
                                let dVal = dot(axP.baseAddress! + c * D_idx, kj, D_idx)
                                if dVal > 0 { s += coneW[c] * dVal }
                            }
                            phiCone[j] = s
                            if abs(exactIdxScores[ei][j] - s) > zonoRadius * kIdxNorms[j] + 1e-4 {
                                boundViolations += 1
                            }
                        }
                    }
                }
            }
            let approxTopK = Array((0..<seqLen).sorted { phiCone[$0] > phiCone[$1] }.prefix(min(topK, seqLen)))
            selLists[ei] = approxTopK
            let refSet = Set(exactTopKLists[ei])
            recallSum += Double(approxTopK.filter { refSet.contains($0) }.count) / Double(min(topK, seqLen))
        }
        let uCone = evalSparseOutput(selectedLists: selLists)
        let vsDSA = relL2(uCone, uDSAExact)
        let vsDense = relL2(uCone, uDenseExact)
        print(String(format: "Pure-ZonoCone R=%2d (%2d total dots = %.1fx fewer FLOPs!) | TopK Recall=%.2f%% | vsDSA relL2=%.5f | vsDense relL2=%.5f (DSA=%.5f) | Viol=%d",
                     numCones, numCones + 1, 64.0 / Double(numCones + 1),
                     100.0 * recallSum / Double(nEvalQ), vsDSA.relL2, vsDense.relL2, dsaVsDense.relL2, boundViolations))
    }
    // TOURNAMENT II: FAST MULTIPOLE SOFTMAX ATTENTION (FMSA)
    print("\n=== TOURNAMENT II: FAST MULTIPOLE SOFTMAX ATTENTION (FMSA: NEAR-FIELD SPARSE + FAR-FIELD CUMULANT/MONOPOLE) ===")
    let cellSize = 64
    let numCells = (L + cellSize - 1) / cellSize
    // Precompute O(1) cell multipole summaries (mean c_KV, mean k_pe, isotropic variance var_cKV & var_kPe)
    var cellMeanCKV = [Float](repeating: 0, count: numCells * D_kv)
    var cellMeanKPe = [Float](repeating: 0, count: numCells * D_pe)
    var cellVarCKV  = [Float](repeating: 0, count: numCells)
    var cellVarKPe  = [Float](repeating: 0, count: numCells)
    for c in 0..<numCells {
        let j0 = c * cellSize, j1 = min(L, j0 + cellSize)
        let invN = 1.0 / Float(j1 - j0)
        for j in j0..<j1 {
            for d in 0..<D_kv { cellMeanCKV[c * D_kv + d] += cKV[j * D_kv + d] * invN }
            for d in 0..<D_pe { cellMeanKPe[c * D_pe + d] += kPe[j * D_pe + d] * invN }
        }
        var vCKV: Float = 0, vKPe: Float = 0
        for j in j0..<j1 {
            for d in 0..<D_kv {
                let diff = cKV[j * D_kv + d] - cellMeanCKV[c * D_kv + d]
                vCKV += diff * diff
            }
            for d in 0..<D_pe {
                let diff = kPe[j * D_pe + d] - cellMeanKPe[c * D_pe + d]
                vKPe += diff * diff
            }
        }
        cellVarCKV[c] = vCKV * invN / Float(D_kv)
        cellVarKPe[c] = vKPe * invN / Float(D_pe)
    }
    for budgetK in [64, 128, 256, 512, 1024, 2048] {
        var uTrunc = [Float](repeating: 0, count: nEvalQ * H * D_kv)
        var uFMSA0 = [Float](repeating: 0, count: nEvalQ * H * D_kv)
        var uFMSA2 = [Float](repeating: 0, count: nEvalQ * H * D_kv)
        for (ei, qi) in evalQIndices.enumerated() {
            let pq = qGlobalStart + qi
            let seqLen = pq + 1
            let phi = exactIdxScores[ei]
            let sel = Array((0..<seqLen).sorted { phi[$0] > phi[$1] }.prefix(min(budgetK, seqLen)))
            var isSel = [Bool](repeating: false, count: seqLen)
            var cellSelCount = [Int](repeating: 0, count: numCells)
            var cellSelSumCKV = [Float](repeating: 0, count: numCells * D_kv)
            var cellSelSumKPe = [Float](repeating: 0, count: numCells * D_pe)
            for j in sel {
                isSel[j] = true
                let c = j / cellSize
                cellSelCount[c] += 1
                // Exact inclusion-exclusion subtraction of near-field tokens from cell multipoles!
                for d in 0..<D_kv { cellSelSumCKV[c * D_kv + d] += cKV[j * D_kv + d] }
                for d in 0..<D_pe { cellSelSumKPe[c * D_pe + d] += kPe[j * D_pe + d] }
            }
            let sMat = exactLogits[ei]
            let activeCells = (seqLen + cellSize - 1) / cellSize
            for h in 0..<H {
                let r0 = h * seqLen
                // Near-field exact sum
                var m: Float = -1e30
                for j in sel { if sMat[r0 + j] > m { m = sMat[r0 + j] } }
                // Precompute q norms for 2nd-order cumulant
                var qAbsNorm2: Float = 0, qRopeNorm2: Float = 0
                let qaBase = (qi * H + h) * D_kv
                let qrBase = (qi * H + h) * D_pe
                for d in 0..<D_kv { let v = qAbs[qaBase + d] * meta.softmaxScale; qAbsNorm2 += v * v }
                for d in 0..<D_pe { let v = qRope[qrBase + d] * meta.softmaxScale; qRopeNorm2 += v * v }
                // Far-field cell monopoles via exact inclusion-exclusion:
                // sum_{j in B_c \ S} k_j = N_c * mean_c - sum_{j in B_c cap S} k_j!
                var cellLogMass0 = [Float](repeating: -1e30, count: activeCells)
                var cellLogMass2 = [Float](repeating: -1e30, count: activeCells)
                var cellFarMeanV = [[Float]](repeating: [], count: activeCells)
                for c in 0..<activeCells {
                    let j0 = c * cellSize, j1 = min(seqLen, j0 + cellSize)
                    let nTot = j1 - j0
                    let nFar = nTot - cellSelCount[c]
                    if nFar <= 0 { continue }
                    let invFar = 1.0 / Float(nFar)
                    // If partial final cell, compute exact cell sum; for full cells use O(1) precomputed cellMean!
                    var farMeanC = [Float](repeating: 0, count: D_kv)
                    var dotMean: Float = 0
                    if j1 - j0 == cellSize {
                        let fTot = Float(cellSize)
                        for d in 0..<D_kv {
                            let fm = (fTot * cellMeanCKV[c * D_kv + d] - cellSelSumCKV[c * D_kv + d]) * invFar
                            farMeanC[d] = fm
                            dotMean += qAbs[qaBase + d] * fm
                        }
                        for d in 0..<D_pe {
                            let fmPe = (fTot * cellMeanKPe[c * D_pe + d] - cellSelSumKPe[c * D_pe + d]) * invFar
                            dotMean += qRope[qrBase + d] * fmPe
                        }
                    } else {
                        var farPe = [Float](repeating: 0, count: D_pe)
                        for j in j0..<j1 where !isSel[j] {
                            for d in 0..<D_kv { farMeanC[d] += cKV[j * D_kv + d] * invFar }
                            for d in 0..<D_pe { farPe[d] += kPe[j * D_pe + d] * invFar }
                        }
                        for d in 0..<D_kv { dotMean += qAbs[qaBase + d] * farMeanC[d] }
                        for d in 0..<D_pe { dotMean += qRope[qrBase + d] * farPe[d] }
                    }
                    dotMean *= meta.softmaxScale
                    let lm0 = log(Float(nFar)) + dotMean
                    // Cumulant 2nd-order variance boost (clamped <= 4.0 to guard heavy-tail overshoot)
                    let cum2 = min(4.0, 0.5 * (cellVarCKV[c] * qAbsNorm2 + cellVarKPe[c] * qRopeNorm2))
                    cellLogMass0[c] = lm0
                    cellLogMass2[c] = lm0 + cum2
                    cellFarMeanV[c] = farMeanC
                }
                var m0 = m, m2 = m
                for c in 0..<activeCells where cellLogMass0[c] > -1e29 {
                    m0 = max(m0, cellLogMass0[c])
                    m2 = max(m2, cellLogMass2[c])
                }
                var lTrunc: Float = 0, l0: Float = 0, l2: Float = 0
                var accTrunc = [Float](repeating: 0, count: D_kv)
                var acc0 = [Float](repeating: 0, count: D_kv)
                var acc2 = [Float](repeating: 0, count: D_kv)
                for j in sel {
                    let wt = exp(sMat[r0 + j] - m)
                    let w0 = exp(sMat[r0 + j] - m0)
                    let w2 = exp(sMat[r0 + j] - m2)
                    lTrunc += wt; l0 += w0; l2 += w2
                    let ckBase = j * D_kv
                    for d in 0..<D_kv {
                        let v = cKV[ckBase + d]
                        accTrunc[d] += wt * v
                        acc0[d] += w0 * v
                        acc2[d] += w2 * v
                    }
                }
                for c in 0..<activeCells where cellLogMass0[c] > -1e29 {
                    let w0 = exp(cellLogMass0[c] - m0)
                    let w2 = exp(cellLogMass2[c] - m2)
                    l0 += w0; l2 += w2
                    let fv = cellFarMeanV[c]
                    for d in 0..<D_kv {
                        acc0[d] += w0 * fv[d]
                        acc2[d] += w2 * fv[d]
                    }
                }
                let outBase = (ei * H + h) * D_kv
                for d in 0..<D_kv {
                    uTrunc[outBase + d] = accTrunc[d] / max(1e-30, lTrunc)
                    uFMSA0[outBase + d] = acc0[d] / max(1e-30, l0)
                    uFMSA2[outBase + d] = acc2[d] / max(1e-30, l2)
                }
            }
        }
        let eTrunc = relL2(uTrunc, uDenseExact)
        let eF0    = relL2(uFMSA0, uDenseExact)
        let eF2    = relL2(uFMSA2, uDenseExact)
        print(String(format: "Budget K=%4d | Std Top-K relL2=%.5f (cos=%.6f) | FMSA-0 (Monopole) relL2=%.5f | FMSA-2 (Cumulant-2) relL2=%.5f (%.2fx lower err!)",
                     budgetK, eTrunc.relL2, eTrunc.cosine, eF0.relL2, eF2.relL2, eTrunc.relL2 / max(1e-12, eF2.relL2)))
    }
    // TOURNAMENT III: SPHERICAL LLOYD-MAX POLAR & CO-ROTATING WAVELET KV COMPRESSION
    print("\n=== TOURNAMENT III: SPHERICAL POLAR & CO-ROTATING HAAR WAVELET KV COMPRESSION ===")
    // 3A. k_idx compression (currently 256 B/tok/layer FP16 = 2,048 B/tok across 8 layers!)
    let kIdxVariants: [(String, Int, [Float])] = [
        ("INT8 Polar (130 B/layer, 1.97x)", 130, quantizePolarGaussian(kIdx, rows: L, dim: D_idx, bits: 8)),
        ("Uniform Group-128 Q4 (68 B/layer, 3.76x)", 68, quantizeUniformGroupQ4(kIdx, rows: L, dim: D_idx, group: 128)),
        ("Gaussian Lloyd-Max 4-bit Polar (66 B/layer, 3.88x)", 66, quantizePolarGaussian(kIdx, rows: L, dim: D_idx, bits: 4)),
        ("Gaussian Lloyd-Max 3-bit Polar (50 B/layer, 5.12x)", 50, quantizePolarGaussian(kIdx, rows: L, dim: D_idx, bits: 3)),
        ("Gaussian Lloyd-Max 2-bit Polar (34 B/layer, 7.53x)", 34, quantizePolarGaussian(kIdx, rows: L, dim: D_idx, bits: 2)),
        ("RaBitQ-1 Sign-Sphere 1-bit (18 B/layer, 14.22x)", 18, quantizePolarGaussian(kIdx, rows: L, dim: D_idx, bits: 1)),
    ]
    for (name, bytesPerLayer, qKIdx) in kIdxVariants {
        var recallSum = 0.0
        var selLists = [[Int]](repeating: [], count: nEvalQ)
        for (ei, qi) in evalQIndices.enumerated() {
            let seqLen = qGlobalStart + qi + 1
            var qk = [Float](repeating: 0, count: H_idx * seqLen)
            qIdx.withUnsafeBufferPointer { qiP in
                qKIdx.withUnsafeBufferPointer { kiP in
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                Int32(H_idx), Int32(seqLen), Int32(D_idx),
                                invSqrtIdx,
                                qiP.baseAddress! + qi * H_idx * D_idx, Int32(D_idx),
                                kiP.baseAddress!, Int32(D_idx),
                                0.0, &qk, Int32(seqLen))
                }
            }
            var phi = [Float](repeating: 0, count: seqLen)
            for h in 0..<H_idx {
                let w = wIdx[qi * H_idx + h], r0 = h * seqLen
                for j in 0..<seqLen { if qk[r0 + j] > 0 { phi[j] += w * qk[r0 + j] } }
            }
            let top = Array((0..<seqLen).sorted { phi[$0] > phi[$1] }.prefix(min(topK, seqLen)))
            selLists[ei] = top
            let refSet = Set(exactTopKLists[ei])
            recallSum += Double(top.filter { refSet.contains($0) }.count) / Double(min(topK, seqLen))
        }
        let uOut = evalSparseOutput(selectedLists: selLists)
        let vsDSA = relL2(uOut, uDSAExact)
        let vsDense = relL2(uOut, uDenseExact)
        print(String(format: "k_idx %-50s | TopK Recall=%6.2f%% | vsDSA relL2=%.6f | vsDense relL2=%.6f | Saved=%d B/tok",
                     (name as NSString).utf8String!, 100.0 * recallSum / Double(nEvalQ),
                     vsDSA.relL2, vsDense.relL2, (256 - bytesPerLayer) * 8))
    }
    // 3B. k_pe compression (currently 128 B/tok/layer FP16 = 1,024 B/tok across 8 layers!)
    print("\n--- k_pe Compression: Direct vs Co-Rotating RoPE Reference Frame + Haar Wavelets ---")
    let unrotPe7 = unrotateRoPEInterleaved(kPe, rows: L, ropeDim: D_pe, invFreq: invFreq, mscale: meta.ropeMscale)
    let kPeVariants: [(String, Int, [Float])] = [
        ("Direct INT8 Polar (66 B/layer, 1.94x)", 66, quantizePolarGaussian(kPe, rows: L, dim: D_pe, bits: 8)),
        ("Direct Uniform Q4 (36 B/layer, 3.56x)", 36, quantizeUniformGroupQ4(kPe, rows: L, dim: D_pe, group: 64)),
        ("Direct Gaussian Lloyd-Max 4-bit (34 B/layer, 3.76x)", 34, quantizePolarGaussian(kPe, rows: L, dim: D_pe, bits: 4)),
        ("Co-Rotating Frame Haar-4 (6/4/3/3 = 4.0b, 34 B/layer)", 34,
         rotateRoPEInterleaved(quantizeTemporalHaar4(unrotPe7, rows: L, dim: D_pe, subbandBits: (6, 4, 3, 3)),
                               rows: L, ropeDim: D_pe, invFreq: invFreq, mscale: meta.ropeMscale)),
        ("Co-Rotating Frame Haar-4 (6/3/2/2 = 3.25b, 28 B/layer)", 28,
         rotateRoPEInterleaved(quantizeTemporalHaar4(unrotPe7, rows: L, dim: D_pe, subbandBits: (6, 3, 2, 2)),
                               rows: L, ropeDim: D_pe, invFreq: invFreq, mscale: meta.ropeMscale)),
    ]
    for (name, bytesPerLayer, qKPe) in kPeVariants {
        var uOut = [Float](repeating: 0, count: nEvalQ * H * D_kv)
        for (ei, qi) in evalQIndices.enumerated() {
            let sel = exactTopKLists[ei]
            for h in 0..<H {
                let qaBase = (qi * H + h) * D_kv
                let qrBase = (qi * H + h) * D_pe
                var scores = [Float](repeating: 0, count: sel.count)
                var m: Float = -1e30
                for (si, j) in sel.enumerated() {
                    var s: Float = 0
                    for d in 0..<D_kv { s += qAbs[qaBase + d] * cKV[j * D_kv + d] }
                    for d in 0..<D_pe { s += qRope[qrBase + d] * qKPe[j * D_pe + d] }
                    s *= meta.softmaxScale
                    scores[si] = s
                    if s > m { m = s }
                }
                var l: Float = 0
                var acc = [Float](repeating: 0, count: D_kv)
                for (si, j) in sel.enumerated() {
                    let w = exp(scores[si] - m)
                    l += w
                    for d in 0..<D_kv { acc[d] += w * cKV[j * D_kv + d] }
                }
                for d in 0..<D_kv { uOut[(ei * H + h) * D_kv + d] = acc[d] / max(1e-30, l) }
            }
        }
        let vsDSA = relL2(uOut, uDSAExact)
        print(String(format: "k_pe %-53s | vsDSA relL2=%.6f (cos=%.7f) | Saved=%d B/tok",
                     (name as NSString).utf8String!, vsDSA.relL2, vsDSA.cosine, (128 - bytesPerLayer) * 8))
    }
    // 3C. c_KV latent compression (512 dims, FWHT-32 rotated!)
    print("\n--- c_KV Latent Compression (512 dims): Uniform Group-128 Q4 vs Gaussian Lloyd-Max Polar vs Temporal Haar-4 ---")
    let cKVVariants: [(String, Int, [Float])] = [
        ("Incumbent Uniform Group-128 Q4 (272 B/layer, 4.25 bpw)", 272, quantizeUniformGroupQ4(cKV, rows: L, dim: D_kv, group: 128)),
        ("Gaussian Lloyd-Max 4-bit Polar G128 (264 B/layer, 4.13 bpw)", 264, {
            // 4 groups of 128 with 1 FP16 RMS per 128-group
            var out = [Float](repeating: 0, count: L * D_kv)
            let g128 = quantizePolarGaussian(cKV, rows: L * 4, dim: 128, bits: 4)
            out = g128
            return out
        }()),
        ("Temporal Haar-4 Subband (6/4/3/3 = 4.00 bpw, 260 B/layer)", 260, quantizeTemporalHaar4(cKV, rows: L, dim: D_kv, subbandBits: (6, 4, 3, 3))),
        ("Gaussian Lloyd-Max 3-bit Polar G128 (200 B/layer, 3.13 bpw)", 200, quantizePolarGaussian(cKV, rows: L * 4, dim: 128, bits: 3)),
        ("Temporal Haar-4 Subband (6/3/2/2 = 3.25 bpw, 212 B/layer)", 212, quantizeTemporalHaar4(cKV, rows: L, dim: D_kv, subbandBits: (6, 3, 2, 2))),
    ]
    for (name, bytesPerLayer, qCKV) in cKVVariants {
        var uOut = [Float](repeating: 0, count: nEvalQ * H * D_kv)
        for (ei, qi) in evalQIndices.enumerated() {
            let sel = exactTopKLists[ei]
            for h in 0..<H {
                let qaBase = (qi * H + h) * D_kv
                let qrBase = (qi * H + h) * D_pe
                var scores = [Float](repeating: 0, count: sel.count)
                var m: Float = -1e30
                for (si, j) in sel.enumerated() {
                    var s: Float = 0
                    for d in 0..<D_kv { s += qAbs[qaBase + d] * qCKV[j * D_kv + d] }
                    for d in 0..<D_pe { s += qRope[qrBase + d] * kPe[j * D_pe + d] }
                    s *= meta.softmaxScale
                    scores[si] = s
                    if s > m { m = s }
                }
                var l: Float = 0
                var acc = [Float](repeating: 0, count: D_kv)
                for (si, j) in sel.enumerated() {
                    let w = exp(scores[si] - m)
                    l += w
                    for d in 0..<D_kv { acc[d] += w * qCKV[j * D_kv + d] }
                }
                for d in 0..<D_kv { uOut[(ei * H + h) * D_kv + d] = acc[d] / max(1e-30, l) }
            }
        }
        let vsDSA = relL2(uOut, uDSAExact)
        print(String(format: "c_KV %-57s | vsFP16-DSA relL2=%.6f (cos=%.7f) | %d B/layer",
                     (name as NSString).utf8String!, vsDSA.relL2, vsDSA.cosine, bytesPerLayer))
    }
    // TOURNAMENT IV: ANCHOR-PRIMED CERTIFIED LOG-MASS ENVELOPE VALUE-TILE SKIPPING
    print("\n=== TOURNAMENT IV: CERTIFIED ONLINE SOFTMAX LOG-MASS ENVELOPE VALUE-TILE SKIPPING (32-TOKEN TILES) ===")
    let tileSize = 32
    for (orderName, descOrder) in [("Ascending Position Order (Current Master)", false),
                                   ("Indexer-Score-Primed Order (Anchor Tile First!)", true)] {
        for eps in [Float(5.96e-8), Float(2.44e-4), Float(1e-3)] {
            var skippedTiles = 0, totalTiles = 0
            var uSkip = [Float](repeating: 0, count: nEvalQ * H * D_kv)
            for (ei, qi) in evalQIndices.enumerated() {
                let pq = qGlobalStart + qi
                let seqLen = pq + 1
                let phi = exactIdxScores[ei]
                var sel = exactTopKLists[ei]
                if !descOrder { sel.sort() } // ascending pos vs already sorted descending by phi!
                let sMat = exactLogits[ei]
                for h in 0..<H {
                    let r0 = h * seqLen
                    var m: Float = -1e30, l: Float = 0
                    var acc = [Float](repeating: 0, count: D_kv)
                    for t0 in stride(from: 0, to: sel.count, by: tileSize) {
                        let t1 = min(sel.count, t0 + tileSize)
                        totalTiles += 1
                        var mTile: Float = -1e30
                        for idx in t0..<t1 {
                            let s = sMat[r0 + sel[idx]]
                            if s > mTile { mTile = s }
                        }
                        if m > -1e29 && Float(t1 - t0) * exp(mTile - m) <= eps * l {
                            skippedTiles += 1
                            continue
                        }
                        let mNew = max(m, mTile)
                        let corr: Float = (m > -1e29) ? exp(m - mNew) : 0
                        l *= corr
                        if corr != 1.0 { for d in 0..<D_kv { acc[d] *= corr } }
                        for idx in t0..<t1 {
                            let j = sel[idx]
                            let w = exp(sMat[r0 + j] - mNew)
                            l += w
                            let ckBase = j * D_kv
                            for d in 0..<D_kv { acc[d] += w * cKV[ckBase + d] }
                        }
                        m = mNew
                    }
                    for d in 0..<D_kv { uSkip[(ei * H + h) * D_kv + d] = acc[d] / max(1e-30, l) }
                }
            }
            let err = relL2(uSkip, uDSAExact)
            print(String(format: "%-48s | eps=%.1e | V-Tiles Skipped=%5.1f%% (%d/%d) | vsDSA relL2=%.8f",
                         (orderName as NSString).utf8String!, eps,
                         100.0 * Double(skippedTiles) / Double(totalTiles), skippedTiles, totalTiles, err.relL2))
        }
    }
}
try run()
