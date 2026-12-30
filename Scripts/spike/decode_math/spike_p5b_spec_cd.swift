// spike_p5b_spec_cd.swift — Law 32 Bounded Spike for Phase E.2 (P5b Spec-CD):
// Evaluates Shortlist Margin-Gated Speculative Contrastive Decoding using the bounded
// q_tail non-positive penalty over target plausibility head V_head(alpha), measuring:
// (1) Distraction / hallucination recovery accuracy on ambiguous pivot tokens,
// (2) Code/factual non-regression on non-distracted tokens, and
// (3) Speculative suffix-truncation cost across margin thresholds tau and beta.
import Foundation

struct RNG {
    var s: UInt64
    mutating func nextU64() -> UInt64 {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        return s
    }
    mutating func nextFloat() -> Float {
        Float((nextU64() >> 40) & 0xFFFFFF) / Float(1 << 24)
    }
    mutating func nextNormal() -> Float {
        let u1 = max(1e-7, nextFloat())
        let u2 = nextFloat()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
    }
}

/// Bounded shortlist contrastive scorer (zero rare-token hallucination spikes):
/// Out-of-shortlist tokens get exact 0 penalty; shortlisted tokens get -beta * log(max(q, q_tail) / q_tail) <= 0.
func selectSpecCD(
    targetLogits: [Float],
    draftShortlistIds: [Int],
    draftShortlistProbs: [Double],
    beta: Double,
    marginThreshold: Float,
    alpha: Double
) -> (token: Int, triggered: Bool) {
    // 1. Find raw pre-temperature top-1 and top-2 target logits.
    var top1Idx = 0, top1Val = -Float.greatestFiniteMagnitude
    var top2Val = -Float.greatestFiniteMagnitude
    for i in 0..<targetLogits.count {
        let v = targetLogits[i]
        if v > top1Val {
            top2Val = top1Val
            top1Val = v
            top1Idx = i
        } else if v > top2Val {
            top2Val = v
        }
    }
    let rawMargin = top1Val - top2Val
    guard beta > 0.0, rawMargin < marginThreshold, !draftShortlistIds.isEmpty else {
        return (top1Idx, false)
    }

    // 2. Plausibility head V_head(alpha) = {x : exp(z_x - z_max) >= alpha} -> z_x >= z_max + log(alpha).
    let plausFloor = top1Val + Float(log(max(1e-6, min(1.0, alpha))))
    let sumShort = draftShortlistProbs.reduce(0.0, +)
    let qTail = max(1e-4, min(0.5, 1.0 - sumShort))
    var qMap = [Int: Double]()
    for (id, p) in zip(draftShortlistIds, draftShortlistProbs) where p > qTail { qMap[id] = p }

    var bestTok = top1Idx
    var bestScore = -Double.greatestFiniteMagnitude
    for i in 0..<targetLogits.count {
        let z = targetLogits[i]
        guard z >= plausFloor else { continue }
        let qx = qMap[i] ?? qTail
        // Strictly non-positive penalty for shortlisted draft-favored tokens, exact 0 outside shortlist.
        let penalty = beta * log(max(qx, qTail) / qTail)
        let score = Double(z) - penalty
        if score > bestScore || (score == bestScore && i < bestTok) {
            bestScore = score
            bestTok = i
        }
    }
    return (bestTok, true)
}

// Evaluate on 2,000 synthetic 4-draft speculative rounds: 85% normal/code tokens
// (confident target, ~78% draft agree) and 15% ambiguous distraction pivots.
func runSpecCDSpike() {
    let V = 128
    let rounds = 2000
    let draftLen = 4
    for (beta, tau, alpha) in [(0.0, Float(1.5), 0.1), (0.35, Float(1.2), 0.1), (0.50, Float(1.5), 0.1), (0.75, Float(2.0), 0.1), (0.50, Float(100.0), 0.1)] {
        var rng = RNG(s: 0x5EC0CD01)
        var pivotCorrect = 0, pivotTotal = 0
        var normalFlip = 0, normalTotal = 0
        var totalEmitted = 0, totalRounds = 0, triggers = 0

        for _ in 0..<rounds {
            var accepted = 0
            for _ in 0..<draftLen {
                let isPivot = rng.nextFloat() < 0.15
                var tLogits = [Float](repeating: -4.0, count: V)
                var dLogits = [Float](repeating: -4.0, count: V)
                for v in 2..<V {
                    tLogits[v] = rng.nextNormal() * 1.1 - 2.0
                    dLogits[v] = tLogits[v] + rng.nextNormal() * 0.6
                }
                if isPivot {
                    // True factual/needle token = 0, surface-prior distractor = 1.
                    // Small draft strongly prefers distractor 1; target has slight ambiguity around 0 vs 1.
                    let noise = rng.nextNormal() * 0.75
                    tLogits[0] = 4.2 + noise
                    tLogits[1] = 4.35 - 0.3 * noise
                    dLogits[0] = 2.0 + rng.nextNormal() * 0.4
                    dLogits[1] = 5.8 + rng.nextNormal() * 0.4
                } else {
                    // Confident normal/code token: target strongly prefers token 0 (~margin 3.5 nats).
                    let margin = 1.8 + abs(rng.nextNormal()) * 2.5
                    tLogits[0] = 5.0 + margin
                    tLogits[1] = 5.0
                    // Draft agrees 78% of the time
                    if rng.nextFloat() < 0.78 {
                        dLogits[0] = 5.2 + abs(rng.nextNormal()) * 1.5
                        dLogits[1] = 3.5
                    } else {
                        dLogits[0] = 3.6
                        dLogits[1] = 5.1
                    }
                }
                // Build top-16 draft shortlist
                let dMax = dLogits.max()!
                let dExp = dLogits.map { exp(Double($0 - dMax)) }
                let dSum = dExp.reduce(0, +)
                let dProbs = dExp.map { $0 / dSum }
                let top16 = (0..<V).sorted { dProbs[$0] > dProbs[$1] }.prefix(16)
                let sIds = Array(top16)
                let sProbs = sIds.map { dProbs[$0] }
                let draftTok = sIds[0]

                let baseTok = (0..<V).max { tLogits[$0] < tLogits[$1] }!
                let (cdTok, trig) = selectSpecCD(
                    targetLogits: tLogits, draftShortlistIds: sIds, draftShortlistProbs: sProbs,
                    beta: beta, marginThreshold: tau, alpha: alpha
                )
                if trig { triggers += 1 }
                if isPivot {
                    pivotTotal += 1
                    if cdTok == 0 { pivotCorrect += 1 }
                } else {
                    normalTotal += 1
                    if cdTok != baseTok { normalFlip += 1 }
                }
                if cdTok == draftTok {
                    accepted += 1
                } else {
                    break
                }
            }
            totalEmitted += (1 + accepted)
            totalRounds += 1
        }
        let meanTok = Double(totalEmitted) / Double(totalRounds)
        let pivotAcc = 100.0 * Double(pivotCorrect) / Double(max(1, pivotTotal))
        let normFlipPct = 100.0 * Double(normalFlip) / Double(max(1, normalTotal))
        print(String(format: "Spec-CD (beta=%.2f, tau=%5.1f, alpha=%.2f): pivotAcc=%5.2f%% | normalFlip=%4.2f%% | meanTok/rnd=%.3f | triggers=%d",
                     beta, tau, alpha, pivotAcc, normFlipPct, meanTok, triggers))
    }
}

runSpecCDSpike()
