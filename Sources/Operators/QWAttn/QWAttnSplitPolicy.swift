// QWAttnSplitPolicy.swift — Wave-aligned Split-KV heuristics across attention operators.
import Foundation

public enum QWAttnSplitPolicy {
    public static func gcd(_ a: Int, _ b: Int) -> Int {
        var x = abs(a), y = abs(b)
        while y != 0 {
            let r = x % y
            x = y
            y = r
        }
        return max(1, x)
    }

    /// Wave-aligned split stride so `totalTGs` distributes evenly across `cores` GPU cores.
    public static func waveAlignedStep(cores: Int, groups: Int) -> Int {
        let c = max(1, cores)
        let g = max(1, groups)
        return c / gcd(c, g)
    }

    public static func denseDecodeSplits(
        keys: Int,
        kvHeads: Int,
        gpuCores: Int = 40,
        tokensPerSplit: Int = 256,
        maxSplits: Int = 64,
        maxLongContextSplits: Int = 256
    ) -> Int {
        guard keys > 0 else { return 8 }
        let tps = max(1, tokensPerSplit)
        let heads = max(1, kvHeads)
        let cores = max(1, gpuCores)
        let cap = keys > 262_144 ? maxLongContextSplits : maxSplits
        let raw = keys > 262_144
            ? min(cap, max(64, (keys + 4095) / 4096))
            : max(8, min(cap, (keys + tps - 1) / tps))
        let tgs = heads * raw
        let wFloor = tgs / cores
        let rem = tgs % cores
        if rem == 0 { return raw }

        func waveEfficiency(_ s: Int) -> Double {
            let totalTGs = heads * s
            let waves = (totalTGs + cores - 1) / cores
            return Double(totalTGs) / Double(waves * cores)
        }

        if wFloor == 0 {
            let sWave = min(cap, cores / heads)
            let target = min(sWave, keys / 64)
            if target > raw && waveEfficiency(target) > waveEfficiency(raw) {
                return target
            }
            return raw
        }

        let sDown = max(1, (wFloor * cores) / heads)
        let sUp = min(cap, ((wFloor + 1) * cores) / heads)
        let minDown = max(8, (raw * 3 + 3) / 4)
        if rem * 2 <= cores && sDown >= minDown && waveEfficiency(sDown) > waveEfficiency(raw) {
            return sDown
        }
        if sUp > raw && waveEfficiency(sUp) > waveEfficiency(raw) {
            return sUp
        }
        if sDown >= minDown && waveEfficiency(sDown) > waveEfficiency(raw) {
            return sDown
        }
        return raw
    }

    public static func sinkRelSplits(
        keys: Int,
        kvHeads: Int,
        batchTokens: Int = 1,
        slidingWindow: Int = 0,
        gpuCores: Int = 40,
        tokensPerSplit: Int = 256,
        maxSplits: Int = 64,
        gqa: Int? = nil
    ) -> Int {
        guard keys > 0 else { return 1 }
        let activeKeys = slidingWindow > 0 ? min(keys, slidingWindow) : keys
        let minActive = slidingWindow > 0 ? 128 : 256
        if activeKeys <= minActive { return 1 }
        let tgZ = (batchTokens >= 2) ? ((batchTokens + 15) / 16) : max(1, batchTokens)
        let gChunks = (batchTokens >= 2) ? max(1, ((gqa ?? 4) + 3) / 4) : 1
        let groups = max(1, kvHeads * tgZ * gChunks)
        let effTps = (batchTokens >= 2) ? max(tokensPerSplit, 1024) : max(tokensPerSplit, 512)
        let raw = max(2, min(maxSplits, (activeKeys + effTps - 1) / effTps))
        let step = waveAlignedStep(cores: gpuCores, groups: groups)
        let aligned = ((raw + step - 1) / step) * step
        let candidate = (aligned <= maxSplits)
            ? aligned
            : (step <= maxSplits ? (maxSplits / step) * step : raw)
        return max(1, min(maxSplits, candidate))
    }

    public static func mbsaTargetSplits(
        rows: Int,
        kvHeads: Int,
        maxKeys: Int,
        gpuCores: Int = 40
    ) -> Int {
        let r = max(1, rows)
        let kvh = max(1, kvHeads)
        let cap = r == 1 ? 64 : 32
        let raw = r == 1
            ? min(cap, max(8, (maxKeys + 191) / 192))
            : min(cap, max(4, 32 / r))
        guard gpuCores > 0 else { return raw }
        let activeGroups = r * kvh
        let step = waveAlignedStep(cores: gpuCores, groups: activeGroups)
        guard step <= cap else { return raw }
        let aligned = (raw / step) * step
        if aligned >= 1 {
            return min(cap, aligned)
        }
        return step * 64 <= maxKeys ? min(cap, step) : raw
    }

    public static func qsaNAXSplits(
        rows: Int,
        kvHeads: Int,
        pos0: Int,
        maxSplits: Int = 32,
        gpuCores: Int = 40,
        hasQSA: Bool = true
    ) -> Int {
        let clampedMax = max(1, maxSplits)
        let activeKeys = hasQSA ? min(2051, max(1, pos0 + rows)) : max(1, pos0 + rows)
        let rawSplits = min(clampedMax, max(1, (activeKeys + 95) / 96))
        let baseTGs = max(1, rows * max(1, kvHeads))
        let targetCapTGs = min(rawSplits * baseTGs, 2 * max(1, gpuCores))
        if targetCapTGs <= gpuCores {
            return max(1, min(clampedMax, rawSplits))
        }
        let waves = max(1, targetCapTGs / max(1, gpuCores))
        let alignedSplits = max(1, (waves * max(1, gpuCores)) / baseTGs)
        return min(clampedMax, min(rawSplits, alignedSplits))
    }

    /// Default HCA Split-KV splits scaled by GPU core tier (`4` Base, `8` Pro/Max, `16` Ultra).
    public static func hcaDefaultSplits(gpuCores: Int) -> Int {
        if gpuCores >= 56 { return 16 }
        if gpuCores >= 13 { return 8 }
        return 4
    }

    /// Wave-aligned Split-KV split count for DFlash 2 / DSpine attention (`activeKeys >= 256`).
    public static func dflashAttnSplits(
        kvHeads: Int,
        qTiles: Int,
        activeKeys: Int,
        maxSplits: Int = 16,
        gpuCores: Int = 40,
        tokensPerSplit: Int = 256
    ) -> Int {
        let cap = max(1, maxSplits)
        guard activeKeys >= 256, cap > 1 else { return 1 }
        let groups = max(1, kvHeads * max(1, qTiles))
        let cores = max(1, gpuCores)
        let tps = max(32, tokensPerSplit)
        let raw = min(cap, max(2, (activeKeys + tps - 1) / tps))
        let step = waveAlignedStep(cores: cores, groups: groups)
        let waveTarget = max(raw, min(cap, max(1, (2 * cores + groups - 1) / groups)))
        let aligned = ((waveTarget + step - 1) / step) * step
        if aligned <= cap && aligned * 64 <= activeKeys + 63 {
            return aligned
        }
        if step <= cap && step * 64 <= activeKeys + 63 {
            let maxAligned = (min(cap, max(1, activeKeys / 64)) / step) * step
            if maxAligned >= 2 { return maxAligned }
        }
        return max(1, min(cap, raw))
    }

    /// Core- and head-group-aware HCA Split-KV splits targeting at least one full GPU wave at `T=1`.
    public static func hcaDefaultSplits(gpuCores: Int, qHeads: Int, hgPerTG: Int, maxSplits: Int = 32) -> Int {
        let cores = max(1, gpuCores)
        let headGroups = max(1, (qHeads + max(1, hgPerTG) - 1) / max(1, hgPerTG))
        let target = (cores + headGroups - 1) / headGroups
        return max(1, min(maxSplits, max(hcaDefaultSplits(gpuCores: cores), target)))
    }
}
