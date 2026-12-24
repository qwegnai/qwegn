// QWMM+DeepSeekV41.swift — Delimited raster ViT grid planning and patch slab construction
// matching `inference/image_processor.py` (plan_image_grid, safe_resize, solve_resize_ratio).
import Accelerate
import Foundation
import QWVision

/// Planned pixel/patch/LLM grid dimensions for delimited-token ViT models.
public struct QWDelimitedImagePlan: Sendable, Equatable {
    public let bestHeight: Int
    public let bestWidth: Int
    public let nVitH: Int
    public let nVitW: Int
    public let nLlmH: Int
    public let nLlmW: Int
    public let useDirectResize: Bool
    public let grid: QWVisionGrid

    public var totalTokens: Int { nLlmH * (nLlmW + 1) + 2 }
}

private func delimitedLlmGrid(bestH: Int, bestW: Int, patch: Int, merge: Int) -> (h: Int, w: Int) {
    let vh = bestH / patch
    let vw = bestW / patch
    return ((vh + merge - 1) / merge, (vw + merge - 1) / merge)
}

private func delimitedTokenCount(nLlmH: Int, nLlmW: Int) -> Int {
    nLlmH * (nLlmW + 1) + 2
}

private func solveDelimitedResizeRatio(
    height: Int, width: Int, patch: Int, merge: Int, maxTokens: Int
) -> (h: Int, w: Int) {
    let r = Double(height) / Double(max(1, width))
    let maxWFloat = (Double(maxTokens - 2) / r + 0.25).squareRoot() - 0.5
    let maxHFloat = maxWFloat * r
    let cell = patch * merge
    if maxWFloat < 1.0 {
        return (max(1, (maxTokens - 2) / 2) * cell, cell)
    }
    if maxHFloat < 1.0 {
        return (cell, max(1, maxTokens - 3) * cell)
    }
    let beta = min(
        maxWFloat.rounded(.down) * Double(cell) / Double(width),
        maxHFloat.rounded(.down) * Double(cell) / Double(height)
    )
    let bestH = max(patch, Int((Double(height) * beta / Double(patch)).rounded(.down)) * patch)
    let bestW = max(patch, Int((Double(width) * beta / Double(patch)).rounded(.down)) * patch)
    return (bestH, bestW)
}

/// Pure-function port of `inference/image_processor.py:plan_image_grid` + `safe_resize`.
public func qwPlanDelimitedImageGrid(
    width origWidth: Int,
    height origHeight: Int,
    spec: QWMMSpec
) throws -> QWDelimitedImagePlan {
    guard origWidth > 0, origHeight > 0 else {
        throw QWGridError.pixelDimensions(expectedH: 1, expectedW: 1, actualH: origHeight, actualW: origWidth)
    }
    let p = max(1, spec.patch)
    let merge = max(1, spec.merge)
    let maxTokens = max(4, spec.maxImageTokens ?? 1500)
    var w = origWidth
    var h = origHeight
    if let maxRatio = spec.maxWhRatio, Double(w) > Double(h) * maxRatio {
        w = Int(Double(h) * maxRatio)
    }
    let minPix = spec.minPixels
    if minPix > 0 && w * h < minPix {
        let ratio = (Double(minPix) / Double(w * h)).squareRoot()
        w = max(1, Int(Double(w) * ratio))
        h = max(1, Int(Double(h) * ratio))
    }
    var bestW = ((w + p - 1) / p) * p
    var bestH = ((h + p - 1) / p) * p
    var (lh, lw) = delimitedLlmGrid(bestH: bestH, bestW: bestW, patch: p, merge: merge)
    if delimitedTokenCount(nLlmH: lh, nLlmW: lw) > maxTokens {
        (bestH, bestW) = solveDelimitedResizeRatio(height: h, width: w, patch: p, merge: merge, maxTokens: maxTokens)
        (lh, lw) = delimitedLlmGrid(bestH: bestH, bestW: bestW, patch: p, merge: merge)
    }
    let vh = bestH / p
    let vw = bestW / p
    let grid = try QWVisionGrid(t: 1, h: vh, w: vw, spec: spec)
    let useDirectResize = spec.maxWhRatio.map { Double(origWidth) >= $0 * Double(origHeight) } ?? false
    return QWDelimitedImagePlan(
        bestHeight: bestH, bestWidth: bestW, nVitH: vh, nVitW: vw,
        nLlmH: lh, nLlmW: lw, useDirectResize: useDirectResize, grid: grid
    )
}

/// Raster-order `(h, w)` 2D RoPE positions matching `inference/vision.py:get_vision_cos_sin`.
public func qwDelimitedRasterRopePositions(grid: QWVisionGrid) -> [Int32] {
    var out: [Int32] = []
    out.reserveCapacity(grid.patches * 2)
    for _ in 0..<grid.t {
        for r in 0..<grid.h {
            for c in 0..<grid.w {
                out.append(Int32(r))
                out.append(Int32(c))
            }
        }
    }
    return out
}

/// Raster-order `[nPatch, 3, p, p]` patch slab from normalized HWC RGB floats.
public func qwBuildDelimitedPatchSlab(
    normalizedRGB: [Float], height: Int, width: Int, grid: QWVisionGrid
) throws -> [Float] {
    let p = grid.spec.patch
    let expH = grid.h * p, expW = grid.w * p
    guard grid.t == 1, height == expH, width == expW else {
        throw QWGridError.pixelDimensions(expectedH: expH, expectedW: expW, actualH: height, actualW: width)
    }
    guard normalizedRGB.count == height * width * 3 else {
        throw QWGridError.bufferLength(expected: height * width * 3, actual: normalizedRGB.count)
    }
    let patchArea = p * p
    let patchCh = 3 * patchArea
    var out = [Float](repeating: 0, count: grid.patches * patchCh)
    for py in 0..<grid.h {
        for px in 0..<grid.w {
            let dstPatch = (py * grid.w + px) * patchCh
            for sr in 0..<p {
                let y = py * p + sr
                for sc in 0..<p {
                    let x = px * p + sc
                    let srcIdx = (y * width + x) * 3
                    let pixOff = sr * p + sc
                    out[dstPatch + pixOff] = normalizedRGB[srcIdx]
                    out[dstPatch + patchArea + pixOff] = normalizedRGB[srcIdx + 1]
                    out[dstPatch + 2 * patchArea + pixOff] = normalizedRGB[srcIdx + 2]
                }
            }
        }
    }
    return out
}

/// Raster-order `[nPatch, 3, p, p]` patch slab from UInt8 RGB pixels with per-channel `(x/255 - mean)/std`.
public func qwBuildDelimitedPatchSlab(
    imageRGB: [UInt8], height: Int, width: Int, grid: QWVisionGrid
) throws -> [Float] {
    let p = grid.spec.patch
    let expH = grid.h * p, expW = grid.w * p
    guard grid.t == 1, height == expH, width == expW else {
        throw QWGridError.pixelDimensions(expectedH: expH, expectedW: expW, actualH: height, actualW: width)
    }
    guard imageRGB.count == height * width * 3 else {
        throw QWGridError.bufferLength(expected: height * width * 3, actual: imageRGB.count)
    }
    let mean = grid.spec.imageMean
    let std = grid.spec.imageStd
    let invStd0 = 1.0 / max(1e-6, std[0]), invStd1 = 1.0 / max(1e-6, std[1]), invStd2 = 1.0 / max(1e-6, std[2])
    let m0 = mean[0], m1 = mean[1], m2 = mean[2]
    let inv255: Float = 1.0 / 255.0
    let patchArea = p * p
    let patchCh = 3 * patchArea
    var out = [Float](repeating: 0, count: grid.patches * patchCh)
    for py in 0..<grid.h {
        for px in 0..<grid.w {
            let dstPatch = (py * grid.w + px) * patchCh
            for sr in 0..<p {
                let y = py * p + sr
                for sc in 0..<p {
                    let x = px * p + sc
                    let srcIdx = (y * width + x) * 3
                    let pixOff = sr * p + sc
                    out[dstPatch + pixOff] = (Float(imageRGB[srcIdx]) * inv255 - m0) * invStd0
                    out[dstPatch + patchArea + pixOff] = (Float(imageRGB[srcIdx + 1]) * inv255 - m1) * invStd1
                    out[dstPatch + 2 * patchArea + pixOff] = (Float(imageRGB[srcIdx + 2]) * inv255 - m2) * invStd2
                }
            }
        }
    }
    return out
}
