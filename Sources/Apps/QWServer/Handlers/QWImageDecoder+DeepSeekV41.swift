// QWImageDecoder+DeepSeekV41.swift — Delimited ViT image resize / centered (127,127,127) pad preprocessing.
import CoreGraphics
import Foundation
import ImageIO
import QWMM

extension QWImageDecoder {
    public static func prepareDelimitedImagePatches(
        urlOrDataUri: String,
        policy: QWImageDecodePolicy = .serverDefault,
        spec: QWMMSpec
    ) throws -> (patches: [Float], grid: QWVisionGrid) {
        let data = try resolveSourceData(urlOrDataUri: urlOrDataUri, policy: policy)
        return try prepareDelimitedImagePatchesData(data, policy: policy, spec: spec)
    }

    static func prepareDelimitedImagePatchesAsync(
        urlOrDataUri: String,
        policy: QWImageDecodePolicy = .serverDefault,
        spec: QWMMSpec
    ) async throws -> (patches: [Float], grid: QWVisionGrid) {
        let data = try await resolveSourceDataAsync(urlOrDataUri: urlOrDataUri, policy: policy)
        return try await runOffCooperativePool {
            try prepareDelimitedImagePatchesData(data, policy: policy, spec: spec)
        }
    }

    public static func prepareDelimitedImagePatchesData(
        _ data: Data,
        policy: QWImageDecodePolicy = .serverDefault,
        spec: QWMMSpec
    ) throws -> (patches: [Float], grid: QWVisionGrid) {
        let (source, orientedW, orientedH, orientation) = try inspectSource(data: data, policy: policy)
        let plan = try qwPlanDelimitedImageGrid(width: orientedW, height: orientedH, spec: spec)
        guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw QWImageDecoderError.imageDecodeFailed("CGImageSourceCreateImageAtIndex failed")
        }
        let canvas: DecodedImage
        if plan.useDirectResize {
            canvas = try renderRGB(
                cgImage: cgImage,
                targetWidth: plan.bestWidth,
                targetHeight: plan.bestHeight,
                orientation: orientation
            )
        } else {
            let scale = min(
                Double(plan.bestWidth) / Double(max(1, orientedW)),
                Double(plan.bestHeight) / Double(max(1, orientedH))
            )
            let fitW = max(1, min(plan.bestWidth, Int((Double(orientedW) * scale).rounded())))
            let fitH = max(1, min(plan.bestHeight, Int((Double(orientedH) * scale).rounded())))
            let fitted = try renderRGB(
                cgImage: cgImage,
                targetWidth: fitW,
                targetHeight: fitH,
                orientation: orientation
            )
            canvas = padCenteredGray127(
                fitted, targetWidth: plan.bestWidth, targetHeight: plan.bestHeight
            )
        }
        let patches = try qwBuildPatchSlab(
            imageRGB: canvas.rgb, height: canvas.height, width: canvas.width, grid: plan.grid
        )
        return (patches, plan.grid)
    }

    /// Mirrors `PIL.ImageOps.pad(image, (targetWidth, targetHeight), color=(127, 127, 127))`.
    private static func padCenteredGray127(
        _ src: DecodedImage, targetWidth: Int, targetHeight: Int
    ) -> DecodedImage {
        if src.width == targetWidth && src.height == targetHeight { return src }
        var dst = [UInt8](repeating: 127, count: targetWidth * targetHeight * 3)
        let offX = max(0, (targetWidth - src.width) / 2)
        let offY = max(0, (targetHeight - src.height) / 2)
        let copyW = min(src.width, targetWidth - offX)
        let copyH = min(src.height, targetHeight - offY)
        let rowBytes = copyW * 3
        src.rgb.withUnsafeBufferPointer { sBuf in
            dst.withUnsafeMutableBufferPointer { dBuf in
                guard let sBase = sBuf.baseAddress, let dBase = dBuf.baseAddress else { return }
                for y in 0..<copyH {
                    let sRow = sBase.advanced(by: y * src.width * 3)
                    let dRow = dBase.advanced(by: ((offY + y) * targetWidth + offX) * 3)
                    UnsafeMutableRawPointer(dRow).copyMemory(from: UnsafeRawPointer(sRow), byteCount: rowBytes)
                }
            }
        }
        return DecodedImage(rgb: dst, width: targetWidth, height: targetHeight)
    }
}
