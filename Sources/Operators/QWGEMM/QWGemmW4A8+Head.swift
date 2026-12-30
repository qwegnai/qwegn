// QWGemmW4A8+Head.swift — W4A8/W8A8 Stage-1 vocabulary head argmax encoder.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWGemmW4A8 {
    public static func headArgmaxSlots(vocabN: Int, rows: Int = 1, useNAX: Bool, useSG: Bool = false) -> Int {
        (useNAX || useSG || rows <= directA16MaxRows(useNAX: useNAX)) ? ((vocabN + 63) / 64) : ((vocabN + 127) / 128)
    }

    public static func encodeHeadStage1Argmax(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        weight: QWWeightView,
        x: QWTensorValue,
        y: QWTensorValue?,
        keysHi: QWTensorValue,
        keysLo: QWTensorValue,
        dummyY: QWTensorValue,
        rows: Int,
        vocabN: Int,
        logitScale: Float = 1.0,
        softcap: Float = 0.0,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws -> Int {
        let k = weight.k
        let grp = weight.groupSize
        guard weight.isInt8NAX, (1...16).contains(rows), vocabN > 0, vocabN <= weight.n,
              k > 0, k % grp == 0,
              (x.shape.dtype == .f16 || x.shape.dtype == .f32),
              let pfx = formatPrefix(bits: weight.bits) else {
            throw QWGemmError.badWeights("\(weight.formatName) head argmax shape/dtype mismatch")
        }
        let tag = try groupTag(grp)
        let useNAX = hal.caps.isMetal4TensorCapable
        let useDirectA16 = rows <= directA16MaxRows(useNAX: useNAX)
        let useSGHead = !useNAX && !useDirectA16 && hal.caps.supportsSimdgroupMMA
        let slots = headArgmaxSlots(vocabN: vocabN, rows: rows, useNAX: useNAX, useSG: useSGHead)
        guard keysHi.shape.elementCount >= rows * slots,
              keysLo.shape.elementCount >= rows * slots else {
            throw QWGemmError.badWeights("\(weight.formatName) head keysHi/keysLo require >= \(rows * slots) elements")
        }
        let directBias: Bool? = (weight.isRotated != hal.weightBasis.rotatesActivations) ? weight.isRotated : nil
        if useDirectA16 {
            let useM4 = rows >= 2
            guard let kernel = headA16ArgmaxKernelName(group: grp, bits: weight.bits, m4: useM4) else {
                throw QWGemmError.badWeights("Unsupported W\(weight.bits)A16 head groupSize \(grp)")
            }
            let pso = try hal.pipeline(kernel, tile16DirectBias: directBias)
            enc.setComputePipelineState(pso)
            weight.blocks.bind(enc, index: 0)
            x.bind(enc, index: 1)
            (y ?? dummyY).bind(enc, index: 2)
            keysHi.bind(enc, index: 3)
            keysLo.bind(enc, index: 4)
            let inF32: UInt32 = (x.shape.dtype == .f32) ? 0x200 : 0
            var params = A16Params(
                m: UInt32(rows), n: UInt32(vocabN), k: UInt32(k),
                xStride: UInt32(k), yStride: UInt32(slots),
                flags: (y != nil ? 1 : 0) | inF32, scale: 1.0,
                logitScale: logitScale, softcap: softcap
            )
            enc.setBytes(&params, length: MemoryLayout<A16Params>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: slots, height: useM4 ? ((rows + 3) / 4) : rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return slots
        }
        let scratch = try resolveScratch(hal: hal, explicit: explicitScratch, rows: rows, k: k)
        try encodeQuantA8(
            enc, hal: hal, x: x, xByteOffset: 0,
            rows: rows, k: k, group: grp, xStride: k, scratch: scratch
        )

        let headKernel: String
        if useNAX {
            headKernel = "qwg_head_\(pfx)_\(tag)_nax_argmax"
        } else if useSGHead, let sgHead = headSGArgmaxKernelName(group: grp, bits: weight.bits) {
            headKernel = sgHead
        } else {
            headKernel = "qwg_head_\(pfx)_\(tag)_argmax"
        }
        let pso = try hal.pipeline(headKernel, tile16DirectBias: directBias)
        enc.setComputePipelineState(pso)
        weight.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 3)
        (y ?? dummyY).bind(enc, index: 4)
        keysHi.bind(enc, index: 5)
        keysLo.bind(enc, index: 6)
        var params = Params(
            m: UInt32(rows),
            n: UInt32(vocabN),
            k: UInt32(k),
            yStride: UInt32(slots),
            flags: y != nil ? 1 : 0,
            scale: 1.0,
            logitScale: logitScale,
            softcap: softcap
        )
        enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 7)
        if useNAX {
            enc.dispatchThreadgroups(
                MTLSize(width: slots, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useSGHead {
            enc.dispatchThreadgroups(
                MTLSize(width: slots, height: (rows + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            enc.dispatchThreadgroups(
                MTLSize(width: slots, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }
        return slots
    }
}
