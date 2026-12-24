// QWWideResidualForward+GDP.swift — Gated DeltaProduct (GDP) conv1d + register-resident recurrence + o_proj.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM

extension QWWideResidualForward {
    private struct QWGDPConvParams {
        var T: UInt32
        var convC: UInt32
        var qkvGateStride: UInt32
        var convK: UInt32
        var saveSnapshots: UInt32
    }

    private struct QWGDPParams {
        var T: UInt32
        var nQKHeads: UInt32
        var nVHeads: UInt32
        var qkDim: UInt32
        var vDim: UInt32
        var nH: UInt32
        var qkvDim: UInt32
        var qkvGateStride: UInt32
        var decayBetaStride: UInt32
        var decayOffset: UInt32
        var outFlags: UInt32
        var saveSnapshots: UInt32
        var qScale: Float
        var rmsEps: Float
        var decayLowerBound: Float
    }

    private struct QWGDPWYParams {
        var T: UInt32
        var nQKHeads: UInt32
        var nVHeads: UInt32
        var qkDim: UInt32
        var vDim: UInt32
        var nH: UInt32
        var qkvDim: UInt32
        var decayBetaStride: UInt32
        var decayOffset: UInt32
        var numChunks: UInt32
        var qScale: Float
        var decayLowerBound: Float
    }

    func encodeGDP(
        cb: any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder,
        weight: QWWideResidualWeights.GDPW,
        slotIndex: Int,
        t: Int,
        updateState: Bool,
        saveSnapshots: Bool
    ) throws {
        guard let gdp = session.gdpConfig else {
            throw QWWideResidualError.missingConfig("GDPConfig")
        }
        profiler?.switchStage("gdp_proj", cb: cb, enc: &enc, hal: hal)
        let qkvC = gdp.qkvChannels
        let zC = gdp.zChannels
        let qkvGateStride = qkvC + zC
        let dbStride = gdp.nVHeads + gdp.nVHeads * gdp.numHouseholder

        try encodeLinear(
            enc, weight: weight.wqkvGate,
            xRotF16: session.normRotABuf, xRawBF16: session.normRawABuf,
            yBF16: session.gdpProjBuf, m: t
        )
        try QWGemmFP.encodeBF16(
            enc, hal: hal, weight: weight.wDecayBeta,
            x: QWFPBufferSlice(buffer: session.normRawABuf, offset: 0, bytes: t * session.descriptor.hidden * 2),
            y: QWFPBufferSlice(buffer: session.gdpDecayBetaBuf, offset: 0, bytes: t * dbStride * 2),
            m: t, inDtype: .bf16, outDtype: .bf16, minNaxRows: 17
        )
        enc.memoryBarrier(scope: .buffers)
        profiler?.switchStage("gdp_conv_recur", cb: cb, enc: &enc, hal: hal)

        let convState = session.primarySlot.convStates[slotIndex]
        let gdpState = session.primarySlot.gdpStates[slotIndex]
        let canSnap = saveSnapshots && updateState
            && session.primarySlot.stepGdpSnapBuf != nil
            && session.primarySlot.stepConvSnapBuf != nil
        let convSnapBuf = canSnap ? session.primarySlot.stepConvSnapBuf! : convState
        let convSnapOff = canSnap ? (slotIndex * session.primarySlot.maxVerifySnapSteps * session.primarySlot.convStateBytesPerLayer) : 0
        let gdpSnapBuf = canSnap ? session.primarySlot.stepGdpSnapBuf! : gdpState
        let gdpSnapOff = canSnap ? (slotIndex * session.primarySlot.maxVerifySnapSteps * session.primarySlot.gdpStateBytesPerLayer) : 0

        var cp = QWGDPConvParams(
            T: UInt32(t), convC: UInt32(qkvC), qkvGateStride: UInt32(qkvGateStride),
            convK: UInt32(gdp.convKernelSize), saveSnapshots: canSnap ? 1 : 0
        )
        let convTG = MTLSize(width: (qkvC + 255) / 256, height: 1, depth: 1)
        if t <= 8 || canSnap {
            enc.setComputePipelineState(pGDPConvDecode)
            enc.setBuffer(session.gdpProjBuf, offset: 0, index: 0)
            enc.setBuffer(weight.convW.buffer, offset: weight.convW.offset, index: 1)
            enc.setBuffer(convState, offset: 0, index: 2)
            enc.setBuffer(session.gdpConvOutBuf, offset: 0, index: 3)
            enc.setBytes(&cp, length: MemoryLayout<QWGDPConvParams>.stride, index: 4)
            enc.setBuffer(convSnapBuf, offset: convSnapOff, index: 5)
            enc.dispatchThreadgroups(convTG, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pGDPConvPrefill)
            enc.setBuffer(session.gdpProjBuf, offset: 0, index: 0)
            enc.setBuffer(weight.convW.buffer, offset: weight.convW.offset, index: 1)
            enc.setBuffer(convState, offset: 0, index: 2)
            enc.setBuffer(session.gdpConvOutBuf, offset: 0, index: 3)
            enc.setBytes(&cp, length: MemoryLayout<QWGDPConvParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (qkvC + 255) / 256, height: t, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if updateState {
                enc.memoryBarrier(scope: .buffers)
                enc.setComputePipelineState(pGDPConvCommit)
                enc.setBuffer(session.gdpProjBuf, offset: 0, index: 0)
                enc.setBuffer(convState, offset: 0, index: 1)
                enc.setBytes(&cp, length: MemoryLayout<QWGDPConvParams>.stride, index: 2)
                enc.dispatchThreadgroups(convTG, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        enc.memoryBarrier(scope: .buffers)

        let oFlags: UInt32 = (weight.oProj.needsF16Input ? 1 : 0) | (weight.oProj.needsF16Input ? 0 : 2)
        var gp = QWGDPParams(
            T: UInt32(t),
            nQKHeads: UInt32(gdp.nQKHeads),
            nVHeads: UInt32(gdp.nVHeads),
            qkDim: UInt32(gdp.qkHeadDim),
            vDim: UInt32(gdp.vHeadDim),
            nH: UInt32(gdp.numHouseholder),
            qkvDim: UInt32(qkvC),
            qkvGateStride: UInt32(qkvGateStride),
            decayBetaStride: UInt32(dbStride),
            decayOffset: 0,
            outFlags: oFlags,
            saveSnapshots: canSnap ? 1 : 0,
            qScale: Float(1.0 / Double(gdp.qkHeadDim).squareRoot()),
            rmsEps: Float(session.descriptor.rmsEps),
            decayLowerBound: gdp.decayLowerBound ?? -1e30
        )
        if t >= 32,
           !canSnap,
           updateState,
           gdp.numHouseholder == 3,
           gdp.qkHeadDim == 128,
           gdp.vHeadDim == 64,
           gdp.nQKHeads == gdp.nVHeads,
           let wyU = session.gdpWyUBuf,
           let wyW = session.gdpWyWBuf,
           let wyKC = session.gdpWyKCarryBuf,
           let wyA = session.gdpWyABuf,
           let wyB = session.gdpWyBBuf,
           let wyDL = session.gdpWyDecayLBuf {
            encodeGDPWYPrefill(
                enc, weight: weight, gdp: gdp, gdpState: gdpState, gp: &gp,
                wyU: wyU, wyW: wyW, wyKC: wyKC, wyA: wyA, wyB: wyB, wyDL: wyDL,
                t: t, qkvC: qkvC, dbStride: dbStride
            )
        } else if t > 8 && !canSnap && updateState && gdp.qkHeadDim <= 128 && gdp.vHeadDim <= 256 {
            enc.setComputePipelineState(pGDPRecurrentPrefillVSplit)
            enc.setBuffer(session.gdpConvOutBuf, offset: 0, index: 0)
            enc.setBuffer(session.gdpDecayBetaBuf, offset: 0, index: 1)
            enc.setBuffer(weight.aLog.buffer, offset: weight.aLog.offset, index: 2)
            enc.setBuffer(weight.dtBias.buffer, offset: weight.dtBias.offset, index: 3)
            enc.setBuffer(gdpState, offset: 0, index: 4)
            enc.setBuffer(session.gdpRawOF32Buf, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<QWGDPParams>.stride, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: gdp.nVHeads, height: (gdp.vHeadDim + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            enc.memoryBarrier(scope: .buffers)

            let normTptg = min(256, max(32, ((gdp.vHeadDim + 31) / 32) * 32))
            enc.setComputePipelineState(pGDPGateONormFWHT32)
            enc.setBuffer(session.gdpRawOF32Buf, offset: 0, index: 0)
            enc.setBuffer(session.gdpProjBuf, offset: 0, index: 1)
            enc.setBuffer(weight.oNormW.buffer, offset: weight.oNormW.offset, index: 2)
            enc.setBuffer(session.gdpAttnOutBuf, offset: 0, index: 3)
            enc.setBuffer(session.gdpOutBuf, offset: 0, index: 4)
            enc.setBytes(&gp, length: MemoryLayout<QWGDPParams>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: gdp.nVHeads, height: t, depth: 1),
                threadsPerThreadgroup: MTLSize(width: normTptg, height: 1, depth: 1)
            )
        } else {
            enc.setComputePipelineState(pGDPRecurrent)
            enc.setBuffer(session.gdpConvOutBuf, offset: 0, index: 0)
            enc.setBuffer(session.gdpProjBuf, offset: 0, index: 1)
            enc.setBuffer(session.gdpDecayBetaBuf, offset: 0, index: 2)
            enc.setBuffer(weight.aLog.buffer, offset: weight.aLog.offset, index: 3)
            enc.setBuffer(weight.dtBias.buffer, offset: weight.dtBias.offset, index: 4)
            enc.setBuffer(weight.oNormW.buffer, offset: weight.oNormW.offset, index: 5)
            enc.setBuffer(gdpState, offset: 0, index: 6)
            enc.setBuffer(session.gdpAttnOutBuf, offset: 0, index: 7)
            enc.setBuffer(session.gdpOutBuf, offset: 0, index: 8)
            enc.setBytes(&gp, length: MemoryLayout<QWGDPParams>.stride, index: 9)
            enc.setBuffer(gdpSnapBuf, offset: gdpSnapOff, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: gdp.nVHeads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.memoryBarrier(scope: .buffers)
        profiler?.switchStage("gdp_oproj", cb: cb, enc: &enc, hal: hal)

        try encodeLinear(
            enc, weight: weight.oProj,
            xRotF16: session.gdpAttnOutBuf, xRawBF16: session.gdpOutBuf,
            yBF16: session.updABuf, m: t
        )
    }

    private func encodeGDPWYPrefill(
        _ enc: any MTLComputeCommandEncoder,
        weight: QWWideResidualWeights.GDPW,
        gdp: QWModelDescriptor.GDPConfig,
        gdpState: any MTLBuffer,
        gp: inout QWGDPParams,
        wyU: any MTLBuffer,
        wyW: any MTLBuffer,
        wyKC: any MTLBuffer,
        wyA: any MTLBuffer,
        wyB: any MTLBuffer,
        wyDL: any MTLBuffer,
        t: Int,
        qkvC: Int,
        dbStride: Int
    ) {
        let numChunks = (t + 7) / 8
        var wp = QWGDPWYParams(
            T: UInt32(t),
            nQKHeads: UInt32(gdp.nQKHeads),
            nVHeads: UInt32(gdp.nVHeads),
            qkDim: UInt32(gdp.qkHeadDim),
            vDim: UInt32(gdp.vHeadDim),
            nH: UInt32(gdp.numHouseholder),
            qkvDim: UInt32(qkvC),
            decayBetaStride: UInt32(dbStride),
            decayOffset: 0,
            numChunks: UInt32(numChunks),
            qScale: gp.qScale,
            decayLowerBound: gp.decayLowerBound
        )
        enc.setComputePipelineState(pGDPWYK1)
        enc.setBuffer(session.gdpConvOutBuf, offset: 0, index: 0)
        enc.setBuffer(session.gdpDecayBetaBuf, offset: 0, index: 1)
        enc.setBuffer(weight.aLog.buffer, offset: weight.aLog.offset, index: 2)
        enc.setBuffer(weight.dtBias.buffer, offset: weight.dtBias.offset, index: 3)
        enc.setBuffer(wyU, offset: 0, index: 4)
        enc.setBuffer(wyW, offset: 0, index: 5)
        enc.setBuffer(wyKC, offset: 0, index: 6)
        enc.setBuffer(wyA, offset: 0, index: 7)
        enc.setBuffer(wyB, offset: 0, index: 8)
        enc.setBuffer(wyDL, offset: 0, index: 9)
        enc.setBytes(&wp, length: MemoryLayout<QWGDPWYParams>.stride, index: 10)
        enc.dispatchThreadgroups(
            MTLSize(width: gdp.nVHeads, height: numChunks, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pGDPWYK2)
        enc.setBuffer(gdpState, offset: 0, index: 0)
        enc.setBuffer(wyU, offset: 0, index: 1)
        enc.setBuffer(wyW, offset: 0, index: 2)
        enc.setBuffer(wyKC, offset: 0, index: 3)
        enc.setBuffer(wyA, offset: 0, index: 4)
        enc.setBuffer(wyB, offset: 0, index: 5)
        enc.setBuffer(wyDL, offset: 0, index: 6)
        enc.setBuffer(session.gdpRawOF32Buf, offset: 0, index: 7)
        enc.setBytes(&wp, length: MemoryLayout<QWGDPWYParams>.stride, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: gdp.nVHeads, height: 4, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.memoryBarrier(scope: .buffers)

        let normTptg = min(256, max(32, ((gdp.vHeadDim + 31) / 32) * 32))
        enc.setComputePipelineState(pGDPGateONormFWHT32)
        enc.setBuffer(session.gdpRawOF32Buf, offset: 0, index: 0)
        enc.setBuffer(session.gdpProjBuf, offset: 0, index: 1)
        enc.setBuffer(weight.oNormW.buffer, offset: weight.oNormW.offset, index: 2)
        enc.setBuffer(session.gdpAttnOutBuf, offset: 0, index: 3)
        enc.setBuffer(session.gdpOutBuf, offset: 0, index: 4)
        enc.setBytes(&gp, length: MemoryLayout<QWGDPParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: gdp.nVHeads, height: t, depth: 1),
            threadsPerThreadgroup: MTLSize(width: normTptg, height: 1, depth: 1)
        )
    }
}
