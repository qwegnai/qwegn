// QWWideResidualWeights.swift — Resident Metal weights container for MistralLarge5 WideResidual trunks.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHead
import QWQuant

enum QWWideResidualError: Error, CustomStringConvertible {
    case allocationFailed(String)
    case missingConfig(String)
    case badState(String)

    var description: String {
        switch self {
        case .allocationFailed(let m): return "QWWideResidual: allocation failed — \(m)"
        case .missingConfig(let m): return "QWWideResidual: missing config — \(m)"
        case .badState(let m): return "QWWideResidual: \(m)"
        }
    }
}

struct WRSlice: @unchecked Sendable {
    let buffer: any MTLBuffer
    let offset: Int
    let length: Int

    func tv(count: Int, dtype: QWDType) -> QWTensorValue {
        QWTensorValue(
            region: QWMRegion(buffer: buffer, base: 0, length: buffer.length),
            offset: offset,
            shape: QWTensorShape([count], dtype)
        )
    }

    func fpSlice(bytes: Int? = nil) -> QWFPBufferSlice {
        QWFPBufferSlice(buffer: buffer, offset: offset, bytes: bytes ?? length)
    }

    func bf16Bank(n: Int, k: Int) -> QWGemmFP.BF16Bank {
        QWGemmFP.BF16Bank(weights: fpSlice(bytes: n * k * 2), n: n, k: k)
    }
}

final class QWWideResidualWeights: @unchecked Sendable {
    struct WideConnW: Sendable {
        let readLogit: WRSlice
        let writeLogit: WRSlice
        let retLogit: WRSlice
    }

    struct GDPW: @unchecked Sendable {
        let wqkvGate: QWLinearWeight
        let convW: WRSlice
        let wDecayBeta: QWGemmFP.BF16Bank
        let aLog: WRSlice
        let dtBias: WRSlice
        let oNormW: WRSlice
        let oProj: QWLinearWeight
    }

    struct SparseMQAW: @unchecked Sendable {
        let qkvProj: QWLinearWeight
        let oProj: QWLinearWeight
        let qIdxNormW: WRSlice
        let qIdxNormB: WRSlice
        let idxWqB: QWLinearWeight
        let idxWk: QWGemmFP.BF16Bank
        let idxWeightsProj: QWGemmFP.BF16Bank
        let idxKNormW: WRSlice
        let idxKNormB: WRSlice
    }

    enum AttnW: @unchecked Sendable {
        case gdp(GDPW)
        case sparseMQA(SparseMQAW)
    }

    struct DenseFFNW: @unchecked Sendable {
        let w1: QWLinearWeight
        let w2: QWLinearWeight
    }

    struct MoEFFNW: @unchecked Sendable {
        let shortcutReadLogit: WRSlice?
        let shortcutPreNormW: WRSlice
        let gate: QWGemmFP.BF16Bank
        let routerBiases: WRSlice
        let routedDownProj: QWLinearWeight
        let routedNormW: WRSlice
        let routedUpProj: QWLinearWeight
        let expertsW1: QWGemmFP.MXFP4Bank
        let expertsW2: QWGemmFP.MXFP4Bank
        let sharedW1: QWLinearWeight
        let sharedW2: QWLinearWeight
    }

    enum FFNW: @unchecked Sendable {
        case none
        case dense(DenseFFNW)
        case moe(MoEFFNW)
    }

    struct BlockW: @unchecked Sendable {
        let layerIdx: Int
        let attnConn: WideConnW
        let inputNormW: WRSlice
        let attn: AttnW
        let ffnConn: WideConnW?
        let postAttnNormW: WRSlice?
        let ffn: FFNW
    }

    struct MTPW: @unchecked Sendable {
        let normE: WRSlice
        let normH: WRSlice
        let norm: WRSlice
        let linear: QWLinearWeight
        let inputNormW: WRSlice
        let postAttnNormW: WRSlice
        let attn: SparseMQAW
        let moe: MoEFFNW
    }

    let embedTokens: WRSlice
    let readoutLogit: WRSlice
    let finalNormW: WRSlice
    let lmHeadTV: QWTensorValue?
    let lmHeadBank: QWGemmFP.BF16Bank?
    let lmHeadStorage: QWHeadStorage
    let blocks: [BlockW]
    let mtp: MTPW?
    let residentBuffers: [any MTLBuffer]
    let totalBytes: Int
    let hasVisionWeights: Bool
    let weightBasis: QWWeightBasis

    init(
        embedTokens: WRSlice,
        readoutLogit: WRSlice,
        finalNormW: WRSlice,
        lmHeadTV: QWTensorValue?,
        lmHeadBank: QWGemmFP.BF16Bank?,
        lmHeadStorage: QWHeadStorage,
        blocks: [BlockW],
        mtp: MTPW?,
        residentBuffers: [any MTLBuffer],
        hasVisionWeights: Bool,
        weightBasis: QWWeightBasis
    ) {
        self.embedTokens = embedTokens
        self.readoutLogit = readoutLogit
        self.finalNormW = finalNormW
        self.lmHeadTV = lmHeadTV
        self.lmHeadBank = lmHeadBank
        self.lmHeadStorage = lmHeadStorage
        self.blocks = blocks
        self.mtp = mtp
        self.residentBuffers = residentBuffers
        self.totalBytes = residentBuffers.reduce(0) { $0 + $1.length }
        self.hasVisionWeights = hasVisionWeights
        self.weightBasis = weightBasis
    }
}
