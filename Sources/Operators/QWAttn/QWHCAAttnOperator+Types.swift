// QWHCAAttnOperator+Types.swift — Weight and ring-state descriptors for HCA attention.
import QWCore
import QWAlloc
import QWGEMM

extension QWHCAAttnOperator {
    public struct LayerWeights: Sendable {
        public let wFusedIn: QWWeightView?
        public let qNormW: QWTensorValue
        public let kvNormW: QWTensorValue
        public let compNormW: QWTensorValue?
        public let ape: QWTensorValue?
        public let wQUpGate: QWWeightView?
        public let woA: QWWeightView?
        public let woARawF16: QWTensorValue?
        public let woB: QWWeightView?
        public let vhaMix: QWTensorValue?
        public let attnSink: QWTensorValue?
        public let lsaWQIdx: QWTensorValue?
        public let lsaWKIdx: QWTensorValue?
        public let indexerWQB: QWWeightView?
        public let indexerWeightsProj: QWTensorValue?
        public let indexerWK: QWTensorValue?
        public let indexerKNormW: QWTensorValue?

        public init(wFusedIn: QWWeightView? = nil,
                    qNormW: QWTensorValue,
                    kvNormW: QWTensorValue,
                    compNormW: QWTensorValue? = nil,
                    ape: QWTensorValue? = nil,
                    wQUpGate: QWWeightView? = nil,
                    woA: QWWeightView? = nil,
                    woARawF16: QWTensorValue? = nil,
                    woB: QWWeightView? = nil,
                    vhaMix: QWTensorValue? = nil,
                    attnSink: QWTensorValue? = nil,
                    lsaWQIdx: QWTensorValue? = nil,
                    lsaWKIdx: QWTensorValue? = nil,
                    indexerWQB: QWWeightView? = nil,
                    indexerWeightsProj: QWTensorValue? = nil,
                    indexerWK: QWTensorValue? = nil,
                    indexerKNormW: QWTensorValue? = nil) {
            self.wFusedIn = wFusedIn
            self.qNormW = qNormW
            self.kvNormW = kvNormW
            self.compNormW = compNormW
            self.ape = ape
            self.wQUpGate = wQUpGate
            self.woA = woA
            self.woARawF16 = woARawF16
            self.woB = woB
            self.vhaMix = vhaMix
            self.attnSink = attnSink
            self.lsaWQIdx = lsaWQIdx
            self.lsaWKIdx = lsaWKIdx
            self.indexerWQB = indexerWQB
            self.indexerWeightsProj = indexerWeightsProj
            self.indexerWK = indexerWK
            self.indexerKNormW = indexerKNormW
        }
    }

    public struct LayerState: Sendable {
        public let hcaLayerIndex: Int
        public let physicalLayer: Int
        public let compressRatio: Int
        public let isKVSource: Bool
        public let kvSourceHcaLayer: Int
        public let maxCompSlots: Int
        public let swaKV: QWTensorValue
        public let compKvPend: QWTensorValue
        public let compScorePend: QWTensorValue
        public let compKV: QWTensorValue
        public let pooledKeys: QWTensorValue?
        public let pooledPolarRmsByteOff: Int
        public let coarseCSR: QWCoarsePoolIndex.LayerCSR?
    }

    public static let splitMaxRows = 15
    public static let maxSelectBatchRows = 32
    public static let emeansProbeClusters = 128
    public static let emeansCandCap = 16384

    internal struct InPrepParams {
        var T: UInt32
        var pos0: UInt32
        var qLoraRank: UInt32
        var headDim: UInt32
        var nopeDim: UInt32
        var ropeDim: UInt32
        var compressRatio: UInt32
        var ringMask: UInt32
        var rmsEps: Float
        var mscale: Float
    }

    internal struct CompressParams {
        var startBlock: UInt32
        var numBlocks: UInt32
        var compressRatio: UInt32
        var headDim: UInt32
        var nopeDim: UInt32
        var ropeDim: UInt32
        var ringMask: UInt32
        var indexDim: UInt32
        var rmsEps: Float
        var mscale: Float
        var hasLSA: UInt32
        var polarRmsByteOff: UInt32
    }

    internal struct QPrepParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var nopeDim: UInt32
        var ropeDim: UInt32
        var qUpStride: UInt32
        var indexDim: UInt32
        var rmsEps: Float
        var mscale: Float
    }

    internal struct AttnParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var qUpStride: UInt32
        var compressRatio: UInt32
        var slidingWindow: UInt32
        var ringMask: UInt32
        var compBudget: UInt32
        var listStride: UInt32
        var useBlockList: UInt32
        var hasSink: UInt32
    }

    internal struct VhaInvRopeParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var nopeDim: UInt32
        var ropeDim: UInt32
        var invMscale: Float
        var hasVHA: UInt32
    }

    internal struct GroupedWoAParams {
        var T: UInt32
        var oGroups: UInt32
        var oLoraRank: UInt32
        var groupIn: UInt32
        var qUpStride: UInt32
        var oGateOffset: UInt32
        var bits: UInt32
        var group: UInt32
        var isIncumbent: UInt32
    }

    internal struct IdxPrepParams {
        var T: UInt32
        var pos0: UInt32
        var hidden: UInt32
        var indexHeads: UInt32
        var indexHeadDim: UInt32
        var ropeDim: UInt32
        var mscale: Float
        var weightScale: Float
    }

    internal struct IdxScoreParams {
        var batchRows: UInt32
        var rowOffset: UInt32
        var pos0: UInt32
        var compressRatio: UInt32
        var indexHeads: UInt32
        var indexHeadDim: UInt32
        var scoreStride: UInt32
        var candStride: UInt32
        var blockSize: UInt32
        var maxCols: UInt32
    }

    internal struct IdxMZFScoreParams {
        var batchRows: UInt32
        var rowOffset: UInt32
        var pos0: UInt32
        var compressRatio: UInt32
        var indexHeads: UInt32
        var indexHeadDim: UInt32
        var scoreStride: UInt32
        var candStride: UInt32
        var blockSize: UInt32
        var maxCols: UInt32
        var polarRmsByteOff: UInt32
    }

    internal struct IdxTopKParams {
        var batchRows: UInt32
        var rowOffset: UInt32
        var pos0: UInt32
        var compressRatio: UInt32
        var scoreStride: UInt32
        var outStride: UInt32
        var candStride: UInt32
        var topK: UInt32
        var blockSize: UInt32
        var mode: UInt32
    }

}
