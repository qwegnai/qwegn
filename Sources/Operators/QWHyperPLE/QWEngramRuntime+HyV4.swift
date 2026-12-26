// QWEngramRuntime+HyV4.swift — Hy4.1 per-head RMSNorm and biased unified-RMSNorm Engram encoders.
import Metal
import QWAlloc
import QWCore

extension QWEngramRuntime {
    public func encodeHyV4HeadNorm(
        _ enc: any MTLComputeCommandEncoder,
        embeds: QWTensorValue,
        headNorms: QWTensorValue,
        rows: Int,
        eps: Float? = nil
    ) {
        guard let pso = psoHyV4HeadNorm else { return }
        var nColsU = UInt32(nHashCols), hdU = UInt32(headDim), epsF = eps ?? rmsnormEps
        enc.setComputePipelineState(pso)
        embeds.bind(enc, index: 0)
        headNorms.bind(enc, index: 1)
        enc.setBytes(&nColsU, length: 4, index: 2)
        enc.setBytes(&hdU, length: 4, index: 3)
        enc.setBytes(&epsF, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: nHashCols, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public func encodeHyV4GateAdd(
        _ enc: any MTLComputeCommandEncoder,
        mhcStream: QWTensorValue,
        kv: QWTensorValue,
        kvBias: QWTensorValue,
        normKey: QWTensorValue,
        normQuery: QWTensorValue,
        preGamma: QWTensorValue,
        perHCScales: QWTensorValue,
        imageMask: QWTensorValue?,
        rows: Int,
        hidden: Int,
        streams: Int,
        eps: Float? = nil
    ) {
        guard let pso = psoHyV4GateAdd else { return }
        var hU = UInt32(hidden), cU = UInt32(streams), epsF = eps ?? rmsnormEps
        var flags: UInt32 = (imageMask != nil) ? 1 : 0
        enc.setComputePipelineState(pso)
        mhcStream.bind(enc, index: 0)
        kv.bind(enc, index: 1)
        kvBias.bind(enc, index: 2)
        normKey.bind(enc, index: 3)
        normQuery.bind(enc, index: 4)
        preGamma.bind(enc, index: 5)
        perHCScales.bind(enc, index: 6)
        (imageMask ?? zeroMaskTensor).bind(enc, index: 7)
        enc.setBytes(&hU, length: 4, index: 8)
        enc.setBytes(&cU, length: 4, index: 9)
        enc.setBytes(&epsF, length: 4, index: 10)
        enc.setBytes(&flags, length: 4, index: 11)
        enc.dispatchThreadgroups(
            MTLSize(width: streams, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }
}
