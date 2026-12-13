// QWGDNF32.swift — GatedDeltaNet prologue, depthwise causal conv, and single/sequence recurrence encoders in f32.
import Metal
import QWAlloc
import QWGEMM
import QWHAL

public enum QWGDNF32 {
    /// Fused T <= 8 depthwise conv + SiLU + per-head q/k L2 norm + glog/beta in f32.
    public static func encodeConvPrepF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, x: QWTensorValue,
                                         w: QWTensorValue, stIn: QWTensorValue, stOut: QWTensorValue,
                                         stC: QWTensorValue? = nil, stD: QWTensorValue? = nil,
                                         b: QWTensorValue, a: QWTensorValue, aLog: QWTensorValue,
                                         dtBias: QWTensorValue, y: QWTensorValue, glog: QWTensorValue,
                                         beta: QWTensorValue, rows: Int = 1, xStride: Int = 10240,
                                         baStride: Int = 48,
                                         ringBase: QWTensorValue? = nil, ringParity: Int = 0) throws {
        let psoConv = try hal.pipeline("qwg_gdn_conv_prep_f32")
        enc.setComputePipelineState(psoConv)
        enc.bindTensors(x, w, stIn, stOut, b, a, aLog, dtBias, y, glog, beta, startIndex: 0)
        let tPacked = ringBase != nil ? (0x8000 | ((ringParity & 7) << 8) | rows) : rows
        enc.setUInt32s(tPacked, xStride, baStride, startIndex: 11)
        (ringBase ?? stC ?? stOut).bind(enc, index: 14)
        (stD ?? stIn).bind(enc, index: 15)
        let kHeads = hal.geometry.gdnQKHeads
        let vHeads = hal.geometry.gdnVHeads
        let totalTG = (kHeads + vHeads) > 0 ? (kHeads + vHeads) : 64
        enc.dispatchCheckedThreadgroups(MTLSize(width: totalTG, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                        pipeline: psoConv)
    }

    /// Fused multi-token depthwise conv + SiLU + per-head q/k L2 norm + glog/beta in f32.
    public static func encodeConvPrepSeqF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, x: QWTensorValue,
                                            w: QWTensorValue, stIn: QWTensorValue, stOut: QWTensorValue,
                                            b: QWTensorValue, a: QWTensorValue, aLog: QWTensorValue,
                                            dtBias: QWTensorValue, y: QWTensorValue, glog: QWTensorValue,
                                            beta: QWTensorValue, rows: Int, xStride: Int = 10240,
                                            baStride: Int? = nil) throws {
        guard rows > 0 else {
            throw QWGDNConvError.badShape("encodeConvPrepSeqF32 requires positive rows")
        }
        let aliasesState = stIn.region.buffer === stOut.region.buffer && {
            let inStart = stIn.region.base + stIn.offset
            let inEnd = inStart + stIn.bytes
            let outStart = stOut.region.base + stOut.offset
            let outEnd = outStart + stOut.bytes
            return inStart < outEnd && outStart < inEnd
        }()
        guard !aliasesState else {
            throw QWGDNConvError.badShape("encodeConvPrepSeqF32 requires distinct non-overlapping stIn and stOut")
        }
        let stride = baStride ?? (aLog.bytes / 4)
        let psoConvSeq = try hal.pipeline("qwg_gdn_conv_prep_seq_f32")
        enc.setComputePipelineState(psoConvSeq)
        enc.bindTensors(x, w, stIn, stOut, b, a, aLog, dtBias, y, glog, beta, startIndex: 0)
        enc.setUInt32s(rows, xStride, stride, startIndex: 11)
        let kHeads = hal.geometry.gdnQKHeads
        let vHeads = hal.geometry.gdnVHeads
        let totalTG = (kHeads + vHeads) > 0 ? (kHeads + vHeads) : 64
        enc.dispatchCheckedThreadgroups(MTLSize(width: totalTG, height: rows, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                        pipeline: psoConvSeq)
    }

    private static func selectRecurrentF32Pipeline(
        hal: QWHal,
        baseName: String,
        k4Name: String
    ) throws -> (pipeline: any MTLComputePipelineState, idealWidth: Int, isK4: Bool) {
        let base = try hal.pipeline(baseName)
        let baseWidth = base.clampedPowerOfTwoThreads(1024, unit: 128)
        let hd = hal.geometry.gdnHeadDim > 0 ? hal.geometry.gdnHeadDim : 128
        if baseWidth < 1024 && hd == 128 {
            let k4 = try hal.pipeline(k4Name)
            if k4.effectiveMaxThreadsPerThreadgroup >= 512 {
                return (k4, 512, true)
            }
        }
        return (base, 1024, false)
    }

    /// Recurrent step on f32 y with fused sigmoid-gated RMSNorm and H_32 rotation.
    public static func encodeRecurrentF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                          y: QWTensorValue, betas: QWTensorValue, glog: QWTensorValue,
                                          state: QWTensorValue, z: QWTensorValue,
                                          normWeight: QWTensorValue, out: QWTensorValue) throws {
        let (pso, idealWidth, _) = try selectRecurrentF32Pipeline(
            hal: hal, baseName: "qwg_gdn_recurrent_f32", k4Name: "qwg_gdn_recurrent_f32_k4")
        enc.setComputePipelineState(pso)
        enc.bindTensors(y, betas, glog, state, z, normWeight, out, startIndex: 0)
        let vHeads = hal.geometry.gdnVHeads > 0 ? hal.geometry.gdnVHeads : 48
        let tgW = pso.clampedPowerOfTwoThreads(idealWidth, unit: 128)
        enc.dispatchCheckedThreadgroups(MTLSize(width: vHeads, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1),
                                        pipeline: pso)
    }

    /// Deferred-replay configuration for `encodeRecurrentRowsF32`, replacing R full-state DRAM writes with 1 write + tiny (k, delta, eg) log.
    public struct DeferredReplay: Sendable {
        public let stateEnd: QWTensorValue
        public let replayLog: QWTensorValue
        public let stateMid: QWTensorValue?
        public let replayCount: Int
        public let readBank: Int

        public init(stateEnd: QWTensorValue, replayLog: QWTensorValue,
                    stateMid: QWTensorValue? = nil, replayCount: Int = 0, readBank: Int = 0) {
            self.stateEnd = stateEnd
            self.replayLog = replayLog
            self.stateMid = stateMid
            self.replayCount = replayCount
            self.readBank = readBank
        }
    }

    public static let deferredReplayBankRows = 12

    /// True when `qwg_gdn_recurrent_rows_f32` (1024-thread) or `qwg_gdn_recurrent_rows_f32_k4` (512-thread)
    /// runs register-resident across the full 128-row key dimension.
    public static func supportsDeferredReplay(hal: QWHal) throws -> Bool {
        let (pso, idealWidth, isK4) = try selectRecurrentF32Pipeline(
            hal: hal, baseName: "qwg_gdn_recurrent_rows_f32", k4Name: "qwg_gdn_recurrent_rows_f32_k4")
        return pso.clampedPowerOfTwoThreads(idealWidth, unit: 128) == 1024 || isK4
    }

    /// Verify rows: R tokens through the T = 1 recurrence in one dispatch (state carried in registers).
    /// Row t reads y[t * 10240], betas/glog[t * 48], z[t * zStride] and writes out[t * 6144].
    public static func encodeRecurrentRowsF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                              y: QWTensorValue, betas: QWTensorValue, glog: QWTensorValue,
                                              state: QWTensorValue, stateRow0: QWTensorValue? = nil,
                                              stateRow1: QWTensorValue? = nil, stateRow2: QWTensorValue? = nil,
                                              z: QWTensorValue, zStride: Int,
                                              normWeight: QWTensorValue, out: QWTensorValue, rows: Int,
                                              ringBase: QWTensorValue? = nil, ringParity: Int = 0,
                                              deferred: DeferredReplay? = nil) throws {
        if rows == 1 && deferred == nil {
            try encodeRecurrentF32(enc, hal: hal, y: y, betas: betas, glog: glog, state: state, z: z,
                                   normWeight: normWeight, out: out)
            return
        }
        let (pso, idealWidth, isK4) = try selectRecurrentF32Pipeline(
            hal: hal, baseName: "qwg_gdn_recurrent_rows_f32", k4Name: "qwg_gdn_recurrent_rows_f32_k4")
        let tptg = pso.clampedPowerOfTwoThreads(idealWidth, unit: 128)
        enc.setComputePipelineState(pso)
        enc.bindTensors(y, betas, glog, state, z, normWeight, out, startIndex: 0)
        if let def = deferred, (tptg == 1024 || isK4) {
            let midFlag = def.stateMid != nil ? 0x20000 : 0
            let rPacked = 0x10000 | midFlag | ((def.readBank & 1) << 18) | ((def.replayCount & 0xF) << 20) | (rows & 0xFF)
            enc.setUInt32s(rPacked, startIndex: 7)
            enc.setUInt32s(zStride, startIndex: 8)
            def.stateEnd.bind(enc, index: 9)
            def.replayLog.bind(enc, index: 10)
            (def.stateMid ?? def.stateEnd).bind(enc, index: 11)
        } else {
            let rPacked = ringBase != nil ? (0x8000 | ((ringParity & 7) << 8) | rows) : rows
            enc.setUInt32s(rPacked, startIndex: 7)
            enc.setUInt32s(zStride, startIndex: 8)
            if let base = ringBase {
                (stateRow0 ?? state).bind(enc, index: 9)
                base.bind(enc, index: 10)
                (stateRow2 ?? state).bind(enc, index: 11)
            } else if let s1 = stateRow1 {
                (stateRow0 ?? state).bind(enc, index: 9)
                s1.bind(enc, index: 10)
                (stateRow2 ?? state).bind(enc, index: 11)
            } else {
                let finalOut = stateRow0 ?? state
                state.bind(enc, index: 9)
                finalOut.bind(enc, index: 10)
                finalOut.bind(enc, index: 11)
            }
        }
        let vHeads = hal.geometry.gdnVHeads > 0 ? hal.geometry.gdnVHeads : 48
        enc.dispatchCheckedThreadgroups(MTLSize(width: vHeads, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1),
                                        pipeline: pso)
    }

    /// Register-resident multi-token GDN recurrence (192 TGs x 128 threads, zero barriers) + in-place norm/sigmoid/H_32.
    public static func encodeRecurrentSeqF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                             y: QWTensorValue, betas: QWTensorValue, glog: QWTensorValue,
                                             state: QWTensorValue, z: QWTensorValue, normWeight: QWTensorValue,
                                             out: QWTensorValue, tokens: Int, convDim: Int, vHeads: Int,
                                             zStride: Int? = nil, out16: QWTensorValue? = nil) throws {
        let psoSeq = try hal.pipeline("qwg_gdn_recurrent_seq_f32")
        enc.setComputePipelineState(psoSeq)
        enc.bindTensors(y, betas, glog, state, out, startIndex: 0)
        enc.setUInt32s(tokens, convDim, vHeads, startIndex: 5)
        enc.dispatchCheckedThreadgroups(MTLSize(width: 4, height: vHeads, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                        pipeline: psoSeq)
        enc.memoryBarrier(scope: .buffers)
        let psoNorm = try hal.pipeline("qwg_gdn_norm_sigmoid_f32")
        enc.setComputePipelineState(psoNorm)
        enc.bindTensors(out, z, normWeight, startIndex: 0)
        enc.setUInt32s(vHeads, zStride ?? (vHeads * 128), startIndex: 3)
        (out16 ?? out).bind(enc, index: 5)
        enc.setUInt32s(out16 != nil ? 1 : 0, startIndex: 6)
        enc.dispatchCheckedThreadgroups(MTLSize(width: vHeads, height: tokens, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                        pipeline: psoNorm)
    }

    /// Multi-slot batched T = 1 depthwise conv + SiLU + q/k L2 norm + glog/beta in f32 (`grid.z = B <= 8`).
    public static func encodeConvPrepBatchF32(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        x: QWTensorValue, w: QWTensorValue,
        stIns: [QWTensorValue], stOuts: [QWTensorValue],
        b: QWTensorValue, a: QWTensorValue, aLog: QWTensorValue,
        dtBias: QWTensorValue, y: QWTensorValue, glog: QWTensorValue,
        beta: QWTensorValue, xStride: Int, baStride: Int
    ) throws {
        let rows = stIns.count
        guard (1...8).contains(rows), stOuts.count == rows else {
            throw QWGDNConvError.badShape("encodeConvPrepBatchF32 requires 1...8 matching states")
        }
        let convElems = stIns[0].shape.elementCount
        var inPtrs = try qwGDNPackBatchStateAddresses(
            enc, rows: rows, expectedElements: convElems, dtype: .f32, alignment: 4,
            stateAt: { stIns[$0] }, badShapeError: QWGDNConvError.badShape
        )
        var outPtrs = try qwGDNPackBatchStateAddresses(
            enc, rows: rows, expectedElements: convElems, dtype: .f32, alignment: 4,
            stateAt: { stOuts[$0] }, badShapeError: QWGDNConvError.badShape
        )
        let pso = try hal.pipeline("qwg_gdn_conv_prep_batch_f32")
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        w.bind(enc, index: 1)
        enc.setBytes(&inPtrs, length: MemoryLayout<QWGDNBatchPtrTable8>.stride, index: 2)
        enc.setBytes(&outPtrs, length: MemoryLayout<QWGDNBatchPtrTable8>.stride, index: 3)
        enc.bindTensors(b, a, aLog, dtBias, y, glog, beta, startIndex: 4)
        enc.setUInt32s(rows, xStride, baStride, startIndex: 11)
        let kHeads = hal.geometry.gdnQKHeads
        let vHeads = hal.geometry.gdnVHeads
        let totalTG = (kHeads + vHeads) > 0 ? (kHeads + vHeads) : 64
        enc.dispatchCheckedThreadgroups(MTLSize(width: totalTG, height: 1, depth: rows),
                                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                        pipeline: pso)
    }

    /// Multi-slot batched T = 1 GDN recurrence + gated norm + H_32 in f32 (`grid.z = B <= 8`).
    public static func encodeRecurrentBatchF32(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        y: QWTensorValue, betas: QWTensorValue, glog: QWTensorValue,
        states: [QWTensorValue], z: QWTensorValue, zStride: Int,
        normWeight: QWTensorValue, out: QWTensorValue
    ) throws {
        let rows = states.count
        guard (1...8).contains(rows) else {
            throw QWGDNConvError.badShape("encodeRecurrentBatchF32 requires 1...8 states")
        }
        let stateElems = states[0].shape.elementCount
        var statePtrs = try qwGDNPackBatchStateAddresses(
            enc, rows: rows, expectedElements: stateElems, dtype: .f32, alignment: 4,
            stateAt: { states[$0] }, badShapeError: QWGDNConvError.badShape
        )
        let (pso, idealWidth, _) = try selectRecurrentF32Pipeline(
            hal: hal, baseName: "qwg_gdn_recurrent_batch_f32", k4Name: "qwg_gdn_recurrent_batch_f32_k4")
        let tptg = pso.clampedPowerOfTwoThreads(idealWidth, unit: 128)
        enc.setComputePipelineState(pso)
        enc.bindTensors(y, betas, glog, startIndex: 0)
        enc.setBytes(&statePtrs, length: MemoryLayout<QWGDNBatchPtrTable8>.stride, index: 3)
        enc.bindTensors(z, normWeight, out, startIndex: 4)
        enc.setUInt32s(rows, zStride, startIndex: 7)
        let vHeads = hal.geometry.gdnVHeads > 0 ? hal.geometry.gdnVHeads : 48
        enc.dispatchCheckedThreadgroups(MTLSize(width: vHeads, height: 1, depth: rows),
                                        threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1),
                                        pipeline: pso)
    }
}
