import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHyperPLE

extension FNGPULayerPasses {
    private static func encodePLEDecodeSmall(_ enc: any MTLComputeCommandEncoder, hal: QWHal, p: FNGPUPLE,
                                             s: FNGPUScratch, stream: QWTensorValue, out: QWTensorValue,
                                             rotEmbed: QWTensorValue,
                                             inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)?,
                                             useInjectNorm: Bool) throws {
        let T = s.T, W = s.width, H = s.hidden, C = s.hc
        if let inj = inInject, useInjectNorm {
            try QWGemm.encodeFnHCInjectNorm(enc, hal: hal, base: inj.base, src: inj.src, inj: inj.scale,
                                            xOut: stream, weight: p.normQuery, xn: s.pleQueryN,
                                            rows: T, width: W, hidden: H, eps: p.eps)
        } else {
            try QWGemm.encodeFnHCNorm(enc, hal: hal, x: stream, weight: p.normQuery, xn: s.pleQueryN,
                                      rows: T, width: W, hidden: H, eps: p.eps)
        }
        try denseProj(enc, hal: hal, s: s, weight: p.keyValueBank, x: rotEmbed, y: s.pleKV, rows: T)
        barrier(enc)
        if pleFusedEnabled {
            try QWGemm.encodeFnPLEFusedGateNorm(
                enc, hal: hal, kv: s.pleKV, queryNorm: s.pleQueryN, normKey: p.normKey, normConv: p.normConv,
                gv: s.pleGV, gvNorm: s.pleGVN, rows: T, hidden: H, hc: C, kvStride: W + H, eps: p.eps)
        } else {
            try pleBatchKeyGate(enc, hal: hal, p: p, s: s, rows: T, strided: true)
            barrier(enc)
            try QWGemm.encodeFnHCNorm(enc, hal: hal, x: s.pleGV, weight: p.normConv, xn: s.pleGVN,
                                      rows: T, width: W, hidden: H, eps: p.eps)
        }
        barrier(enc)
        let p0 = p.parity & QWFourSlotRollbackRing.ringMask
        let hist = p.history[p0]
        try QWGemm.encodeFnPLEConv(enc, hal: hal, gv: s.pleGV, gvNorm: s.pleGVN, convWeight: p.convW, out: out,
                                   rows: T, width: W, kernel: p.kernel, dilation: p.dilation, hist: hist, residual: stream)
        if T == 1 {
            let p1 = (p0 + 1) & QWFourSlotRollbackRing.ringMask
            try QWGemm.encodeFnPLEHistory(enc, hal: hal, oldHist: hist, gvNorm: s.pleGVN, newHist: p.history[p1],
                                          width: W, historyRows: p.historyRows, rows: 1)
            p.parity = p1
        } else if T < 8, p.history.count == 8,
                  (1..<8).allSatisfy({ p.history[$0].region.buffer === p.history[0].region.buffer
                      && (p.history[$0].region.base + p.history[$0].offset)
                          == (p.history[0].region.base + p.history[0].offset + $0 * p.historyRows * W * 4) }) {
            try QWGemm.encodeFnPLEHistoryRing(enc, hal: hal, oldHist: hist, gvNorm: s.pleGVN, ringBase: p.history[0],
                                              width: W, historyRows: p.historyRows, rows: T, parity: p0)
            p.parity = (p0 + T) & QWFourSlotRollbackRing.ringMask
        } else {
            if T >= 8 { barrier(enc) }
            for t in 0..<T {
                let curP = (p0 + t) & QWFourSlotRollbackRing.ringMask
                let nxtP = (curP + 1) & QWFourSlotRollbackRing.ringMask
                let rowGVN = s.pleGVN.slice(byteOffset: t * W * 4, count: W, dtype: .f32)
                try QWGemm.encodeFnPLEHistory(enc, hal: hal, oldHist: p.history[curP], gvNorm: rowGVN,
                                              newHist: p.history[nxtP], width: W, historyRows: p.historyRows, rows: 1)
                if t + 1 < T { barrier(enc) }
            }
            p.parity = (p0 + T) & QWFourSlotRollbackRing.ringMask
        }
        barrier(enc)
    }

    public static func ple(_ enc: any MTLComputeCommandEncoder, hal: QWHal, p: FNGPUPLE, s: FNGPUScratch,
                           stream: QWTensorValue, out: QWTensorValue, embed: QWTensorValue? = nil,
                           inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                           plePreRotated: Bool = false) throws {
        let T = s.T, W = s.width, H = s.hidden, C = s.hc, E = p.embedDim
        let useInjectNorm = (inInject != nil) && pleFusedEnabled
        if let inj = inInject, !useInjectNorm {
            try QWHCOperator.encodeInject(enc, hal: hal, base: inj.base, src: inj.src, scale: inj.scale,
                                          out: stream, rows: T, hidden: H, hc: C)
        }
        let e = embed ?? s.pleEmbed
        let rotEmbed: QWTensorValue
        if hal.weightBasis.rotatesActivations && !plePreRotated {
            try QWGemm.encodeH32F32(enc, hal: hal, x: e, out: s.rot32, rows: T, hidden: E)
            barrier(enc)
            rotEmbed = s.rot32
        } else {
            rotEmbed = e
        }
        if T <= 8 {
            try encodePLEDecodeSmall(enc, hal: hal, p: p, s: s, stream: stream, out: out,
                                     rotEmbed: rotEmbed, inInject: inInject, useInjectNorm: useInjectNorm)
            return
        }
        if let inj = inInject, useInjectNorm {
            try QWGemm.encodeFnHCInjectNorm(enc, hal: hal, base: inj.base, src: inj.src, inj: inj.scale,
                                            xOut: stream, weight: p.normQuery, xn: s.pleQueryN,
                                            rows: T, width: W, hidden: H, eps: p.eps)
        } else {
            try QWGemm.encodeFnHCNorm(enc, hal: hal, x: stream, weight: p.normQuery, xn: s.pleQueryN, rows: T, width: W, hidden: H, eps: p.eps)
        }
        let x16Pre: QWTensorValue?
        if T >= 64 && W % 64 == 0 && H % 64 == 0 && E % 64 == 0 && E <= s.width {
            let count = T * E
            let xHi = s.naxX16.slice(byteOffset: 0, count: count, dtype: .f16)
            try QWGemm.encodeCast(enc, hal: hal, x32: rotEmbed, y16: xHi, count: count)
            barrier(enc)
            x16Pre = xHi
        } else {
            if !pleFusedEnabled { barrier(enc) }
            x16Pre = nil
        }
        let p0 = p.parity & QWFourSlotRollbackRing.ringMask
        let p1 = (p0 + 1) & QWFourSlotRollbackRing.ringMask
        let hist = p.history[p0]
        if pleFusedEnabled {
            try denseProj(enc, hal: hal, s: s, weight: p.keyValueBank, x: rotEmbed, y: s.pleKV, rows: T, x16Precast: x16Pre)
            barrier(enc)
            try QWGemm.encodeFnPLEFusedGateNorm(
                enc, hal: hal, kv: s.pleKV, queryNorm: s.pleQueryN, normKey: p.normKey, normConv: p.normConv,
                gv: s.pleGV, gvNorm: s.pleGVN, rows: T, hidden: H, hc: C, kvStride: W + H, eps: p.eps)
            barrier(enc)
            try QWGemm.encodeFnPLEConv(enc, hal: hal, gv: s.pleGV, gvNorm: s.pleGVN, convWeight: p.convW, out: out,
                                       rows: T, width: W, kernel: p.kernel, dilation: p.dilation, hist: hist, residual: stream)
            try QWGemm.encodeFnPLEHistory(enc, hal: hal, oldHist: hist, gvNorm: s.pleGVN, newHist: p.history[p1],
                                          width: W, historyRows: p.historyRows, rows: T)
            p.parity = p1
            barrier(enc)
            return
        }
        try denseProj(enc, hal: hal, s: s, weight: p.keyBank, x: rotEmbed, y: s.pleK, rows: T, x16Precast: x16Pre)
        try denseProj(enc, hal: hal, s: s, weight: p.valueBank, x: rotEmbed, y: s.pleV, rows: T, x16Precast: x16Pre)
        barrier(enc)
        try QWGemm.encodeFnHCNorm(enc, hal: hal, x: s.pleK, weight: p.normKey, xn: s.pleKeyN, rows: T, width: W, hidden: H, eps: p.eps)
        barrier(enc)
        try QWGemm.encodeFnPLEGate(enc, hal: hal, keyNorm: s.pleKeyN, queryNorm: s.pleQueryN, vals: s.pleV, gv: s.pleGV,
                                   rows: T, hidden: H, hc: C)
        barrier(enc)
        try QWGemm.encodeFnHCNorm(enc, hal: hal, x: s.pleGV, weight: p.normConv, xn: s.pleGVN, rows: T, width: W, hidden: H, eps: p.eps)
        barrier(enc)
        try QWGemm.encodeFnPLEConv(enc, hal: hal, gv: s.pleGV, gvNorm: s.pleGVN, convWeight: p.convW, out: s.pleOut, rows: T,
                                   width: W, kernel: p.kernel, dilation: p.dilation, hist: hist)
        try QWGemm.encodeFnPLEHistory(enc, hal: hal, oldHist: hist, gvNorm: s.pleGVN, newHist: p.history[p1],
                                      width: W, historyRows: p.historyRows, rows: T)
        p.parity = p1
        barrier(enc)
        try QWGemm.encodeAddF32(enc, hal: hal, a: stream, b: s.pleOut, out: out, count: T * W)
        barrier(enc)
    }

    static func pleBatchKeyGate(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                p: FNGPUPLE, s: FNGPUScratch, rows: Int, strided: Bool = true) throws {
        let W = s.width, H = s.hidden, C = s.hc, kvRow = W + H
        if strided {
            try QWGemm.encodeFnHCNorm(enc, hal: hal, x: s.pleKV, weight: p.normKey, xn: s.pleKeyN,
                                      rows: rows, width: W, hidden: H, eps: p.eps, xStride: kvRow)
            barrier(enc)
            let values = s.pleKV.slice(byteOffset: W * 4, count: (rows - 1) * kvRow + H, dtype: .f32)
            try QWGemm.encodeFnPLEGate(enc, hal: hal, keyNorm: s.pleKeyN, queryNorm: s.pleQueryN,
                                       vals: values, gv: s.pleGV, rows: rows, hidden: H, hc: C, valStride: kvRow)
        } else {
            for b in 0..<rows {
                let key = s.pleKV.slice(byteOffset: b * kvRow * 4, count: W, dtype: .f32)
                let keyNorm = s.pleKeyN.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
                try QWGemm.encodeFnHCNorm(enc, hal: hal, x: key, weight: p.normKey, xn: keyNorm,
                                          rows: 1, width: W, hidden: H, eps: p.eps)
            }
            barrier(enc)
            for b in 0..<rows {
                let values = s.pleKV.slice(byteOffset: (b * kvRow + W) * 4, count: H, dtype: .f32)
                let keyNorm = s.pleKeyN.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
                let queryNorm = s.pleQueryN.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
                let gv = s.pleGV.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
                try QWGemm.encodeFnPLEGate(enc, hal: hal, keyNorm: keyNorm, queryNorm: queryNorm,
                                           vals: values, gv: gv, rows: 1, hidden: H, hc: C)
            }
        }
    }
}
