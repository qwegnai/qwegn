// DriverInitPhases+ResidencyAndLSA.swift — HCA Weight-SVD LSA sidecar loader and unified
// Metal residency set / resource-binding helpers for QWEngineDriver.

import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWHyperPLE
import QWQuant

extension QWEngineDriver {

    static func loadHCALSASidecar(
        hal: QWHal,
        geometry: QWModelGeometry,
        lsaConfig: QWLSAConfig,
        packPath: String,
        pack: QWQuant.Pack?,
        safetensors: QWSafeTensorsContainer?,
        hcaLayers: [Int]
    ) -> (buffer: any MTLBuffer, indexDim: Int, byLayer: [Int: (wq: QWTensorValue, wk: QWTensorValue)])? {
        guard lsaConfig.isEnabled, let hca = geometry.hcaConfig, !hcaLayers.isEmpty else {
            return nil
        }
        let inDim = hca.qkNopeHeadDim
        guard inDim > 0 else { return nil }
        var indexDim = QWLSAConfig.defaultIndexDim
        let sidecarURL = QWLSAConfig.resolveSidecarURL(
            packPath: packPath, explicitSidecarPath: lsaConfig.sidecarPath)

        var rawPairs: [(physLayer: Int, wq: [UInt16], wk: [UInt16])] = []
        if lsaConfig.mode != .svd, let url = sidecarURL,
           let loaded = try? QWLSASidecar(url: url, descriptor: geometry.descriptor) {
            indexDim = loaded.header.provenance.indexDim
            let shape = [indexDim, inDim]
            for vLayer in hcaLayers {
                let phys = geometry.executionPlan[vLayer]
                let wq = (try? loaded.readF16Tensor("layers.\(phys).wq_idx", expectedShape: shape))
                    ?? QWLSASidecar.synthesizeDeterministicOrthogonalBasis(
                        inDim: inDim, indexDim: indexDim, seed: UInt64(phys &* 2 &+ 1))
                let wk = (try? loaded.readF16Tensor("layers.\(phys).wk_idx", expectedShape: shape)) ?? wq
                rawPairs.append((phys, wq, wk))
            }
        } else {
            let synth: [Int: (wq: [UInt16], wk: [UInt16])]?
            if let pk = pack {
                synth = try? QWLSASidecar.synthesizeFromPack(
                    pack: pk, descriptor: geometry.descriptor, indexDim: indexDim)
            } else if let st = safetensors {
                synth = try? QWLSASidecar.synthesizeFromSafeTensors(
                    container: st, descriptor: geometry.descriptor, indexDim: indexDim)
            } else {
                synth = nil
            }
            for vLayer in hcaLayers {
                let phys = geometry.executionPlan[vLayer]
                if let p = synth?[phys] {
                    rawPairs.append((phys, p.wq, p.wk))
                } else {
                    let b = QWLSASidecar.synthesizeDeterministicOrthogonalBasis(
                        inDim: inDim, indexDim: indexDim, seed: UInt64(phys &* 2 &+ 1))
                    rawPairs.append((phys, b, b))
                }
            }
        }

        let elemsPerMat = indexDim * inDim
        let strideBytes = ((elemsPerMat * 2) + 255) & ~255
        let totalBytes = max(4096, rawPairs.count * 2 * strideBytes)
        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            return nil
        }
        buf.label = "hca-lsa-sidecar"
        let bufPtr = buf.contents()
        memset(bufPtr, 0, totalBytes)
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        var out: [Int: (wq: QWTensorValue, wk: QWTensorValue)] = [:]
        var cursor = 0
        for item in rawPairs {
            let wqOff = cursor
            cursor += strideBytes
            let wkOff = cursor
            cursor += strideBytes
            let wqDst = bufPtr.advanced(by: wqOff)
            item.wq.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, !raw.isEmpty {
                    wqDst.copyMemory(from: base, byteCount: raw.count)
                }
            }
            let wkDst = bufPtr.advanced(by: wkOff)
            item.wk.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, !raw.isEmpty {
                    wkDst.copyMemory(from: base, byteCount: raw.count)
                }
            }
            let wqT = QWTensorValue(region: reg, offset: wqOff, shape: QWTensorShape([elemsPerMat], .f16))
            let wkT = QWTensorValue(region: reg, offset: wkOff, shape: QWTensorShape([elemsPerMat], .f16))
            out[item.physLayer] = (wqT, wkT)
        }
        return (buf, indexDim, out)
    }

    static func makeEngramRuntimeIfNeeded(
        packPath: String,
        hal: QWHal,
        geometry: QWModelGeometry,
        maxRows: Int,
        tuning: QWEngineTuning
    ) throws -> QWEngramRuntime? {
        guard geometry.engramConfig != nil else { return nil }
        var isDir: ObjCBool = false
        let url = URL(fileURLWithPath: packPath.expandingTildePath)
        let modelDir = (FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue)
            ? url : url.deletingLastPathComponent()
        let streamNgrams = tuning.streamNgramsExplicit ? tuning.streamNgrams : true
        return try QWEngramRuntime(
            modelDir: modelDir, hal: hal, geometry: geometry,
            maxRows: max(maxRows, 16), streamNgrams: streamNgrams
        )
    }

    private func forEachResidentBuffer(_ visit: (any MTLBuffer, MTLResourceUsage) -> Void) {
        var seen: Set<ObjectIdentifier> = []
        func visitUnique(_ buf: any MTLBuffer, usage: MTLResourceUsage) {
            if seen.insert(ObjectIdentifier(buf)).inserted {
                visit(buf, usage)
            }
        }
        visitUnique(hal.gatedNormScratch, usage: [.read, .write])
        for buf in arena.allBuffers { visitUnique(buf, usage: [.read, .write]) }
        if let lsa = lsaOperator { visitUnique(lsa.region.buffer, usage: [.read, .write]) }
        if let mla = mlaOperator { visitUnique(mla.region.buffer, usage: [.read, .write]) }
        if let mbsa = mbsaOperator { visitUnique(mbsa.region.buffer, usage: [.read, .write]) }
        if let hca = hcaOperator { visitUnique(hca.region.buffer, usage: [.read, .write]) }
        if let eg = engramRuntime {
            for b in eg.activeBuffers { visitUnique(b, usage: [.read, .write]) }
        }
        if let hcaLsa = hcaLsaBuffer { visitUnique(hcaLsa, usage: .read) }
        if let mhc = mhcSplit { visitUnique(mhc.partials, usage: [.read, .write]) }
        if let w4a8 = hal.w4a8Scratch { visitUnique(w4a8.buffer, usage: [.read, .write]) }
        if let ce = coldEvents {
            visitUnique(ce.promoList, usage: [.read, .write])
            visitUnique(ce.bridgeTick, usage: [.read, .write])
            visitUnique(ce.residentIds, usage: [.read, .write])
        }
        if let sm = spanMapIds { visitUnique(sm, usage: [.read, .write]) }
        if geometry.hcaConfig == nil, geometry.blockSparseGQAConfig == nil,
           let bmlp = try? sharedBatchMLP() {
            visitUnique(bmlp.sums.region.buffer, usage: [.read, .write])
            visitUnique(bmlp.downRows.region.buffer, usage: [.read, .write])
        }
        if let df = dflashDrafter {
            for b in df.residentBuffers { visitUnique(b, usage: [.read, .write]) }
            visitUnique(df.targetHidden.region.buffer, usage: [.read, .write])
            for slot in df.sessionSlots {
                visitUnique(slot.kSlab.region.buffer, usage: [.read, .write])
                visitUnique(slot.vSlab.region.buffer, usage: [.read, .write])
            }
        }
        if let ds = dsparkDrafter {
            for b in ds.activeBuffers { visitUnique(b, usage: [.read, .write]) }
        }
        if let dfly = dflyDrafter {
            for b in dfly.activeBuffers { visitUnique(b, usage: [.read, .write]) }
            for b in dfly.weights.allBuffers { visitUnique(b, usage: .read) }
        }
        if let echo = echoDrafter { visitUnique(echo.region.buffer, usage: [.read, .write]) }
        if let ew = echoWeights {
            for b in ew.residentBuffers { visitUnique(b, usage: .read) }
        }
        switch headStorage {
        case .f16(let t), .bf16(let t): visitUnique(t.region.buffer, usage: .read)
        case .q4g(let w): visitUnique(w.blocks.region.buffer, usage: .read)
        }
        if let emb = mtpDeviceEmbedding {
            visitUnique(emb.buffer, usage: .read)
            visitUnique(emb.tokens, usage: [.read, .write])
        }
        if let dh = mtpDraftHead {
            for buf in dh.mappedBuffers { visitUnique(buf, usage: .read) }
        }
        for lw in layersW {
            visitUnique(lw.gu.view.blocks.region.buffer, usage: .read)
            visitUnique(lw.down.blocks.region.buffer, usage: .read)
            if let g = lw.gdn {
                visitUnique(g.inProj.blocks.region.buffer, usage: .read)
                visitUnique(g.out.blocks.region.buffer, usage: .read)
            }
            if let sc = lw.shortConv {
                visitUnique(sc.inProj.blocks.region.buffer, usage: .read)
                visitUnique(sc.outProj.blocks.region.buffer, usage: .read)
            }
            if let a = lw.attn {
                visitUnique(a.qkvProj.blocks.region.buffer, usage: .read)
                visitUnique(a.o.blocks.region.buffer, usage: .read)
                if let gp = a.gateProj { visitUnique(gp.blocks.region.buffer, usage: .read) }
                if let qb = a.qkvBias { visitUnique(qb.region.buffer, usage: .read) }
                if let ob = a.oBias { visitUnique(ob.region.buffer, usage: .read) }
                if let q = a.mbsa?.qkvIdxProj { visitUnique(q.blocks.region.buffer, usage: .read) }
                if let fg = a.mla?.flashGateW { visitUnique(fg.region.buffer, usage: .read) }
                if let fb = a.mla?.flashBias { visitUnique(fb.region.buffer, usage: .read) }
            }
            if let hc = lw.hca {
                if let f = hc.wFusedIn { visitUnique(f.blocks.region.buffer, usage: .read) }
                if let q = hc.wQUpGate { visitUnique(q.blocks.region.buffer, usage: .read) }
                if let oa = hc.woA { visitUnique(oa.blocks.region.buffer, usage: .read) }
                if let ob = hc.woB { visitUnique(ob.blocks.region.buffer, usage: .read) }
                if let qb = hc.indexerWQB { visitUnique(qb.blocks.region.buffer, usage: .read) }
                if let wp = hc.indexerWeightsProj { visitUnique(wp.region.buffer, usage: .read) }
                if let wk = hc.indexerWK { visitUnique(wk.region.buffer, usage: .read) }
                if let kn = hc.indexerKNormW { visitUnique(kn.region.buffer, usage: .read) }
            }
            if let eg = lw.engram {
                visitUnique(eg.wkv.blocks.region.buffer, usage: .read)
                visitUnique(eg.qkWeight.region.buffer, usage: .read)
            }
            if let m = lw.moe {
                if let lat = m.latent {
                    visitUnique(lat.fc1.blocks.region.buffer, usage: .read)
                    visitUnique(lat.fc2.blocks.region.buffer, usage: .read)
                }
                if let gm = m.coldStreamer?.gpuSlotMap { visitUnique(gm, usage: [.read, .write]) }
            }
        }
        if let mw = mtpWeights {
            for b in [mw.fc.blocks.region.buffer, mw.qkvProj.blocks.region.buffer, mw.o.blocks.region.buffer,
                      mw.gu.view.blocks.region.buffer, mw.down.blocks.region.buffer] {
                visitUnique(b, usage: .read)
            }
            if let qb = mw.qkvBias { visitUnique(qb.region.buffer, usage: .read) }
            if let ob = mw.oBias { visitUnique(ob.region.buffer, usage: .read) }
        }
    }

    func allResidentBuffers() -> [any MTLBuffer] {
        var resident: [any MTLBuffer] = []
        forEachResidentBuffer { buf, _ in resident.append(buf) }
        return resident
    }

    func bindResidentResources(_ enc: any MTLComputeCommandEncoder) {
        forEachResidentBuffer { buf, usage in enc.useResource(buf, usage: usage) }
    }
}
