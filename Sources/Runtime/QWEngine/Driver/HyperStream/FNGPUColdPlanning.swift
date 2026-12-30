// FNGPUColdPlanning.swift — HyperStream MoE cold-expert sizing, shared staging pools, and partial DirectIO loading.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWLoad
import QWQuant

enum FNGPUColdPlanning {
    struct Fused3DInfo: Sendable {
        let perExpertBytes: Int
        let totalExpertBytes: Int
        let moeLayers: Int
        let totalExperts: Int
        let topK: Int
        let intermediate: Int
        let hidden: Int
        let guKind: QWWeightView.ContainerKind
        let downKind: QWWeightView.ContainerKind
    }

    struct Plan: Sendable, Equatable {
        let residentExperts: Int
        let totalExperts: Int
        let stagingSlots: Int
        let perExpertBytes: Int
        let moeLayers: Int
        let nonExpertBytes: Int
        let residentWeightsBytes: Int
        let stagingBytes: Int

        var isStreaming: Bool { residentExperts < totalExperts }
        var effectiveWeightsBytes: Int { residentWeightsBytes + stagingBytes }
    }

    /// Probes `.qwp` 3D `mlp.experts.{gate_up_proj,down_proj}` layout for non-SWAR, non-latent MoE layers.
    static func inspectFused3DExperts(
        pack: QWQuant.Pack,
        descriptor d: QWModelDescriptor,
        prefix: String,
        rotatesActivations: Bool,
        isMetal4TensorCapable: Bool = true
    ) -> Fused3DInfo? {
        inspectFused3DExperts(
            tensors: pack.tensors, descriptor: d, prefix: prefix,
            rotatesActivations: rotatesActivations, isMetal4TensorCapable: isMetal4TensorCapable
        )
    }

    static func inspectFused3DExperts(
        tensors: [String: QWQTensorEntry],
        descriptor d: QWModelDescriptor,
        prefix: String,
        rotatesActivations: Bool,
        isMetal4TensorCapable: Bool = true
    ) -> Fused3DInfo? {
        guard let experts = d.numExperts, experts > 1,
              let inter = d.moeIntermediate, inter > 0,
              let topK = d.expertsPerTok, topK > 0,
              d.numLayers > 0 else { return nil }
        let p0 = prefix + "layers.0."
        guard tensors[p0 + "mlp.experts.latent_d"] == nil,
              let gu0 = tensors[p0 + "mlp.experts.gate_up_proj"],
              let dn0 = tensors[p0 + "mlp.experts.down_proj"],
              PlaneLayout.resolve(gu0) == .hq4, PlaneLayout.resolve(dn0) == .hq4,
              !gu0.isSWAR, !dn0.isSWAR,
              gu0.shape.count == 3, dn0.shape.count == 3,
              let guPer = gu0.eHq4, let dnPer = dn0.eHq4,
              guPer > 0, dnPer > 0,
              (gu0.experts ?? gu0.shape[0]) == experts,
              (dn0.experts ?? dn0.shape[0]) == experts else { return nil }
        // W4A8/W8A8 cold prefill requires Metal 4 NAX and matching activation basis (FNGPUColdMoE uses hal.weightBasis).
        if gu0.isInt8NAX || dn0.isInt8NAX {
            guard isMetal4TensorCapable,
                  gu0.isRotatedHQ == rotatesActivations,
                  dn0.isRotatedHQ == rotatesActivations else { return nil }
        }
        let guKind = containerKind(entry: gu0, rotatesActivations: rotatesActivations)
        let downKind = containerKind(entry: dn0, rotatesActivations: rotatesActivations)
        guard guPer == 2 * inter * guKind.rowBytes(k: d.hidden),
              dnPer == d.hidden * downKind.rowBytes(k: inter) else { return nil }
        var totalBytes = 0
        var moeLayers = 0
        for i in 0..<d.numLayers {
            let lp = prefix + "layers.\(i)."
            guard let gu = tensors[lp + "mlp.experts.gate_up_proj"],
                  let dn = tensors[lp + "mlp.experts.down_proj"],
                  let guB = PlaneLayout.hq4.byteCount(gu),
                  let dnB = PlaneLayout.hq4.byteCount(dn),
                  gu.eHq4 == guPer, dn.eHq4 == dnPer,
                  containerKind(entry: gu, rotatesActivations: rotatesActivations) == guKind,
                  containerKind(entry: dn, rotatesActivations: rotatesActivations) == downKind else { return nil }
            totalBytes += guB + dnB
            moeLayers += 1
        }
        guard moeLayers > 0 else { return nil }
        return Fused3DInfo(
            perExpertBytes: guPer + dnPer,
            totalExpertBytes: totalBytes,
            moeLayers: moeLayers,
            totalExperts: experts,
            topK: topK,
            intermediate: inter,
            hidden: d.hidden,
            guKind: guKind,
            downKind: downKind
        )
    }

    static func validateExplicitResidency(requested: Int?, numExperts: Int?, fused3D: Fused3DInfo?) throws {
        guard let req = requested else { return }
        guard let totalE = numExperts, totalE > 1 else {
            throw FNGPUError.notHQ4("explicit --resident-experts-per-layer \(req) unsupported for dense model")
        }
        guard req > 0 else {
            throw FNGPUError.notHQ4("explicit --resident-experts-per-layer must be positive (got \(req))")
        }
        if req < totalE, fused3D == nil {
            throw FNGPUError.notHQ4("explicit --resident-experts-per-layer \(req) unsupported for this expert format or GPU family")
        }
    }

    static func containerKind(entry: QWQTensorEntry, rotatesActivations: Bool) -> QWWeightView.ContainerKind {
        let bits = entry.hqBits
        let group = entry.hqGroup
        if entry.isW4A8 {
            return .w4a8Swiz(group: group, rotated: entry.isRotatedHQ)
        }
        if entry.isW8A8 {
            return .w8a8Swiz(group: group, rotated: entry.isRotatedHQ)
        }
        if rotatesActivations && entry.isSHVQ {
            return .shvq(bits: bits, group: group)
        }
        if rotatesActivations && entry.isIncumbentHQ4 {
            return .incumbentHQ4G32
        }
        return rotatesActivations
            ? .rotatedHQ(bits: bits, group: group)
            : .nativeAffine(bits: bits, group: group)
    }

    /// Chooses shared cold staging slot count: full miss space when <= 256 MiB (enables GPU span-map prefill),
    /// otherwise capped to preserve resident expert slots on 16 GiB machines.
    static func stagingSlots(totalExperts: Int, residentExperts: Int, topK: Int, perExpertBytes: Int) -> Int {
        let coldE = max(0, totalExperts - residentExperts)
        guard coldE > 0 else { return 0 }
        let maxWholeSpanBytes = 256 << 20
        if coldE * max(1, perExpertBytes) <= maxWholeSpanBytes {
            return coldE
        }
        return min(coldE, max(topK * 8, 64))
    }

    /// Computes resident expert count per layer from explicit request or available UMA headroom.
    static func plan(
        totalWeightsBytes: Int,
        totalExpertBytes: Int,
        perExpertBytes: Int,
        moeLayers: Int,
        totalExperts: Int,
        topK: Int,
        requestedResidentExperts: Int?,
        availableBytes: Int,
        fixedOverheadBytes: Int,
        minKVBytes: Int,
        safetyMarginBytes: Int = 256 << 20
    ) -> Plan {
        let nonExpertBytes = max(64 << 20, totalWeightsBytes - totalExpertBytes)
        if let req = requestedResidentExperts, req > 0 {
            let clamped = max(topK, min(totalExperts, req))
            if clamped >= totalExperts {
                return Plan(
                    residentExperts: totalExperts, totalExperts: totalExperts, stagingSlots: 0,
                    perExpertBytes: perExpertBytes, moeLayers: moeLayers, nonExpertBytes: nonExpertBytes,
                    residentWeightsBytes: totalWeightsBytes, stagingBytes: 0
                )
            }
            let slots = stagingSlots(totalExperts: totalExperts, residentExperts: clamped,
                                     topK: topK, perExpertBytes: perExpertBytes)
            let resW = nonExpertBytes + moeLayers * clamped * perExpertBytes
            return Plan(
                residentExperts: clamped, totalExperts: totalExperts, stagingSlots: slots,
                perExpertBytes: perExpertBytes, moeLayers: moeLayers, nonExpertBytes: nonExpertBytes,
                residentWeightsBytes: resW, stagingBytes: slots * perExpertBytes
            )
        }
        let fullRequired = totalWeightsBytes + fixedOverheadBytes + minKVBytes
        if availableBytes <= 0 || fullRequired <= availableBytes {
            return Plan(
                residentExperts: totalExperts, totalExperts: totalExperts, stagingSlots: 0,
                perExpertBytes: perExpertBytes, moeLayers: moeLayers, nonExpertBytes: nonExpertBytes,
                residentWeightsBytes: totalWeightsBytes, stagingBytes: 0
            )
        }
        // Step down resident experts until non-expert trunk + resident experts + staging + overhead + KV fits.
        let layerCost = max(1, moeLayers * perExpertBytes)
        let maxBudget = availableBytes - nonExpertBytes - fixedOverheadBytes - minKVBytes - safetyMarginBytes
        var best = topK
        if maxBudget > 0 {
            let rough = min(totalExperts - 1, max(topK, maxBudget / layerCost))
            var cand = rough
            while cand >= topK {
                let slots = stagingSlots(totalExperts: totalExperts, residentExperts: cand,
                                         topK: topK, perExpertBytes: perExpertBytes)
                let needed = cand * layerCost + slots * perExpertBytes
                if needed <= maxBudget {
                    best = cand
                    break
                }
                cand -= 1
            }
        }
        let aligned = (best >= 16) ? max(topK, (best / 4) * 4) : best
        let slots = stagingSlots(totalExperts: totalExperts, residentExperts: aligned,
                                 topK: topK, perExpertBytes: perExpertBytes)
        let resW = nonExpertBytes + aligned * layerCost
        return Plan(
            residentExperts: aligned, totalExperts: totalExperts, stagingSlots: slots,
            perExpertBytes: perExpertBytes, moeLayers: moeLayers, nonExpertBytes: nonExpertBytes,
            residentWeightsBytes: resW, stagingBytes: slots * perExpertBytes
        )
    }

    static func allocateSharedColdBanks(
        hal: QWHal,
        coldE: Int,
        inter: Int,
        hidden: Int,
        guKind: QWWeightView.ContainerKind,
        downKind: QWWeightView.ContainerKind
    ) throws -> (gu: QWWeightView, down: QWWeightView) {
        let guBytes = coldE * 2 * inter * guKind.rowBytes(k: hidden)
        let downBytes = coldE * hidden * downKind.rowBytes(k: inter)
        guard guBytes > 0, downBytes > 0, guBytes % 2 == 0, downBytes % 2 == 0,
              let guBuf = hal.device.makeBuffer(length: guBytes, options: .storageModeShared),
              let dnBuf = hal.device.makeBuffer(length: downBytes, options: .storageModeShared) else {
            throw FNGPUError.notHQ4("failed to allocate HyperStream cold expert staging pool")
        }
        guBuf.label = "fn-cold-gu"
        dnBuf.label = "fn-cold-down"
        let guPtr = guBuf.contents()
        let dnPtr = dnBuf.contents()
        withExtendedLifetime(guBuf) { _ = memset(guPtr, 0, guBytes) }
        withExtendedLifetime(dnBuf) { _ = memset(dnPtr, 0, downBytes) }
        hal.makeResident([guBuf, dnBuf])
        let guBlocks = QWTensorValue(region: QWMRegion(buffer: guBuf, base: 0, length: guBytes),
                                     offset: 0, shape: QWTensorShape([guBytes / 2], .f16))
        let dnBlocks = QWTensorValue(region: QWMRegion(buffer: dnBuf, base: 0, length: downBytes),
                                     offset: 0, shape: QWTensorShape([downBytes / 2], .f16))
        guard let guView = QWWeightView(blocks: guBlocks, n: coldE * 2 * inter, k: hidden, containerKind: guKind),
              let downView = QWWeightView(blocks: dnBlocks, n: coldE * hidden, k: inter, containerKind: downKind) else {
            throw FNGPUError.notHQ4("invalid HyperStream cold staging weight views")
        }
        return (gu: guView, down: downView)
    }

    /// Loads experts `0..<resE` into writable `.storageModeShared` Metal buffers via DirectIO and wires a dynamic LRU streamer.
    static func loadPartialExpertBanks(
        hal: QWHal,
        io: PlaneIO,
        layerPrefix: String,
        resE: Int,
        totalExperts: Int,
        inter: Int,
        hidden: Int,
        stagingSlots: Int,
        guKind: QWWeightView.ContainerKind,
        downKind: QWWeightView.ContainerKind,
        sharedCold: (gu: QWWeightView, down: QWWeightView)
    ) throws -> (gateUp: QWWeightView, down: QWWeightView, streamer: QWEngineDriver.ColdExpertStreamer) {
        let guRowBytes = guKind.rowBytes(k: hidden)
        let dnRowBytes = downKind.rowBytes(k: inter)
        let guBytes = resE * 2 * inter * guRowBytes
        let dnBytes = resE * hidden * dnRowBytes
        let dnOff = (guBytes + 255) & ~255
        let totalBytes = dnOff + dnBytes
        guard guBytes > 0, dnBytes > 0,
              let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw FNGPUError.notHQ4("\(layerPrefix): failed to allocate writable resident expert bank")
        }
        buf.label = "fn-moe-res-\(layerPrefix)"
        let basePtr = buf.contents()
        let guDst = basePtr
        let dnDst = basePtr.advanced(by: dnOff)
        try withExtendedLifetime(buf) {
            try io.loadSlice(layerPrefix + "mlp.experts.gate_up_proj", layout: .hq4,
                             byteOffset: 0, byteCount: guBytes, into: guDst)
            try io.loadSlice(layerPrefix + "mlp.experts.down_proj", layout: .hq4,
                             byteOffset: 0, byteCount: dnBytes, into: dnDst)
        }
        hal.makeResident([buf])
        let region = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        let guBlocks = QWTensorValue(region: region, offset: 0, shape: QWTensorShape([guBytes / 2], .f16))
        let dnBlocks = QWTensorValue(region: region, offset: dnOff, shape: QWTensorShape([dnBytes / 2], .f16))
        guard let guView = QWWeightView(blocks: guBlocks, n: resE * 2 * inter, k: hidden, containerKind: guKind),
              let dnView = QWWeightView(blocks: dnBlocks, n: resE * hidden, k: inter, containerKind: downKind) else {
            throw FNGPUError.notHQ4("\(layerPrefix): invalid resident expert bank views")
        }
        let coldGuPtr = sharedCold.gu.blocks.region.buffer.contents()
            .advanced(by: sharedCold.gu.blocks.region.base + sharedCold.gu.blocks.offset)
        let coldDnPtr = sharedCold.down.blocks.region.buffer.contents()
            .advanced(by: sharedCold.down.blocks.region.base + sharedCold.down.blocks.offset)
        let streamer = QWEngineDriver.ColdExpertStreamer(
            io: io,
            layerPrefix: layerPrefix,
            residentExperts: resE,
            totalExperts: totalExperts,
            stagingSlots: stagingSlots,
            intermediate: inter,
            hidden: hidden,
            guRowBytes: guRowBytes,
            downRowBytes: dnRowBytes,
            guBasePtr: coldGuPtr,
            downBasePtr: coldDnPtr
        )
        streamer.enableDynamicResidency()
        if let map = streamer.attachGPUSlotMap(device: hal.device) {
            hal.makeResident([map])
        }
        return (gateUp: guView, down: dnView, streamer: streamer)
    }
}
