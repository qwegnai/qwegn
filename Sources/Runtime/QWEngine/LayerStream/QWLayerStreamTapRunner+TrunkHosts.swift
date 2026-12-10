// QWLayerStreamTapRunner+TrunkHosts.swift — Single-layer streaming trunk hosts
// reusing QWEngineDriver, FNGPULayerPasses, and QWInkling2Forward across all model families.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGDN
import QWGEMM
import QWHAL
import QWHead
import QWHyperPLE
import QWKV
import QWLoad
import QWMLP
import QWNorm
import QWQuant
import QWRope

// MARK: - Sub-Arena Allocation Helper

enum QWStreamArenaFactory {
    static func makeSubArena(device: any MTLDevice, bytes: Int, label: String, untracked: Bool = true) throws -> QWSubArena {
        let aligned = max(4096, ((bytes + 4095) / 4096) * 4096)
        let opts: MTLResourceOptions = untracked
            ? [.storageModeShared, .hazardTrackingModeUntracked]
            : .storageModeShared
        let maxBuf = max(4096, (Int(device.maxBufferLength) / 4096) * 4096)
        if aligned <= maxBuf {
            guard let buf = device.makeBuffer(length: aligned, options: opts) else {
                throw QWAllocError.outOfSpace(region: label, asked: aligned, free: 0)
            }
            return QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: aligned))
        }
        var regions: [QWMRegion] = []
        var rem = aligned
        while rem > 0 {
            let chunk = min(maxBuf, rem)
            guard let buf = device.makeBuffer(length: chunk, options: opts) else {
                throw QWAllocError.outOfSpace(region: label, asked: chunk, free: 0)
            }
            regions.append(QWMRegion(buffer: buf, base: 0, length: chunk))
            rem -= chunk
        }
        return QWSubAllocator(regions: regions)
    }

    static func releaseSubArena(_ arena: inout QWSubArena?) {
        arena = nil
    }
}

// MARK: - 1. Standard Trunk Host (Dense, MoE, GQA, GDN, KDA, MLA, HCA, Sandwich, mHC)

final class QWStandardStreamingHost: @unchecked Sendable {
    let driver: QWEngineDriver
    let session: QWEngineSession
    let dummyLayer: QWEngineDriver.LayerW
    let useF32Residual: Bool
    let mhcStreams: Int
    let residualWidth: Int
    let residualDtype: QWDType
    let hasAttn: Bool
    let hasGDN: Bool
    let hasHCA: Bool
    let maxChunk: Int
    let residentBytes: Int

    init(
        hal: QWHal,
        geometry: QWModelGeometry,
        source: any QWStreamingCheckpointSource,
        maxContext: Int,
        chunkSize: Int,
        kvMode: QWKVMode = .f16
    ) throws {
        let numV = geometry.numVirtualLayers
        let allAttn = (0..<numV).filter { geometry.isVirtualLayerFullAttention($0) }
        let allHca = (0..<numV).filter { geometry.isVirtualLayerCompressedAttention($0) }
        let allGdn = (0..<numV).filter { geometry.isVirtualLayerGDN($0) }
        self.hasAttn = !allAttn.isEmpty
        self.hasHCA = !allHca.isEmpty
        self.hasGDN = !allGdn.isEmpty
        self.maxChunk = max(1, min(chunkSize, maxContext))
        self.mhcStreams = geometry.mhcConfig?.streams ?? 1
        self.useF32Residual = (source.sourceKind != .qwp) || (geometry.mhcConfig != nil)
        self.residualWidth = self.mhcStreams * geometry.hidden
        self.residualDtype = self.useF32Residual ? .f32 : .f16

        let attnL = allAttn.first.map { [$0] } ?? []
        let hcaL = allHca.first.map { [$0] } ?? []
        let gdnL = allGdn.first.map { [$0] } ?? []
        var aMap = [Int](repeating: -1, count: numV); for v in allAttn { aMap[v] = 0 }
        var hMap = [Int](repeating: -1, count: numV); for v in allHca { hMap[v] = 0 }
        var gMap = [Int](repeating: -1, count: numV); for v in allGdn { gMap[v] = 0 }

        let weightFormat: QWWeightFormat = (source.sourceKind == .mlxAffine)
            ? .nativeAffine(bits: 8, groupSize: 64) : .hq4G32
        let stdAttnEnabled = hasAttn && !geometry.usesAnyMLA && geometry.hcaConfig == nil
            && geometry.blockSparseGQAConfig == nil && geometry.attentionSinkRelConfig == nil

        let pipes = try QWEngineDriver.resolveCorePipelines(
            hal: hal, weightFormat: weightFormat, mhcConfig: geometry.mhcConfig)
        let mhcSplit = try QWMHCSplitRouter(hal: hal, geometry: geometry)
        let attnPrefill = try QWAttnPrefill(
            hal: hal, backend: .naxX64,
            geometry: geometry, enabled: stdAttnEnabled)
        let pagedAttnPrefill = try QWAttnPagedPrefill(hal: hal, geometry: geometry, kvMode: kvMode, enabled: stdAttnEnabled)
        let pagedAttnPrefillGen = try QWAttnPagedPrefillGeneral(hal: hal, geometry: geometry, enabled: stdAttnEnabled)
        let headVal = try QWHead(hal: hal, geometry: geometry)
        let gdnNormSig = geometry.gdnGatingConfig.map { $0.outputNormAct == .sigmoid }
        let gdnGateSc = geometry.gdnGatingConfig?.outputGateScale ?? 1.0
        let gdnPrefill = try QWGDNPrefill(
            hal: hal, scanBackend: .hybrid, solveBackend: .scalar,
            normSigmoid: gdnNormSig, gateScale: gdnGateSc, enabled: hasGDN)
        let gdnConv = try QWGDNConv(hal: hal, geometry: geometry, enabled: hasGDN)
        let gdnDecode = try QWGDNDecode(hal: hal, normSigmoid: gdnNormSig, gateScale: gdnGateSc, enabled: hasGDN)

        let effectiveRopeRows = max(maxContext + 16, geometry.maxPositionEmbeddings)
        let tableRopeRows = geometry.usesLatentOrCompressedAttention ? 1 : effectiveRopeRows
        let ropeBytes = tableRopeRows * max(1, geometry.rotaryDims) * 4
        let weightsBytes = qwAlignUp(ropeBytes + max(4 << 20, geometry.hidden * 64), 4096)

        let actPlan = QWScratchArenaBuilder.activationBytes(
            geometry: geometry, prefillChunkRows: maxChunk, mtpDrafts: 0,
            maxTokens: maxContext, useGroupedNAX: true, maxBufferLength: Int(hal.device.maxBufferLength))
        let f32Extra = useF32Residual
            ? (2 * maxChunk * geometry.hidden * 4 + maxChunk * max(2 * geometry.intermediate, 2 * geometry.hidden) * 2) : 0
        let actBytes = qwAlignUp(actPlan.actBytes + f32Extra + (16 << 20), 4096)

        let kvLayers = attnL.isEmpty ? [0] : attnL
        let pBytes = QWKVCache.pageBytes(mode: kvMode, geometry: geometry)
        let kvBytes: Int
        if hasAttn {
            let pages = QWEngineDriver.kvPagesPerPool(maxTokens: maxContext + maxChunk)
            kvBytes = qwAlignUp(QWKVCache.tableSlotBytes * 2 * QWKVCache.maxSeqs + 2 * pages * pBytes + (8 << 20), 4096)
        } else {
            kvBytes = qwAlignUp(QWKVCache.tableSlotBytes * 2 * QWKVCache.maxSeqs + 4 * pBytes + (2 << 20), 4096)
        }
        let pCarveBytes = QWEngineDriver.partialsScratchBytes(geometry: geometry, mtpDrafts: 0, maxTokens: maxContext)
        let gdnOneBytes = hasGDN
            ? (QWSlotGeometry.recElems(geometry: geometry) * 4 + QWSlotGeometry.ringElems(geometry: geometry) * 2) : 4096
        let gdnBytes = qwAlignUp(pCarveBytes + gdnOneBytes + (4 << 20), 4096)

        let arena = try QWArena(hal: hal, weights: weightsBytes, activations: actBytes, kv: kvBytes, gdnStates: gdnBytes)
        let wsub = arena.weightsRegion()
        let asub = arena.activationsRegion()
        let gsub = arena.gdnRegion()

        let ropeTables = Self.makeRopeTables(rows: tableRopeRows, maxContext: maxContext, geometry: geometry)
        let ropeApply = try QWRopeApply(tables: ropeTables, hal: hal, weights: wsub, arena: arena, geometry: geometry)
        let dummy = try Self.makeDummyLayer(wsub: wsub, geometry: geometry)
        self.dummyLayer = dummy

        let kvCache = try QWKVCache(
            hal: hal, arena: arena, layers: kvLayers, mode: kvMode,
            geometry: geometry, layerSlidingWindows: kvLayers.map { _ in 0 })
        let pOff = try gsub.allocate(bytes: max(256, pCarveBytes))
        let builtScratch = try QWEngineDriver.makeDecodeAndPrefillScratch(
            asub: asub, gsub: gsub, geometry: geometry, maxPrefillChunk: maxChunk,
            pOff: pOff, pCarveBytes: pCarveBytes, useGroupedNAX: true,
            allocateF32Residuals: useF32Residual)
        let gdnSlots = try QWEngineDriver.buildGDNSlots(
            gsub: gsub, geometry: geometry, gdnLayerCount: gdnL.count,
            mtpDrafts: 0, dflashDrafter: nil, slotCount: 1)

        let lsaOff = QWLSAConfig(mode: .off)
        let mlaCfg = geometry.mlaConfig
        let firstMLAHasGate: Bool = {
            guard let l0 = allAttn.first, mlaCfg?.outputGateMode == .elementWiseFromHidden else { return false }
            let phys = geometry.executionPlan.indices.contains(l0) ? geometry.executionPlan[l0] : l0
            let blk = QWStreamMaterializer.layerPrefix(source: source, layer: phys)
            return source.hasTensor("\(blk)self_attn.gate_proj.weight") || source.hasTensor("\(blk)attention.gate_proj.weight")
        }()
        let mlaOp = try QWMLAAttnOperator.makeIfEnabled(
            hal: hal, geometry: geometry, attnLayers: attnL,
            maxContext: maxContext, maxPrefillChunk: maxChunk, lsaConfig: lsaOff,
            alphaQ: mlaCfg?.alphaQ ?? 1.0, alphaKV: mlaCfg?.alphaKV ?? 1.0,
            indexerKNormIsRMS: mlaCfg?.indexerKNormIsRMS ?? false,
            softmaxScaleOverride: mlaCfg?.softmaxScale,
            oGateInQKV: firstMLAHasGate || (geometry.hybridMLAConfig == nil && mlaCfg?.outputGateMode == .elementWiseFromHidden),
            hasSub2KVBL: false)
        let mbsaOp = try QWMBSAAttnOperator.makeIfEnabled(
            hal: hal, geometry: geometry, attnLayers: attnL,
            kvMode: kvMode, maxContext: maxContext, maxPrefillChunk: maxChunk)
        let hcaOp = try QWHCAAttnOperator.makeIfEnabled(
            hal: hal, geometry: geometry, hcaLayers: hcaL,
            maxContext: maxContext, maxPrefillChunk: maxChunk, lsaConfig: lsaOff)

        let plan = try QWEnginePlan(
            geometry: geometry, modelId: "layer-stream", geometryDigest: "layer-stream",
            prefillChunkRows: maxChunk, kvStorageMode: String(describing: kvMode))
        let kernels = try QWLayerKernelRegistry.resolve(plan: plan)
        guard let embedStub = hal.device.makeBuffer(length: 4096, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "stream.embedStub", asked: 4096, free: 0)
        }
        let hostFinalNorm = try QWStreamMaterializer.loadInterLoopFinalNormOrFallback(
            source: source, geometry: geometry, arena: wsub, hal: hal, fallback: dummy.ln1)
        let dummyHead = QWHeadStorage.f16(dummy.ln1)
        let stdState = QWDriverStandardState(
            pack: nil, embedReader: nil, embedScalesReader: nil, embedBiasesReader: nil,
            arena: arena, kvCache: kvCache, ropeApply: ropeApply,
            attnLayers: attnL, hcaLayers: hcaL, gdnLayers: gdnL, attnDecode: nil,
            pagedAttnPrefill: pagedAttnPrefill, pagedAttnPrefillGeneral: pagedAttnPrefillGen,
            gdnConv: gdnConv, gdnDecode: gdnDecode, gdnPrefill: gdnPrefill,
            head: headVal, pipelines: pipes, mhcSplit: mhcSplit, attnPrefill: attnPrefill,
            gdnIndexMap: gMap, attnIndexMap: aMap, hcaIndexMap: hMap,
            layersW: Array(repeating: dummy, count: geometry.numLayers),
            mtpWeights: nil, echoWeights: nil, mhcExitHead: nil, multimaxParams: nil,
            embedPlane: "", embedRawOff: 0, mtpDeviceEmbedding: nil,
            mtpBatchedMLP: nil, mtpBatchedTrunk: nil, mtpSharedAttentionPartials: nil,
            embedStaging: embedStub, headStorage: dummyHead,
            finalNorm: hostFinalNorm, finalGatedNorm: nil,
            mtpDraftHead: nil, mtpScratch: nil, mtpDraftEncoder: nil, echoDrafter: nil,
            dflashDrafter: nil, dsparkDrafter: nil, gdnReplayCheckpoint: nil,
            mtpPromptEmbeddings: nil, verifyWindow: nil, mtpCache: nil,
            sc: builtScratch.sc, psc: builtScratch.psc,
            lsaOperator: nil, mlaOperator: mlaOp, mbsaOperator: mbsaOp, hcaOperator: hcaOp,
            hcaLsaBuffer: nil, pscBuffer: asub.region.buffer,
            pscByteOffset: asub.region.base + builtScratch.gsOff,
            pscByteLength: max(256, asub.usedBytes - builtScratch.gsOff)
        )
        let capPlan = try QWCapacityPlan.plan(
            nativeWindow: max(maxContext, geometry.maxPositionEmbeddings), requested: maxContext,
            perTokenBytes: 1, fixedBytes: arena.committedBytes,
            availableBytes: max(arena.committedBytes + maxContext, hal.caps.maxWorkingSetBytes),
            yarnAllowed: true)
        let box = QWEngineDriver.StreamingHostBox(
            geometry: geometry, weightFormat: weightFormat, hal: hal, ropeRows: effectiveRopeRows,
            plan: plan, layerKernels: kernels, kvMode: kvMode, capacityPlan: capPlan,
            prefillChunkSize: maxChunk, standardState: stdState, gdnSlot: gdnSlots[0])
        self.driver = QWEngineDriver(streamingBox: box)

        let kvHandle = try kvCache.allocate(promptTokens: hasAttn ? maxContext : 16)
        let slot = gdnSlots[0]
        let sess = QWEngineSession(
            kv: kvHandle, rec: slot.rec, ring: slot.ring,
            recSlab: slot.recSlab, ringSlab: slot.ringSlab,
            shortConvRingSlab: slot.shortConvRingSlab,
            shortConvRing: slot.shortConvRing,
            isSparseMoE: geometry.numExperts > 0)
        if hasAttn {
            sess.attnKVViews = try kvCache.layerViewsAll(kvHandle, layers: attnL)
        }
        self.session = sess
        self.residentBytes = arena.committedBytes
    }

    func installLayer(_ lw: QWEngineDriver.LayerW, at physicalLayer: Int) {
        driver.layersW[physicalLayer] = lw
    }

    func clearLayer(at physicalLayer: Int) {
        driver.layersW[physicalLayer] = dummyLayer
    }

    func readsMHCStream(physicalLayer p: Int) -> Bool {
        guard let mhc = driver.geometry.mhcConfig else { return false }
        return p > mhc.start && p < mhc.end
    }

    func writesMHCStream(physicalLayer p: Int) -> Bool {
        guard let mhc = driver.geometry.mhcConfig else { return false }
        return p >= mhc.start && (p < mhc.end - 1 || (p == mhc.end - 1 && mhc.hasExitHead))
    }

    func encodeResetRowState(_ cb: any MTLCommandBuffer) {
        session.position = 0
        guard hasGDN, let blit = cb.makeBlitCommandEncoder() else { return }
        let recBase = session.recSlab.region.base + session.recSlab.offset
        let ringBase = session.ringSlab.region.base + session.ringSlab.offset
        blit.fill(buffer: session.recSlab.region.buffer, range: recBase..<(recBase + session.recSlab.bytes), value: 0)
        blit.fill(buffer: session.ringSlab.region.buffer, range: ringBase..<(ringBase + session.ringSlab.bytes), value: 0)
        if let scSlab = session.shortConvRingSlab {
            let scBase = scSlab.region.base + scSlab.offset
            blit.fill(buffer: scSlab.region.buffer, range: scBase..<(scBase + scSlab.bytes), value: 0)
        }
        blit.endEncoding()
    }

    func encodeLayerChunk(
        cb: any MTLCommandBuffer,
        visit: Int,
        physicalLayer p: Int,
        weights: QWEngineDriver.LayerW,
        pos: Int,
        rows: Int,
        inBuf: any MTLBuffer,
        inByteOffset: Int,
        outBuf: any MTLBuffer,
        outByteOffset: Int
    ) throws -> QWTensorValue {
        let psc = driver.psc
        let h = driver.geometry.hidden
        let elemB = useF32Residual ? 4 : 2
        let readMHC = readsMHCStream(physicalLayer: p)
        let writeMHC = writesMHCStream(physicalLayer: p)
        let inCols = readMHC ? (mhcStreams * h) : h
        let outCols = writeMHC ? (mhcStreams * h) : h
        let dstIn: QWTensorValue = readMHC ? psc.mhcStream! : (useF32Residual ? psc.x32! : psc.x)
        let srcOut: QWTensorValue = writeMHC ? psc.mhcStream! : (useF32Residual ? psc.x32! : psc.x)

        if let blit = cb.makeBlitCommandEncoder() {
            let rowStrideB = residualWidth * elemB
            let copyB = inCols * elemB
            if copyB == rowStrideB {
                blit.copy(
                    from: inBuf, sourceOffset: inByteOffset,
                    to: dstIn.region.buffer, destinationOffset: dstIn.region.base + dstIn.offset,
                    size: rows * copyB)
            } else {
                for r in 0..<rows {
                    blit.copy(
                        from: inBuf, sourceOffset: inByteOffset + r * rowStrideB,
                        to: dstIn.region.buffer, destinationOffset: dstIn.region.base + dstIn.offset + r * copyB,
                        size: copyB)
                }
            }
            blit.endEncoding()
        }

        guard let enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("failed to create compute encoder for standard visit \(visit)")
        }
        driver.hal.touchKeepAlive(enc)
        driver.activeCB = cb
        driver.activeEnc = enc
        let ctx = QWLayerPrefillContext(
            driver: driver, enc: enc, session: session,
            position: pos, layer: visit, weights: weights, rows: rows,
            mode: .chunked, isIsolatedLayerVisit: true)
        do {
            try driver.layerKernels[p].encodePrefillChunk(ctx)
        } catch {
            let activeEnc = driver.activeEnc ?? enc
            driver.activeEnc = nil
            driver.activeCB = nil
            activeEnc.endEncoding()
            throw error
        }
        let activeEnc = driver.activeEnc ?? enc
        driver.activeEnc = nil
        driver.activeCB = nil
        activeEnc.endEncoding()

        if let blit = cb.makeBlitCommandEncoder() {
            let rowStrideB = residualWidth * elemB
            let copyB = outCols * elemB
            if copyB == rowStrideB {
                blit.copy(
                    from: srcOut.region.buffer, sourceOffset: srcOut.region.base + srcOut.offset,
                    to: outBuf, destinationOffset: outByteOffset,
                    size: rows * copyB)
            } else {
                for r in 0..<rows {
                    blit.copy(
                        from: srcOut.region.buffer, sourceOffset: srcOut.region.base + srcOut.offset + r * copyB,
                        to: outBuf, destinationOffset: outByteOffset + r * rowStrideB,
                        size: copyB)
                }
            }
            blit.endEncoding()
        }
        return srcOut.slice(byteOffset: 0, count: rows * outCols, dtype: residualDtype)
    }

    private static func makeRopeTables(rows: Int, maxContext: Int, geometry: QWModelGeometry) -> QWRopeTables {
        let origMaxPos = geometry.originalMaxPositionEmbeddings
        let nativeYarn = geometry.yarnRopeConfig
        let betaFast = Float(nativeYarn?.betaFast ?? 32.0)
        let betaSlow = Float(nativeYarn?.betaSlow ?? 1.0)
        let yarn: QWYaRNConfig? = maxContext > geometry.maxPositionEmbeddings
            ? QWYaRNConfig.config1M(targetContext: maxContext, originalMaxPosition: origMaxPos, betaFast: betaFast, betaSlow: betaSlow)
            : nativeYarn.map { QWYaRNConfig(factor: Float($0.factor), originalMaxPosition: $0.originalMaxPositionEmbeddings, betaFast: betaFast, betaSlow: betaSlow) }
        return QWRopeTables(rows: rows, yarn: yarn, geometry: geometry)
    }

    private static func makeDummyLayer(wsub: QWSubAllocator, geometry: QWModelGeometry) throws -> QWEngineDriver.LayerW {
        let h = max(32, geometry.hidden)
        let ln = try wsub.allocate(QWTensorShape([h], .f16))
        let blk = try wsub.allocate(QWTensorShape([h], .bf16))
        let view = QWWeightView(blocks: blk, n: 1, k: h, containerKind: .bf16)!
        return QWEngineDriver.LayerW(
            ln1: ln, ln2: ln, gu: QWMLPWeight(view: view), down: view,
            kind: .fullAttention, gdn: nil, attn: nil, moe: nil)
    }
}

// MARK: - 2. HyperStream Trunk Host (`hcCount > 1 && mhcConfig == nil`)

final class QWHyperStreamStreamingHost: @unchecked Sendable {
    let hal: QWHal
    let descriptor: QWModelDescriptor
    let geometry: QWModelGeometry
    let ctx: FNGPUContext
    let arena: QWArena
    let scratch: FNGPUScratch
    let attnState: FNGPUAttnDecodeState?
    let gdnStateRing: QWTensorValue?
    let gdnConvRing: QWTensorValue?
    let gdnStates: [QWTensorValue]
    let gdnConv: [QWTensorValue]
    let pleHistoryRing: QWTensorValue?
    let pleHistory: [QWTensorValue]
    let pleEmbeddings: [Int: FNNgramEmbedding]
    let streamIn: QWTensorValue
    let streamOut: QWTensorValue
    let rope: QWRopeCPU
    let hc: Int
    let width: Int
    let maxChunk: Int
    let residentBytes: Int

    init(
        hal: QWHal,
        descriptor: QWModelDescriptor,
        geometry: QWModelGeometry,
        maxContext: Int,
        chunkSize: Int,
        pleRows: (any FNNgramRows)?,
        kvModeRaw: String = "f16"
    ) throws {
        guard let hcCount = descriptor.hcCount, let lowrank = descriptor.hcLowrank else {
            throw QWEngineDriverError.badConfig("HyperStream host requires hcCount and hcLowrank")
        }
        self.hal = hal
        self.descriptor = descriptor
        self.geometry = geometry
        self.hc = hcCount
        self.width = hcCount * descriptor.hidden
        self.maxChunk = max(1, min(chunkSize, maxContext))
        self.ctx = try FNGPUContext(hal: hal, doors: [], geometry: geometry)

        if let yc = descriptor.yarnRopeConfig {
            self.rope = QWRopeCPU(
                rotaryDim: descriptor.rotaryDims, theta: descriptor.ropeTheta,
                yarnFactor: Float(yc.factor), originalMaxPosition: yc.originalMaxPositionEmbeddings,
                betaFast: Float(yc.betaFast), betaSlow: Float(yc.betaSlow))
        } else {
            self.rope = QWRopeCPU(
                rotaryDim: descriptor.rotaryDims, theta: descriptor.ropeTheta,
                originalMaxPosition: descriptor.maxPositionEmbeddings)
        }

        let compress = max(1, descriptor.indexerCompressRatio ?? 4)
        let kvCap = qwAlignUp(max(maxContext + 16, maxChunk + 16), max(compress, 16))
        let kvMode = try QWQSAKVStorageMode.resolve(kvModeRaw)
        let hasFull = (0..<descriptor.numLayers).contains { descriptor.isFullAttention($0) }
        let hasGDN = (0..<descriptor.numLayers).contains { !descriptor.isFullAttention($0) }
        let hasPLE = !descriptor.pleModuleIndices.isEmpty

        let h = descriptor.hidden
        let convDim = 2 * descriptor.gdnQKHeads * descriptor.gdnHeadDim + descriptor.gdnVHeads * descriptor.gdnHeadDim
        let stateElems = descriptor.gdnVHeads * descriptor.gdnHeadDim * descriptor.gdnHeadDim
        let gdnRingBytes = hasGDN ? (8 * (3 * convDim + stateElems) * 4) : 0
        let pleHistRows = hasPLE ? ((descriptor.pleConvKernel ?? 4) - 1) * (descriptor.ngramSize ?? 3) : 0
        let pleHistBytes = hasPLE ? (8 * pleHistRows * width * 4) : 0
        let attnKVBytes = hasFull ? (kvCap * (2 * descriptor.kvHeads * descriptor.headDim * 4 + (descriptor.indexerHeadDim ?? 128) * 4) + (32 << 20)) : (1 << 20)
        let scratchEst = max(128 << 20, maxChunk * max(width * 24, (descriptor.expertsPerTok ?? 8) * (descriptor.moeIntermediate ?? 1024) * 12) * 4)
        let ropeBytes = hasFull ? (kvCap * descriptor.rotaryDims * 12) : 0
        let actBytes = qwAlignUp(scratchEst + gdnRingBytes + pleHistBytes + ropeBytes + 2 * maxChunk * width * 4 + (32 << 20), 4096)

        let localArena = try QWArena(hal: hal, weights: 4 << 20, activations: actBytes, kv: qwAlignUp(attnKVBytes, 4096), gdnStates: 1 << 20)
        self.arena = localArena
        let act = localArena.activationsRegion()
        let dummySub = localArena.weightsRegion()
        let stubTV = try dummySub.allocate(QWTensorShape([max(64, h)], .bf16))
        let stubView = QWWeightView(blocks: stubTV, n: 1, k: max(64, h), containerKind: .bf16)!

        if hasGDN {
            let cRing = try act.allocate(QWTensorShape([8 * 3 * convDim], .f32))
            let sRing = try act.allocate(QWTensorShape([8 * stateElems], .f32))
            self.gdnConvRing = cRing; self.gdnStateRing = sRing
            self.gdnConv = (0..<8).map { cRing.slice(byteOffset: $0 * 3 * convDim * 4, count: 3 * convDim, dtype: .f32) }
            self.gdnStates = (0..<8).map { sRing.slice(byteOffset: $0 * stateElems * 4, count: stateElems, dtype: .f32) }
        } else {
            self.gdnConvRing = nil; self.gdnStateRing = nil; self.gdnConv = []; self.gdnStates = []
        }

        if hasPLE && pleHistRows > 0 {
            let hCount = pleHistRows * width
            let pRing = try act.allocate(QWTensorShape([8 * hCount], .f32))
            self.pleHistoryRing = pRing
            self.pleHistory = (0..<8).map { pRing.slice(byteOffset: $0 * hCount * 4, count: hCount, dtype: .f32) }
        } else {
            self.pleHistoryRing = nil; self.pleHistory = []
        }

        let dummyGDN: FNGPUGDNMixer? = hasGDN ? FNGPUGDNMixer(
            qkv: stubView, z: stubView, qkvZ: stubView, out: stubView, inProjBA: stubView,
            conv: stubTV, normWeight: stubTV, aLog: stubTV, dtBias: stubTV,
            inProjB: stubTV, inProjA: stubTV, inProjBA32: stubTV,
            states: gdnStates, convState: gdnConv, replayLog: nil,
            vHeads: descriptor.gdnVHeads, kHeads: descriptor.gdnQKHeads,
            kDim: descriptor.gdnHeadDim, vDim: descriptor.gdnHeadDim, convDim: convDim) : nil
        let dummyAttn: FNGPUAttnMixer? = hasFull ? FNGPUAttnMixer(
            bank: stubView, oProj: stubView, qNorm: stubTV, kNorm: stubTV, iqNorm: stubTV, ikNorm: stubTV,
            heads: descriptor.qHeads, kvHeads: descriptor.kvHeads, headDim: descriptor.headDim,
            indexHeads: descriptor.indexerHeads ?? 4, indexKVHeads: descriptor.indexerKvHeads ?? 1,
            indexHeadDim: descriptor.indexerHeadDim ?? 128, rotaryDim: rope.rotaryDim,
            compress: descriptor.indexerCompressRatio ?? 4,
            blockTopK: (descriptor.indexerBudget ?? 2048) / max(1, descriptor.indexerCompressRatio ?? 4),
            bankRows: descriptor.qHeads * 2 * descriptor.headDim + 2 * descriptor.kvHeads * descriptor.headDim
                + ((descriptor.indexerHeads ?? 4) + (descriptor.indexerKvHeads ?? 1)) * (descriptor.indexerHeadDim ?? 128),
            rope: rope) : nil
        let dummyMoE = FNGPUMoE(
            gateAndSharedBF16: stubTV, gateUp: stubView, down: stubView,
            sharedGateUp: stubView, sharedDown: stubView, sharedGateScalar: stubTV,
            experts: descriptor.numExperts ?? 64, topK: descriptor.expertsPerTok ?? 8,
            intermediate: descriptor.moeIntermediate ?? 1024,
            sharedIntermediate: descriptor.sharedExpertIntermediate ?? 1024)
        self.scratch = try FNGPUScratch(
            arena: localArena, T: maxChunk, hidden: h, hc: hcCount, lowrank: lowrank,
            moe: dummyMoE, ple: nil, gdn: dummyGDN, attn: dummyAttn,
            extraEmbedDim: descriptor.pleEmbedDim ?? 0, maxCapacity: kvCap)
        self.attnState = try dummyAttn.map { a in
            try FNGPUAttnDecodeState(arena: localArena, mixer: a, hidden: h, capacity: kvCap, kvMode: kvMode)
        }
        self.streamIn = try act.allocate(QWTensorShape([maxChunk * width], .f32))
        self.streamOut = try act.allocate(QWTensorShape([maxChunk * width], .f32))

        var pleMap: [Int: FNNgramEmbedding] = [:]
        if let rows = pleRows, let ng = descriptor.ngramSize, let hpn = descriptor.headsPerNgram,
           let baseV = descriptor.ngramVocabSizeBase, let seed = descriptor.ngramSeed {
            let eos = Int64(descriptor.eosTokenIds.first ?? 0)
            for (pleIdx, lIdx) in descriptor.pleModuleIndices.enumerated() {
                pleMap[lIdx] = FNNgramEmbedding(
                    vocab: descriptor.vocab, ngram: ng, headsPerNgram: hpn,
                    baseVocab: baseV, seed: seed, eos: eos, pleLayerIndex: pleIdx, rows: rows)
            }
        }
        self.pleEmbeddings = pleMap
        self.residentBytes = arena.committedBytes
    }

    func encodeResetRowState(_ cb: any MTLCommandBuffer, layer: FNGPULayerWeights) {
        if case .gdn(let g) = layer.mixer { g.resetParities() }
        layer.ple?.parity = 0
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        if let r = gdnStateRing {
            let b = r.region.base + r.offset
            blit.fill(buffer: r.region.buffer, range: b..<(b + r.bytes), value: 0)
        }
        if let c = gdnConvRing {
            let b = c.region.base + c.offset
            blit.fill(buffer: c.region.buffer, range: b..<(b + c.bytes), value: 0)
        }
        if let p = pleHistoryRing {
            let b = p.region.base + p.offset
            blit.fill(buffer: p.region.buffer, range: b..<(b + p.bytes), value: 0)
        }
        blit.endEncoding()
    }

    func prewarmPLEIfNeeded(layerIndex: Int, config: QWLayerStreamTapConfig) throws {
        guard let emb = pleEmbeddings[layerIndex],
              let hfRows = emb.rows as? QWHFPLENgramRows else { return }
        let hc = (emb.ngram - 1) * emb.headsPerNgram
        guard hc > 0 else { return }
        var rowIDs: [Int] = []
        rowIDs.reserveCapacity(config.totalTokens * hc)
        var scratchIDs = [UInt32](repeating: 0, count: hc)
        for rowIdx in 0..<config.rowCount {
            let start = config.rowOffsets[rowIdx]
            let len = config.rowLengths[rowIdx]
            let rowToks64 = (0..<len).map { Int64(config.activeInputIds[start + $0]) }
            scratchIDs.withUnsafeMutableBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                for t in 0..<len {
                    emb.writeTokenRowIds(into: base, tokens: rowToks64, startPos: t, t: 0)
                    for hIdx in 0..<hc { rowIDs.append(Int(base[hIdx])) }
                }
            }
        }
        _ = try hfRows.prewarm(rowIDs: rowIDs)
    }

    func stagePLEIfNeeded(layerIndex: Int, rowTokens: [Int64], pos: Int, rows: Int) {
        guard let emb = pleEmbeddings[layerIndex], rows > 0 else { return }
        let dst = arena.cpuPointer(of: scratch.pleEmbed).assumingMemoryBound(to: Float.self)
        let addr = Int(bitPattern: dst)
        withExtendedLifetime(scratch.pleEmbed.region.buffer) {
            QWPLEOperator.stageTargets([(emb, addr)], history: rowTokens, startPos: pos, count: rows)
        }
    }

    func encodeLayerChunk(
        cb: any MTLCommandBuffer,
        layer: FNGPULayerWeights,
        pos: Int,
        rows: Int,
        inBuf: any MTLBuffer,
        inByteOffset: Int,
        outBuf: any MTLBuffer,
        outByteOffset: Int
    ) throws -> QWTensorValue {
        scratch.T = rows
        let bytes = rows * width * 4
        if let blit = cb.makeBlitCommandEncoder() {
            blit.copy(
                from: inBuf, sourceOffset: inByteOffset,
                to: streamIn.region.buffer, destinationOffset: streamIn.region.base + streamIn.offset,
                size: bytes)
            blit.endEncoding()
        }
        guard var enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("failed to create compute encoder for HyperStream layer \(layer.index)")
        }
        hal.touchKeepAlive(enc)
        do {
            try FNGPULayerPasses.layerPrefill(
                &enc, cb: cb, ctx: ctx, layer: layer, s: scratch,
                stream: streamIn, out: streamOut, attnState: attnState, pos: pos,
                pleEmbed: layer.ple != nil ? scratch.pleEmbed : nil,
                inInject: nil, deferOutInject: false)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
        if let blit = cb.makeBlitCommandEncoder() {
            blit.copy(
                from: streamOut.region.buffer, sourceOffset: streamOut.region.base + streamOut.offset,
                to: outBuf, destinationOffset: outByteOffset,
                size: bytes)
            blit.endEncoding()
        }
        return streamOut.slice(byteOffset: 0, count: rows * width, dtype: .f32)
    }
}

// MARK: - 3. Inkling-2 Trunk Host (`descriptor.inkling2Config != nil`)

final class QWInkling2StreamingHost: @unchecked Sendable {
    let hal: QWHal
    let descriptor: QWModelDescriptor
    let ink2: QWModelDescriptor.Inkling2Config
    let session: QWInkling2Session
    let forward: QWInkling2Forward
    let globalArena: QWSubArena
    let residentBytes: Int

    struct LoopVisitState: Sendable {
        var blocksSlots: [Int] = []
        var preludeBlocksCount: Int = 0
        var lastBankStateCount: Int = 0
        var bankValid: Bool = false
    }

    init(
        hal: QWHal,
        descriptor: QWModelDescriptor,
        ink2: QWModelDescriptor.Inkling2Config,
        source: any QWStreamingCheckpointSource,
        maxContext: Int,
        chunkSize: Int,
        kvModeRaw: UInt32 = 0
    ) throws {
        self.hal = hal
        self.descriptor = descriptor
        self.ink2 = ink2
        self.session = try QWInkling2Session(
            device: hal.device, descriptor: descriptor, ink2: ink2,
            capacity: max(maxContext + 16, chunkSize + 16), kvModeRaw: kvModeRaw,
            enableSpeculative: false, enableQWPScratch: source.sourceKind == .qwp,
            prefillChunkSize: chunkSize, singleVisitState: true)

        let mdl = QWStreamMaterializer.modelPrefix(source: source)
        let loopLayers = max(1, ink2.loopCoreEnd - ink2.loopCoreStart)
        let mqBytes = loopLayers * 4 * descriptor.hidden * 4 + (1 << 20)
        let gArena = try QWStreamArenaFactory.makeSubArena(device: hal.device, bytes: mqBytes, label: "ink2.msgQueries")
        let mqTV = try source.loadTensor(names: ["\(mdl)message_queries"], dtype: .f32, transform: .none, into: gArena, hal: hal)
        let stubTV = try gArena.allocate(QWTensorShape([descriptor.hidden], .bf16))
        let stubS = QWStreamMaterializer.sliceFrom(stubTV)
        let stubWeights = QWInkling2Weights(
            embedTokens: stubS, embedNorm: stubS,
            lmHeadSlice: nil, lmHeadTV: nil, lmHeadBank: nil, lmHeadStorage: .bf16(stubTV),
            finalNorm: stubS, finalInputQuery: stubS,
            messageQueries: QWStreamMaterializer.sliceFrom(mqTV),
            layers: [], residentBuffers: [gArena.region.buffer],
            hasVisionWeights: false, weightBasis: source.weightBasis,
            isQuantizedQWP: source.sourceKind == .qwp)
        self.globalArena = gArena
        self.forward = try QWInkling2Forward(hal: hal, weights: stubWeights, session: session, lsaOperator: nil)
        self.residentBytes = session.residentStateBytes + session.scratchBytes + gArena.totalCapacityBytes
    }

    func encodeResetRowState(_ cb: any MTLCommandBuffer) {
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        blit.fill(buffer: session.convStatesSlab, range: 0..<session.convStatesSlab.length, value: 0)
        blit.endEncoding()
    }

    func encodeVisitChunk(
        cb: any MTLCommandBuffer,
        visit: Int,
        physicalLayer lIdx: Int,
        weights lw: QWInkling2Weights.LayerWeights,
        tokenStart: Int,
        posOffset: Int,
        rows t: Int,
        preState: LoopVisitState,
        pingPong: QWActivationPingPongStore,
        inBuf: any MTLBuffer,
        inByteOffset: Int,
        outBuf: any MTLBuffer,
        outByteOffset: Int,
        captureTapBuf: (any MTLBuffer)? = nil,
        tapSlot: Int? = nil
    ) throws -> LoopVisitState {
        let h = descriptor.hidden
        let xBytes = t * h * 2
        if let blit = cb.makeBlitCommandEncoder() {
            blit.copy(from: inBuf, sourceOffset: inByteOffset, to: session.xBuf, destinationOffset: 0, size: xBytes)
            blit.endEncoding()
        }
        // Restore persisted AttnRes ring slots, loop prelude, and loop bank for this token slice.
        for s in preState.blocksSlots {
            try pingPong.readInk2Plane(.blocksRing(s), tokenStart: tokenStart, tokenCount: t,
                                       into: session.blocksRingBuf, dstOffset: s * xBytes)
        }
        if lIdx == ink2.loopCoreStart && visit != lIdx {
            try pingPong.readInk2Plane(.prelude, tokenStart: tokenStart, tokenCount: t,
                                       into: session.preludeBuf, dstOffset: 0)
        }
        let willUseExistingBank = preState.bankValid && lIdx >= ink2.loopCoreStart
            && lIdx < ink2.loopCoreEnd && !(lIdx == ink2.loopCoreStart && visit != lIdx)
        if willUseExistingBank {
            for st in 0..<preState.lastBankStateCount {
                try pingPong.readInk2Plane(.bank(st), tokenStart: tokenStart, tokenCount: t,
                                           into: session.bankBuf, dstOffset: st * t * h * 4)
            }
        }

        var state = preState
        var curXBuf: any MTLBuffer = session.xBuf
        var curXOff = 0
        var activeEnc: (any MTLComputeCommandEncoder)?
        func getEncoder(_: Ink2Stage?) throws -> any MTLComputeCommandEncoder {
            if let existing = activeEnc { return existing }
            guard let enc = cb.makeComputeCommandEncoder() else {
                throw QWInkling2Error.badState("failed to create compute encoder for visit \(visit)")
            }
            hal.touchKeepAlive(enc)
            activeEnc = enc
            return enc
        }

        let kv = session.visitKV(for: visit, slot: session.primarySlotState)
        let cBase = session.convSlotBase(for: visit)
        try forward.encodeVisitChunk(
            visit: visit, lIdx: lIdx, lw: lw, kv: kv,
            convSlotBase: cBase, convSlab: session.convStatesSlab,
            t: t, posOffset: posOffset,
            curXBuf: &curXBuf, curXOff: &curXOff,
            blocksSlots: &state.blocksSlots,
            preludeBlocksCount: &state.preludeBlocksCount,
            lastBankStateCount: &state.lastBankStateCount,
            bankValid: &state.bankValid,
            updateState: true, useSlotLSA: false, forceDenseAttention: true,
            captureTapBuf: captureTapBuf, tapSlot: tapSlot,
            cb: cb, beginEncoder: getEncoder, setEncoder: { activeEnc = $0 })
        activeEnc?.endEncoding()

        if let blit = cb.makeBlitCommandEncoder() {
            blit.copy(from: curXBuf, sourceOffset: curXOff, to: outBuf, destinationOffset: outByteOffset, size: xBytes)
            blit.endEncoding()
        }
        return state
    }

    func persistVisitAuxPlanes(
        visit: Int,
        physicalLayer lIdx: Int,
        tokenStart: Int,
        rows t: Int,
        postState: LoopVisitState,
        pingPong: QWActivationPingPongStore
    ) throws {
        let h = descriptor.hidden
        if lIdx == ink2.loopCoreStart && visit == lIdx {
            try pingPong.writeInk2Plane(.prelude, tokenStart: tokenStart, tokenCount: t,
                                        from: session.preludeBuf, srcOffset: 0)
        } else if lIdx == ink2.loopCoreStart && visit != lIdx {
            for st in 0..<postState.lastBankStateCount {
                try pingPong.writeInk2Plane(.bank(st), tokenStart: tokenStart, tokenCount: t,
                                            from: session.bankBuf, srcOffset: st * t * h * 4)
            }
        }
        if ink2.isAttnResBlockBoundary(lIdx), let newSlot = postState.blocksSlots.last {
            try pingPong.writeInk2Plane(.blocksRing(newSlot), tokenStart: tokenStart, tokenCount: t,
                                        from: session.blocksRingBuf, srcOffset: newSlot * t * h * 2)
        }
    }
}
