import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant

// FlashNext per-layer embedding dispatches (Sources/QWMetal/qwple.metal).
extension QWGemm {
    /// gv f32 [T, W] = sigmoid(sign(g) sqrt(|g|)) * vals, g = <keyNorm, queryNorm> per (token, stream) / sqrt(H).
    public static func encodeFnPLEGate(_ enc: any MTLComputeCommandEncoder, hal: QWHal, keyNorm: QWTensorValue,
                                       queryNorm: QWTensorValue, vals: QWTensorValue, gv: QWTensorValue,
                                       rows: Int, hidden: Int, hc: Int, valStride: Int? = nil) throws {
        if let valStride { precondition(valStride >= hidden) }
        enc.setComputePipelineState(try hal.pipeline(valStride == nil ? "qwg_ple_gate" : "qwg_ple_gate_strided"))
        enc.bindTensors(keyNorm, queryNorm, vals, gv, startIndex: 0)
        enc.setUInt32s(hidden, hc, startIndex: 4)
        if let valStride { enc.setUInt32s(valStride, startIndex: 6) }
        enc.dispatchThreadgroups(MTLSize(width: rows * hc, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// Fused key norm + PLE gate + conv norm over packed `kv` [T, kvStride], emitting `gv` and `gvNorm` [T, W].
    public static func encodeFnPLEFusedGateNorm(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                                kv: QWTensorValue, queryNorm: QWTensorValue,
                                                normKey: QWTensorValue, normConv: QWTensorValue,
                                                gv: QWTensorValue, gvNorm: QWTensorValue,
                                                rows: Int, hidden: Int, hc: Int, kvStride: Int, eps: Float) throws {
        precondition(kvStride >= hc * hidden)
        let pso = try hal.pipeline("qwg_ple_fused_gate_norm")
        enc.setComputePipelineState(pso)
        enc.bindTensors(kv, queryNorm, normKey, normConv, gv, gvNorm, startIndex: 0)
        enc.setUInt32s(hidden, hc, kvStride, startIndex: 6)
        enc.setPod(eps, index: 9)
        enc.dispatchCheckedThreadgroups(MTLSize(width: hc, height: rows, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                        pipeline: pso)
    }

    /// out f32 [T, W] = (residual ? residual + : 0) gv + SiLU(causal dilated depthwise conv over gvNorm).
    public static func encodeFnPLEConv(_ enc: any MTLComputeCommandEncoder, hal: QWHal, gv: QWTensorValue,
                                       gvNorm: QWTensorValue, convWeight: QWTensorValue, out: QWTensorValue,
                                       rows: Int, width: Int, kernel: Int, dilation: Int,
                                       hist: QWTensorValue? = nil, residual: QWTensorValue? = nil) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_ple_conv"))
        enc.bindTensors(gv, gvNorm, convWeight, out, startIndex: 0)
        enc.setUInt32s(width, kernel, dilation, rows, startIndex: 4)
        // No history: bind any buffer; HL = 0 means the kernel never reads it.
        (hist ?? gv).bind(enc, index: 8)
        enc.setUInt32s(hist == nil ? 0 : (kernel - 1) * dilation, startIndex: 9)
        (residual ?? gv).bind(enc, index: 10)
        enc.setUInt32s(residual == nil ? 0 : 1, startIndex: 11)
        enc.dispatchThreads(MTLSize(width: width, height: rows, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    /// Roll the PLE conv history: newHist = last HL rows of [oldHist | gvNorm]. HL = (K-1)*dilation.
    public static func encodeFnPLEHistory(_ enc: any MTLComputeCommandEncoder, hal: QWHal, oldHist: QWTensorValue,
                                          gvNorm: QWTensorValue, newHist: QWTensorValue, width: Int, historyRows: Int, rows: Int) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_ple_hist"))
        enc.bindTensors(oldHist, gvNorm, newHist, startIndex: 0)
        enc.setUInt32s(width, historyRows, rows, startIndex: 3)
        enc.dispatchThreads(MTLSize(width: width, height: historyRows, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    /// Roll all `rows` (1..<8) contiguous 8-slot PLE rollback ring entries in one parallel dispatch.
    public static func encodeFnPLEHistoryRing(_ enc: any MTLComputeCommandEncoder, hal: QWHal, oldHist: QWTensorValue,
                                              gvNorm: QWTensorValue, ringBase: QWTensorValue, width: Int,
                                              historyRows: Int, rows: Int, parity: Int) throws {
        precondition(rows >= 1 && rows < 8, "8-slot PLE history ring requires rows in 1..<8")
        enc.setComputePipelineState(try hal.pipeline("qwg_ple_hist"))
        enc.bindTensors(oldHist, gvNorm, ringBase, startIndex: 0)
        let tPacked = UInt32(0x8000_0000) | (UInt32(parity & 7) << 24) | UInt32(rows & 0x00FF_FFFF)
        var wU = UInt32(width), hlU = UInt32(historyRows), tU = tPacked
        enc.setBytes(&wU, length: 4, index: 3)
        enc.setBytes(&hlU, length: 4, index: 4)
        enc.setBytes(&tU, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: width, height: historyRows, depth: rows),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}

public enum FNPLEBackingMode: String, Sendable {
    case gpuShared = "GPU shared (UMA zero-copy)"
    case mmapStream = "CPU mmap stream"
    case preadStream = "CPU pread stream"

    public func residencyDescription(residentBytes: Int, fileBytes: Int) -> String {
        switch self {
        case .gpuShared:
            return String(format: "%@, %.2f GB", rawValue, Double(residentBytes) / Double(1 << 30))
        case .mmapStream:
            return String(format: "%@ (%.2f GB host, 0.00 GB GPU)", rawValue, Double(fileBytes) / Double(1 << 30))
        case .preadStream:
            return "\(rawValue) (0.00 GB GPU)"
        }
    }
}

/// Resident Metal view over a QNGRAM v3 `vq2g32` or `vq4g32` file for zero-`pread` GPU PLE gather.
public struct FNGPUPLETable: @unchecked Sendable {
    public let buffer: any MTLBuffer
    public let headDim: Int
    public let entryCount: Int
    public let dataOffset: Int
    public let rowsPerSector: Int
    public let rowBytes: Int
    public let dtype: QWNgramDType

    public init(buffer: any MTLBuffer, headDim: Int, entryCount: Int,
                dataOffset: Int, rowsPerSector: Int, rowBytes: Int,
                dtype: QWNgramDType = .vq2g32) {
        self.buffer = buffer
        self.headDim = headDim
        self.entryCount = entryCount
        self.dataOffset = dataOffset
        self.rowsPerSector = rowsPerSector
        self.rowBytes = rowBytes
        self.dtype = dtype
    }

    public init?(binRows: FNNgramBinRows, device: any MTLDevice) {
        guard let buf = binRows.makeResidentGPUBuffer(device: device) else { return nil }
        self.buffer = buf
        self.headDim = binRows.headDim
        self.entryCount = binRows.entryCount
        self.dataOffset = binRows.dataOffset
        self.rowsPerSector = binRows.rowsPerSector
        self.rowBytes = binRows.rowBytes
        self.dtype = binRows.dtype
    }

    public static func isResidentMappingAdmissible(binRows: FNNgramBinRows, weightsURL: URL,
                                                   packDiskBytes: Int? = nil,
                                                   hasPLE: Bool, streamNgrams: Bool, hal: QWHal,
                                                   weightsEstimate: Int, fixedScratchBytes: Int,
                                                   minKVBytes: Int, availableBytes: Int,
                                                   osReserveGiB: Double? = nil) -> Bool {
        guard hasPLE, !streamNgrams else { return false }
        let resolvedPackBytes = packDiskBytes
            ?? ((try? FileManager.default.attributesOfItem(atPath: weightsURL.path)[.size] as? Int) ?? 0)
        let liveSnap = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
        let liveAvail = QWCapacityBudget.availableBytes(osReserveGiB: osReserveGiB, physicalMemoryBytes: liveSnap.physicalBytes)
        let physBytes = (availableBytes > 0 && availableBytes < liveAvail)
            ? (availableBytes + max(0, liveSnap.physicalBytes - liveAvail))
            : liveSnap.physicalBytes
        let snap = QWDeviceMemorySnapshot(
            physicalBytes: physBytes,
            reclaimableBytes: liveSnap.reclaimableBytes,
            maxWorkingSetBytes: liveSnap.maxWorkingSetBytes
        )
        return QWResidencyAdmission.isPLEAdmissible(
            weightsEstimate: weightsEstimate, packDiskBytes: resolvedPackBytes,
            fixedScratchBytes: fixedScratchBytes, pleFileBytes: binRows.fileBytes,
            minKVBytes: minKVBytes, osReserveGiB: osReserveGiB, snapshot: snap)
    }

    public static func openIfAdmissible(backing: any FNNgramRows, weightsURL: URL,
                                        packDiskBytes: Int? = nil,
                                        hasPLE: Bool, streamNgrams: Bool = false, hal: QWHal,
                                        weightsEstimate: Int, fixedScratchBytes: Int,
                                        minKVBytes: Int, availableBytes: Int,
                                        osReserveGiB: Double? = nil) -> FNGPUPLETable? {
        guard ProcessInfo.processInfo.environment["QWG_PLE_GPU_GATHER"] != "0",
              let binRows = backing as? FNNgramBinRows,
              (binRows.dtype == .vq2g32 || binRows.dtype == .vq4g32),
              isResidentMappingAdmissible(
                  binRows: binRows, weightsURL: weightsURL, packDiskBytes: packDiskBytes,
                  hasPLE: hasPLE, streamNgrams: streamNgrams,
                  hal: hal, weightsEstimate: weightsEstimate, fixedScratchBytes: fixedScratchBytes,
                  minKVBytes: minKVBytes, availableBytes: availableBytes, osReserveGiB: osReserveGiB) else { return nil }
        return FNGPUPLETable(binRows: binRows, device: hal.device)
    }

    public static func resolveBacking(assetsURL: URL, weightsURL: URL,
                                      packDiskBytes: Int? = nil,
                                      hasPLE: Bool, streamNgrams: Bool,
                                      streamNgramsExplicit: Bool = false, hal: QWHal,
                                      weightsEstimate: Int, fixedScratchBytes: Int,
                                      retainedPrefillBytes: ((Int) -> Int)? = nil,
                                      ngramRowCacheBytes: Int = 64 << 20,
                                      requestedWarmCacheBytes: Int = 0,
                                      requestedSessions: Int = 4,
                                      minKVBytes: Int, availableBytes: Int,
                                      osReserveGiB: Double? = nil) throws -> (
        rows: any FNNgramRows,
        gpuTable: FNGPUPLETable?,
        residentBytes: Int,
        backingMode: FNPLEBackingMode,
        residencyNote: String?
    ) {
        let baseRows = try FNNgramRowsLoader.open(assetsURL: assetsURL, mapped: false)
        let resolvedPackBytes = packDiskBytes
            ?? ((try? FileManager.default.attributesOfItem(atPath: weightsURL.path)[.size] as? Int) ?? 0)
        let effectiveWeights = max(weightsEstimate, resolvedPackBytes)
        let pleDiskBytes = (baseRows as? FNNgramBinRows)?.fileBytes ?? 0
        let retainedWithPLE = retainedPrefillBytes?(effectiveWeights + pleDiskBytes + fixedScratchBytes + minKVBytes) ?? 0
        let retainedStreaming = retainedPrefillBytes?(effectiveWeights + ngramRowCacheBytes + fixedScratchBytes + minKVBytes) ?? 0
        var effectiveStream = streamNgrams
        var autoStreamed = false
        if hasPLE, !streamNgrams, !streamNgramsExplicit, requestedWarmCacheBytes > 0,
           let binRows = baseRows as? FNNgramBinRows {
            let snap = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
            if QWResidencyAdmission.shouldAutoStreamPLE(
                weightsEstimate: weightsEstimate, packDiskBytes: resolvedPackBytes,
                baseScratchBytes: fixedScratchBytes,
                retainedPrefillWithPLE: retainedWithPLE,
                retainedPrefillStreaming: retainedStreaming,
                pleFileBytes: binRows.fileBytes,
                ngramRowCacheBytes: ngramRowCacheBytes,
                minKVBytes: minKVBytes,
                requestedWarmCacheBytes: requestedWarmCacheBytes,
                requestedSessions: requestedSessions,
                osReserveGiB: osReserveGiB, snapshot: snap
            ) {
                effectiveStream = true
                autoStreamed = true
            }
        }
        let residentScratch = fixedScratchBytes + max(0, retainedWithPLE)
        let gpuPLE = openIfAdmissible(
            backing: baseRows, weightsURL: weightsURL, packDiskBytes: resolvedPackBytes,
            hasPLE: hasPLE, streamNgrams: effectiveStream,
            hal: hal, weightsEstimate: weightsEstimate, fixedScratchBytes: residentScratch,
            minKVBytes: minKVBytes, availableBytes: availableBytes, osReserveGiB: osReserveGiB)
        if let gpuPLE {
            let mode = FNPLEBackingMode.gpuShared
            return (baseRows, gpuPLE, gpuPLE.buffer.length, mode,
                    hasPLE ? mode.residencyDescription(residentBytes: gpuPLE.buffer.length, fileBytes: gpuPLE.buffer.length) : nil)
        }
        if let binRows = baseRows as? FNNgramBinRows,
           isResidentMappingAdmissible(
               binRows: binRows, weightsURL: weightsURL, packDiskBytes: resolvedPackBytes,
               hasPLE: hasPLE, streamNgrams: effectiveStream,
               hal: hal, weightsEstimate: weightsEstimate, fixedScratchBytes: residentScratch,
               minKVBytes: minKVBytes, availableBytes: availableBytes, osReserveGiB: osReserveGiB) {
            let mappedRows = try FNNgramRowsLoader.open(assetsURL: assetsURL, mapped: true)
            let mode = FNPLEBackingMode.mmapStream
            return (mappedRows, nil, binRows.fileBytes, mode,
                    hasPLE ? mode.residencyDescription(residentBytes: 0, fileBytes: binRows.fileBytes) : nil)
        }
        let mode = FNPLEBackingMode.preadStream
        let note: String?
        if hasPLE && autoStreamed {
            note = "CPU pread stream (auto-selected to preserve warm prefix cache on tight UMA; pass --no-stream-ngrams to force resident PLE)"
        } else {
            note = hasPLE ? mode.residencyDescription(residentBytes: 0, fileBytes: 0) : nil
        }
        return (baseRows, nil, 0, mode, note)
    }
}

extension QWGemm {
    /// Gathers `numTargets * rowsPerTarget` VQ2_G32/VQ4_G32 rows directly from resident `table.buffer`.
    public static func encodeFnPLEVQ2Gather(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                            table: FNGPUPLETable, rowIds: QWTensorValue,
                                            targetFloatOffsets: QWTensorValue, outRegion: QWMRegion,
                                            rowsPerTarget: Int, numTargets: Int,
                                            applyH32: Bool = false) throws {
        guard rowsPerTarget > 0, numTargets > 0 else { return }
        precondition(table.headDim % 32 == 0, "VQ PLE gather requires headDim % 32 == 0")
        let isVQ4 = table.dtype == .vq4g32
        let pso = try hal.pipeline(isVQ4 ? "qwg_ple_vq4_gather" : "qwg_ple_vq2_gather")
        enc.setComputePipelineState(pso)
        enc.setBuffer(table.buffer, offset: 0, index: 0)
        rowIds.bind(enc, index: 1)
        targetFloatOffsets.bind(enc, index: 2)
        enc.setBuffer(outRegion.buffer, offset: outRegion.base, index: 3)
        enc.setUInt32s(table.headDim, rowsPerTarget, numTargets,
                       table.dataOffset, table.rowsPerSector, table.rowBytes,
                       applyH32 ? 1 : 0, startIndex: 4)
        let groupsPerRow = table.headDim / 32
        let totalTeams = numTargets * rowsPerTarget * groupsPerRow
        let teamsPerTG = isVQ4 ? 32 : 16
        let tgs = max(1, min(1024, (totalTeams + teamsPerTG - 1) / teamsPerTG))
        enc.dispatchCheckedThreadgroups(MTLSize(width: tgs, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                        pipeline: pso)
    }

    /// Computes n-gram PLE row IDs on-device matching `FNNgramEmbedding.writeTokenRowIds` bit-for-bit.
    public static func encodeFnPLENgramRowIds(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        tokens: QWTensorValue,
        multipliers: QWTensorValue,
        headSizes: QWTensorValue,
        headOffsets: QWTensorValue,
        rowIds: QWTensorValue,
        eosToken: Int64,
        numTargets: Int,
        rows: Int,
        ngram: Int,
        headsPerNgram: Int,
        prefix: (Int64, Int64, Int64, Int64)
    ) throws {
        guard numTargets > 0, rows > 0, (2...5).contains(ngram), headsPerNgram > 0 else { return }
        struct QWPLEHashParams {
            var eosToken: Int64
            var prefix: (Int64, Int64, Int64, Int64)
            var numTargets: UInt32
            var rows: UInt32
            var ngram: UInt32
            var headsPerNgram: UInt32
            var prefixLen: UInt32
            var pad: UInt32
        }
        let hc = (ngram - 1) * headsPerNgram
        let total = numTargets * rows * hc
        let pso = try hal.pipeline("qwg_ple_ngram_row_ids")
        enc.setComputePipelineState(pso)
        enc.bindTensors(tokens, multipliers, headSizes, headOffsets, rowIds, startIndex: 0)
        let params = QWPLEHashParams(
            eosToken: eosToken,
            prefix: prefix,
            numTargets: UInt32(numTargets),
            rows: UInt32(rows),
            ngram: UInt32(ngram),
            headsPerNgram: UInt32(headsPerNgram),
            prefixLen: UInt32(ngram - 1),
            pad: 0
        )
        enc.setPod(params, index: 5)
        let tgW = min(256, max(32, ((total + 31) / 32) * 32))
        enc.dispatchCheckedThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1),
            pipeline: pso
        )
    }

    /// Residual injection into the HC streams: out[t, c, :] = base[t, c, :] + src[t, :] * inj[t, c].
    public static func encodeFnInject(_ enc: any MTLComputeCommandEncoder, hal: QWHal, base: QWTensorValue,
                                      src: QWTensorValue, inj: QWTensorValue, out: QWTensorValue,
                                      rows: Int, hidden: Int, hc: Int) throws {
        let pso = try hal.pipeline("qwg_inject")
        enc.setComputePipelineState(pso)
        enc.bindTensors(base, src, inj, out, startIndex: 0)
        enc.setUInt32s(hidden, hc, startIndex: 4)
        enc.dispatchCheckedThreads(MTLSize(width: hc * hidden, height: rows, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                   pipeline: pso)
    }
}
