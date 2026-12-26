// QWEngramRuntime+Loading.swift — Manifest lookup, UMA mmap admission, and table opening helpers.
import Foundation
import QWCore
import QWLoad
import QWQuant

extension QWEngramRuntime {
    internal static func findRouterManifest(in modelDir: URL) throws -> (assetsDir: URL, routerURL: URL) {
        let fm = FileManager.default
        for rel in ["engram_router.json", "assets/engram_router.json"] {
            let u = modelDir.appendingPathComponent(rel)
            if fm.fileExists(atPath: u.path) {
                return (u.deletingLastPathComponent(), u)
            }
        }
        throw QWSafeTensorsError.badHeader("missing engram_router.json in \(modelDir.path)")
    }

    /// Decides whether QNGRAM Engram shards should mmap into UMA or refuse `--no-stream-ngrams`.
    /// Exempts `< 1 GiB` synthetic fixtures so small CI runners can still exercise the mapped path.
    public static func shouldMapQngramTables(
        totalBytes: Int,
        streamNgrams: Bool,
        snapshot: QWDeviceMemorySnapshot
    ) -> (map: Bool, refuseReason: String?, freeBytes: Int) {
        if streamNgrams || totalBytes <= 0 { return (false, nil, 0) }
        if totalBytes < (1 << 30) { return (true, nil, snapshot.reclaimableBytes ?? snapshot.physicalBytes) }
        let avail = QWResidencyAdmission.availableBytes(snapshot: snapshot)
        if avail > 0 && totalBytes > avail {
            return (false, "Engram mmap (\(totalBytes) B) exceeds available UMA (\(avail) B); use --stream-ngrams", avail)
        }
        if let reclaimable = snapshot.reclaimableBytes {
            let floor = QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: snapshot.physicalBytes)
            let liveHeadroom = max(0, reclaimable - floor)
            if totalBytes > liveHeadroom {
                return (false, "Engram mmap (\(totalBytes) B) exceeds reclaimable UMA headroom (\(liveHeadroom) B); use --stream-ngrams", liveHeadroom)
            }
            return (true, nil, liveHeadroom)
        }
        return (true, nil, avail)
    }

    internal static func openTable(
        spec: Manifest.TableSpec,
        assetsDir: URL,
        modelDir: URL,
        streamNgrams: Bool,
        allowMap: Bool
    ) throws -> any FNNgramRows {
        let fm = FileManager.default
        if spec.format == "qngram", let file = spec.file {
            let url = assetsDir.appendingPathComponent(file)
            return try FNNgramBinRows(url: url, mapped: allowMap && !streamNgrams)
        }
        guard let wFile = spec.weight_file, let wOff = spec.weight_off,
              let rows = spec.rows, let hd = spec.head_dim else {
            throw QWSafeTensorsError.badHeader("incomplete HF Engram table spec: \(spec.format)")
        }
        let baseDir: URL
        if let sd = spec.source_dir, !sd.isEmpty,
           fm.fileExists(atPath: URL(fileURLWithPath: sd).appendingPathComponent(wFile).path) {
            baseDir = URL(fileURLWithPath: sd)
        } else if fm.fileExists(atPath: modelDir.appendingPathComponent(wFile).path) {
            baseDir = modelDir
        } else {
            baseDir = assetsDir
        }
        let wURL = baseDir.appendingPathComponent(wFile)
        let isFP8 = (spec.format == "hf_fp8_e8m0") || (spec.weight_dtype == "F8_E4M3")
        let sURL = spec.scale_file.map { baseDir.appendingPathComponent($0) }
        return try QWEngramDirectRows(
            weightURL: wURL, weightOff: wOff,
            scaleURL: sURL, scaleOff: spec.scale_off ?? 0,
            rowCount: rows, headDim: hd,
            blockSize: spec.block_size ?? 32,
            isFP8: isFP8,
            noCache: streamNgrams
        )
    }
}
