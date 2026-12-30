// PrefixCache+Standalone.swift — Standalone `.qwcache` memory-pack mount & unmount helpers.
import Foundation
import QWCore
import QWKV

extension QWEngineDriver {
    /// Mounts a standalone `.qwcache` file from `fileURL` into warm RAM as a pinned shared base prefix.
    public func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        try trunkExecutor.mountStandalonePrefixCache(from: fileURL)
    }

    func mountStandardStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        return try withFlightPermit {
            if prefixStore == nil {
                let existingSSD = cacheDiskManager?.config
                try configurePrefixCacheLocked(config: QWCacheConfig(
                    warmByteLimit: 512 << 20,
                    ssdByteLimit: existingSSD?.ssdByteLimit ?? 0,
                    entryLimit: max(32, existingSSD?.entryLimit ?? 32),
                    cacheDirectory: existingSSD?.cacheDirectory ?? QWCacheConfig.defaultCacheDirectory,
                    wipeOnStart: false
                ))
            }
            guard let store = prefixStore else {
                throw QWEngineDriverError.state("prefix store unavailable for mounting memory pack")
            }
            let read = try QWCacheDiskManager.readStandaloneFile(at: fileURL, kvCache: kvCache, mtpCache: mtpCache)
            var adopted = false
            defer {
                if !adopted {
                    kvCache.releaseSharedPrefix(read.trunk)
                    if let m = read.mtp { mtpCache?.releaseSharedPrefix(m) }
                }
            }
            guard QWPrefixCacheCoordinator.validateStandaloneRead(
                tokens: read.metadata.tokens, mode: read.metadata.mode, statePosition: read.state.position,
                logitsCount: read.logits.count, logitsBytes: sc.logits.bytes, nextToken: read.nextToken,
                vocab: geometry.vocab, hasReadMTP: read.mtp != nil, hasEngineMTP: mtpCache != nil
            ) else {
                throw QWEngineDriverError.state("standalone prefix cache payload, logits, mode, or MTP mismatch")
            }
            let mzfPolar = usesMZFPolarSidecars
            if read.state.position > 0, (mlaOperator != nil || hcaOperator != nil || mbsaOperator != nil || lsaOperator != nil) {
                let fileHasPolar = read.metadata.mode.contains("+mzf_polar")
                if fileHasPolar != mzfPolar {
                    let hint = fileHasPolar
                        ? "restart with --mzf-mode auto/polar_nax or rebuild .qwcache"
                        : "restart with --mzf-mode off or rebuild .qwcache"
                    throw QWEngineDriverError.state(
                        "standalone prefix cache MZF layout mismatch (cache=\(fileHasPolar ? "polar" : "fp16"), live=\(mzfPolar ? "polar" : "fp16")); \(hint)")
                }
            }
            lsaOperator?.setPinnedBaseState(nil, position: 0)
            try validateMLAIndexerState(read.state.mlaIndexerData, position: read.state.position)
            let sharedPrefix = QWEngineSharedPrefix(state: read.state, trunk: read.trunk, mtp: read.mtp)
            let cached = QWEngineCachedPrefix(prefix: sharedPrefix, nextToken: read.nextToken, logits: read.logits)
            let pinMode = Self.prefixPolicyKey(backend: mtpBackend, drafts: mtpDrafts, mode: gdnPrefillMode, mzfPolarSidecars: mzfPolar)
            guard try pinSharedBaseValue(store: store, tokens: read.metadata.tokens, mode: pinMode, value: cached) else {
                throw QWEngineDriverError.state("failed to pin mounted prefix cache into warm store")
            }
            adopted = true
            return (read.metadata.tokens, cached.memoryBytes)
        }
    }

    /// Unmounts all pinned shared-base prefixes from the warm prefix store.
    public func unmountSharedBasePrefixes() { trunkExecutor.unmountSharedBasePrefixes() }

    func unmountStandardSharedBasePrefixes() {
        if flight.try() {
            defer { flight.unlock() }
            lsaOperator?.setPinnedBaseState(nil, position: 0)
            prefixStore?.removeSharedBaseEntries()
        }
    }
}
