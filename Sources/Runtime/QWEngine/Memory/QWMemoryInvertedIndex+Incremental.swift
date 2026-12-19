// QWMemoryInvertedIndex+Incremental.swift — Incremental span-level inverted index
// update reusing existing postings for unchanged files.

import Foundation
import QWCore

extension QWMemoryInvertedIndex {
    /// Incrementally updates `existing` by retaining units and postings for `unchangedPaths`
    /// and re-indexing only modified or newly added entries.
    public static func updateIncremental(
        existing: QWMemoryInvertedIndex?,
        entries: [QWMemoryManifest.FileEntry],
        rootURL: URL,
        contentsByPath: [String: String]? = nil,
        unchangedPaths: Set<String>
    ) -> QWMemoryInvertedIndex {
        guard let existing, !unchangedPaths.isEmpty else {
            return build(entries: entries, rootURL: rootURL, contentsByPath: contentsByPath)
        }
        let entryPaths = Set(entries.map(\.relativePath))
        let existingPaths = Set(existing.units.map(\.relativePath))
        let reusedPaths = unchangedPaths.intersection(entryPaths).intersection(existingPaths)
        guard !reusedPaths.isEmpty else {
            return build(entries: entries, rootURL: rootURL, contentsByPath: contentsByPath)
        }

        var keptUnits: [IndexedUnit] = []
        keptUnits.reserveCapacity(existing.units.count)
        var oldToNew = [Int](repeating: -1, count: existing.units.count)
        var totalLength = 0
        for (oldIdx, unit) in existing.units.enumerated() where reusedPaths.contains(unit.relativePath) {
            oldToNew[oldIdx] = keptUnits.count
            keptUnits.append(unit)
            totalLength += unit.tokenLength
        }

        var exactPostings = remapPostings(existing.exactPostings, oldToNew: oldToNew)
        var termPostings = remapPostings(existing.termPostings, oldToNew: oldToNew)
        var subtokenPostings = remapPostings(existing.subtokenPostings, oldToNew: oldToNew)

        for entry in entries where !reusedPaths.contains(entry.relativePath) {
            totalLength += appendEntryUnits(
                entry: entry,
                rootURL: rootURL,
                contentsByPath: contentsByPath,
                units: &keptUnits,
                exactPostings: &exactPostings,
                termPostings: &termPostings,
                subtokenPostings: &subtokenPostings
            )
        }

        let avg = keptUnits.isEmpty ? 1.0 : Double(totalLength) / Double(keptUnits.count)
        return QWMemoryInvertedIndex(
            units: keptUnits,
            exactPostings: exactPostings,
            termPostings: termPostings,
            subtokenPostings: subtokenPostings,
            avgUnitLength: avg
        )
    }

    private static func remapPostings(
        _ map: [String: [Posting]],
        oldToNew: [Int]
    ) -> [String: [Posting]] {
        var out: [String: [Posting]] = [:]
        out.reserveCapacity(map.count)
        for (term, list) in map {
            var filtered: [Posting] = []
            for p in list {
                let oldIdx = Int(p.unitIndex)
                if oldIdx >= 0, oldIdx < oldToNew.count {
                    let newIdx = oldToNew[oldIdx]
                    if newIdx >= 0 {
                        filtered.append(Posting(unitIndex: UInt32(newIdx), tf: p.tf))
                    }
                }
            }
            if !filtered.isEmpty {
                out[term] = filtered
            }
        }
        return out
    }
}
