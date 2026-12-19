// QWServeRestoreTests.swift — Tests for startup model restoration gating rules.

import Foundation
import Testing
@testable import qwg
@testable import QWServer

@Suite("Startup model restore gating")
struct QWServeRestoreTests {
    private func makeResolved(
        modelPackPath: String = "/models/p.qwp",
        decisionModelPackPath: String = "",
        lazy: Bool = false,
        sourceSummary: [String: String]
    ) -> QWResolvedServerConfig {
        QWResolvedServerConfig(
            host: "127.0.0.1",
            port: 8080,
            apiKey: "",
            corsAllowedOrigins: [],
            allowLocalImagePaths: false,
            allowRemoteImageURLs: false,
            pinModel: false,
            modelPackPath: modelPackPath,
            modelName: "p",
            modelAlias: "",
            maxContext: 4096,
            kvMode: "q4",
            ropeScalingType: "none",
            ropeScalingFactor: 1.0,
            temperature: 0.7,
            topP: 0.9,
            topK: 40,
            maxTokens: 512,
            repetitionPenalty: 1.05,
            seed: -1,
            enableThinking: true,
            reasoningEffort: "xhigh",
            systemPrompt: "",
            speculativeDecodingEnabled: true,
            mtpDrafts: 3,
            mtpBackend: "variational",
            mtpRelaxedMargin: 1.5,
            mtpRelaxedMinProb: 0.0,
            mtpDraftStrategy: "full",
            mtpQuadraticSeeding: true,
            mtpAdaptiveDepth: false,
            mtpEntropyThreshold: 0.6,
            dflashDraftPackPath: "",
            dflashSelectorTopK: 16,
            dsparkConfidenceSchedule: true,
            gdnPrefill: "auto",
            evictPrefillScratch: "auto",
            prefillChunkSize: 4096,
            maxConcurrentSessions: 4,
            lsaMode: "off",
            lsaBudget: 0,
            lsaClusterBlock: 16,
            lsaSidecarPath: "",
            lsaCrossLoopReuse: true,
            lsaLoopShareStride: 1,
            warmRAMLimitGB: 0.0,
            ssdCacheEnabled: false,
            ssdCacheLimitGB: 0.0,
            cacheDir: "",
            logDir: "",
            logFileName: "",
            logLevel: "info",
            lazy: lazy,
            loadVision: false,
            decisionModelPackPath: decisionModelPackPath,
            decisionComputeUnit: "auto",
            decisionLoadVision: true,
            sourceSummary: sourceSummary
        )
    }

    @Test("Blocking pre-bind restore triggers only on explicit CLI flags")
    func blockingDecision() {
        #expect(!QwgServeRestore.shouldBlockBeforeBind(resolved: makeResolved(
            sourceSummary: ["lazyLoad": "config-file", "pack": "config-file"]
        )))
        #expect(QwgServeRestore.shouldBlockBeforeBind(resolved: makeResolved(
            sourceSummary: ["lazyLoad": "cli", "pack": "config-file"]
        )))
        #expect(QwgServeRestore.shouldBlockBeforeBind(resolved: makeResolved(
            sourceSummary: ["lazyLoad": "config-file", "pack": "cli"]
        )))
        #expect(QwgServeRestore.shouldBlockBeforeBind(resolved: makeResolved(
            decisionModelPackPath: "/models/d.qwp",
            sourceSummary: ["lazyLoad": "config-file", "decisionModelPackPath": "cli"]
        )))
    }

    @Test("Background restore honors configured packs and skips discovered fallbacks")
    func backgroundFilter() {
        #expect(QwgServeRestore.shouldRestorePrimaryInBackground(resolved: makeResolved(
            sourceSummary: ["pack": "config-file"]
        )))
        #expect(QwgServeRestore.shouldRestorePrimaryInBackground(resolved: makeResolved(
            sourceSummary: ["pack": "env"]
        )))
        #expect(!QwgServeRestore.shouldRestorePrimaryInBackground(resolved: makeResolved(
            sourceSummary: ["pack": "discovered (~/.qwg/models/foo)"]
        )))
        #expect(!QwgServeRestore.shouldRestorePrimaryInBackground(resolved: makeResolved(
            modelPackPath: "",
            sourceSummary: ["pack": "config-file"]
        )))
        #expect(QwgServeRestore.shouldRestoreDecisionInBackground(resolved: makeResolved(
            decisionModelPackPath: "/models/d.qwp",
            sourceSummary: ["decisionModelPackPath": "config-file"]
        )))
        #expect(!QwgServeRestore.shouldRestoreDecisionInBackground(resolved: makeResolved(
            decisionModelPackPath: "/models/d.qwp",
            sourceSummary: ["decisionModelPackPath": "none"]
        )))
    }
}
