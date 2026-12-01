// QWHttpSecuritySupport.swift — Loopback/CORS/CSRF/path guards and cancellation hub.

import Darwin
import Foundation
import Network
import QWCore
import Synchronization

public enum QWHttpServerError: Error, LocalizedError, Equatable, Sendable {
    case unauthenticatedNonLoopbackBind(host: String)
    case invalidListenHost(String)
    case invalidLogDirectory(String)

    public var errorDescription: String? {
        switch self {
        case .unauthenticatedNonLoopbackBind(let host):
            return "QWHttpServer: refusing unauthenticated bind on non-loopback host '\(host)'; configure --api-key / QWG_API_KEY first"
        case .invalidListenHost(let host):
            return "QWHttpServer: invalid listen host '\(host)'"
        case .invalidLogDirectory(let reason):
            return "QWHttpServer: invalid log directory: \(reason)"
        }
    }
}

public struct QWMemoryWorkspaceAccessError: Error, LocalizedError, Equatable, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

final class QWWorkspacePolicyRegistry: @unchecked Sendable {
    static let shared = QWWorkspacePolicyRegistry()
    private let lock = NSLock()
    private var entries: [ObjectIdentifier: Entry] = [:]

    private struct Entry {
        weak var actor: AnyObject?
        var roots: [String] = []
        var settingsRoots: [String] = []
    }

    func setAllowedRoots(_ roots: [String], for actor: AnyObject) {
        let id = ObjectIdentifier(actor)
        lock.withLock {
            entries = entries.filter { $0.value.actor != nil }
            var entry = entries[id] ?? Entry(actor: actor)
            entry.actor = actor
            entry.roots = roots
            if entry.roots.isEmpty && entry.settingsRoots.isEmpty {
                entries.removeValue(forKey: id)
            } else {
                entries[id] = entry
            }
        }
    }

    func setSettingsRoots(_ roots: [String], for actor: AnyObject) {
        let id = ObjectIdentifier(actor)
        lock.withLock {
            entries = entries.filter { $0.value.actor != nil }
            var entry = entries[id] ?? Entry(actor: actor)
            entry.actor = actor
            entry.settingsRoots = roots
            if entry.roots.isEmpty && entry.settingsRoots.isEmpty {
                entries.removeValue(forKey: id)
            } else {
                entries[id] = entry
            }
        }
    }

    func allowedRoots(for actor: AnyObject) -> [String] {
        let id = ObjectIdentifier(actor)
        return lock.withLock {
            entries = entries.filter { $0.value.actor != nil }
            guard let entry = entries[id] else { return [] }
            return entry.roots + entry.settingsRoots
        }
    }
}

public enum QWHttpSecurity {
    private static let blockedSystemLogPrefixes = [
        "/etc", "/private/etc", "/System", "/Library",
        "/Applications", "/usr", "/bin", "/sbin", "/private/var/root",
    ]

    public static func isLoopbackHost(_ host: String) -> Bool {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if trimmed == "localhost" || trimmed == "::1" || trimmed == "[::1]" {
            return true
        }
        var addr = in_addr()
        if inet_pton(AF_INET, trimmed, &addr) == 1 {
            return (UInt32(bigEndian: addr.s_addr) >> 24) == 127
        }
        return false
    }

    public static func isLoopbackHostHeader(_ rawHostHeader: String) -> Bool {
        let trimmed = rawHostHeader.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if trimmed.hasPrefix("[") {
            guard let closeIdx = trimmed.firstIndex(of: "]") else { return false }
            let hostPart = String(trimmed[...closeIdx])
            let after = trimmed[trimmed.index(after: closeIdx)...]
            if !after.isEmpty {
                guard after.hasPrefix(":") else { return false }
                let portPart = after.dropFirst()
                guard !portPart.isEmpty, portPart.allSatisfy(\.isNumber) else { return false }
            }
            return isLoopbackHost(hostPart)
        }
        let colonCount = trimmed.filter { $0 == ":" }.count
        if colonCount == 1, let colonIdx = trimmed.firstIndex(of: ":") {
            let portPart = trimmed[trimmed.index(after: colonIdx)...]
            guard !portPart.isEmpty, portPart.allSatisfy(\.isNumber) else { return false }
            return isLoopbackHost(String(trimmed[..<colonIdx]))
        }
        return isLoopbackHost(trimmed)
    }

    public static func isJSONContentType(_ headers: [String: String]) -> Bool {
        guard let raw = headers["content-type"] else { return false }
        let mediaType = raw.split(separator: ";", maxSplits: 1).first?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        return mediaType == "application/json"
    }

    public static func isMultipartFormDataContentType(_ headers: [String: String]) -> Bool {
        guard let raw = headers["content-type"] else { return false }
        let parts = raw.split(separator: ";").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard let media = parts.first?.lowercased(), media == "multipart/form-data" else {
            return false
        }
        return parts.dropFirst().contains { param in
            let low = param.lowercased()
            guard low.hasPrefix("boundary=") else { return false }
            let val = param.dropFirst("boundary=".count).trimmingCharacters(in: CharacterSet(charactersIn: "\" "))
            return !val.isEmpty
        }
    }

    public static func isValidMutationOrigin(
        headers: [String: String],
        allowlist: [String],
        requireJSONContentType: Bool = false,
        allowMultipartContentType: Bool = false
    ) -> Bool {
        if let rawOrigin = headers["origin"] {
            guard resolvedAllowedOrigin(rawOrigin, allowlist: allowlist) != nil else {
                return false
            }
        } else if let secFetchSite = headers["sec-fetch-site"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
                  secFetchSite == "cross-site" {
            return false
        }
        if allowMultipartContentType && isMultipartFormDataContentType(headers) {
            return true
        }
        if requireJSONContentType {
            return isJSONContentType(headers)
        }
        if headers["content-type"] != nil {
            return isJSONContentType(headers)
        }
        return true
    }

    public static func isInsideAppBundle(_ url: URL) -> Bool {
        url.pathComponents.contains { $0.lowercased().hasSuffix(".app") }
    }

    public static func canonicalDirectoryContainment(_ candidate: URL, inside root: URL) -> Bool {
        let candPath = candidate.resolvingSymlinksInPath().standardizedFileURL.path
        let rootPath = root.resolvingSymlinksInPath().standardizedFileURL.path
        let prefix = rootPath.hasSuffix("/") ? rootPath : (rootPath + "/")
        return candPath == rootPath || candPath.hasPrefix(prefix)
    }

    public static func isUserOwnedDirectory(_ url: URL) -> Bool {
        var st = stat()
        guard stat(url.path, &st) == 0 else { return false }
        let isDir = (st.st_mode & S_IFMT) == S_IFDIR
        return isDir && st.st_uid == getuid()
    }

    public static func validateSafeLogFileName(_ rawName: String) throws {
        let trimmed = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              trimmed != ".",
              trimmed != "..",
              !trimmed.contains("/"),
              !trimmed.contains("\\"),
              !trimmed.contains("\0") else {
            throw QWHttpServerError.invalidLogDirectory("logFileName must be a valid relative filename")
        }
    }

    public static func validateSafeModelsDirectory(
        _ rawDir: String,
        fileManager: FileManager = .default
    ) throws -> URL {
        let trimmed = rawDir.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw QWMetadataValidationError("modelsDir must not be empty")
        }
        let expanded = trimmed.expandingTildePath
        let rawURL = URL(fileURLWithPath: expanded, isDirectory: true)
        guard !isInsideAppBundle(rawURL) else {
            throw QWMetadataValidationError("modelsDir must not reside inside an application bundle")
        }
        let resolvedURL = rawURL.resolvingSymlinksInPath().standardizedFileURL
        guard resolvedURL.path != "/", !isInsideAppBundle(resolvedURL) else {
            throw QWMetadataValidationError("modelsDir '\(resolvedURL.path)' is not permitted")
        }
        for blocked in blockedSystemLogPrefixes {
            if resolvedURL.path == blocked || resolvedURL.path.hasPrefix(blocked + "/") {
                throw QWMetadataValidationError("modelsDir '\(resolvedURL.path)' is inside a protected system path")
            }
        }
        var isDir: ObjCBool = false
        if fileManager.fileExists(atPath: resolvedURL.path, isDirectory: &isDir), !isDir.boolValue {
            throw QWMetadataValidationError("modelsDir '\(resolvedURL.path)' exists and is not a directory")
        }
        return resolvedURL
    }

    private static let sensitiveCredentialSuffixes = [
        ".ssh", ".aws", ".gnupg", ".kube", ".config/gcloud",
        "Library/Keychains", "Library/Cookies", "Library/Application Support/Keychain",
    ]

    private static func sensitiveCredentialPathMatch(_ resolvedURL: URL, homePath: String) -> Bool {
        for suffix in sensitiveCredentialSuffixes {
            let blockedHome = (homePath as NSString).appendingPathComponent(suffix)
            if resolvedURL.path == blockedHome || resolvedURL.path.hasPrefix(blockedHome + "/") {
                return true
            }
        }
        return false
    }

    public static func validateRegisteredPackPath(
        _ rawPath: String,
        allowedRoots: [URL],
        existingAllowedPath: String? = nil,
        allowEnvOptIn: Bool = true,
        label: String = "Model pack",
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws {
        let allowUnregistered = allowEnvOptIn && environment["QWG_ALLOW_UNREGISTERED_MODEL_PATHS"] == "1"
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !allowUnregistered, !trimmed.isEmpty else { return }
        let candURL = URL(fileURLWithPath: trimmed.expandingTildePath)
        let inRegistered = allowedRoots.contains { canonicalDirectoryContainment(candURL, inside: $0) }
        let matchesExisting: Bool = {
            guard let existing = existingAllowedPath?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !existing.isEmpty else { return false }
            return candURL.resolvingSymlinksInPath().standardizedFileURL.path
                == URL(fileURLWithPath: existing.expandingTildePath).resolvingSymlinksInPath().standardizedFileURL.path
        }()
        guard inRegistered || matchesExisting else {
            throw QWMetadataValidationError("\(label) must reside under a registered models or cache directory")
        }
    }

    public static func validateSafeLogDirectory(
        _ rawDir: String,
        createIfInQwgRoot: Bool = false,
        fileManager: FileManager = .default
    ) throws -> URL {
        let trimmed = rawDir.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw QWHttpServerError.invalidLogDirectory("logDir must not be empty")
        }
        let expanded = trimmed.expandingTildePath
        let rawURL = URL(fileURLWithPath: expanded, isDirectory: true)
        guard !isInsideAppBundle(rawURL) else {
            throw QWHttpServerError.invalidLogDirectory("logDir must not reside inside an application bundle")
        }
        let resolvedURL = rawURL.resolvingSymlinksInPath().standardizedFileURL
        guard resolvedURL.path != "/", !isInsideAppBundle(resolvedURL) else {
            throw QWHttpServerError.invalidLogDirectory("logDir '\(resolvedURL.path)' is not permitted")
        }
        for blocked in blockedSystemLogPrefixes {
            if resolvedURL.path == blocked || resolvedURL.path.hasPrefix(blocked + "/") {
                throw QWHttpServerError.invalidLogDirectory("logDir '\(resolvedURL.path)' is inside a protected system path")
            }
        }
        let homePath = fileManager.homeDirectoryForCurrentUser.resolvingSymlinksInPath().standardizedFileURL.path
        guard !sensitiveCredentialPathMatch(resolvedURL, homePath: homePath) else {
            throw QWHttpServerError.invalidLogDirectory("logDir '\(resolvedURL.path)' is inside a protected credential path")
        }

        let qwgRoot = QWPaths.rootDirectoryURL.resolvingSymlinksInPath().standardizedFileURL
        let insideQwgRoot = canonicalDirectoryContainment(resolvedURL, inside: qwgRoot)

        var isDir: ObjCBool = false
        if fileManager.fileExists(atPath: resolvedURL.path, isDirectory: &isDir) {
            guard isDir.boolValue else {
                throw QWHttpServerError.invalidLogDirectory("logDir '\(resolvedURL.path)' exists and is not a directory")
            }
            guard isUserOwnedDirectory(resolvedURL) else {
                throw QWHttpServerError.invalidLogDirectory("logDir '\(resolvedURL.path)' must be owned by the current user")
            }
            return resolvedURL
        }

        guard insideQwgRoot else {
            throw QWHttpServerError.invalidLogDirectory(
                "logDir '\(resolvedURL.path)' must resolve inside ~/.qwg or an existing user-owned directory"
            )
        }

        var probe = resolvedURL
        while probe.path != "/" {
            var parentIsDir: ObjCBool = false
            if fileManager.fileExists(atPath: probe.path, isDirectory: &parentIsDir) {
                guard parentIsDir.boolValue, isUserOwnedDirectory(probe) else {
                    throw QWHttpServerError.invalidLogDirectory("ancestor '\(probe.path)' is not a user-owned directory")
                }
                break
            }
            probe = probe.deletingLastPathComponent()
        }

        if createIfInQwgRoot {
            try fileManager.createDirectory(
                at: resolvedURL,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let postURL = resolvedURL.resolvingSymlinksInPath().standardizedFileURL
            var postIsDir: ObjCBool = false
            guard canonicalDirectoryContainment(postURL, inside: qwgRoot),
                  fileManager.fileExists(atPath: postURL.path, isDirectory: &postIsDir),
                  postIsDir.boolValue,
                  isUserOwnedDirectory(postURL) else {
                throw QWHttpServerError.invalidLogDirectory("created logDir failed post-creation safety checks")
            }
            return postURL
        }
        return resolvedURL
    }

    public static func resolvedAllowedWorkspaceRootURLs(
        configuredRoots: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [URL] {
        var candidates: [String] = [
            QWPaths.rootDirectoryURL.appendingPathComponent("workspaces", isDirectory: true).path
        ]
        candidates.append(contentsOf: configuredRoots)
        if let envRaw = environment["QWG_ALLOWED_WORKSPACE_ROOTS"], !envRaw.isEmpty {
            let parts = envRaw.split(separator: ":").map {
                String($0).trimmingCharacters(in: .whitespacesAndNewlines)
            }
            candidates.append(contentsOf: parts)
        }
        var seen = Set<String>()
        var out: [URL] = []
        for raw in candidates {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.contains("\0") else { continue }
            let url = URL(fileURLWithPath: trimmed.expandingTildePath, isDirectory: true)
                .resolvingSymlinksInPath().standardizedFileURL
            guard url.path != "/", !isInsideAppBundle(url) else { continue }
            if seen.insert(url.path).inserted {
                out.append(url)
            }
        }
        return out
    }

    public static func validateSafeWorkspaceRoot(
        _ rawRoot: String,
        fileManager: FileManager = .default
    ) throws -> URL {
        let trimmed = rawRoot.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw QWMetadataValidationError("Workspace root must not be empty")
        }
        let rawURL = URL(fileURLWithPath: trimmed.expandingTildePath, isDirectory: true)
        guard !isInsideAppBundle(rawURL) else {
            throw QWMetadataValidationError("Workspace root must not reside inside an application bundle")
        }
        let resolvedURL = rawURL.resolvingSymlinksInPath().standardizedFileURL
        let homePath = fileManager.homeDirectoryForCurrentUser.resolvingSymlinksInPath().standardizedFileURL.path
        guard resolvedURL.path != "/",
              resolvedURL.path != "/Users",
              resolvedURL.path != "/Volumes",
              resolvedURL.path != homePath,
              !isInsideAppBundle(resolvedURL) else {
            throw QWMetadataValidationError("Workspace root '\(resolvedURL.path)' is too broad or not permitted")
        }
        for blocked in blockedSystemLogPrefixes + ["/dev"] {
            if resolvedURL.path == blocked || resolvedURL.path.hasPrefix(blocked + "/") {
                throw QWMetadataValidationError("Workspace root '\(resolvedURL.path)' is inside a protected system path")
            }
        }
        guard !sensitiveCredentialPathMatch(resolvedURL, homePath: homePath) else {
            throw QWMetadataValidationError("Workspace root '\(resolvedURL.path)' is inside a protected credential path")
        }
        var isDir: ObjCBool = false
        if fileManager.fileExists(atPath: resolvedURL.path, isDirectory: &isDir), !isDir.boolValue {
            throw QWMetadataValidationError("Workspace root '\(resolvedURL.path)' exists and is not a directory")
        }
        return resolvedURL
    }

    public static func validateAllowedWorkspacePath(
        _ rawPath: String,
        configuredRoots: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> URL {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw QWMemoryWorkspaceAccessError("Workspace path must not be empty")
        }
        let candidate = URL(fileURLWithPath: trimmed.expandingTildePath, isDirectory: true)
            .resolvingSymlinksInPath().standardizedFileURL
        guard candidate.path != "/", !isInsideAppBundle(candidate) else {
            throw QWMemoryWorkspaceAccessError("Workspace path '\(candidate.path)' is not permitted")
        }
        let allowedRoots = resolvedAllowedWorkspaceRootURLs(configuredRoots: configuredRoots, environment: environment)
        guard allowedRoots.contains(where: { canonicalDirectoryContainment(candidate, inside: $0) }) else {
            throw QWMemoryWorkspaceAccessError(
                "Workspace path '\(candidate.path)' is outside allowed workspace roots; add it in Settings -> Allowed Workspace Roots, QWG_ALLOWED_WORKSPACE_ROOTS, or ~/.qwg/workspaces"
            )
        }
        return candidate
    }

    public static func constantTimeEquals(_ lhs: String, _ rhs: String) -> Bool {
        let a = Array(lhs.utf8)
        let b = Array(rhs.utf8)
        var diff: UInt8 = a.count == b.count ? 0 : 1
        let n = max(a.count, b.count)
        for i in 0..<n {
            let ca = i < a.count ? a[i] : 0
            let cb = i < b.count ? b[i] : 0
            diff |= (ca ^ cb)
        }
        return diff == 0 && a.count == b.count
    }

    public static func extractPresentedToken(headers: [String: String]) -> String? {
        if let auth = headers["authorization"] {
            let trimmed = auth.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.lowercased().hasPrefix("bearer ") {
                let token = String(trimmed.dropFirst(7)).trimmingCharacters(in: .whitespacesAndNewlines)
                if !token.isEmpty { return token }
            }
        }
        if let key = headers["x-api-key"]?.trimmingCharacters(in: .whitespacesAndNewlines), !key.isEmpty {
            return key
        }
        return nil
    }

    public static func resolvedAllowedOrigin(_ rawOrigin: String?, allowlist: [String]) -> String? {
        guard let rawOrigin else { return nil }
        let origin = rawOrigin.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !origin.isEmpty else { return nil }
        if allowlist.contains(where: { $0.trimmingCharacters(in: .whitespacesAndNewlines) == origin }) {
            return origin
        }
        guard let comps = URLComponents(string: origin),
              let scheme = comps.scheme?.lowercased(),
              (scheme == "http" || scheme == "https"),
              let host = comps.host?.lowercased(),
              comps.user == nil, comps.password == nil,
              (comps.path.isEmpty || comps.path == "/"),
              comps.query == nil, comps.fragment == nil,
              origin.hasSuffix("/") == false else {
            return nil
        }
        return isLoopbackHost(host) ? origin : nil
    }

    public static func escapeHTML(_ text: String) -> String {
        var out = ""
        out.reserveCapacity(text.count)
        for ch in text {
            switch ch {
            case "&": out.append("&amp;")
            case "<": out.append("&lt;")
            case ">": out.append("&gt;")
            case "\"": out.append("&quot;")
            case "'": out.append("&#39;")
            default: out.append(ch)
            }
        }
        return out
    }
}
