// QWHttpServer+AgentProxy.swift — Zero-CORS exact-port same-origin proxy to qwg-agent UDS.

import Darwin
import Foundation
import Network
import QWCore

private final class AgentSSEProxyState: @unchecked Sendable {
    private let lock = NSLock()
    private var fd: Int32, slotReleased = false
    private let supervisor: QWAgentSupervisor
    init(fd: Int32, supervisor: QWAgentSupervisor) { self.fd = fd; self.supervisor = supervisor }
    func shutdownAndRelease() {
        let rel = lock.withLock { () -> Bool in if fd >= 0 { _ = Darwin.shutdown(fd, SHUT_RDWR) }; guard !slotReleased else { return false }; slotReleased = true; return true }
        if rel { supervisor.releaseSSESlot() }
    }
    func closeFDAndRelease() {
        let (f, rel) = lock.withLock { () -> (Int32, Bool) in let c = fd; fd = -1; let r = !slotReleased; slotReleased = true; return (c, r) }
        if f >= 0 { _ = Darwin.close(f) }; if rel { supervisor.releaseSSESlot() }
    }
}

private struct UDSChunkDecoder {
    private var buf = Data(), rem: Int?, done = false
    mutating func feed(_ input: Data) -> (decoded: Data, finished: Bool, malformed: Bool) {
        if done { return (Data(), true, false) }; buf.append(input); var out = Data()
        while !done {
            if let r = rem {
                if r == 0 {
                    guard buf.count >= 2 else { break }
                    guard buf[buf.startIndex] == 0x0D && buf[buf.startIndex + 1] == 0x0A else { return (out, true, true) }
                    buf.removeFirst(2); rem = nil; continue
                }
                if buf.isEmpty { break }; let take = min(r, buf.count); out.append(buf.prefix(take)); buf.removeFirst(take); rem = r - take; continue
            }
            guard let crlf = buf.range(of: Data("\r\n".utf8)) else { break }
            let hex = String(decoding: buf[..<crlf.lowerBound], as: UTF8.self).split(separator: ";", maxSplits: 1).first?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard let size = Int(hex, radix: 16), size >= 0 else { return (out, true, true) }
            buf.removeSubrange(..<crlf.upperBound); if size == 0 { done = true; break }; rem = size
        }
        return (out, done, false)
    }
}

extension QWHttpServer {
    var activeListenPort: UInt16 { listener?.port?.rawValue ?? port }

    static func agentProxyReadTimeoutSeconds(method: String, cleanPath: String, isSSE: Bool) -> Int {
        if isSSE { return 45 }
        if method == "POST" && cleanPath == "/v1/agent/workspaces/pick" { return 185 }
        if method == "POST" && cleanPath.hasPrefix("/v1/agent/sessions/") && cleanPath.hasSuffix("/compact") { return 190 }
        if (method == "POST" || method == "PATCH" || method == "DELETE") && cleanPath.hasPrefix("/v1/agent/mcp/") { return 55 }
        return 30
    }

    func isAgentProxyPath(_ cleanPath: String) -> Bool {
        cleanPath == "/v1/agent" || cleanPath.hasPrefix("/v1/agent/") || cleanPath == "/ui/agent" || cleanPath.hasPrefix("/ui/agent/")
    }

    func sendAgentRawData(_ connection: NWConnection, status: Int, contentType: String, data: Data, extraHeaders: [String] = []) {
        var header = "HTTP/1.1 \(status) \(Self.agentReasonPhrase(for: status))\r\nContent-Type: \(contentType)\r\nContent-Length: \(data.count)\r\nVary: Origin, Sec-Fetch-Site\r\nX-Content-Type-Options: nosniff\r\n"
        for line in extraHeaders { header += "\(line)\r\n" }
        let packet = Data((header + "Connection: close\r\n\r\n").utf8) + data, id = ObjectIdentifier(connection)
        connection.send(content: packet, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { [weak self] _ in
            self?.cleanupConnectionState(for: id); connection.cancel()
        })
    }

    func sendAgentError(_ connection: NWConnection, status: Int, code: String, message: String, extraHeaders: [String] = []) {
        let errType = switch status {
        case 401: "authentication_error"; case 403: "permission_error"; case 429: "rate_limit_error"
        case 502: "server_error"; case 503: "unavailable_error"; default: "invalid_request_error"
        }
        let data = (try? JSONSerialization.data(withJSONObject: ["error": ["code": code, "type": errType, "message": message]])) ?? Data()
        sendAgentRawData(connection, status: status, contentType: "application/json; charset=utf-8", data: data, extraHeaders: extraHeaders)
    }

    func handleAgentProxy(connection: NWConnection, method: String, path: String, cleanPath: String, headers: [String: String], body: Data) {
        if let expectedKey = apiKey {
            guard let p = QWHttpSecurity.extractPresentedToken(headers: headers), QWHttpSecurity.constantTimeEquals(p, expectedKey) else {
                sendAgentError(connection, status: 401, code: "UNAUTHORIZED", message: "Unauthorized"); return
            }
        }
        guard QWClientIdentity.nonLoopbackPeerHost(from: connection.endpoint) == nil else {
            sendAgentError(connection, status: 403, code: "REMOTE_FORBIDDEN", message: "Agent endpoints allow loopback peers only."); return
        }
        guard let expectedOrigin = Self.validatedLoopbackHostOrigin(headers["host"], activePort: activeListenPort),
              Self.validateAgentOriginAndFetchSite(method: method, headers: headers, expectedOrigin: expectedOrigin) else {
            sendAgentError(connection, status: 403, code: "ORIGIN_FORBIDDEN", message: "Cross-origin or non-same-origin request rejected."); return
        }
        if method == "OPTIONS" {
            sendAgentRawData(connection, status: 204, contentType: "text/plain; charset=utf-8", data: Data(), extraHeaders: ["Allow: GET, POST, PATCH, DELETE, OPTIONS"]); return
        }
        if (method == "POST" || method == "PATCH" || method == "DELETE") && (!body.isEmpty || headers["content-type"] != nil) && !QWHttpSecurity.isJSONContentType(headers) {
            sendAgentError(connection, status: 415, code: "UNSUPPORTED_MEDIA_TYPE", message: "Expected Content-Type: application/json."); return
        }
        guard let supervisor = agentSupervisor else {
            sendAgentError(connection, status: 503, code: "AGENT_DISABLED", message: "Local qwg-agent sidecar is disabled."); return
        }
        let isSSE = method == "GET" && cleanPath.hasPrefix("/v1/agent/sessions/") && cleanPath.hasSuffix("/events")
        let readTimeoutSec = Self.agentProxyReadTimeoutSeconds(method: method, cleanPath: cleanPath, isSSE: isSSE)
        if isSSE && !supervisor.tryAcquireSSESlot() {
            sendAgentError(connection, status: 429, code: "SSE_QUOTA_EXCEEDED", message: "Maximum 8 concurrent agent SSE streams reached.", extraHeaders: ["Retry-After: 2"]); return
        }
        let proxyTask = Task { [weak self] in
            guard let self else { if isSSE { supervisor.releaseSSESlot() }; return }
            await self.forwardToAgentUDS(connection: connection, supervisor: supervisor, method: method, path: path, headers: headers, body: body, isSSE: isSSE, readTimeoutSec: readTimeoutSec)
        }
        registerCancellationHandler(for: connection) { proxyTask.cancel() }
    }

    private func forwardToAgentUDS(connection: NWConnection, supervisor: QWAgentSupervisor, method: String, path: String, headers: [String: String], body: Data, isSSE: Bool, readTimeoutSec: Int) async {
        let endpoint: (socketPath: String, authToken: String)
        do { endpoint = try await supervisor.ensureRunning(enginePort: activeListenPort) }
        catch QWAgentSupervisorError.disabled { if isSSE { supervisor.releaseSSESlot() }; sendAgentError(connection, status: 503, code: "AGENT_DISABLED", message: "Local qwg-agent sidecar is disabled."); return }
        catch QWAgentSupervisorError.binaryUnavailable(let msg) { if isSSE { supervisor.releaseSSESlot() }; sendAgentError(connection, status: 503, code: "AGENT_UNAVAILABLE", message: msg); return }
        catch { if isSSE { supervisor.releaseSSESlot() }; sendAgentError(connection, status: 503, code: "AGENT_STARTING", message: "Local qwg-agent is starting.", extraHeaders: ["Retry-After: 1"]); return }
        var req = "\(method) \(path) HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer \(endpoint.authToken)\r\nContent-Length: \(body.count)\r\nConnection: close\r\n"
        for k in ["accept", "content-type", "last-event-id", "x-request-id", "x-session-id"] { if let v = headers[k] { req += "\(k): \(v)\r\n" } }
        let reqBytes = Data((req + "\r\n").utf8) + body
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { if isSSE { supervisor.releaseSSESlot() }; cont.resume(); return }
                self.pumpUDSExchange(connection: connection, supervisor: supervisor, socketPath: endpoint.socketPath, requestData: reqBytes, isSSE: isSSE, readTimeoutSec: readTimeoutSec); cont.resume()
            }
        }
    }

    private func pumpUDSExchange(connection: NWConnection, supervisor: QWAgentSupervisor, socketPath: String, requestData: Data, isSSE: Bool, readTimeoutSec: Int) {
        guard let fd = QWAgentSupervisor.connectUnixSocket(socketPath: socketPath, timeoutSeconds: 2.0) else {
            if isSSE { supervisor.releaseSSESlot() }; sendAgentError(connection, status: 503, code: "AGENT_STARTING", message: "Agent socket unreachable.", extraHeaders: ["Retry-After: 1"]); return
        }
        var tv = timeval(tv_sec: readTimeoutSec, tv_usec: 0); _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        let sseState: AgentSSEProxyState? = isSSE ? AgentSSEProxyState(fd: fd, supervisor: supervisor) : nil
        if let sseState { registerCancellationHandler(for: connection) { sseState.shutdownAndRelease() } }
        func cleanupFD() { if let sseState { sseState.closeFDAndRelease() } else { _ = Darwin.close(fd) } }
        guard QWAgentSupervisor.writeAll(fd: fd, data: requestData) else { cleanupFD(); sendAgentError(connection, status: 502, code: "ENGINE_ERROR", message: "Failed writing request to qwg-agent."); return }
        var buffer = Data(), headerEnd: Range<Data.Index>?
        while headerEnd == nil && buffer.count < 65_536, let chunk = QWAgentSupervisor.readFromFD(fd: fd, maxBytes: 16_384), !chunk.isEmpty {
            buffer.append(chunk); headerEnd = buffer.range(of: Data("\r\n\r\n".utf8))
        }
        guard let sep = headerEnd, let parsed = Self.parseUpstreamHead(Data(buffer[..<sep.lowerBound])) else {
            cleanupFD(); sendAgentError(connection, status: 502, code: "ENGINE_ERROR", message: "Malformed response from qwg-agent."); return
        }
        let initialBody = Data(buffer[sep.upperBound...]), contentType = parsed.headers["content-type"] ?? "application/octet-stream"
        if isSSE && parsed.status == 200 && contentType.lowercased().hasPrefix("text/event-stream") {
            streamUDSBodyAsSSE(fd: fd, connection: connection, initialBody: initialBody, chunked: parsed.isChunked, sseState: sseState); cleanupFD(); return
        }
        let bodyData = readNonSSEBody(fd: fd, initialBody: initialBody, parsed: parsed, maxBytes: 32 * 1024 * 1024); cleanupFD()
        guard let bodyData else { sendAgentError(connection, status: 502, code: "ENGINE_ERROR", message: "Agent response exceeded 32 MiB or truncated."); return }
        let keys = ["cache-control", "cross-origin-resource-policy", "referrer-policy", "content-disposition", "x-request-id", "x-session-id", "x-blob-total-bytes", "x-blob-has-more", "retry-after"]
        sendAgentRawData(connection, status: parsed.status, contentType: contentType, data: bodyData, extraHeaders: keys.compactMap { k in parsed.headers[k].map { "\(k): \($0)" } })
    }

    private func streamUDSBodyAsSSE(fd: Int32, connection: NWConnection, initialBody: Data, chunked: Bool, sseState: AgentSSEProxyState?) {
        let writer = makeSSEWriter(for: connection) { sseState?.shutdownAndRelease() }
        writer.sendRaw(Data("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nVary: Origin, Sec-Fetch-Site\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n".utf8))
        var decoder = UDSChunkDecoder()
        func emit(_ raw: Data) -> Bool {
            if raw.isEmpty { return true }; if !chunked { writer.sendRaw(raw); return true }
            let res = decoder.feed(raw); if !res.decoded.isEmpty { writer.sendRaw(res.decoded) }; return !res.finished && !res.malformed
        }
        var active = emit(initialBody)
        while active && !writer.isClosed && !isPeerGone(connection), let chunk = QWAgentSupervisor.readFromFD(fd: fd, maxBytes: 16_384), !chunk.isEmpty { active = emit(chunk) }
        if !writer.isClosed { writer.finish() }
    }

    private func readNonSSEBody(fd: Int32, initialBody: Data, parsed: (status: Int, headers: [String: String], isChunked: Bool, contentLength: Int?), maxBytes: Int) -> Data? {
        var raw = initialBody, decoder = UDSChunkDecoder(), decoded = Data()
        if parsed.isChunked { let f = decoder.feed(raw); raw.removeAll(keepingCapacity: true); if f.malformed { return nil }; decoded.append(f.decoded); if f.finished { return decoded } }
        while true {
            if let cl = parsed.contentLength { if cl > maxBytes { return nil }; if raw.count >= cl { return Data(raw.prefix(cl)) } }
            else if (parsed.isChunked ? decoded.count : raw.count) > maxBytes { return nil }
            guard let chunk = QWAgentSupervisor.readFromFD(fd: fd, maxBytes: 16_384), !chunk.isEmpty else { break }
            if parsed.isChunked { let s = decoder.feed(chunk); if s.malformed { return nil }; decoded.append(s.decoded); if decoded.count > maxBytes { return nil }; if s.finished { return decoded } }
            else { raw.append(chunk) }
        }
        if parsed.isChunked { return nil }; if let cl = parsed.contentLength, raw.count < cl { return nil }; return raw.count <= maxBytes ? raw : nil
    }

    private static func parseUpstreamHead(_ data: Data) -> (status: Int, headers: [String: String], isChunked: Bool, contentLength: Int?)? {
        let lines = String(decoding: data, as: UTF8.self).components(separatedBy: "\r\n")
        guard let parts = lines.first?.split(separator: " ", maxSplits: 2), parts.count >= 2, let status = Int(parts[1]) else { return nil }
        var hdrs: [String: String] = [:]
        for line in lines.dropFirst() { if let idx = line.firstIndex(of: ":") { hdrs[line[..<idx].trimmingCharacters(in: .whitespaces).lowercased()] = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces) } }
        return (status, hdrs, hdrs["transfer-encoding"]?.lowercased().contains("chunked") ?? false, hdrs["content-length"].flatMap { Int($0) })
    }

    private static func validatedLoopbackHostOrigin(_ rawHost: String?, activePort: UInt16) -> String? {
        guard let raw = rawHost?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty, QWHttpSecurity.isLoopbackHostHeader(raw) else { return nil }
        let low = raw.lowercased(), (h, p): (String, UInt16?)
        if low.hasPrefix("[") {
            guard let c = low.firstIndex(of: "]") else { return nil }; let after = low[low.index(after: c)...]
            if after.isEmpty { (h, p) = (String(low[...c]), nil) } else { guard let pv = UInt16(after.dropFirst()) else { return nil }; (h, p) = (String(low[...c]), pv) }
        } else if let colon = low.firstIndex(of: ":") {
            guard let pv = UInt16(low[low.index(after: colon)...]) else { return nil }; (h, p) = (String(low[..<colon]), pv)
        } else { (h, p) = (low, nil) }
        guard (p ?? 80) == activePort else { return nil }; return p != nil ? "http://\(h):\(p!)" : "http://\(h)"
    }

    private static func validateAgentOriginAndFetchSite(method: String, headers: [String: String], expectedOrigin: String) -> Bool {
        if let o = headers["origin"] { guard o.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == expectedOrigin else { return false } }
        else if (method == "POST" || method == "PATCH" || method == "DELETE") && headers["sec-fetch-site"] != nil { return false }
        if let sfs = headers["sec-fetch-site"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            return (method == "GET" || method == "HEAD") ? (sfs == "same-origin" || sfs == "none") : sfs == "same-origin"
        }
        if let rawRef = headers["referer"]?.trimmingCharacters(in: .whitespacesAndNewlines), !rawRef.isEmpty {
            guard let comps = URLComponents(string: rawRef), comps.scheme?.lowercased() == "http", comps.user == nil, comps.password == nil, let h = comps.host?.lowercased() else { return false }
            let rh = h.contains(":") ? "[\(h)]" : h; return (comps.port != nil ? "http://\(rh):\(comps.port!)" : "http://\(rh)") == expectedOrigin
        }
        return true
    }

    private static func agentReasonPhrase(for status: Int) -> String {
        switch status {
        case 200: "OK"; case 201: "Created"; case 202: "Accepted"; case 204: "No Content"; case 400: "Bad Request"
        case 401: "Unauthorized"; case 403: "Forbidden"; case 404: "Not Found"; case 405: "Method Not Allowed"; case 409: "Conflict"
        case 413: "Payload Too Large"; case 415: "Unsupported Media Type"; case 429: "Too Many Requests"; case 502: "Bad Gateway"; case 503: "Service Unavailable"
        default: "Status"
        }
    }
}
