/* M6 Bicameral Chat Guardrails: Agent & Knobs controls, named SSE parsing, 1-click Claim Check, and Monitor trace chips. */

function isDecisionSidecarReadyForChat() {
  const connected = typeof isConnected !== "undefined" && isConnected;
  const facts = typeof publishedModel !== "undefined" && publishedModel ? publishedModel.facts : null;
  return Boolean(connected && facts && facts.decisionSidecarLoaded === true);
}

function computeDecisionStateKvPct(facts) {
  if (!facts) return null;
  const hits = typeof facts.decisionStateCacheHits === "number" ? facts.decisionStateCacheHits : 0;
  const lookups = typeof facts.decisionStateCacheLookups === "number" ? facts.decisionStateCacheLookups : 0;
  if (lookups <= 0) return null;
  return Math.round((hits / lookups) * 100);
}

function computeDecisionBicameralOps(facts) {
  if (!facts) return 0;
  const routes = typeof facts.decisionBicameralAutoRoutes === "number" ? facts.decisionBicameralAutoRoutes : 0;
  const audits = typeof facts.decisionBicameralAudits === "number" ? facts.decisionBicameralAudits : 0;
  const checks = typeof facts.decisionBicameralToolChecks === "number" ? facts.decisionBicameralToolChecks : 0;
  const pruned = typeof facts.decisionBicameralToolsPruned === "number" && facts.decisionBicameralToolsPruned > 0 ? 1 : 0;
  return routes + audits + checks + pruned;
}

function syncChatSidecarBadge(connected, modelObj) {
  if (typeof document === "undefined") return;
  const sidecarEl = document.getElementById("chat-sidecar-badge");
  if (!sidecarEl) return;
  const facts = modelObj && modelObj.facts ? modelObj.facts : null;
  if (connected && facts && facts.decisionSidecarLoaded) {
    const lat = typeof facts.decisionSidecarMeanLatencyMs === "number" ? ` · ${facts.decisionSidecarMeanLatencyMs.toFixed(1)}ms` : "";
    const kvPct = computeDecisionStateKvPct(facts);
    const kvStr = kvPct !== null ? ` · KV ${kvPct}%` : "";
    const label = `Decision: ${facts.decisionSidecarModel || "Ready"}${lat}${kvStr}`;
    sidecarEl.hidden = false;
    sidecarEl.classList.remove("is-off");
    sidecarEl.textContent = label;
    sidecarEl.title = `${label} — click to switch Decision Model`;
  } else if (connected) {
    sidecarEl.hidden = false;
    sidecarEl.classList.add("is-off");
    sidecarEl.textContent = "Decision: Off";
    sidecarEl.title = "Select or switch Decision Model (System-1)";
  } else {
    sidecarEl.hidden = true;
  }
}

function renderChatBicameralControls(session) {
  if (typeof document === "undefined") return;
  const slot = document.getElementById("chat-bicameral-slot");
  if (!slot) return;
  const s = session || (typeof getActiveChatSession === "function" ? getActiveChatSession() : null);
  const p = (s && s.params) ? s.params : {};
  const loaded = isDecisionSidecarReadyForChat();
  const dis = loaded ? "" : " disabled";
  const auditVal = p.groundingAudit || "off";
  const fwVal = p.toolFirewall || "off";
  const pruneVal = p.toolSchemaPrune || "off";
  const hintHtml = loaded
    ? `<span class="panel-sub mono">Sidecar active · 0 ms overhead when Off</span>`
    : `<span class="panel-sub">Load a decision model to enable · <button type="button" class="chat-bicameral-link" onclick="openSwitchModelModal('decision')">Load Decision Model…</button></span>`;

  slot.innerHTML = `
    <div class="chat-bicameral-block">
      <div class="chat-drawer-head">
        <span class="chat-field-label">Bicameral Guardrails (Decision Sidecar)</span>
        ${hintHtml}
      </div>
      <div class="chat-bicameral-grid">
        <div class="chat-param-item">
          <label for="chat-param-grounding-audit">Grounding Audit</label>
          <select id="chat-param-grounding-audit" name="chat-param-grounding-audit" class="select select-sm"${dis} onchange="updateChatParam('groundingAudit', this.value, 'string')">
            <option value="off"${auditVal === "off" ? " selected" : ""}>Off</option>
            <option value="post_flight_nli"${auditVal === "post_flight_nli" ? " selected" : ""}>Post-Flight NLI</option>
          </select>
        </div>
        <div class="chat-param-item">
          <label for="chat-param-tool-firewall">Tool Firewall</label>
          <select id="chat-param-tool-firewall" name="chat-param-tool-firewall" class="select select-sm"${dis} onchange="updateChatParam('toolFirewall', this.value, 'string')">
            <option value="off"${fwVal === "off" ? " selected" : ""}>Off</option>
            <option value="advisory"${fwVal === "advisory" ? " selected" : ""}>Advisory</option>
            <option value="strict"${fwVal === "strict" ? " selected" : ""}>Strict (Block)</option>
          </select>
        </div>
        <div class="chat-param-item">
          <label for="chat-param-tool-prune">Tool-Schema Prune</label>
          <select id="chat-param-tool-prune" name="chat-param-tool-prune" class="select select-sm"${dis} onchange="updateChatParam('toolSchemaPrune', this.value, 'string')">
            <option value="off"${pruneVal === "off" ? " selected" : ""}>Off</option>
            <option value="turn1_safe"${pruneVal === "turn1_safe" ? " selected" : ""}>Turn-1 Safe</option>
            <option value="session_sticky"${pruneVal === "session_sticky" ? " selected" : ""}>Session-Sticky</option>
          </select>
        </div>
      </div>
    </div>`;
}

function applyBicameralMetadata(meta, params) {
  if (!meta || !params) return meta;
  if (params.groundingAudit && params.groundingAudit !== "off") meta.grounding_audit = String(params.groundingAudit);
  if (params.toolFirewall && params.toolFirewall !== "off") meta.tool_firewall = String(params.toolFirewall);
  if (params.toolSchemaPrune && params.toolSchemaPrune !== "off") meta.tool_schema_prune = String(params.toolSchemaPrune);
  return meta;
}

function handleBicameralSSELine(rawLine, sseState, assistantMsg) {
  const line = (rawLine || "").trim();
  if (!line) { sseState.event = ""; return false; }
  if (line.startsWith("event:")) {
    sseState.event = line.slice(6).trim();
    return sseState.event.startsWith("qwegn.");
  }
  if (sseState.event && sseState.event.startsWith("qwegn.") && line.startsWith("data:")) {
    const evName = sseState.event;
    sseState.event = "";
    try {
      const payload = JSON.parse(line.slice(5).trim());
      if (evName === "qwegn.grounding_audit" && assistantMsg) assistantMsg.groundingAudit = payload;
      else if (evName === "qwegn.tool_firewall" && assistantMsg) assistantMsg.toolFirewall = payload;
    } catch (_) {}
    return true;
  }
  return false;
}

function buildChatAuditButtonHtml(msg) {
  if (!msg || msg.role !== "assistant" || msg.isStreaming || !msg.content) return "";
  const busy = Boolean(msg.isAuditing);
  return `<button type="button" class="chat-turn-btn" data-chat-action="audit-claims" data-msg-id="${escapeHtml(msg.id)}"${busy ? " disabled" : ""}>${busy ? "Auditing…" : "Audit Claims"}</button>`;
}

function buildChatBicameralTurnHtml(msg) {
  if (!msg || msg.role !== "assistant") return "";
  let html = "";
  if (msg.toolFirewall && msg.toolFirewall.decision) {
    const fw = msg.toolFirewall;
    const dec = String(fw.decision || "safe").toLowerCase();
    const cls = dec === "block" ? "is-err" : (dec === "warn" ? "is-warn" : "is-ok");
    const riskPct = typeof fw.risk_score === "number" ? `${Math.round(fw.risk_score * 100)}% risk` : "";
    const findings = Array.isArray(fw.findings) ? fw.findings : [];
    const detailItems = findings.map((f) => {
      const fDec = String(f.decision || "safe").toLowerCase();
      return `<li class="chat-bi-row"><span class="chat-bi-tag mono ${fDec === "block" ? "is-err" : (fDec === "warn" ? "is-warn" : "is-ok")}">${escapeHtml(fDec)}</span><code class="mono">${escapeHtml(f.tool_name || "tool")}</code><span class="chat-bi-reason">${escapeHtml(f.reason || "")}</span></li>`;
    }).join("");
    html += `<details class="chat-bicameral-details"${dec === "block" ? " open" : ""}>
      <summary class="chat-bicameral-summary"><span class="chat-bi-title">Tool Firewall</span><span class="chat-bi-tag mono ${cls}">${escapeHtml(dec.toUpperCase())}</span>${riskPct ? `<span class="panel-sub mono">${escapeHtml(riskPct)}</span>` : ""}</summary>
      ${detailItems ? `<ul class="chat-bi-list">${detailItems}</ul>` : ""}
    </details>`;
  }
  if (msg.groundingAudit && msg.groundingAudit.status) {
    const ga = msg.groundingAudit;
    const status = String(ga.status || "no_evidence");
    const claims = Array.isArray(ga.claims) ? ga.claims : [];
    const sup = typeof ga.supported_count === "number" ? ga.supported_count : 0;
    const flagged = typeof ga.flagged_count === "number" ? ga.flagged_count : 0;
    const canary = Boolean(ga.injection_canary_triggered);
    const tierRaw = String(ga.evidence_tier || "none");
    const tierLabel = tierRaw === "vault_v2" ? "Vault v2" : (tierRaw === "turn_context" ? "Turn ctx" : "");
    const lat = typeof ga.latency_ms === "number" && ga.latency_ms > 0 ? `${Math.round(ga.latency_ms)} ms` : "";
    let badgeText = "No evidence";
    let badgeCls = "is-muted";
    if (canary) { badgeText = "Canary flagged"; badgeCls = "is-err"; }
    else if (status === "verified") { badgeText = `${sup}/${claims.length} supported`; badgeCls = "is-ok"; }
    else if (status === "flagged") { badgeText = `${flagged} flagged · ${sup}/${claims.length}`; badgeCls = "is-warn"; }
    else if (status === "unavailable") { badgeText = "Sidecar offline"; badgeCls = "is-muted"; }

    const rows = claims.map((c) => {
      const v = String(c.verdict || "unverifiable").toLowerCase();
      const vCls = v === "supported" ? "is-ok" : (v === "contradicted" ? "is-err" : (v === "unsupported" ? "is-warn" : "is-muted"));
      const pct = typeof c.confidence === "number" ? `${Math.round(c.confidence * 100)}%` : "";
      return `<li class="chat-bi-row"><span class="chat-bi-tag mono ${vCls}">${escapeHtml(v)}</span><span class="chat-bi-claim">${escapeHtml(c.claim || "")}</span>${pct ? `<span class="panel-sub mono">${escapeHtml(pct)}</span>` : ""}</li>`;
    }).join("");
    const sources = Array.isArray(ga.evidence_sources) && ga.evidence_sources.length
      ? `<div class="chat-bi-sources mono">Sources: ${escapeHtml(ga.evidence_sources.join(", "))}</div>` : "";
    const reason = !claims.length && ga.reason
      ? `<div class="panel-sub">${escapeHtml(ga.reason)}</div>` : "";

    html += `<details class="chat-bicameral-details"${canary || flagged > 0 ? " open" : ""}>
      <summary class="chat-bicameral-summary"><span class="chat-bi-title">Claim Check (NLI)</span><span class="chat-bi-tag mono ${badgeCls}">${escapeHtml(badgeText)}</span>${tierLabel ? `<span class="knob-pill mono">${escapeHtml(tierLabel)}</span>` : ""}${lat ? `<span class="panel-sub mono">${escapeHtml(lat)}</span>` : ""}</summary>
      ${rows ? `<ul class="chat-bi-list">${rows}</ul>` : reason}${sources}
    </details>`;
  }
  return html;
}

async function runOnDemandClaimAudit(msgId) {
  if (typeof getActiveChatSession !== "function") return;
  const session = getActiveChatSession();
  const idx = session.messages.findIndex((m) => m.id === msgId);
  if (idx === -1) return;
  const msg = session.messages[idx];
  if (!msg || !msg.content || msg.isAuditing) return;
  if (!isDecisionSidecarReadyForChat()) {
    if (typeof notifyChat === "function") notifyChat("Load a decision model first (click the Decision pill in header).", true);
    return;
  }
  msg.isAuditing = true;
  if (typeof renderChatTranscript === "function") renderChatTranscript();
  try {
    const prior = session.messages.slice(0, idx).map((m) => ({
      role: m.role, content: m.content || "", name: m.toolName || undefined
    }));
    const body = { answer_text: msg.content, messages: prior, max_claims: 8 };
    const ws = typeof session.workspacePath === "string" ? session.workspacePath.trim() : "";
    if (ws) body.workspace_root = ws;
    const base = typeof API_BASE !== "undefined" ? API_BASE : "";
    const res = await fetch(`${base}/v1/cognitive/audit-claims`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((json.error && json.error.message) || json.message || `HTTP ${res.status}`);
    msg.groundingAudit = json;
    if (typeof fetchDashboard === "function") fetchDashboard();
  } catch (err) {
    if (typeof notifyChat === "function") notifyChat("Claim audit failed: " + (err ? err.message : "error"), true);
  } finally {
    msg.isAuditing = false;
    if (typeof persistChatSessions === "function") persistChatSessions();
    if (typeof renderChatTranscript === "function") renderChatTranscript();
  }
}

function buildRequestBicameralTraceHtml(req) {
  if (!req || typeof req.bicameralTrace !== "string" || !req.bicameralTrace.trim()) return "";
  const chips = req.bicameralTrace.split("|").map((s) => s.trim()).filter(Boolean)
    .map((chip) => `<span class="knob-pill mono chat-bi-trace-chip">${escapeHtml(chip)}</span>`).join("");
  return chips ? `<div class="chat-bi-trace-row"><span class="panel-sub mono">Bicameral:</span>${chips}</div>` : "";
}

let chatSidebarDrawerOpen = false;
let chatSidebarListenersBound = false;

function isNarrowChatViewport() {
  if (typeof window === "undefined") return false;
  if (typeof window.matchMedia === "function") return window.matchMedia("(max-width: 900px)").matches;
  return typeof window.innerWidth === "number" && window.innerWidth <= 900;
}

function syncChatResponsiveSidebarState() {
  if (typeof document === "undefined") return;
  const layout = document.getElementById("chat-layout");
  const expandBtn = document.getElementById("chat-expand-sidebar-btn");
  const backdrop = document.getElementById("chat-sidebar-backdrop");
  const narrow = isNarrowChatViewport();
  if (!narrow) chatSidebarDrawerOpen = false;
  const collapsed = typeof chatState !== "undefined" && Boolean(chatState.sidebarCollapsed);
  if (layout) {
    layout.classList.toggle("sidebar-collapsed", !narrow && collapsed);
    layout.classList.toggle("sidebar-drawer-open", narrow && chatSidebarDrawerOpen);
  }
  if (expandBtn) expandBtn.hidden = narrow ? chatSidebarDrawerOpen : !collapsed;
  if (backdrop) backdrop.hidden = !(narrow && chatSidebarDrawerOpen);
}

function toggleChatResponsiveSidebar() {
  if (isNarrowChatViewport()) {
    chatSidebarDrawerOpen = !chatSidebarDrawerOpen;
    syncChatResponsiveSidebarState();
    return;
  }
  if (typeof chatState !== "undefined") {
    chatState.sidebarCollapsed = !chatState.sidebarCollapsed;
    if (typeof persistChatSessions === "function") persistChatSessions();
  }
  syncChatResponsiveSidebarState();
}

function closeChatSidebarDrawer() {
  if (!chatSidebarDrawerOpen) return;
  chatSidebarDrawerOpen = false;
  syncChatResponsiveSidebarState();
}

function bindChatSidebarResponsiveListeners() {
  if (chatSidebarListenersBound || typeof window === "undefined") return;
  chatSidebarListenersBound = true;
  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(max-width: 900px)");
    const onMqChange = () => syncChatResponsiveSidebarState();
    if (typeof mq.addEventListener === "function") mq.addEventListener("change", onMqChange);
    else if (typeof mq.addListener === "function") mq.addListener(onMqChange);
  }
  if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
    document.addEventListener("keydown", (ev) => {
      if (ev && ev.key === "Escape" && chatSidebarDrawerOpen) closeChatSidebarDrawer();
    });
  }
}
