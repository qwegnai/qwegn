// decisions.js — Offline /ui?tab=decisions workbench for single-pass decision evaluation.

let decisionWorkbenchState = {
  initialized: false,
  settingsLoaded: false,
  sidecarStatus: null,
  lastCapsSig: "",
  dialect: "native",
  threshold: 0.7,
  alwaysEmitBox: false,
  layout: "auto",
  antiBias: false,
  selectedPackPath: "",
  userPickedPackPath: false,
  selectedComputeUnit: "auto",
  selectedLoadVision: true,
  stateMode: "text",
  stateText: "Patient reports mild fever (38.1 C) for 2 days without chest pain.",
  chain: "default",
  truncation: "error",
  scoreReadout: "mean",
  images: [],
  questions: [
    {
      name: "triage_tier",
      kind: "choice",
      instructions: "Classify urgency tier",
      options: "routine,urgent,emergency",
      minVal: "",
      maxVal: ""
    }
  ],
  lastResponse: null,
  lastEndpoint: "/v1/decisions"
};

function getActiveDecisionCapabilities() {
  const status = decisionWorkbenchState.sidecarStatus;
  const facts = typeof publishedModel !== "undefined" && publishedModel ? publishedModel.facts : null;
  if (status && status.loaded && status.capabilities) {
    const c = status.capabilities;
    return {
      loaded: true,
      supportedKinds: Array.isArray(c.supportedKinds) ? c.supportedKinds : (Array.isArray(status.supported_kinds) ? status.supported_kinds : null),
      supportsPacked: Boolean(c.supportsIsolatedPacking || c.supportsCoupledPacking),
      hasVision: Boolean(c.hasVision),
      hasGridReadout: Boolean(c.hasGridReadout),
      isCoreAIBundle: Boolean(c.isCoreAIBundle),
      maxInputTokens: Number(c.maxInputTokens || status.max_context_length || 0)
    };
  }
  if (facts && facts.decisionSidecarLoaded) {
    return {
      loaded: true,
      supportedKinds: Array.isArray(facts.decisionSidecarSupportedKinds) ? facts.decisionSidecarSupportedKinds : null,
      supportsPacked: Boolean(facts.decisionSidecarSupportsPacked),
      hasVision: facts.decisionSidecarVision !== false,
      hasGridReadout: facts.decisionSidecarVision !== false,
      isCoreAIBundle: String(facts.decisionSidecarBackend || "").includes("coreai"),
      maxInputTokens: Number(facts.decisionSidecarMaxContext || 0)
    };
  }
  return {
    loaded: false,
    supportedKinds: null,
    supportsPacked: false,
    hasVision: true,
    hasGridReadout: true,
    isCoreAIBundle: false,
    maxInputTokens: 0
  };
}

function formatDecisionBytes(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes >= 1073741824) return `${(bytes / 1073741824).toFixed(2)} GiB`;
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KiB`;
  return `${bytes} B`;
}

function decisionConfidenceRailBadge(conf) {
  const thRaw = Number(decisionWorkbenchState.threshold);
  const th = Number.isFinite(thRaw) ? Math.max(0.05, Math.min(0.99, thRaw)) : 0.7;
  if (typeof conf !== "number" || !Number.isFinite(conf)) {
    return `<span class="dec-pill mono">Confidence —</span>`;
  }
  const pct = (conf * 100).toFixed(1);
  const acting = conf >= th;
  const cls = acting ? "is-acting" : "is-failopen";
  const thStr = th.toFixed(2);
  const label = acting ? `Acting ≥ ${thStr} (${pct}%)` : `Fail-Open < ${thStr} (${pct}%)`;
  return `<span class="dec-pill mono ${cls}">${escapeHtml(label)}</span>`;
}

function extractDecisionSpanRange(ans) {
  if (!ans || !ans.span) return null;
  const sp = ans.span;
  let lo = null;
  let hi = null;
  if (Array.isArray(sp) && sp.length >= 2) {
    lo = Number(sp[0]);
    hi = Number(sp[1]);
  } else if (typeof sp === "object") {
    lo = typeof sp.lowerBound === "number" ? sp.lowerBound : (typeof sp.start === "number" ? sp.start : null);
    hi = typeof sp.upperBound === "number" ? sp.upperBound : (typeof sp.end === "number" ? sp.end : null);
  }
  if (lo === null || hi === null || !Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return null;
  return { lo: Math.max(0, Math.floor(lo)), hi: Math.max(0, Math.floor(hi)) };
}

function renderDecisionSpanHighlightHTML(stateText, ans) {
  const text = String(stateText || "");
  const r = extractDecisionSpanRange(ans);
  if (!text || !r) return "";
  let before = "";
  let mid = "";
  let after = "";
  if (typeof TextEncoder === "function" && typeof TextDecoder === "function") {
    const enc = new TextEncoder().encode(text);
    const dec = new TextDecoder("utf-8", { fatal: false });
    const lo = Math.min(r.lo, enc.length);
    const hi = Math.min(r.hi, enc.length);
    before = dec.decode(enc.slice(0, lo));
    mid = dec.decode(enc.slice(lo, hi));
    after = dec.decode(enc.slice(hi));
  } else {
    before = text.slice(0, r.lo);
    mid = text.slice(r.lo, r.hi);
    after = text.slice(r.hi);
  }
  if (!mid) return "";
  return `<div class="dec-span-preview">${escapeHtml(before)}<mark class="dec-span-mark">${escapeHtml(mid)}</mark>${escapeHtml(after)}</div>`;
}

function renderDecisionBoxesSVGHTML(imgSrc, boxes) {
  if (!imgSrc || !Array.isArray(boxes) || boxes.length === 0) return "";
  const rects = boxes.map((b, idx) => {
    const left = Math.max(0, Math.min(1, Number(b.left || 0))) * 1000;
    const top = Math.max(0, Math.min(1, Number(b.top || 0))) * 1000;
    const right = Math.max(0, Math.min(1, Number(b.right || 0))) * 1000;
    const bottom = Math.max(0, Math.min(1, Number(b.bottom || 0))) * 1000;
    const w = Math.max(2, right - left);
    const h = Math.max(2, bottom - top);
    const conf = typeof b.confidence === "number" ? `${(b.confidence * 100).toFixed(0)}%` : "—";
    const ty = Math.max(18, top - 6);
    return `<g>
      <rect x="${left.toFixed(1)}" y="${top.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="rgba(56,139,253,0.14)" stroke="#56d4ff" stroke-width="5" />
      <text x="${left.toFixed(1)}" y="${ty.toFixed(1)}" fill="#56d4ff" font-size="26" font-family="monospace">#${idx + 1} (${escapeHtml(conf)})</text>
    </g>`;
  }).join("");
  return `<div class="dec-box-stage"><img src="${escapeHtml(imgSrc)}" alt="Decision vision preview" /><svg class="dec-box-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none">${rects}</svg></div>`;
}

function summarizeDecisionAnswerValue(ans) {
  if (!ans) return "—";
  if (ans.abstained) return "Abstained";
  if (ans.noul !== null && ans.noul !== undefined) return ans.noul ? "true (yes)" : "false (no)";
  if (typeof ans.choice === "string" && ans.choice) return ans.choice;
  if (Array.isArray(ans.selectedChoices) && ans.selectedChoices.length) return ans.selectedChoices.join(", ");
  if (typeof ans.score === "number") return ans.score.toFixed(3);
  if (typeof ans.estimate === "number") return ans.estimate.toFixed(3);
  if (typeof ans.number === "number") return String(ans.number);
  if (typeof ans.date === "string" && ans.date) return ans.date;
  if (typeof ans.text === "string" && ans.text) return ans.text;
  if (Array.isArray(ans.boxes) && ans.boxes.length) return `${ans.boxes.length} box(es)`;
  if (ans.found === false) return "not found";
  return "—";
}

function renderDecisionResultsHTML(rawResp, stateText, imagesList) {
  const resp = typeof normalizeDecisionWireResponse === "function" ? normalizeDecisionWireResponse(rawResp) : rawResp;
  if (!resp || !Array.isArray(resp.answers)) {
    return `<div class="panel-sub">Submit a decision query to inspect calibrated distributions, spans, boxes, and confidence rails.</div>`;
  }
  const usage = resp.usage || {};
  const rawLat = typeof usage.latencyMs === "number" ? usage.latencyMs : (typeof usage.latency_ms === "number" ? Number(usage.latency_ms) : null);
  const rawTok = typeof usage.promptTokens === "number" ? usage.promptTokens : (typeof usage.input_tokens === "number" ? usage.input_tokens : usage.prompt_tokens);
  const latText = rawLat !== null ? `${rawLat.toFixed(2)} ms` : "—";
  const tokText = typeof rawTok === "number" ? `${rawTok} tok` : "—";
  const metaHtml = `<div class="dec-status-meta" style="margin-bottom:8px;">
    <span class="dec-pill mono">Backend: ${escapeHtml(resp.backend || "—")}</span>
    <span class="dec-pill mono">Model: ${escapeHtml(resp.model || "—")}</span>
    <span class="dec-pill mono">Latency: ${escapeHtml(latText)}</span>
    <span class="dec-pill mono">Prompt: ${escapeHtml(tokText)}</span>
  </div>`;

  const firstImg = Array.isArray(imagesList) && imagesList.length ? imagesList[0] : null;
  const answersHtml = resp.answers.map((ans) => {
    const valStr = summarizeDecisionAnswerValue(ans);
    const probs = Array.isArray(ans.probs) ? ans.probs.slice().sort((a, b) => (b.value || 0) - (a.value || 0)) : [];
    const probsHtml = probs.length
      ? `<div class="dec-prob-list">${probs.map((p) => {
          const v = Math.max(0, Math.min(1, Number(p.value || 0)));
          const pct = (v * 100).toFixed(1);
          return `<div class="dec-prob-row">
            <div class="dec-prob-head mono"><span>${escapeHtml(p.key || "")}</span><span>${pct}%</span></div>
            <div class="bar-bg"><div class="bar-fg" style="width:${pct}%;background:var(--accent);"></div></div>
          </div>`;
        }).join("")}</div>`
      : "";
    const spanHtml = renderDecisionSpanHighlightHTML(stateText, ans);
    const boxHtml = Array.isArray(ans.boxes) && ans.boxes.length && firstImg
      ? renderDecisionBoxesSVGHTML(firstImg, ans.boxes)
      : (Array.isArray(ans.boxes) && ans.boxes.length
          ? `<div class="panel-sub mono" style="margin-top:6px;">${ans.boxes.map((b, i) => `#${i + 1} [${Number(b.left).toFixed(3)}, ${Number(b.top).toFixed(3)}, ${Number(b.right).toFixed(3)}, ${Number(b.bottom).toFixed(3)}]`).join(" · ")}</div>`
          : "");
    return `<div class="dec-q-card">
      <div class="dec-status-strip">
        <strong class="mono">${escapeHtml(ans.name || "q")} · ${escapeHtml(ans.kind || "decision")}</strong>
        ${decisionConfidenceRailBadge(ans.confidence)}
      </div>
      <div class="mono" style="font-size:13px;color:var(--ink);">Answer: <strong>${escapeHtml(valStr)}</strong></div>
      ${probsHtml}
      ${spanHtml}
      ${boxHtml}
    </div>`;
  }).join("");
  return metaHtml + answersHtml;
}

function buildDecisionRequestPayload(st) {
  const s = st || decisionWorkbenchState;
  let parsedState = s.stateText || "";
  if (s.stateMode === "json") {
    try { parsedState = JSON.parse(parsedState || "{}"); } catch (_) { parsedState = s.stateText || ""; }
  }
  const questions = (s.questions || []).map((q, idx) => {
    const out = {
      name: (q.name || `q${idx}`).trim() || `q${idx}`,
      kind: q.kind || "noul",
      instructions: q.instructions || "",
      score_readout: s.scoreReadout || "mean",
      chain: s.chain || "default"
    };
    const rawOpts = String(q.options || "").split(",").map((x) => x.trim()).filter(Boolean);
    if (rawOpts.length > 0 && ["choice", "multiple", "score"].includes(out.kind)) {
      out.options = rawOpts;
    }
    if (out.kind === "estimate") {
      if (q.minVal !== "" && Number.isFinite(Number(q.minVal))) out.min = Number(q.minVal);
      if (q.maxVal !== "" && Number.isFinite(Number(q.maxVal))) out.max = Number(q.maxVal);
    }
    return out;
  });
  const body = {
    state: parsedState,
    questions: questions,
    truncation: s.truncation || "error",
    chain: s.chain || "default"
  };
  if (s.layout && s.layout !== "auto") body.layout = s.layout;
  if (s.antiBias) body.anti_bias = true;
  if (Array.isArray(s.images) && s.images.length > 0) {
    body.images = s.images;
  }
  return body;
}

function buildDecisionSnippets(payload, endpointUrl) {
  const base = endpointUrl || API_BASE;
  const safePayload = Object.assign({}, payload);
  if (Array.isArray(safePayload.images) && safePayload.images.length > 0) {
    safePayload.images = safePayload.images.map((_, i) => `data:image/png;base64,<IMAGE_${i}>`);
  }
  const jsonStr = JSON.stringify(safePayload, null, 2);
  const curlDecisions = `curl -sS ${base}/v1/decisions \\\n  -H "Content-Type: application/json" \\\n  -d '${jsonStr}'`;
  const curlSystemOne = `curl -sS ${base}/v1/systemone \\\n  -H "Content-Type: application/json" \\\n  -d '${jsonStr}'`;
  const q0 = Array.isArray(safePayload.questions) && safePayload.questions[0] ? safePayload.questions[0] : null;
  const cliParts = [`qwg decide --server ${base}`];
  if (safePayload.layout) cliParts.push(`--layout ${safePayload.layout}`);
  if (safePayload.anti_bias) cliParts.push(`--anti-bias`);
  if (q0 && q0.instructions) cliParts.push(`-q ${JSON.stringify(q0.instructions)}`);
  if (typeof safePayload.state === "string" && safePayload.state) cliParts.push(`--state ${JSON.stringify(safePayload.state.slice(0, 120))}`);
  const cliDecide = cliParts.join(" ");
  const hermesMcp = `hermes mcp add qwegine --transport http --url ${base}/mcp`;
  return { curlDecisions, curlSystemOne, cliDecide, hermesMcp };
}

function updateDecisionSidecarPanel(model) {
  const strip = document.getElementById("dec-sidecar-banner");
  if (!strip) return;
  const facts = model && model.facts ? model.facts : null;
  const status = decisionWorkbenchState.sidecarStatus;
  const loaded = Boolean((facts && facts.decisionSidecarLoaded) || (status && status.loaded));
  const modelName = (facts && facts.decisionSidecarModel) || (status && status.model_name) || "No sidecar loaded";
  const backend = (facts && facts.decisionSidecarBackend) || (status && status.backend_kind) || "—";
  const bytesVal = (facts && facts.decisionSidecarBytes !== undefined) ? facts.decisionSidecarBytes : (status ? status.estimated_bytes : null);
  const latVal = (facts && facts.decisionSidecarMeanLatencyMs !== undefined) ? facts.decisionSidecarMeanLatencyMs : (status ? status.mean_latency_ms : null);
  const reqVal = (facts && facts.decisionSidecarTotalRequests !== undefined) ? facts.decisionSidecarTotalRequests : (status ? status.total_requests : null);
  const visVal = (facts && facts.decisionSidecarVision !== undefined) ? facts.decisionSidecarVision : (status ? status.vision_enabled : undefined);
  const ctxVal = (facts && facts.decisionSidecarMaxContext) || (status && status.max_context_length) || 0;
  const caps = getActiveDecisionCapabilities();
  const latStr = typeof latVal === "number" && Number.isFinite(latVal) ? `${latVal.toFixed(1)} ms` : "—";
  const reqStr = typeof reqVal === "number" && Number.isFinite(reqVal) ? String(reqVal) : "—";
  const visStr = visVal === true ? "Vision" : (visVal === false ? "Text-Only" : "");
  const ctxStr = ctxVal > 0 && typeof formatCompactDecisionTokens === "function" ? `${formatCompactDecisionTokens(ctxVal)} ctx` : "";
  const modelsList = typeof discoveredModelsList !== "undefined" ? discoveredModelsList : [];
  const loaderHtml = typeof renderDecisionLoaderControlsHTML === "function"
    ? renderDecisionLoaderControlsHTML(decisionWorkbenchState, modelsList)
    : "";

  strip.innerHTML = `
    <div class="dec-status-meta">
      <span class="dot ${loaded ? "dot-active" : "dot-idle"}"></span>
      <strong class="mono">${escapeHtml(loaded ? modelName : "Decision Sidecar Unloaded (select a pack to hot-load)")}</strong>
      ${loaded ? `<span class="dec-pill mono">${escapeHtml(backend)}</span>` : ""}
      ${loaded && caps.supportsPacked ? `<span class="dec-pill mono">Packed</span>` : ""}
      ${loaded && ctxStr ? `<span class="dec-pill mono">${escapeHtml(ctxStr)}</span>` : ""}
      ${loaded && visStr ? `<span class="dec-pill mono">${escapeHtml(visStr)}</span>` : ""}
      ${loaded ? `<span class="dec-pill mono">Mem: ${escapeHtml(formatDecisionBytes(bytesVal))}</span>` : ""}
      ${loaded ? `<span class="dec-pill mono">Mean: ${escapeHtml(latStr)}</span>` : ""}
      ${loaded ? `<span class="dec-pill mono">Calls: ${escapeHtml(reqStr)}</span>` : ""}
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
      ${loaderHtml}
      <button type="button" class="btn btn-sm dec-ctrl-btn" onclick="refreshDecisionSidecarStatus()">Refresh</button>
      ${loaded ? `<button type="button" class="btn btn-sm btn-danger dec-ctrl-btn" onclick="unloadDecisionSidecarFromWeb()">Unload Sidecar</button>` : ""}
    </div>`;
}

async function loadDecisionSidecarFromWeb(packPath, computeUnit, loadVision, persist) {
  const pathVal = String(packPath || "").trim();
  if (!pathVal) {
    showToast("Select or enter a decision pack path first.", true);
    return;
  }
  try {
    const payload = {
      pack_path: pathVal,
      compute_unit: computeUnit || decisionWorkbenchState.selectedComputeUnit || "auto",
      load_vision: loadVision !== undefined ? Boolean(loadVision) : Boolean(decisionWorkbenchState.selectedLoadVision),
      persist: Boolean(persist)
    };
    const res = await fetch(`${API_BASE}/v1/decisions/model/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Qwegn-Client": "webui" },
      body: JSON.stringify(payload)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((data.error && data.error.message) || data.message || `HTTP ${res.status}`);
    decisionWorkbenchState.sidecarStatus = data;
    decisionWorkbenchState.selectedPackPath = pathVal;
    showToast(`Loaded decision model: ${data.model_name || pathVal}.`);
    updateDecisionSidecarPanel(typeof publishedModel !== "undefined" ? publishedModel : null);
    if (typeof fetchDashboard === "function") fetchDashboard();
    if (persist && typeof loadLiveSettings === "function" && document.getElementById("settings-form-host")) loadLiveSettings();
    if (typeof loadModelsHub === "function" && typeof modelsHubPayload !== "undefined" && modelsHubPayload) loadModelsHub(false, true);
  } catch (err) {
    showToast("Decision model load failed: " + err.message, true);
  }
}

async function loadConfiguredDecisionSidecarFromWeb() {
  try {
    const res = await fetch(`${API_BASE}/v1/decisions/model/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Qwegn-Client": "webui" },
      body: JSON.stringify({})
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((data.error && data.error.message) || data.message || `HTTP ${res.status}`);
    decisionWorkbenchState.sidecarStatus = data;
    if (data.pack_path) decisionWorkbenchState.selectedPackPath = data.pack_path;
    showToast(`Loaded decision model: ${data.model_name || "Decision Sidecar"}.`);
    updateDecisionSidecarPanel(typeof publishedModel !== "undefined" ? publishedModel : null);
    if (typeof fetchDashboard === "function") fetchDashboard();
  } catch (err) {
    showToast("Decision model load failed: " + err.message, true);
  }
}

function loadDecisionSidecarFromSelect() {
  const sel = document.getElementById("dec-loader-pack");
  const p = (sel && sel.value) || decisionWorkbenchState.selectedPackPath;
  loadDecisionSidecarFromWeb(p, decisionWorkbenchState.selectedComputeUnit, decisionWorkbenchState.selectedLoadVision, true);
}

async function refreshDecisionSidecarStatus() {
  try {
    const res = await fetch(`${API_BASE}/v1/decisions/status`);
    if (res.ok) {
      decisionWorkbenchState.sidecarStatus = await res.json();
      const livePath = decisionWorkbenchState.sidecarStatus && decisionWorkbenchState.sidecarStatus.loaded
        ? decisionWorkbenchState.sidecarStatus.pack_path
        : "";
      if (livePath && !decisionWorkbenchState.userPickedPackPath) {
        decisionWorkbenchState.selectedPackPath = livePath;
      }
    }
  } catch (_) {}
  const caps = getActiveDecisionCapabilities();
  const capsSig = JSON.stringify([caps.loaded, caps.supportedKinds, caps.supportsPacked, caps.hasVision]);
  if (decisionWorkbenchState.initialized && capsSig !== decisionWorkbenchState.lastCapsSig) {
    decisionWorkbenchState.lastCapsSig = capsSig;
    renderDecisionWorkbench();
    return;
  }
  updateDecisionSidecarPanel(typeof publishedModel !== "undefined" ? publishedModel : null);
}

async function unloadDecisionSidecarFromWeb(clearDefault) {
  try {
    const opts = clearDefault
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clear_default: true }) }
      : { method: "POST" };
    const res = await fetch(`${API_BASE}/v1/decisions/model/unload`, opts);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    decisionWorkbenchState.sidecarStatus = await res.json();
    if (clearDefault) decisionWorkbenchState.selectedPackPath = "";
    showToast(clearDefault ? "Decision model unloaded and default cleared." : "Decision model unloaded.");
    updateDecisionSidecarPanel(typeof publishedModel !== "undefined" ? publishedModel : null);
    if (typeof fetchDashboard === "function") fetchDashboard();
    if (clearDefault && typeof loadLiveSettings === "function" && document.getElementById("settings-form-host")) loadLiveSettings();
    if (typeof loadModelsHub === "function" && typeof modelsHubPayload !== "undefined" && modelsHubPayload) loadModelsHub(false, true);
  } catch (err) {
    showToast("Unload failed: " + err.message, true);
  }
}

function addDecisionQuestionRow() {
  decisionWorkbenchState.questions.push({
    name: `q${decisionWorkbenchState.questions.length}`,
    kind: "noul",
    instructions: "Evaluate property",
    options: "",
    minVal: "0",
    maxVal: "100"
  });
  renderDecisionWorkbench();
}

function removeDecisionQuestionRow(idx) {
  if (decisionWorkbenchState.questions.length <= 1) return;
  decisionWorkbenchState.questions.splice(idx, 1);
  renderDecisionWorkbench();
}

function handleDecisionQuestionField(idx, field, val) {
  if (!decisionWorkbenchState.questions[idx]) return;
  decisionWorkbenchState.questions[idx][field] = val;
  if (field === "kind") renderDecisionWorkbench();
  else refreshDecisionSnippetsDOM();
}

function handleDecisionImagesChange(ev) {
  const files = Array.from((ev && ev.target && ev.target.files) || []).slice(0, 4);
  if (!files.length) return;
  Promise.all(files.map((file) => new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => resolve("");
    reader.readAsDataURL(file);
  }))).then((uris) => {
    decisionWorkbenchState.images = uris.filter(Boolean);
    renderDecisionWorkbench();
  });
}

function clearDecisionImages() {
  decisionWorkbenchState.images = [];
  renderDecisionWorkbench();
}

function refreshDecisionSnippetsDOM() {
  const host = document.getElementById("dec-snippets-host");
  if (!host) return;
  const reqObj = typeof buildDecisionDialectRequest === "function"
    ? buildDecisionDialectRequest(decisionWorkbenchState)
    : { endpoint: "/v1/decisions", body: buildDecisionRequestPayload(decisionWorkbenchState) };
  const sn = buildDecisionSnippets(reqObj.body, API_BASE);
  const activeCurl = `curl -sS ${API_BASE}${reqObj.endpoint} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(reqObj.body, null, 2)}'`;
  decisionWorkbenchState.lastCurlSnippet = activeCurl;
  host.innerHTML = `
    <div class="panel-sub mono" style="margin-bottom:4px;">POST ${escapeHtml(reqObj.endpoint)} (${escapeHtml(decisionWorkbenchState.dialect || "native")})</div>
    <pre class="dec-snippet-pre">${escapeHtml(activeCurl)}</pre>
    <div class="panel-sub mono" style="margin-top:8px;">CLI, System-1 Alias &amp; Hermes MCP</div>
    <pre class="dec-snippet-pre">${escapeHtml(sn.cliDecide)}\n\n${escapeHtml(sn.curlSystemOne)}\n\n# Register MCP server:\n${escapeHtml(sn.hermesMcp)}</pre>`;
}

function applyDecisionPreset(presetId) {
  if (typeof DECISION_WORKBENCH_PRESETS === "undefined") return;
  const found = DECISION_WORKBENCH_PRESETS.find((p) => p.id === presetId);
  if (!found) return;
  decisionWorkbenchState.stateMode = "text";
  decisionWorkbenchState.stateText = found.stateText;
  decisionWorkbenchState.images = (found.images || []).slice();
  decisionWorkbenchState.threshold = typeof found.threshold === "number" ? found.threshold : 0.7;
  decisionWorkbenchState.layout = found.layout || "auto";
  decisionWorkbenchState.antiBias = Boolean(found.antiBias);
  decisionWorkbenchState.alwaysEmitBox = Boolean(found.alwaysEmitBox);
  decisionWorkbenchState.questions = found.questions.map((q) => Object.assign({}, q));
  decisionWorkbenchState.lastResponse = null;
  renderDecisionWorkbench();
}

function openDecisionsWithPrefill(text, images) {
  decisionWorkbenchState.stateMode = "text";
  if (typeof text === "string" && text.trim()) decisionWorkbenchState.stateText = text;
  if (Array.isArray(images)) decisionWorkbenchState.images = images.slice(0, 4);
  decisionWorkbenchState.initialized = true;
  if (typeof switchTab === "function") switchTab("decisions");
  renderDecisionWorkbench();
}

async function runDecisionWorkbench(mode) {
  if (mode && mode !== "decisions") decisionWorkbenchState.dialect = mode;
  else if (mode === "decisions" && decisionWorkbenchState.dialect === "qwegn_ask") decisionWorkbenchState.dialect = "native";
  const reqObj = typeof buildDecisionDialectRequest === "function"
    ? buildDecisionDialectRequest(decisionWorkbenchState)
    : { endpoint: "/v1/decisions", body: buildDecisionRequestPayload(decisionWorkbenchState) };
  decisionWorkbenchState.lastEndpoint = reqObj.endpoint;
  const resHost = document.getElementById("dec-results-host");
  if (resHost) resHost.innerHTML = `<div class="panel-sub mono">Evaluating ${escapeHtml(reqObj.endpoint)}…</div>`;
  try {
    const res = await fetch(`${API_BASE}${reqObj.endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Qwegn-Client": "webui" },
      body: JSON.stringify(reqObj.body)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = (data.error && data.error.message) || data.message || `HTTP ${res.status}`;
      throw new Error(msg);
    }
    decisionWorkbenchState.lastResponse = data;
    if (resHost) {
      resHost.innerHTML = renderDecisionResultsHTML(data, decisionWorkbenchState.stateText, decisionWorkbenchState.images);
    }
    refreshDecisionSidecarStatus();
  } catch (err) {
    if (resHost) resHost.innerHTML = `<div class="dec-pill is-failopen mono">${escapeHtml(err.message)}</div>`;
    showToast("Decision error: " + err.message, true);
  }
}

function renderDecisionWorkbench() {
  const host = document.getElementById("decisions-workbench-host");
  if (!host) return;
  const st = decisionWorkbenchState;
  const caps = getActiveDecisionCapabilities();
  const kindSupported = (k) => !caps.supportedKinds || caps.supportedKinds.includes(k);
  const qCards = st.questions.map((q, idx) => {
    const showOpts = ["choice", "multiple", "score"].includes(q.kind);
    const showEst = q.kind === "estimate";
    return `<div class="dec-q-card">
      <div class="dec-q-row">
        <input class="input mono select-sm" aria-label="Question name" value="${escapeHtml(q.name)}" placeholder="name" oninput="handleDecisionQuestionField(${idx}, 'name', this.value)" />
        <select class="select select-sm" aria-label="Question kind" onchange="handleDecisionQuestionField(${idx}, 'kind', this.value)">
          ${["noul", "choice", "multiple", "score", "read", "estimate", "box", "boxes"].map((k) => {
            const ok = kindSupported(k);
            return `<option value="${k}" ${q.kind === k ? "selected" : ""} ${ok ? "" : "disabled"}>${k}${ok ? "" : " (unsupported)"}</option>`;
          }).join("")}
        </select>
        ${st.questions.length > 1 ? `<button type="button" class="btn btn-sm dec-ctrl-btn" onclick="removeDecisionQuestionRow(${idx})">Remove</button>` : ""}
      </div>
      <input class="input" aria-label="Question instructions" value="${escapeHtml(q.instructions)}" placeholder="Decision question instructions…" oninput="handleDecisionQuestionField(${idx}, 'instructions', this.value)" />
      ${showOpts ? `<input class="input mono" aria-label="Comma-separated options" value="${escapeHtml(q.options)}" placeholder="Comma-separated options/labels…" oninput="handleDecisionQuestionField(${idx}, 'options', this.value)" />` : ""}
      ${showEst ? `<div class="dec-q-row">
        <input class="input mono select-sm" aria-label="Minimum value" type="number" value="${escapeHtml(q.minVal)}" placeholder="min" oninput="handleDecisionQuestionField(${idx}, 'minVal', this.value)" />
        <input class="input mono select-sm" aria-label="Maximum value" type="number" value="${escapeHtml(q.maxVal)}" placeholder="max" oninput="handleDecisionQuestionField(${idx}, 'maxVal', this.value)" />
      </div>` : ""}
    </div>`;
  }).join("");

  const renderPresetBtn = (p) => {
    const unsupported = caps.loaded && Array.isArray(p.questions) && p.questions.some((q) => !kindSupported(q.kind));
    const tip = unsupported ? ` title="Requires question kind not supported by active sidecar"` : "";
    return `<button type="button" class="chip-btn dec-ctrl-btn${unsupported ? " is-unsupported" : ""}"${tip} onclick="applyDecisionPreset('${escapeHtml(p.id)}')">${escapeHtml(p.label)}</button>`;
  };
  const allPresets = typeof DECISION_WORKBENCH_PRESETS !== "undefined" ? DECISION_WORKBENCH_PRESETS : [];
  const auditIds = new Set(["pr_invariant", "paper_audit", "contract_xray"]);
  const corePresetsHtml = allPresets.filter((p) => !auditIds.has(p.id)).map(renderPresetBtn).join("");
  const auditPresetsHtml = allPresets.filter((p) => auditIds.has(p.id)).map(renderPresetBtn).join("");
  const dialects = [
    ["native", "Qwegn", "/v1/decisions"],
    ["systemone", "SystemOne", "/v1/systemone"],
    ["openai", "OpenAI", "/v1/decisions (OpenAI)"],
    ["qwegn_ask", "Qwegn Ask", "/v1/qwegn"]
  ];
  const dialectBtns = dialects.map(([id, lbl, ep]) =>
    `<button type="button" class="chip-btn dec-ctrl-btn ${st.dialect === id ? "is-active" : ""}" title="${escapeHtml(ep)}" onclick="decisionWorkbenchState.dialect='${id}';renderDecisionWorkbench()">${escapeHtml(lbl)}</button>`
  ).join("");
  const thumbs = st.images.map((uri) => `<img class="dec-thumb" width="64" height="64" src="${escapeHtml(uri)}" alt="Attached image" />`).join("");
  const activeEp = st.dialect === "systemone" ? "/v1/systemone" : (st.dialect === "qwegn_ask" ? "/v1/qwegn" : "/v1/decisions");
  const runLabel = st.dialect === "qwegn_ask" ? "Ask Qwegn" : "Evaluate";

  host.innerHTML = `<div class="dec-shell">
    <article class="card-panel"><div id="dec-sidecar-banner" class="dec-status-strip"></div></article>
    <div class="dec-grid">
      <article class="card-panel dec-col">
        <div class="panel-head"><h2 class="panel-title">State, Images &amp; Questions</h2>
          <button type="button" class="btn btn-sm dec-ctrl-btn" onclick="addDecisionQuestionRow()">+ Question</button>
        </div>
        ${corePresetsHtml ? `<div class="dec-group"><div class="dec-group-label">Presets</div><div class="dec-preset-grid" aria-label="Decision presets">${corePresetsHtml}</div></div>` : ""}
        ${auditPresetsHtml ? `<div class="dec-group"><div class="dec-group-label">Matrix &amp; Audit</div><div class="dec-preset-grid" aria-label="Audit presets">${auditPresetsHtml}</div></div>` : ""}
        <div class="dec-group"><div class="dec-group-label">Wire Dialect</div><div class="dec-dialect-row" aria-label="Wire API dialect">${dialectBtns}</div></div>
        <div class="dec-q-row">
          <select class="select select-sm" aria-label="State mode" onchange="decisionWorkbenchState.stateMode=this.value;refreshDecisionSnippetsDOM()">
            <option value="text" ${st.stateMode === "text" ? "selected" : ""}>State: Text</option>
            <option value="json" ${st.stateMode === "json" ? "selected" : ""}>State: JSON</option>
          </select>
          <select class="select select-sm" aria-label="Score readout" onchange="decisionWorkbenchState.scoreReadout=this.value;refreshDecisionSnippetsDOM()">
            ${["mean", "argmax", "median"].map((r) => `<option value="${r}" ${st.scoreReadout === r ? "selected" : ""}>Readout: ${r}</option>`).join("")}
          </select>
          <input class="input mono select-sm" aria-label="Decision chain" value="${escapeHtml(st.chain)}" placeholder="Chain: default" title="Decision chain name" oninput="decisionWorkbenchState.chain=this.value;refreshDecisionSnippetsDOM()" />
          <select class="select select-sm" aria-label="Truncation policy" onchange="decisionWorkbenchState.truncation=this.value;refreshDecisionSnippetsDOM()">
            ${["error", "auto_state", "head", "tail", "middle"].map((p) => `<option value="${p}" ${st.truncation === p ? "selected" : ""}>Truncate: ${p}</option>`).join("")}
          </select>
        </div>
        <div class="dec-q-row">
          <label class="chat-inline-check"><span class="panel-sub mono">Fail-Open ≥</span>
            <input id="dec-threshold-input" class="input mono select-sm" type="number" step="0.05" min="0.05" max="0.99" aria-label="Confidence threshold" value="${Number(st.threshold || 0.7).toFixed(2)}" oninput="decisionWorkbenchState.threshold=parseFloat(this.value)||0.7;renderDecisionWorkbench()" />
          </label>
          ${caps.supportsPacked ? `<select class="select select-sm" aria-label="Packing layout" onchange="decisionWorkbenchState.layout=this.value;refreshDecisionSnippetsDOM()">
            ${[["auto", "Layout: Auto"], ["accuracy", "Layout: Accuracy"], ["throughput", "Layout: Throughput"], ["coupled", "Layout: Coupled"]].map(([v, l]) => `<option value="${v}" ${(st.layout || "auto") === v ? "selected" : ""}>${l}</option>`).join("")}
          </select>
          <label class="chat-inline-check" title="Average probabilities across option-order permutations">
            <input type="checkbox" ${st.antiBias ? "checked" : ""} onchange="decisionWorkbenchState.antiBias=this.checked;refreshDecisionSnippetsDOM()" />
            <span class="panel-sub">anti_bias</span>
          </label>` : ""}
          <label class="chat-inline-check" ${caps.hasVision ? "" : `title="Active decision sidecar does not support vision boxes"`}>
            <input type="checkbox" ${st.alwaysEmitBox && caps.hasVision ? "checked" : ""} ${caps.hasVision ? "" : "disabled"} onchange="decisionWorkbenchState.alwaysEmitBox=this.checked;refreshDecisionSnippetsDOM()" />
            <span class="panel-sub">always_emit_box</span>
          </label>
        </div>
        <textarea class="input mono" rows="4" aria-label="Decision state text" oninput="decisionWorkbenchState.stateText=this.value;refreshDecisionSnippetsDOM()">${escapeHtml(st.stateText)}</textarea>
        <div class="dec-q-row">
          <input id="dec-image-input" type="file" accept="image/*" multiple hidden onchange="handleDecisionImagesChange(event)" />
          <button type="button" class="btn btn-sm dec-ctrl-btn" ${caps.hasVision ? "" : `disabled title="Active decision sidecar is text-only"`} onclick="document.getElementById('dec-image-input')?.click()">Attach Image</button>
          ${st.images.length ? `<button type="button" class="btn btn-sm dec-ctrl-btn" onclick="clearDecisionImages()">Clear Images (${st.images.length})</button>` : `<span class="panel-sub">${caps.hasVision ? "Optional vision input (multimodal decision pack)" : "Active sidecar is text-only (vision disabled)"}</span>`}
        </div>
        ${thumbs ? `<div class="dec-img-thumbs">${thumbs}</div>` : ""}
        ${qCards}
        <div class="dec-q-row">
          <button id="dec-evaluate-btn" type="button" class="btn btn-primary btn-sm dec-ctrl-btn" onclick="runDecisionWorkbench('${escapeHtml(st.dialect || "native")}')">${escapeHtml(runLabel)}</button>
          <span class="panel-sub mono">POST ${escapeHtml(activeEp)}</span>
        </div>
      </article>
      <div class="dec-col">
        <article class="card-panel">
          <div class="panel-head"><h2 class="panel-title">Calibrated Output</h2>
            <button type="button" class="btn btn-sm dec-ctrl-btn" onclick="copyDecisionText(decisionWorkbenchState.lastResponse ? JSON.stringify(decisionWorkbenchState.lastResponse, null, 2) : '', 'JSON response')">Copy JSON</button>
          </div>
          <div id="dec-results-host">${renderDecisionResultsHTML(st.lastResponse, st.stateText, st.images)}</div>
        </article>
        <article class="card-panel">
          <div class="panel-head"><h2 class="panel-title">API &amp; Hermes MCP Snippets</h2>
            <button type="button" class="btn btn-sm dec-ctrl-btn" onclick="copyDecisionText(decisionWorkbenchState.lastCurlSnippet, 'curl request')">Copy curl</button>
          </div>
          <div id="dec-snippets-host"></div>
        </article>
      </div>
    </div>
  </div>`;
  updateDecisionSidecarPanel(typeof publishedModel !== "undefined" ? publishedModel : null);
  refreshDecisionSnippetsDOM();
}

function onDecisionsTabActivated() {
  if (!decisionWorkbenchState.initialized) {
    decisionWorkbenchState.initialized = true;
    renderDecisionWorkbench();
  }
  if (!decisionWorkbenchState.settingsLoaded && typeof fetch === "function") {
    decisionWorkbenchState.settingsLoaded = true;
    fetch(`${API_BASE}/v1/settings`).then((r) => (r.ok ? r.json() : null)).then((s) => {
      if (!s) return;
      if (s.decisionDefaultTruncation) decisionWorkbenchState.truncation = s.decisionDefaultTruncation;
      if (s.decisionDefaultScoreReadout) decisionWorkbenchState.scoreReadout = s.decisionDefaultScoreReadout;
      if (typeof s.decisionAlwaysEmitBox === "boolean") decisionWorkbenchState.alwaysEmitBox = s.decisionAlwaysEmitBox;
      const livePath = decisionWorkbenchState.sidecarStatus && decisionWorkbenchState.sidecarStatus.loaded
        ? decisionWorkbenchState.sidecarStatus.pack_path
        : "";
      if (!decisionWorkbenchState.userPickedPackPath && !decisionWorkbenchState.selectedPackPath) {
        decisionWorkbenchState.selectedPackPath = livePath || s.decisionModelPackPath || "";
      }
      if (s.decisionComputeUnit) decisionWorkbenchState.selectedComputeUnit = s.decisionComputeUnit;
      if (typeof s.decisionLoadVision === "boolean") decisionWorkbenchState.selectedLoadVision = s.decisionLoadVision;
      renderDecisionWorkbench();
    }).catch(() => {});
  }
  if (typeof loadDiscoveredModels === "function" && (typeof discoveredModelsList === "undefined" || !discoveredModelsList || !discoveredModelsList.length)) {
    const p = loadDiscoveredModels();
    if (p && typeof p.then === "function") {
      p.then(() => updateDecisionSidecarPanel(typeof publishedModel !== "undefined" ? publishedModel : null));
    }
  }
  refreshDecisionSidecarStatus();
}
