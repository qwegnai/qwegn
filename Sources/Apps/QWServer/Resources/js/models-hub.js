// models-hub.js — Unified local + qwegnai Hugging Face Hub catalog and per-model pull progress.

let modelsHubPayload = null;
let activeModelsFilter = "all";
let modelsHubPollTimer = null;
let modelsHubLastPhaseByRepo = {};
let modelsHubPullModeByRepo = {};
let lastModelsActiveSig = "";

function formatModelBytes(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) return "—";
  const gib = bytes / 1073741824;
  if (gib >= 1) return `${gib.toFixed(2)} GiB`;
  const mib = bytes / 1048576;
  if (mib >= 1) return `${mib.toFixed(1)} MiB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KiB`;
}

function formatPullSpeed(bps) {
  if (typeof bps !== "number" || !Number.isFinite(bps) || bps <= 0) return "";
  const mib = bps / 1048576;
  if (mib >= 1) return `${mib.toFixed(1)} MiB/s`;
  return `${Math.round(bps / 1024)} KiB/s`;
}

function isSafeHubCardUrl(rawUrl) {
  if (!rawUrl) return false;
  const trimmed = String(rawUrl).trim();
  if (typeof URL === "function") {
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol === "https:") return true;
      return parsed.protocol === "http:" && (parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost");
    } catch {
      return false;
    }
  }
  const lower = trimmed.toLowerCase();
  return lower.startsWith("https:" + "//")
    || lower.startsWith("http:" + "//127.0.0.1")
    || lower.startsWith("http:" + "//localhost");
}

function isPullInFlight(pull) {
  return Boolean(pull && (pull.phase === "queueing" || pull.phase === "fetching_tree" || pull.phase === "downloading"));
}

function syncModelsHubPollTimer(items) {
  const anyActive = Array.isArray(items) && items.some((item) => isPullInFlight(item.pullProgress));
  if (anyActive && !modelsHubPollTimer) {
    modelsHubPollTimer = setInterval(() => { loadModelsHub(false, true); }, 500);
  } else if (!anyActive && modelsHubPollTimer) {
    clearInterval(modelsHubPollTimer);
    modelsHubPollTimer = null;
  }
}

function detectCompletedOrFailedPulls(items) {
  if (!Array.isArray(items)) return;
  let needsLocalRescan = false;
  const activeName = typeof publishedModel !== "undefined" && publishedModel ? publishedModel.modelId : null;
  items.forEach((item) => {
    const pull = item.pullProgress;
    if (!pull || !pull.repoId) return;
    const prevPhase = modelsHubLastPhaseByRepo[pull.repoId];
    modelsHubLastPhaseByRepo[pull.repoId] = pull.phase;
    if (prevPhase && prevPhase !== pull.phase && isPullInFlight({ phase: prevPhase })) {
      const wasUpdate = modelsHubPullModeByRepo[pull.repoId] === "update";
      delete modelsHubPullModeByRepo[pull.repoId];
      const isResident = Boolean(item.active || (activeName && item.name === activeName));
      if (pull.phase === "completed") {
        needsLocalRescan = true;
        if (typeof showToast === "function") {
          if (wasUpdate && isResident) {
            showToast(`Updated ${item.name}. Click Reload Model to load new files.`);
          } else if (wasUpdate) {
            showToast(`Updated ${item.name} in models folder.`);
          } else {
            showToast(`Downloaded ${item.name} to models folder.`);
          }
        }
      } else if (pull.phase === "error") {
        if (typeof showToast === "function") showToast(`${wasUpdate ? "Update" : "Download"} failed (${item.name}): ${pull.errorMessage || "unknown error"}`, true);
      } else if (pull.phase === "cancelled") {
        if (typeof showToast === "function") showToast(`Cancelled ${wasUpdate ? "update" : "download"} for ${item.name}.`);
      }
    }
  });
  if (needsLocalRescan && typeof loadDiscoveredModels === "function") {
    loadDiscoveredModels();
  }
}

async function loadModelsHub(forceRefresh = false, silent = false) {
  try {
    const suffix = forceRefresh ? "?refresh=1" : "";
    const res = await fetch(`${API_BASE}/v1/models/hub${suffix}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    modelsHubPayload = payload;
    detectCompletedOrFailedPulls(payload.items);
    syncModelsHubPollTimer(payload.items);
    renderModelsHubView();
  } catch (err) {
    if (!silent && typeof showToast === "function") {
      showToast("Failed to load model hub: " + err.message, true);
    }
    if (!modelsHubPayload && typeof loadDiscoveredModels === "function") {
      loadDiscoveredModels();
    }
  }
}

function setModelsFilter(filterName) {
  activeModelsFilter = filterName;
  document.querySelectorAll("[data-models-filter]").forEach((btn) => {
    const active = btn.getAttribute("data-models-filter") === filterName;
    btn.classList.toggle("is-active", active);
    if (typeof btn.setAttribute === "function") {
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
  });
  renderModelsHubView();
}

function filteredModelsHubItems(items) {
  const qEl = typeof document !== "undefined" ? document.getElementById("models-search") : null;
  const q = (qEl && qEl.value ? qEl.value : "").trim().toLowerCase();
  const filtered = items.filter((item) => {
    if (activeModelsFilter === "installed" && !item.installed) return false;
    if (activeModelsFilter === "updates" && !(item.installed && item.updateAvailable)) return false;
    if (activeModelsFilter === "available" && item.installed) return false;
    if (activeModelsFilter === "decision" && !(item.role === "decision" || item.isDecisionCapable)) return false;
    if (activeModelsFilter === "drafters" && item.role !== "drafter") return false;
    if (!q) return true;
    const hay = [
      item.name || "",
      item.repoId || "",
      item.role || "",
      item.isNew ? "new" : "",
      item.isRecentlyUpdated ? "updated" : "",
      item.updateAvailable ? "update" : "",
      ...(Array.isArray(item.capabilities) ? item.capabilities : [])
    ].join(" ").toLowerCase();
    return hay.includes(q);
  });

  const activeName = typeof publishedModel !== "undefined" && publishedModel ? publishedModel.modelId : null;
  const rankOf = (item) => {
    if (item.active || (activeName && item.name === activeName)) return 0;
    if (isPullInFlight(item.pullProgress)) return 1;
    if (item.installed && item.updateAvailable && item.role !== "drafter") return 2;
    if (item.installed && item.updateAvailable && item.role === "drafter") return 3;
    if (item.installed && item.role !== "drafter") return 4;
    if (item.installed && item.role === "drafter") return 5;
    if (!item.installed && (item.isNew || item.isRecentlyUpdated) && item.role !== "drafter") return 6;
    if (!item.installed && (item.isNew || item.isRecentlyUpdated) && item.role === "drafter") return 7;
    if (!item.installed && item.role !== "drafter") return 8;
    return 9;
  };
  return filtered.slice().sort((a, b) => {
    const dr = rankOf(a) - rankOf(b);
    if (dr !== 0) return dr;
    return String(a.name || "").localeCompare(String(b.name || ""));
  });
}

function renderModelsHubMeta(payload) {
  const destEl = document.getElementById("models-dest-path");
  const freeEl = document.getElementById("models-free-disk");
  const syncEl = document.getElementById("models-hub-banner");
  const counts = { all: 0, installed: 0, updates: 0, available: 0, decision: 0, drafters: 0 };
  const items = Array.isArray(payload.items) ? payload.items : [];
  items.forEach((m) => {
    counts.all += 1;
    if (m.installed) counts.installed += 1;
    else counts.available += 1;
    if (m.installed && m.updateAvailable) counts.updates += 1;
    if (m.role === "decision" || m.isDecisionCapable) counts.decision += 1;
    if (m.role === "drafter") counts.drafters += 1;
  });
  Object.keys(counts).forEach((k) => {
    const chip = document.querySelector(`[data-models-filter="${k}"]`);
    if (chip) {
      const label = k.charAt(0).toUpperCase() + k.slice(1);
      chip.textContent = `${label} (${counts[k]})`;
      if (k === "updates" && chip.classList && typeof chip.classList.toggle === "function") {
        chip.classList.toggle("has-updates", counts.updates > 0);
      }
    }
  });
  if (destEl) {
    destEl.textContent = payload.modelsDir || "~/.qwg/models";
    destEl.title = payload.resolvedModelsDir || payload.modelsDir || "";
  }
  if (freeEl) {
    freeEl.textContent = typeof payload.freeDiskBytes === "number"
      ? `${formatModelBytes(payload.freeDiskBytes)} free`
      : "Free space: —";
  }
  if (syncEl) {
    if (payload.hubSyncState === "offline") {
      syncEl.textContent = `Hugging Face Hub offline — showing installed models${items.some((i) => !i.installed) ? " + cached qwegnai catalog" : ""}${payload.hubError ? ` (${payload.hubError})` : ""}.`;
      syncEl.hidden = false;
    } else {
      syncEl.hidden = true;
    }
  }
}

function umaFitBadgeHtml(item, physicalMemoryBytes) {
  if (!item.umaFit) return "";
  const ramText = physicalMemoryBytes > 0 ? `${Math.round(physicalMemoryBytes / 1073741824)} GiB` : "UMA";
  if (item.umaFit === "fits") {
    return `<span class="model-fit-pill is-fits">Fits ${ramText} UMA</span>`;
  }
  if (item.umaFit === "streamed") {
    return `<span class="model-fit-pill is-streamed">NVMe Streamed</span>`;
  }
  return `<span class="model-fit-pill is-exceeds">Exceeds ${ramText} RAM</span>`;
}

function modelPullProgressHtml(item, cardIndex) {
  const pull = item.pullProgress;
  if (!pull) return "";
  const active = isPullInFlight(pull);
  const isErr = pull.phase === "error";
  if (!active && !isErr) return "";

  const total = typeof pull.totalBytes === "number" && pull.totalBytes > 0 ? pull.totalBytes : (item.sizeBytes || 0);
  const done = typeof pull.downloadedBytes === "number" ? pull.downloadedBytes : 0;
  const isDeterminate = pull.phase === "downloading" && total > 0;
  const pct = isDeterminate ? Math.min(100, Math.max(0, Math.round((done / total) * 100))) : 0;
  const phaseLabelId = `model-pull-lbl-${cardIndex}`;
  const phaseLabel = pull.phase === "queueing" ? "Queued…"
    : pull.phase === "fetching_tree" ? "Fetching file list…"
    : isErr ? `Download failed: ${pull.errorMessage || "error"}`
    : `Downloading (${pull.completedFiles || 0}/${pull.totalFiles || 0} files)`;
  const speed = formatPullSpeed(pull.bytesPerSecond);
  const rightMeta = isErr ? "" : (isDeterminate ? `${pct}%${speed ? ` · ${speed}` : ""}` : "Preparing…");
  const valAttr = isDeterminate ? ` value="${pct}"` : "";
  const byteSummary = total > 0 ? `${formatModelBytes(done)} / ${formatModelBytes(total)}` : formatModelBytes(done);

  return `
    <div class="model-pull-box ${isErr ? "is-error" : ""}">
      <div class="model-pull-head">
        <span id="${phaseLabelId}" class="mono">${escapeHtml(phaseLabel)}</span>
        <span class="mono num">${escapeHtml(rightMeta)}</span>
      </div>
      <progress class="model-pull-progress" max="100"${valAttr} aria-labelledby="${phaseLabelId}"></progress>
      <div class="model-pull-stats mono num">
        <span class="model-pull-file" title="${escapeHtml(pull.currentFile || "")}">${escapeHtml(pull.currentFile || (isErr ? "" : "Waiting for shard…"))}</span>
        <span>${escapeHtml(byteSummary)}</span>
      </div>
    </div>`;
}

function formatShortIsoDate(iso) {
  if (!iso || typeof iso !== "string") return "";
  const match = iso.match(/^(\d{4}-\d{2}-\d{2})/);
  return match ? match[1] : "";
}

function modelUpdateTooltip(item) {
  const count = typeof item.updateFileCount === "number" && item.updateFileCount > 0 ? item.updateFileCount : 0;
  const sizePart = typeof item.updateBytes === "number" && item.updateBytes > 0
    ? ` (${formatModelBytes(item.updateBytes)})`
    : "";
  if (count > 0) {
    return `${count} ${count === 1 ? "file" : "files"} changed on Hugging Face${sizePart}`;
  }
  return `Updated files available on Hugging Face${sizePart}`;
}

function modelStickerHtml(item, activePull) {
  if (activePull) return "";
  if (item.installed && item.updateAvailable) {
    const tip = modelUpdateTooltip(item);
    return `<span class="model-sticker is-update mono" title="${escapeHtml(tip)}">Update</span>`;
  }
  if (!item.installed && item.isNew) {
    const day = formatShortIsoDate(item.createdAt);
    const tip = day ? `Published on qwegnai Hub (${day})` : "New on qwegnai Hub";
    return `<span class="model-sticker is-new mono" title="${escapeHtml(tip)}">New</span>`;
  }
  if (!item.installed && item.isRecentlyUpdated) {
    const day = formatShortIsoDate(item.lastModified);
    const tip = day ? `Updated on qwegnai Hub (${day})` : "Recently updated on qwegnai Hub";
    return `<span class="model-sticker is-updated mono" title="${escapeHtml(tip)}">Updated</span>`;
  }
  return "";
}

function renderModelHubCard(item, idx, payload) {
  const activeName = typeof publishedModel !== "undefined" && publishedModel ? publishedModel.modelId : null;
  const activeSidecarName = typeof publishedModel !== "undefined" && publishedModel && publishedModel.facts && publishedModel.facts.decisionSidecarLoaded
    ? publishedModel.facts.decisionSidecarModel
    : null;
  const isResident = Boolean(item.active || (activeName && item.name === activeName));
  const isActiveSidecar = Boolean(activeSidecarName && item.name === activeSidecarName);
  const isDecisionRole = Boolean(item.role === "decision" || item.isDecisionCapable);
  const pull = item.pullProgress;
  const activePull = isPullInFlight(pull);
  const pullError = Boolean(pull && pull.phase === "error");
  const hasUpdate = Boolean(item.installed && item.updateAvailable);

  let statusText = "Available";
  let statusClass = "is-available";
  if (activePull) {
    statusText = pull.phase === "queueing" ? "Queued" : "Downloading";
    statusClass = "is-downloading";
  } else if (pullError) {
    statusText = "Pull Failed";
    statusClass = "is-error";
  } else if (isActiveSidecar) {
    statusText = "Active Sidecar";
    statusClass = "is-resident ink-secondary";
  } else if (isResident) {
    statusText = "Resident";
    statusClass = "is-resident ink-secondary";
  } else if (item.installed && item.role === "drafter") {
    statusText = "Drafter";
    statusClass = "is-drafter";
  } else if (item.installed && isDecisionRole) {
    statusText = "Decision";
    statusClass = "is-installed";
  } else if (item.installed) {
    statusText = "Installed";
    statusClass = "is-installed";
  } else if (item.role === "drafter") {
    statusText = "Drafter · HF";
    statusClass = "is-drafter";
  } else if (isDecisionRole) {
    statusText = "Decision · HF";
    statusClass = "is-available";
  }

  const subText = item.installed && item.packPath
    ? middleTruncate(item.packPath, 46)
    : (item.repoId || "Local pack");
  const subTitle = item.installed && item.packPath ? item.packPath : (item.repoId || "");
  const sizeLabel = formatModelBytes(item.sizeBytes);
  const revDay = formatShortIsoDate(item.lastModified);
  const revPill = revDay
    ? `<span class="model-rev-pill mono num" title="Latest Hugging Face revision (${escapeHtml(revDay)})">Rev ${escapeHtml(revDay)}</span>`
    : "";
  const fitPill = umaFitBadgeHtml(item, payload.physicalMemoryBytes || 0);
  const stickerHtml = modelStickerHtml(item, activePull);
  const caps = (Array.isArray(item.capabilities) ? item.capabilities : [])
    .map((c) => `<span class="knob-pill mono">${escapeHtml(c)}</span>`)
    .join("");

  const cardUrl = isSafeHubCardUrl(item.cardURL) ? item.cardURL : null;
  const hfLinkHtml = cardUrl
    ? `<a class="btn btn-sm model-hf-link" href="${escapeHtml(cardUrl)}" target="_blank" rel="noopener noreferrer" aria-label="HF Card for ${escapeHtml(item.name)} (opens in new tab)">HF Card ↗</a>`
    : `<span></span>`;

  const disabledAttr = payload.loopbackActionsAllowed === false ? ` disabled title="Downloads restricted to loopback host"` : "";
  const actions = [];
  if (activePull && item.repoId) {
    actions.push(`<button type="button" class="btn btn-danger btn-sm" data-cancel-pull-repo="${escapeHtml(item.repoId)}" aria-label="Cancel download of ${escapeHtml(item.name)}">Cancel</button>`);
  } else if (!item.installed && item.repoId) {
    const btnLabel = pullError ? "Retry Download" : "Download";
    actions.push(`<button type="button" class="btn btn-primary btn-sm" data-pull-model-repo="${escapeHtml(item.repoId)}" data-pull-mode="install" aria-label="${btnLabel} ${escapeHtml(item.name)}"${disabledAttr}>${btnLabel}</button>`);
  } else if (item.installed) {
    if ((hasUpdate || pullError) && item.repoId) {
      const deltaText = typeof item.updateBytes === "number" && item.updateBytes > 0
        ? ` · ${formatModelBytes(item.updateBytes)}`
        : "";
      const updateLabel = pullError ? "Retry Update" : `Update${deltaText}`;
      const updateTip = payload.loopbackActionsAllowed === false
        ? "Downloads restricted to loopback host"
        : modelUpdateTooltip(item);
      const dis = payload.loopbackActionsAllowed === false ? " disabled" : "";
      actions.push(`<button type="button" class="btn btn-update btn-sm" data-pull-model-repo="${escapeHtml(item.repoId)}" data-pull-mode="update" title="${escapeHtml(updateTip)}" aria-label="${escapeHtml(updateLabel)} ${escapeHtml(item.name)}"${dis}>${escapeHtml(updateLabel)}</button>`);
    }
    if (item.role === "drafter") {
      actions.push(`<button type="button" class="btn btn-sm" data-configure-drafter-path="${escapeHtml(item.packPath || "")}" aria-label="Configure drafter ${escapeHtml(item.name)} in Settings">Configure Drafter →</button>`);
    } else if (isDecisionRole) {
      if (isActiveSidecar) {
        actions.push(`<button type="button" class="btn btn-danger btn-sm" data-unload-decision-sidecar="true">Unload Sidecar</button>`);
      } else {
        actions.push(`<button type="button" class="btn ${hasUpdate ? "" : "btn-primary"} btn-sm" data-load-decision-path="${escapeHtml(item.packPath || "")}" data-load-decision-vision="${item.hasVision ? "true" : "false"}">Load Sidecar</button>`);
      }
      if (isResident) {
        actions.push(`<button type="button" class="btn btn-sm" data-select-model-name="${escapeHtml(item.name)}" data-select-model-path="${escapeHtml(item.packPath || "")}" aria-label="Reload ${escapeHtml(item.name)}">Reload Model</button>`);
      }
    } else {
      actions.push(`<button type="button" class="btn ${isResident || hasUpdate ? "" : "btn-primary"} btn-sm" data-select-model-name="${escapeHtml(item.name)}" data-select-model-path="${escapeHtml(item.packPath || "")}" aria-label="${isResident ? "Reload" : "Activate"} ${escapeHtml(item.name)}">${isResident ? "Reload Model" : "Activate"}</button>`);
    }
  }

  return `
    <article class="model-card${!activePull && hasUpdate ? " has-update" : ""}">
      <div class="model-card-body">
        <header class="model-card-head">
          <div style="min-width:0;flex:1;">
            <h3 class="model-card-title" style="margin:0;">${escapeHtml(item.name)}</h3>
            <div class="model-card-path mono" title="${escapeHtml(subTitle)}">${escapeHtml(subText)}</div>
          </div>
          <div class="model-card-badges">
            ${stickerHtml}
            <span class="knob-pill mono model-status-pill ${statusClass}">${escapeHtml(statusText)}</span>
          </div>
        </header>
        <div class="model-card-meta-row">
          <span class="model-size-pill mono num" title="Pack size">${escapeHtml(sizeLabel)}</span>
          ${revPill}
          ${fitPill}
        </div>
        <div class="model-card-caps">${caps}</div>
        ${modelPullProgressHtml(item, idx)}
      </div>
      <footer class="model-card-foot">
        ${hfLinkHtml}
        <div class="model-card-actions">${actions.join("")}</div>
      </footer>
    </article>`;
}

function buildLocalModelsHubFallback() {
  const models = typeof discoveredModelsList !== "undefined" && Array.isArray(discoveredModelsList) ? discoveredModelsList : [];
  const drafters = typeof discoveredDraftersList !== "undefined" && Array.isArray(discoveredDraftersList) ? discoveredDraftersList : [];
  const facts = typeof publishedModel !== "undefined" && publishedModel && publishedModel.facts ? publishedModel.facts : null;
  const hostBytes = facts && typeof facts.physicalMemoryGB === "number" ? facts.physicalMemoryGB * 1073741824 : 0;
  const toFit = (sz) => {
    if (!hostBytes || !sz) return null;
    return sz <= hostBytes * 0.78 ? "fits" : (sz <= hostBytes * 1.15 ? "streamed" : "exceeds");
  };
  const items = models.filter((m) => m && m.supported !== false).map((m) => ({
    name: m.name,
    packPath: m.packPath || "",
    installed: true,
    role: m.isDecisionCapable ? "decision" : "primary",
    isDecisionCapable: Boolean(m.isDecisionCapable),
    hasVision: Boolean(m.hasVision),
    sizeBytes: typeof m.sizeBytes === "number" ? m.sizeBytes : null,
    umaFit: toFit(m.sizeBytes),
    capabilities: Array.isArray(m.capabilities) ? m.capabilities : []
  })).concat(drafters.map((d) => ({
    name: d.name,
    packPath: d.packPath || "",
    installed: true,
    role: "drafter",
    isDecisionCapable: false,
    hasVision: false,
    sizeBytes: typeof d.sizeBytes === "number" ? d.sizeBytes : null,
    umaFit: toFit(d.sizeBytes),
    capabilities: Array.isArray(d.capabilities) ? d.capabilities : ["drafter"]
  })));
  return { modelsDir: "~/.qwg/models", freeDiskBytes: null, physicalMemoryBytes: hostBytes, items };
}

function syncModelsHubActiveState(model) {
  const facts = model && model.facts ? model.facts : null;
  const sig = [
    model ? model.modelId : "",
    model && model.lifecycle ? model.lifecycle.phase : "",
    Boolean(facts && facts.decisionSidecarLoaded),
    facts ? facts.decisionSidecarModel : ""
  ].join("|");
  if (sig === lastModelsActiveSig) return;
  lastModelsActiveSig = sig;
  renderModelsHubView();
}

function renderModelsHubView() {
  const container = document.getElementById("models-cards-grid");
  if (!container) return;
  const payload = modelsHubPayload || buildLocalModelsHubFallback();
  if (!payload || !Array.isArray(payload.items)) return;
  renderModelsHubMeta(payload);
  const visible = filteredModelsHubItems(payload.items);
  if (visible.length === 0) {
    container.innerHTML = `<div class="panel-sub" style="padding:24px;text-align:center;">No models match the active filter.</div>`;
    return;
  }
  container.innerHTML = visible.map((item, idx) => renderModelHubCard(item, idx, payload)).join("");
}

async function startModelPullFromHub(repoId, mode = "install") {
  if (!repoId) return;
  try {
    modelsHubPullModeByRepo[repoId] = mode === "update" ? "update" : "install";
    const res = await fetch(`${API_BASE}/v1/models/pull`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo: repoId })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      delete modelsHubPullModeByRepo[repoId];
      throw new Error(data.message || `HTTP ${res.status}`);
    }
    if (typeof showToast === "function") {
      showToast(mode === "update" ? `Started updating ${repoId}.` : `Started downloading ${repoId}.`);
    }
    await loadModelsHub(false, true);
  } catch (err) {
    if (typeof showToast === "function") {
      showToast(`${mode === "update" ? "Update" : "Download"} failed: ` + err.message, true);
    }
  }
}

async function cancelModelPullFromHub(repoId) {
  if (!repoId) return;
  try {
    const res = await fetch(`${API_BASE}/v1/models/pull/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo: repoId })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.message || `HTTP ${res.status}`);
    await loadModelsHub(false, true);
  } catch (err) {
    if (typeof showToast === "function") showToast("Cancel failed: " + err.message, true);
  }
}

async function revealModelsDirectoryInFinder() {
  try {
    const res = await fetch(`${API_BASE}/v1/models/reveal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" }
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.message || `HTTP ${res.status}`);
  } catch (err) {
    if (typeof showToast === "function") showToast("Open models folder failed: " + err.message, true);
  }
}

if (typeof document !== "undefined") {
  document.addEventListener("click", (event) => {
    const pullBtn = event.target && event.target.closest ? event.target.closest("[data-pull-model-repo]") : null;
    if (pullBtn) {
      startModelPullFromHub(
        pullBtn.getAttribute("data-pull-model-repo") || "",
        pullBtn.getAttribute("data-pull-mode") || "install"
      );
      return;
    }
    const cancelBtn = event.target && event.target.closest ? event.target.closest("[data-cancel-pull-repo]") : null;
    if (cancelBtn) {
      cancelModelPullFromHub(cancelBtn.getAttribute("data-cancel-pull-repo") || "");
      return;
    }
    const drafterBtn = event.target && event.target.closest ? event.target.closest("[data-configure-drafter-path]") : null;
    if (drafterBtn && typeof switchTab === "function") {
      switchTab("settings");
    }
  });
}
