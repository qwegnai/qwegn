// settings.js — WebUI Settings tab rendering, knob parity, and /v1/settings persistence.

const SETTINGS_SECTION_IDS = ["model", "sampling", "speculative", "lsa", "memory", "cache"];

const SETTINGS_ICONS = {
  model: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="14" height="14" rx="3"/><rect x="7" y="7" width="6" height="6" rx="1"/></svg>`,
  sampling: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="4" y1="6" x2="16" y2="6"/><line x1="4" y1="10" x2="16" y2="10"/><line x1="4" y1="14" x2="16" y2="14"/><circle cx="8" cy="6" r="1.8" fill="currentColor"/><circle cx="13" cy="10" r="1.8" fill="currentColor"/><circle cx="7" cy="14" r="1.8" fill="currentColor"/></svg>`,
  speculative: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 2.5 4.5 11H10l-1 6.5L15.5 9H10l1-6.5Z"/></svg>`,
  lsa: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="5" cy="10" r="2"/><circle cx="14.5" cy="5.5" r="2"/><circle cx="14.5" cy="14.5" r="2"/><path d="M6.8 9.1 12.7 6.4M6.8 10.9l5.9 2.7"/></svg>`,
  memory: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="5" width="14" height="10" rx="2"/><path d="M6.5 5V3M10 5V3M13.5 5V3M6.5 17v-2M10 17v-2M13.5 17v-2"/></svg>`,
  cache: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><ellipse cx="10" cy="5.2" rx="6.5" ry="2.6"/><path d="M3.5 5.2v9.6c0 1.4 2.9 2.6 6.5 2.6s6.5-1.2 6.5-2.6V5.2M3.5 10c0 1.4 2.9 2.6 6.5 2.6s6.5-1.2 6.5-2.6"/></svg>`,
  thermal: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 12.5a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z"/><path d="M10 12.5V4.5a1.5 1.5 0 0 1 3 0v6.2"/><path d="M7.5 11.2V4.5a2.5 2.5 0 0 1 5 0v6.7a4 4 0 1 1-5 0Z"/></svg>`,
  reserve: `<svg class="settings-sec-icon" viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 2.5 16 5v4.8c0 3.7-2.5 6.4-6 7.7-3.5-1.3-6-4-6-7.7V5l6-2.5Z"/></svg>`,
};

let settingsScrollSpyBound = false;
let settingsScrollSpyRaf = 0;

function readBoolControl(el) {
  return Boolean(el && (el.type === "checkbox" ? el.checked : el.value === "true"));
}

function formatNumericSetting(val) {
  if (val === undefined || val === null || val === "") return "";
  const num = Number(val);
  if (!Number.isFinite(num)) return String(val).replace(/,/g, ".");
  return String(num);
}

function parseLocaleFloat(raw) {
  const s = String(raw === undefined || raw === null ? "" : raw).trim().replace(/,/g, ".");
  if (!s) return NaN;
  return parseFloat(s);
}

function parseLocaleInt(raw) {
  const s = String(raw === undefined || raw === null ? "" : raw).trim().replace(/[\s,_]/g, "");
  if (!s) return NaN;
  return parseInt(s, 10);
}

function restartPillHtml(text) {
  return `<span class="restart-tag" aria-hidden="true">${escapeHtml(text || "Restart")}</span>`;
}

function sectionHeadHtml(secKey, title, desc) {
  const icon = SETTINGS_ICONS[secKey] || "";
  return `<header class="settings-section-head">
    <div class="settings-section-title-row">${icon}<h3 class="panel-title settings-section-title">${title}</h3></div>
    <p class="settings-section-desc">${desc}</p>
  </header>`;
}

function rowHtml(opts) {
  const cls = ["settings-row", opts.extraClass || ""].filter(Boolean).join(" ");
  const hid = opts.hidden ? " hidden" : "";
  const desc = opts.desc ? `<span class="setting-row-desc">${opts.desc}</span>` : "";
  const note = opts.noteHtml || "";
  const tag = opts.restart ? restartPillHtml(opts.restart) : "";
  const label = opts.forId
    ? `<label class="setting-row-label" for="${opts.forId}">${opts.label}</label>`
    : `<span class="setting-row-label">${opts.label}</span>`;
  const ctrlCls = ["setting-row-control", opts.wide ? "is-wide" : ""].filter(Boolean).join(" ");
  return `<div class="${cls}"${hid}>
    <div class="setting-row-meta">${label}${desc}${note}</div>
    <div class="${ctrlCls}">${tag}${opts.control}</div>
  </div>`;
}

function numInputHtml(opts) {
  const minA = opts.min !== undefined ? ` min="${opts.min}"` : "";
  const maxA = opts.max !== undefined ? ` max="${opts.max}"` : "";
  const stepA = opts.step !== undefined ? ` step="${opts.step}"` : "";
  const phA = opts.placeholder !== undefined ? ` placeholder="${escapeHtml(opts.placeholder)}"` : "";
  const disA = opts.disabled ? " disabled" : "";
  const onA = opts.oninput ? ` oninput="${opts.oninput}"` : "";
  const defA = opts.defaultVal !== undefined ? ` data-tuning-default="${opts.defaultVal}"` : "";
  const val = escapeHtml(formatNumericSetting(opts.value));
  if (opts.kind === "int") {
    return `<input id="${opts.id}" class="input mono" type="number"${minA}${maxA}${stepA}${phA}${disA}${onA} ${opts.attr}${defA} value="${val}" />`;
  }
  return `<input id="${opts.id}" class="input mono settings-num-input" type="text" inputmode="decimal" lang="en-US"${minA}${maxA}${stepA}${phA}${disA}${onA} ${opts.attr}${defA} value="${val}" />`;
}

function switchFieldHtml(opts) {
  const inputId = opts.id || `settings-sw-${String(opts.attr || "").replace(/[^a-zA-Z0-9]+/g, "-")}`;
  const disAttr = opts.disabled ? " disabled" : "";
  const chkAttr = opts.checked ? " checked" : "";
  const onAttr = opts.onchange ? ` onchange="${opts.onchange}"` : "";
  const defAttr = opts.defaultVal !== undefined ? ` data-tuning-default="${opts.defaultVal}"` : "";
  return rowHtml({
    forId: inputId,
    label: opts.label,
    desc: opts.desc,
    restart: opts.restart,
    extraClass: opts.extraClass,
    hidden: opts.hidden,
    control: `<input id="${inputId}" type="checkbox" class="qwg-switch" ${opts.attr}${defAttr}${chkAttr}${disAttr}${onAttr} />`,
  });
}

function setActiveSettingsNavChip(secId) {
  document.querySelectorAll("#settings-subnav [data-settings-sec]").forEach((btn) => {
    const active = btn.getAttribute("data-settings-sec") === secId;
    btn.classList.toggle("is-active", active);
    if (active) btn.setAttribute("aria-current", "true");
    else if (typeof btn.removeAttribute === "function") btn.removeAttribute("aria-current");
  });
}

function scrollToSettingsSection(secId) {
  setActiveSettingsNavChip(secId);
  const el = document.getElementById(`settings-sec-${secId}`);
  if (el && typeof el.scrollIntoView === "function") el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function updateSettingsScrollSpy() {
  if (typeof document === "undefined" || typeof document.querySelector !== "function") return;
  const shell = document.querySelector("main.shell");
  if (!shell || typeof shell.getBoundingClientRect !== "function") return;
  const view = document.getElementById("view-settings");
  if (view && view.classList && typeof view.classList.contains === "function" && view.classList.contains("hidden")) return;
  const threshold = shell.getBoundingClientRect().top + 96;
  let active = SETTINGS_SECTION_IDS[0];
  for (const id of SETTINGS_SECTION_IDS) {
    const sec = document.getElementById(`settings-sec-${id}`);
    if (!sec || typeof sec.getBoundingClientRect !== "function") continue;
    if (sec.getBoundingClientRect().top <= threshold) active = id;
  }
  setActiveSettingsNavChip(active);
}

function initSettingsScrollSpy() {
  if (settingsScrollSpyBound || typeof document === "undefined" || typeof document.querySelector !== "function") return;
  const shell = document.querySelector("main.shell");
  if (!shell || typeof shell.addEventListener !== "function") return;
  settingsScrollSpyBound = true;
  shell.addEventListener("scroll", () => {
    if (typeof requestAnimationFrame === "function") {
      if (settingsScrollSpyRaf) return;
      settingsScrollSpyRaf = requestAnimationFrame(() => {
        settingsScrollSpyRaf = 0;
        updateSettingsScrollSpy();
      });
    } else {
      updateSettingsScrollSpy();
    }
  }, { passive: true });
}

function readTuningVal(s, id, fallback) {
  const raw = s && s.engineTuning && typeof s.engineTuning === "object" ? s.engineTuning[id] : null;
  if (!raw || typeof raw !== "object") return fallback;
  if (raw.string !== undefined) return raw.string;
  if (raw.int !== undefined) return raw.int;
  if (raw.double !== undefined) return raw.double;
  if (raw.bool !== undefined) return raw.bool;
  return fallback;
}

async function loadLiveSettings() {
  const status = document.getElementById("settings-status-msg");
  if (status) status.textContent = "Loading…";
  try {
    if (!Array.isArray(discoveredModelsList) || discoveredModelsList.length === 0) {
      await loadDiscoveredModels();
    }
    const res = await fetch(`${API_BASE}/v1/settings`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    loadedSettingsObj = await res.json();
    renderSettingsForm(loadedSettingsObj);
    updateSettingsDirtyState();
    initSettingsScrollSpy();
    if (status) status.textContent = "";
  } catch (err) {
    if (status) status.textContent = "Load failed";
    showToast("Failed to load settings: " + err.message, true);
  }
}

function collectSettingsDraftPayload() {
  if (!loadedSettingsObj) return null;
  const payload = Object.assign({}, loadedSettingsObj);
  document.querySelectorAll("[data-setting]").forEach((el) => {
    if (el.readOnly) return;
    const key = el.getAttribute("data-setting");
    if (el.hasAttribute("data-setting-nullable") && el.value === "") {
      if (loadedSettingsObj[key] === undefined) delete payload[key];
      else if (loadedSettingsObj[key] === null) payload[key] = null;
      else payload[key] = "";
    } else {
      payload[key] = el.value;
    }
  });
  document.querySelectorAll("[data-setting-int]").forEach((el) => {
    const val = parseLocaleInt(el.value);
    if (Number.isFinite(val)) payload[el.getAttribute("data-setting-int")] = val;
  });
  document.querySelectorAll("[data-setting-float]").forEach((el) => {
    const val = parseLocaleFloat(el.value);
    if (Number.isFinite(val)) payload[el.getAttribute("data-setting-float")] = val;
  });
  document.querySelectorAll("[data-setting-bool]").forEach((el) => {
    const key = el.getAttribute("data-setting-bool");
    if (el.type === "checkbox") {
      payload[key] = Boolean(el.checked);
    } else if (el.value === "") {
      if (loadedSettingsObj[key] === undefined) delete payload[key];
      else payload[key] = null;
    } else {
      payload[key] = el.value === "true";
    }
  });
  document.querySelectorAll("[data-setting-list]").forEach((el) => {
    const key = el.getAttribute("data-setting-list");
    payload[key] = String(el.value || "").split(",").map((v) => v.trim()).filter(Boolean);
  });

  const existingTuning = loadedSettingsObj.engineTuning && typeof loadedSettingsObj.engineTuning === "object"
    ? loadedSettingsObj.engineTuning
    : {};
  const tuning = Object.assign({}, existingTuning);
  document.querySelectorAll("[data-tuning-string]").forEach((el) => {
    const id = el.getAttribute("data-tuning-string");
    const def = el.getAttribute("data-tuning-default");
    if (el.value === def) delete tuning[id];
    else if (!(existingTuning[id] && existingTuning[id].string === el.value)) tuning[id] = { string: el.value };
  });
  document.querySelectorAll("[data-tuning-int]").forEach((el) => {
    const id = el.getAttribute("data-tuning-int");
    const def = parseLocaleInt(el.getAttribute("data-tuning-default"));
    const val = parseLocaleInt(el.value);
    if (!Number.isFinite(val) || val === def) delete tuning[id];
    else if (!(existingTuning[id] && existingTuning[id].int === val)) tuning[id] = { int: val };
  });
  document.querySelectorAll("[data-tuning-double]").forEach((el) => {
    const id = el.getAttribute("data-tuning-double");
    const def = parseLocaleFloat(el.getAttribute("data-tuning-default"));
    const val = parseLocaleFloat(el.value);
    if (!Number.isFinite(val) || val === def) delete tuning[id];
    else if (!(existingTuning[id] && existingTuning[id].double === val)) tuning[id] = { double: val };
  });
  document.querySelectorAll("[data-tuning-bool]").forEach((el) => {
    const id = el.getAttribute("data-tuning-bool");
    const def = el.getAttribute("data-tuning-default") === "true";
    const val = readBoolControl(el);
    if (val === def) delete tuning[id];
    else if (!(existingTuning[id] && existingTuning[id].bool === val)) tuning[id] = { bool: val };
  });
  payload.engineTuning = tuning;
  return payload;
}

function updateSettingsDirtyState() {
  const dirtyBadge = document.getElementById("settings-dirty-badge");
  const syncedBadge = document.getElementById("settings-synced-badge");
  const discardBtn = document.getElementById("settings-discard-btn");
  if (!loadedSettingsObj) {
    if (dirtyBadge) dirtyBadge.hidden = true;
    if (syncedBadge) syncedBadge.hidden = true;
    if (discardBtn) discardBtn.disabled = true;
    return;
  }
  const draft = collectSettingsDraftPayload();
  const dirty = JSON.stringify(draft) !== JSON.stringify(loadedSettingsObj);
  if (dirtyBadge) dirtyBadge.hidden = !dirty;
  if (syncedBadge) syncedBadge.hidden = dirty;
  if (discardBtn) discardBtn.disabled = !dirty;
}

function discardLiveSettings() {
  if (!loadedSettingsObj) return;
  renderSettingsForm(loadedSettingsObj);
  updateSettingsDirtyState();
  const status = document.getElementById("settings-status-msg");
  if (status) status.textContent = "";
  showToast("Reverted unsaved changes.");
}

function isExternalDrafterBackend(backend) {
  const b = String(backend || "").toLowerCase();
  return b === "dflash2" || b === "dflash" || b === "dspine";
}

function compatibleDraftersForModel(modelName) {
  const list = Array.isArray(discoveredDraftersList) ? discoveredDraftersList : [];
  if (!modelName) return list;
  return list.filter((d) => Array.isArray(d.compatibleModels) && d.compatibleModels.includes(modelName));
}

function nativeMaxDraftsForModel(modelName) {
  const match = (Array.isArray(discoveredModelsList) ? discoveredModelsList : []).find((m) => m.name === modelName);
  return (match && typeof match.maxSpeculativeDrafts === "number" && match.maxSpeculativeDrafts > 0)
    ? match.maxSpeculativeDrafts
    : 15;
}

function updateMtpDraftsHint() {
  const backendEl = document.getElementById("settings-mtp-backend");
  const draftsEl = document.getElementById("settings-mtp-drafts");
  const noteEl = document.getElementById("settings-mtp-drafts-note");
  if (!draftsEl || !noteEl) return;
  const isExt = backendEl ? isExternalDrafterBackend(backendEl.value) : false;
  const count = parseLocaleInt(draftsEl.value);
  if (isExt && Number.isFinite(count) && count > 0) {
    noteEl.textContent = `Block size B = ${count + 1}; sparse-MoE adaptive window trims automatically on high entropy.`;
    noteEl.hidden = false;
  } else {
    noteEl.textContent = "";
    noteEl.hidden = true;
  }
}

function handleWebMTPDraftsInput() {
  updateMtpDraftsHint();
  updateSettingsDirtyState();
}

function handleWebMTPBackendChange(selectEl) {
  const newBackend = String(selectEl && selectEl.value ? selectEl.value : "").toLowerCase();
  const isExt = isExternalDrafterBackend(newBackend);
  const isDSpark = newBackend === "dspark";
  const isVar = newBackend === "variational";
  document.querySelectorAll(".spec-native-only").forEach((el) => { el.hidden = isExt || isDSpark; });
  document.querySelectorAll(".spec-dflash-only").forEach((el) => { el.hidden = !isExt; });
  document.querySelectorAll(".spec-dspark-only").forEach((el) => { el.hidden = !isDSpark; });
  document.querySelectorAll(".mtp-variational-only").forEach((el) => { el.hidden = !isVar; });

  const modelInput = document.querySelector("[data-setting='modelName']");
  const modelName = modelInput ? modelInput.value : (loadedSettingsObj ? loadedSettingsObj.modelName : "");
  const draftsEl = document.getElementById("settings-mtp-drafts");
  const drafterSel = document.getElementById("settings-drafter-select");
  const drafterPathEl = document.getElementById("settings-drafter-pack-path");
  const compat = compatibleDraftersForModel(modelName);

  if (isExt) {
    const currentPath = drafterPathEl ? drafterPathEl.value.trim() : "";
    const currentMatch = compat.find((d) => d.packPath === currentPath && d.backend === newBackend);
    const targetDrafter = currentMatch || compat.find((d) => d.backend === newBackend) || compat[0] || null;
    if (targetDrafter) {
      if (drafterSel) drafterSel.value = targetDrafter.packPath;
      if (drafterPathEl) drafterPathEl.value = targetDrafter.packPath;
      if (draftsEl) {
        const maxD = typeof targetDrafter.maxDrafts === "number" && targetDrafter.maxDrafts > 0 ? targetDrafter.maxDrafts : 7;
        draftsEl.max = String(maxD);
        draftsEl.value = String(maxD);
      }
    }
  } else if (draftsEl) {
    const nativeMax = nativeMaxDraftsForModel(modelName);
    draftsEl.max = String(nativeMax);
    const cur = parseLocaleInt(draftsEl.value);
    if (Number.isFinite(cur) && cur > nativeMax) {
      draftsEl.value = String(Math.min(3, nativeMax));
    }
  }
  updateMtpDraftsHint();
  updateSettingsDirtyState();
}

function handleWebDrafterSelectChange(selectEl) {
  const path = selectEl ? selectEl.value : "";
  const drafterPathEl = document.getElementById("settings-drafter-pack-path");
  const backendEl = document.getElementById("settings-mtp-backend");
  const draftsEl = document.getElementById("settings-mtp-drafts");
  if (drafterPathEl) drafterPathEl.value = path;
  const tildeSuffix = path.startsWith("~/") ? path.slice(1) : null;
  const match = (Array.isArray(discoveredDraftersList) ? discoveredDraftersList : []).find(
    (d) => d.packPath === path || (tildeSuffix && typeof d.packPath === "string" && d.packPath.endsWith(tildeSuffix))
  );
  if (match) {
    if (backendEl && isExternalDrafterBackend(backendEl.value)) {
      backendEl.value = match.backend;
    }
    if (draftsEl && typeof match.maxDrafts === "number" && match.maxDrafts > 0) {
      draftsEl.max = String(match.maxDrafts);
      draftsEl.value = String(match.maxDrafts);
    }
  }
  updateMtpDraftsHint();
  updateSettingsDirtyState();
}

function handleWebDrafterPathInput(inputEl) {
  const path = inputEl ? inputEl.value.trim() : "";
  const drafterSel = document.getElementById("settings-drafter-select");
  const backendEl = document.getElementById("settings-mtp-backend");
  const draftsEl = document.getElementById("settings-mtp-drafts");
  const tildeSuffix = path.startsWith("~/") ? path.slice(1) : null;
  const match = (Array.isArray(discoveredDraftersList) ? discoveredDraftersList : []).find(
    (d) => d.packPath === path || (tildeSuffix && typeof d.packPath === "string" && d.packPath.endsWith(tildeSuffix))
  );
  if (match) {
    if (drafterSel) drafterSel.value = match.packPath;
    if (backendEl && isExternalDrafterBackend(backendEl.value)) {
      backendEl.value = match.backend;
    }
    if (draftsEl && typeof match.maxDrafts === "number" && match.maxDrafts > 0) {
      draftsEl.max = String(match.maxDrafts);
      draftsEl.value = String(match.maxDrafts);
    }
  }
  updateMtpDraftsHint();
  updateSettingsDirtyState();
}

function handleWebLsaModeChange(selectEl) {
  const isOff = String(selectEl && selectEl.value ? selectEl.value : "") === "off";
  document.querySelectorAll(".lsa-active-only").forEach((el) => { el.hidden = isOff; });
  updateSettingsDirtyState();
}

function handleWebMTPAdaptiveChange(selectEl) {
  const thrEl = document.getElementById("settings-mtp-entropy");
  if (thrEl) thrEl.disabled = !readBoolControl(selectEl);
  updateSettingsDirtyState();
}

function handleWebColdEventsChange(selectEl) {
  const overlapEl = document.getElementById("settings-cold-overlap");
  if (overlapEl) overlapEl.disabled = !readBoolControl(selectEl);
  updateSettingsDirtyState();
}

function handleWebSsdCacheToggle(selectEl) {
  const enabled = readBoolControl(selectEl);
  const limitEl = document.getElementById("settings-ssd-limit");
  const dirEl = document.getElementById("settings-cache-dir");
  if (limitEl) limitEl.disabled = !enabled;
  if (dirEl) dirEl.disabled = !enabled;
  updateSettingsDirtyState();
}

function renderSettingsForm(s) {
  const host = document.getElementById("settings-form-host");
  if (!host || !s) return;
  const memFacts = typeof publishedModel !== "undefined" && publishedModel && publishedModel.facts ? publishedModel.facts : null;
  const mountedMem = memFacts && memFacts.mountedMemoryPack ? memFacts : null;
  const kvEnforced = Boolean(mountedMem && mountedMem.mountedMemoryPackKV);
  const activeKV = kvEnforced ? mountedMem.mountedMemoryPackKV : s.kvMode;
  const fanStatusText = memFacts && memFacts.fanControlStatus ? memFacts.fanControlStatus : "System Auto";
  const memStatusText = mountedMem
    ? `Mounted: ${mountedMem.mountedMemoryPack}${mountedMem.mountedMemoryPackRoot ? " · " + mountedMem.mountedMemoryPackRoot : ""}`
    : "No .qwcache mounted. Enter a repo root to attach indexed context.";
  const isExt = isExternalDrafterBackend(s.mtpBackend);
  const lowerBackend = String(s.mtpBackend || "").toLowerCase();
  const isDSpark = lowerBackend === "dspark";
  const isVar = lowerBackend === "variational";
  const isLsaOff = String(s.lsaMode || "auto").toLowerCase() === "off";
  const compatDrafters = compatibleDraftersForModel(s.modelName);
  const dflashAvail = compatDrafters.some((d) => d.backend === "dflash2");
  const dspineAvail = compatDrafters.some((d) => d.backend === "dspine");
  const curPack = typeof s.dflashDraftPackPath === "string" ? s.dflashDraftPackPath.trim() : "";
  const matchedDrafter = (curPack && compatDrafters.find((d) => d.packPath === curPack))
    || compatDrafters.find((d) => d.backend === lowerBackend) || compatDrafters[0] || null;
  const maxDraftsLimit = isExt
    ? (matchedDrafter && typeof matchedDrafter.maxDrafts === "number" ? matchedDrafter.maxDrafts : 7)
    : nativeMaxDraftsForModel(s.modelName);
  const draftTokensVal = (typeof s.mtpDrafts === "number" && Number.isFinite(s.mtpDrafts)) ? s.mtpDrafts : 3;
  const strategyVal = s.mtpDraftStrategy || "hybrid";
  const topKVal = (typeof s.dflashSelectorTopK === "number" && Number.isFinite(s.dflashSelectorTopK)) ? s.dflashSelectorTopK : 16;
  const relaxedMarginVal = (typeof s.mtpRelaxedMargin === "number" && Number.isFinite(s.mtpRelaxedMargin)) ? s.mtpRelaxedMargin : 1.5;
  const relaxedFloorVal = (typeof s.mtpRelaxedMinProb === "number" && Number.isFinite(s.mtpRelaxedMinProb)) ? s.mtpRelaxedMinProb : 0.2;
  const entropyThresholdVal = (typeof s.mtpEntropyThreshold === "number" && Number.isFinite(s.mtpEntropyThreshold)) ? s.mtpEntropyThreshold : 0.7;
  const adaptiveDepthVal = Boolean(s.mtpAdaptiveDepth);

  const lsaBudgetVal = (typeof s.lsaBudget === "number" && Number.isFinite(s.lsaBudget)) ? s.lsaBudget : 2048;
  const lsaBudgetPresets = [512, 1024, 2048, 4096, 8192, 16384];
  const customLsaBudgetOpt = !lsaBudgetPresets.includes(lsaBudgetVal)
    ? `<option value="${lsaBudgetVal}" selected>${lsaBudgetVal.toLocaleString("en-US")} tokens (Custom)</option>` : "";
  const lsaBlockVal = (typeof s.lsaClusterBlock === "number" && Number.isFinite(s.lsaClusterBlock)) ? s.lsaClusterBlock : 512;
  const lsaBlockPresets = [256, 512, 1024, 4096];
  const customLsaBlockOpt = !lsaBlockPresets.includes(lsaBlockVal)
    ? `<option value="${lsaBlockVal}" selected>${lsaBlockVal} (Custom)</option>` : "";
  const mzfPresets = ["auto", "polar_nax", "full", "off"];
  const mzfCur = s.mzfMode || "auto";
  const customMzfOpt = !mzfPresets.includes(mzfCur)
    ? `<option value="${escapeHtml(mzfCur)}" selected>${escapeHtml(mzfCur)} (Custom)</option>` : "";

  const memoryPolicyVal = readTuningVal(s, "memoryPolicy", "maxResident");
  const osReserveVal = readTuningVal(s, "osReserveGiB", 8);
  const residentExpertsVal = readTuningVal(s, "residentExpertsPerLayer", 0);
  const moeSpecBudgetVal = readTuningVal(s, "moeSpecBudget", 0);
  const streamNgramsVal = Boolean(readTuningVal(s, "streamNgrams", false));
  const expertCacheVal = readTuningVal(s, "expertCache", true) !== false;
  const coldEventsVal = readTuningVal(s, "coldEvents", true) !== false;
  const coldEventOverlapVal = readTuningVal(s, "coldEventOverlap", true) !== false;
  const prefillSpanMapVal = readTuningVal(s, "prefillSpanMap", true) !== false;
  const prefillChunkVal = (typeof s.prefillChunkSize === "number" && Number.isFinite(s.prefillChunkSize)) ? s.prefillChunkSize : 512;
  const maxSessionsVal = (typeof s.maxConcurrentSessions === "number" && Number.isFinite(s.maxConcurrentSessions)) ? s.maxConcurrentSessions : 8;
  const ssdEnabledVal = Boolean(s.ssdCacheEnabled);
  const ssdLimitVal = (typeof s.ssdCacheLimitGB === "number" && Number.isFinite(s.ssdCacheLimitGB)) ? s.ssdCacheLimitGB : 10.0;

  const drafterOptions = compatDrafters.map((d) =>
    `<option value="${escapeHtml(d.packPath)}" ${curPack === d.packPath ? "selected" : ""}>${escapeHtml(d.name)}</option>`
  );
  if (curPack && !compatDrafters.some((d) => d.packPath === curPack)) {
    const customLabel = curPack.split("/").filter(Boolean).pop() || curPack;
    drafterOptions.unshift(`<option value="${escapeHtml(curPack)}" selected>${escapeHtml(customLabel)} (Custom Path)</option>`);
  }
  if (drafterOptions.length === 0) drafterOptions.push(`<option value="" selected>No compatible drafter pack installed</option>`);
  const topKPresets = [1, 4, 8, 16];
  const customTopKOpt = !topKPresets.includes(topKVal) ? `<option value="${topKVal}" selected>${topKVal} (Custom)</option>` : "";
  const allDisc = typeof discoveredModelsList !== "undefined" && Array.isArray(discoveredModelsList) ? discoveredModelsList : [];
  const decModels = allDisc.filter((m) => m && m.isDecisionCapable && m.supported !== false);
  const decCurPath = String(s.decisionModelPackPath || "").trim();
  const selDec = decModels.find((m) => m.packPath === decCurPath || m.name === decCurPath) || null;
  const scHasVis = selDec ? Boolean(selDec.hasVision) : true;
  const scIsCoreAI = selDec ? Boolean(selDec.isCoreAIBundle) : decCurPath.toLowerCase().endsWith(".aimodel");
  const scHint = selDec
    ? `${selDec.hasVision ? "Vision" : "Text-Only"}${selDec.nativeWindow ? ` · ${Math.round(selDec.nativeWindow / 1024)}K ctx` : ""}${selDec.decisionArchetype ? ` · ${typeof decisionArchetypeShortLabel === "function" ? decisionArchetypeShortLabel(selDec.decisionArchetype) : selDec.decisionArchetype}` : ""} · ${scIsCoreAI ? "ANE CoreAI" : "Metal 4"}`
    : "";
  const decSelectOpts = [`<option value="">Custom / Disabled</option>`].concat(
    decModels.map((m) => `<option value="${escapeHtml(m.packPath)}" ${decCurPath === m.packPath ? "selected" : ""}>${escapeHtml(m.name)}</option>`)
  ).join("");
  const memPolicyLabel = memoryPolicyVal === "safe" ? "Safe (No Swap)" : "Max Resident";
  const coolingLabel = s.coolingPolicy === "max" ? "Max Blast" : (s.coolingPolicy === "proactive" ? "Proactive" : "System Auto");

  host.innerHTML = `
    <section id="settings-sec-model" class="metric-cell settings-section-card">
      ${sectionHeadHtml("model", "Model, Loading &amp; Context", "Configure model paths, startup residency, KV precision, and the optional Decision sidecar.")}
      <div class="settings-rows">
        ${rowHtml({ forId: "settings-models-dir", label: "Models Directory", desc: "Local folder scanned for QWP model packs.", wide: true,
          control: `<input id="settings-models-dir" class="input mono" data-setting="modelsDir" value="${escapeHtml(s.modelsDir || "~/.qwg/models")}" placeholder="~/.qwg/models" />` })}
        ${rowHtml({ forId: "settings-workspace-roots", label: "Allowed Workspace Roots", desc: "Comma-separated directories permitted for memory packs.", wide: true,
          control: `<input id="settings-workspace-roots" class="input mono" data-setting-list="allowedWorkspaceRoots" value="${escapeHtml(Array.isArray(s.allowedWorkspaceRoots) ? s.allowedWorkspaceRoots.join(", ") : "")}" placeholder="~/Developer, ~/Projects" />` })}
        ${rowHtml({ label: "Active Model", desc: "Currently loaded or configured primary checkpoint.",
          control: `<span id="settings-active-model" class="settings-readonly-chip mono">${escapeHtml(s.modelName || "—")}</span><input type="hidden" data-setting="modelName" value="${escapeHtml(s.modelName || "")}" readonly />` })}
        ${switchFieldHtml({ id: "settings-lazy-load", label: "Lazy Load on First Request", desc: "Defer weight loading until the first inference request arrives.", attr: `data-setting-bool="lazyLoad"`, checked: s.lazyLoad === true, restart: "Restart" })}
        ${switchFieldHtml({ id: "settings-load-vision", label: "Load Vision Tower", desc: "Keep multimodal vision encoder weights resident in unified memory.", attr: `data-setting-bool="loadVision"`, checked: Boolean(s.loadVision) })}
        ${rowHtml({ forId: "settings-max-context", label: "Max Context Tokens", desc: "Upper token window limit advertised by the server.", restart: "Restart",
          control: numInputHtml({ id: "settings-max-context", kind: "int", attr: `data-setting-int="maxContext"`, min: 64, max: 16777216, value: s.maxContext }) })}
        ${rowHtml({ forId: "settings-kv-mode", label: "KV Mode", desc: kvEnforced ? "Locked by active Memory Pack precision." : "Precision used to store attention keys and values.", restart: kvEnforced ? "Memory Pack" : "Restart",
          control: `<select id="settings-kv-mode" class="select" data-setting="kvMode" ${kvEnforced ? "disabled" : ""}><option value="f16" ${activeKV === "f16" ? "selected" : ""}>FP16</option><option value="q8" ${activeKV === "q8" ? "selected" : ""}>Q8_0</option><option value="q4" ${activeKV === "q4" ? "selected" : ""}>Q4_0</option></select>` })}
        ${decModels.length ? rowHtml({ forId: "settings-decision-select", label: "Installed Decision Sidecar", desc: "Pick a local System-1 decision pack.",
          control: `<select id="settings-decision-select" class="select" onchange="const i=document.getElementById('settings-decision-pack');if(i){i.value=this.value;i.dispatchEvent(new Event('input',{bubbles:true}));}">${decSelectOpts}</select>` }) : ""}
        ${rowHtml({ forId: "settings-decision-pack", label: "Decision Sidecar Model Pack", desc: "Optional dual-slot model path or .aimodel bundle.", noteHtml: scHint ? `<span class="setting-row-note mono">Capabilities: ${escapeHtml(scHint)}</span>` : "", wide: true,
          control: `<input id="settings-decision-pack" class="input mono" data-setting="decisionModelPackPath" value="${escapeHtml(s.decisionModelPackPath || "")}" placeholder="~/.qwg/models/&lt;decision-pack&gt; or .aimodel" />` })}
      </div>
      <details class="dec-adv-disclosure settings-adv-disclosure"><summary>Advanced Sidecar Options</summary>
        <div class="settings-rows">
          ${rowHtml({ forId: "settings-decision-unit", label: "Decision Sidecar Compute Unit", desc: "Select execution backend for System-1 sidecar inference.",
            control: `<select id="settings-decision-unit" class="select" data-setting="decisionComputeUnit"><option value="auto" ${(s.decisionComputeUnit || "auto") === "auto" ? "selected" : ""}>Auto (ANE / Metal 4)</option><option value="metal" ${s.decisionComputeUnit === "metal" ? "selected" : ""}>Metal 4 GPU</option><option value="ane" ${s.decisionComputeUnit === "ane" ? "selected" : ""} ${(!scIsCoreAI && decCurPath && s.decisionComputeUnit !== "ane") ? "disabled" : ""}>Apple Neural Engine (ANE)${(!scIsCoreAI && decCurPath) ? " (.aimodel only)" : ""}</option></select>` })}
          ${switchFieldHtml({ id: "settings-decision-vision", label: `Load Decision Vision Tower${scHasVis ? "" : " (Text-Only Pack)"}`, attr: `data-setting-bool="decisionLoadVision"`, checked: s.decisionLoadVision !== false, disabled: !scHasVis })}
          ${rowHtml({ forId: "settings-decision-readout", label: "Decision Score Readout",
            control: `<select id="settings-decision-readout" class="select" data-setting="decisionDefaultScoreReadout"><option value="mean" ${(s.decisionDefaultScoreReadout || "mean") === "mean" ? "selected" : ""}>Mean (Calibrated)</option><option value="argmax" ${s.decisionDefaultScoreReadout === "argmax" ? "selected" : ""}>Argmax (MAP)</option><option value="median" ${s.decisionDefaultScoreReadout === "median" ? "selected" : ""}>Median</option></select>` })}
          ${rowHtml({ forId: "settings-decision-truncation", label: "Decision Truncation Policy",
            control: `<select id="settings-decision-truncation" class="select" data-setting="decisionDefaultTruncation"><option value="error" ${(s.decisionDefaultTruncation || "error") === "error" ? "selected" : ""}>Strict Error</option><option value="auto_state" ${s.decisionDefaultTruncation === "auto_state" ? "selected" : ""}>Auto State (Preserve Question)</option><option value="head" ${s.decisionDefaultTruncation === "head" ? "selected" : ""}>Keep Head</option><option value="tail" ${s.decisionDefaultTruncation === "tail" ? "selected" : ""}>Keep Tail</option><option value="middle" ${s.decisionDefaultTruncation === "middle" ? "selected" : ""}>Keep Head &amp; Tail</option></select>` })}
          ${switchFieldHtml({ id: "settings-decision-always-box", label: `Always Emit Best-Effort Box${scHasVis ? "" : " (Requires Vision)"}`, attr: `data-setting-bool="decisionAlwaysEmitBox"`, checked: s.decisionAlwaysEmitBox === true, disabled: !scHasVis })}
        </div>
      </details>
    </section>

    <section id="settings-sec-sampling" class="metric-cell settings-section-card">
      ${sectionHeadHtml("sampling", "Sampling &amp; Reasoning", "Default decoding parameters and reasoning effort applied when requests omit overrides.")}
      <div class="settings-rows">
        ${rowHtml({ forId: "settings-temperature", label: "Temperature", desc: "Sampling randomness (0 = greedy, higher = more varied).",
          control: numInputHtml({ id: "settings-temperature", kind: "float", attr: `data-setting-float="temperature"`, step: "0.05", min: 0, max: 2, value: s.temperature }) })}
        ${rowHtml({ forId: "settings-top-p", label: "Top-P", desc: "Nucleus probability mass cutoff.",
          control: numInputHtml({ id: "settings-top-p", kind: "float", attr: `data-setting-float="topP"`, step: "0.05", min: 0, max: 1, value: s.topP }) })}
        ${rowHtml({ forId: "settings-top-k", label: "Top-K", desc: "Limit candidate pool to top K tokens (0 disables).",
          control: numInputHtml({ id: "settings-top-k", kind: "int", attr: `data-setting-int="topK"`, min: 0, max: 2048, value: s.topK }) })}
        ${rowHtml({ forId: "settings-max-tokens", label: "Max Tokens", desc: "Default output token ceiling per completion.",
          control: numInputHtml({ id: "settings-max-tokens", kind: "int", attr: `data-setting-int="maxTokens"`, min: 1, max: 16777216, value: s.maxTokens }) })}
        ${rowHtml({ forId: "settings-rep-penalty", label: "Repetition Penalty", desc: "Penalize previously generated tokens (1.0 = off).",
          control: numInputHtml({ id: "settings-rep-penalty", kind: "float", attr: `data-setting-float="repetitionPenalty"`, step: "0.01", min: 1, max: 2, placeholder: "1.0", value: s.repetitionPenalty }) })}
        ${rowHtml({ forId: "settings-seed", label: "Seed", desc: "Deterministic RNG seed (-1 for random).",
          control: numInputHtml({ id: "settings-seed", kind: "int", attr: `data-setting-int="seed"`, step: "1", placeholder: "-1", value: s.seed }) })}
        ${rowHtml({ forId: "settings-thinking-mode", label: "Thinking Mode", desc: "Toggle internal reasoning trace generation.",
          control: `<select id="settings-thinking-mode" class="select" data-setting-bool="enableThinking"><option value="" ${(s.enableThinking === null || s.enableThinking === undefined) ? "selected" : ""}>Server Default</option><option value="true" ${s.enableThinking === true ? "selected" : ""}>Enabled</option><option value="false" ${s.enableThinking === false ? "selected" : ""}>Disabled</option></select>` })}
        ${rowHtml({ forId: "settings-reasoning-effort", label: "Reasoning Effort", desc: "Target thinking depth or auto-route via Decision sidecar.",
          control: `<select id="settings-reasoning-effort" class="select" data-setting="reasoningEffort" data-setting-nullable="true"><option value="" ${!s.reasoningEffort ? "selected" : ""}>Server Default</option><option value="auto" ${s.reasoningEffort === "auto" ? "selected" : ""}>Auto (Decision Sidecar)</option><option value="off" ${s.reasoningEffort === "off" ? "selected" : ""}>Off</option><option value="xhigh" ${s.reasoningEffort === "xhigh" ? "selected" : ""}>Extra High (xhigh)</option><option value="high" ${s.reasoningEffort === "high" ? "selected" : ""}>High</option><option value="medium" ${s.reasoningEffort === "medium" ? "selected" : ""}>Medium</option><option value="low" ${s.reasoningEffort === "low" ? "selected" : ""}>Low</option></select>` })}
        ${rowHtml({ forId: "settings-system-prompt", label: "Default System Prompt", desc: "Prepended when requests do not provide a system message.", wide: true, extraClass: "settings-row-align-top",
          control: `<textarea id="settings-system-prompt" class="input mono settings-textarea" rows="3" data-setting="systemPrompt" data-setting-nullable="true" placeholder="Default system prompt for requests without a system turn…">${escapeHtml(s.systemPrompt !== undefined && s.systemPrompt !== null ? s.systemPrompt : "")}</textarea>` })}
      </div>
    </section>

    <section id="settings-sec-speculative" class="metric-cell settings-section-card">
      ${sectionHeadHtml("speculative", "Speculative Decoding", "Configure MTP heads, external block drafters (DFlash 2 / DSpine), and draft verification.")}
      <div class="settings-rows">
        ${switchFieldHtml({ id: "settings-spec-enabled", label: "Speculative Decoding", desc: "Enable multi-token draft speculation with exact target verification.", attr: `data-setting-bool="speculativeDecodingEnabled"`, checked: Boolean(s.speculativeDecodingEnabled), restart: "Restart" })}
        ${rowHtml({ forId: "settings-mtp-backend", label: "MTP Backend", desc: "Choose built-in MTP or an installed external drafter.", restart: "Restart",
          control: `<select id="settings-mtp-backend" class="select" data-setting="mtpBackend" onchange="handleWebMTPBackendChange(this)"><option value="standard" ${s.mtpBackend === "standard" ? "selected" : ""}>Standard</option><option value="variational" ${s.mtpBackend === "variational" ? "selected" : ""}>Variational</option><option value="dflash2" ${s.mtpBackend === "dflash2" ? "selected" : ""} ${(s.mtpBackend !== "dflash2" && !dflashAvail) ? "disabled" : ""}>DFlash 2${dflashAvail ? "" : " (No Pack Installed)"}</option><option value="dspine" ${s.mtpBackend === "dspine" ? "selected" : ""} ${(s.mtpBackend !== "dspine" && !dspineAvail) ? "disabled" : ""}>DSpine${dspineAvail ? "" : " (No Pack Installed)"}</option><option value="dspark" ${s.mtpBackend === "dspark" ? "selected" : ""}>DSpark</option></select>` })}
        ${rowHtml({ forId: "settings-mtp-drafts", label: "MTP Draft Tokens", desc: "Draft tokens proposed per verification step.", restart: "Restart",
          noteHtml: `<span id="settings-mtp-drafts-note" class="setting-row-note" ${(isExt && draftTokensVal > 0) ? "" : "hidden"}>${(isExt && draftTokensVal > 0) ? `Block size B = ${draftTokensVal + 1}; sparse-MoE adaptive window trims automatically on high entropy.` : ""}</span>`,
          control: numInputHtml({ id: "settings-mtp-drafts", kind: "int", attr: `data-setting-int="mtpDrafts"`, min: 0, max: maxDraftsLimit, step: 1, value: draftTokensVal, oninput: "handleWebMTPDraftsInput()" }) })}
        ${rowHtml({ forId: "settings-mtp-strategy", label: "Draft Strategy", restart: "Restart", extraClass: "spec-native-only", hidden: isExt || isDSpark,
          control: `<select id="settings-mtp-strategy" class="select" data-setting="mtpDraftStrategy"><option value="hybrid" ${strategyVal === "hybrid" ? "selected" : ""}>Hybrid (MTP + N-Gram)</option><option value="neural" ${strategyVal === "neural" ? "selected" : ""}>MTP Only</option><option value="ngram" ${strategyVal === "ngram" ? "selected" : ""}>N-Gram Only</option></select>` })}
        ${switchFieldHtml({ id: "settings-dspark-schedule", label: "DSpark Confidence Schedule", attr: `data-setting-bool="dsparkConfidenceSchedule"`, checked: Boolean(s.dsparkConfidenceSchedule), restart: "Restart", extraClass: "spec-dspark-only", hidden: !isDSpark })}
        ${rowHtml({ forId: "settings-mtp-relaxed-margin", label: "Relaxed Margin (ε nats)", restart: "Restart", extraClass: "mtp-variational-only", hidden: !isVar,
          control: numInputHtml({ id: "settings-mtp-relaxed-margin", kind: "float", attr: `data-setting-float="mtpRelaxedMargin"`, step: "0.1", min: 0, max: 10, value: relaxedMarginVal }) })}
        ${rowHtml({ forId: "settings-mtp-relaxed-floor", label: "Fidelity Floor (τ)", restart: "Restart", extraClass: "mtp-variational-only", hidden: !isVar,
          control: numInputHtml({ id: "settings-mtp-relaxed-floor", kind: "float", attr: `data-setting-float="mtpRelaxedMinProb"`, step: "0.05", min: 0, max: 1, value: relaxedFloorVal }) })}
        ${switchFieldHtml({ id: "settings-mtp-quadratic", label: "Quadratic Prefix Seeding", attr: `data-setting-bool="mtpQuadraticSeeding"`, checked: s.mtpQuadraticSeeding !== false, restart: "Restart", extraClass: "mtp-variational-only", hidden: !isVar })}
        ${switchFieldHtml({ id: "settings-mtp-adaptive", label: "Adaptive Draft Depth (Entropy Stop)", desc: "Stop drafting early when entropy exceeds threshold.", attr: `data-setting-bool="mtpAdaptiveDepth"`, checked: adaptiveDepthVal, restart: "Restart", extraClass: "spec-native-only", hidden: isExt || isDSpark, onchange: "handleWebMTPAdaptiveChange(this)" })}
        ${rowHtml({ forId: "settings-mtp-entropy", label: "MTP Entropy Threshold", restart: "Restart", extraClass: "spec-native-only", hidden: isExt || isDSpark,
          control: numInputHtml({ id: "settings-mtp-entropy", kind: "float", attr: `data-setting-float="mtpEntropyThreshold"`, step: "0.05", min: 0.05, max: 1, value: entropyThresholdVal, disabled: !adaptiveDepthVal }) })}
        ${rowHtml({ forId: "settings-drafter-select", label: "Drafter Model", restart: "Restart", extraClass: "spec-dflash-only", hidden: !isExt,
          control: `<select id="settings-drafter-select" class="select" onchange="handleWebDrafterSelectChange(this)">${drafterOptions.join("")}</select>` })}
        ${rowHtml({ forId: "settings-drafter-pack-path", label: "Drafter Pack Path", restart: "Restart", extraClass: "spec-dflash-only", hidden: !isExt, wide: true,
          control: `<input id="settings-drafter-pack-path" class="input mono" data-setting="dflashDraftPackPath" value="${escapeHtml(curPack)}" placeholder="~/.qwg/models/&lt;drafter-pack&gt;" onchange="handleWebDrafterPathInput(this)" />` })}
        ${rowHtml({ forId: "settings-dflash-topk", label: "Selector Top-K", restart: "Restart", extraClass: "spec-dflash-only", hidden: !isExt,
          control: `<select id="settings-dflash-topk" class="select" data-setting-int="dflashSelectorTopK">${customTopKOpt}<option value="1" ${topKVal === 1 ? "selected" : ""}>1 (Argmax)</option><option value="4" ${topKVal === 4 ? "selected" : ""}>4</option><option value="8" ${topKVal === 8 ? "selected" : ""}>8</option><option value="16" ${topKVal === 16 ? "selected" : ""}>16 (Default)</option></select>` })}
      </div>
    </section>

    <section id="settings-sec-lsa" class="metric-cell settings-section-card">
      ${sectionHeadHtml("lsa", "Latent Sparse Attention (LSA)", "Control sparse key selection budgets, cluster block sizing, and MZF-KV modes for long contexts.")}
      <div class="settings-rows">
        ${rowHtml({ forId: "settings-lsa-mode", label: "LSA Mode", desc: "Sparse attention indexing strategy for long prompts.", restart: "Restart",
          control: `<select id="settings-lsa-mode" class="select" data-setting="lsaMode" onchange="handleWebLsaModeChange(this)"><option value="off" ${s.lsaMode === "off" ? "selected" : ""}>Off</option><option value="auto" ${s.lsaMode === "auto" ? "selected" : ""}>Auto</option><option value="sidecar" ${s.lsaMode === "sidecar" ? "selected" : ""}>Sidecar (.qlsa)</option><option value="svd" ${s.lsaMode === "svd" ? "selected" : ""}>Weight-SVD</option><option value="qsa-cluster" ${s.lsaMode === "qsa-cluster" ? "selected" : ""}>QSA-Cluster</option></select>` })}
        ${rowHtml({ forId: "settings-mzf-mode", label: "MZF-KV Mode", desc: "Select Polar-LM4 / FMSA-2 sparse KV acceleration mode.", restart: "Restart",
          control: `<select id="settings-mzf-mode" class="select" data-setting="mzfMode">${customMzfOpt}<option value="auto" ${mzfCur === "auto" ? "selected" : ""}>Auto (Default)</option><option value="polar_nax" ${mzfCur === "polar_nax" ? "selected" : ""}>Polar-NAX</option><option value="full" ${mzfCur === "full" ? "selected" : ""}>Full (+ FMSA-2)</option><option value="off" ${mzfCur === "off" ? "selected" : ""}>Off</option></select>` })}
        ${rowHtml({ forId: "settings-lsa-budget", label: "Key Budget (k)", desc: "Retained sparse tokens; k=2,048 scales adaptively at long context.", restart: "Restart", extraClass: "lsa-active-only", hidden: isLsaOff,
          control: `<select id="settings-lsa-budget" class="select" data-setting-int="lsaBudget">${customLsaBudgetOpt}<option value="512" ${lsaBudgetVal === 512 ? "selected" : ""}>512 tokens</option><option value="1024" ${lsaBudgetVal === 1024 ? "selected" : ""}>1,024 tokens</option><option value="2048" ${lsaBudgetVal === 2048 ? "selected" : ""}>Auto / 2,048 (Adaptive ≤16K)</option><option value="4096" ${lsaBudgetVal === 4096 ? "selected" : ""}>4,096 tokens</option><option value="8192" ${lsaBudgetVal === 8192 ? "selected" : ""}>8,192 tokens</option><option value="16384" ${lsaBudgetVal === 16384 ? "selected" : ""}>16,384 tokens</option></select>` })}
        ${rowHtml({ forId: "settings-lsa-block", label: "Cluster Block (L)", restart: "Restart", extraClass: "lsa-active-only", hidden: isLsaOff,
          control: `<select id="settings-lsa-block" class="select" data-setting-int="lsaClusterBlock">${customLsaBlockOpt}<option value="256" ${lsaBlockVal === 256 ? "selected" : ""}>256 tokens</option><option value="512" ${lsaBlockVal === 512 ? "selected" : ""}>512 tokens (Default)</option><option value="1024" ${lsaBlockVal === 1024 ? "selected" : ""}>1,024 tokens</option><option value="4096" ${lsaBlockVal === 4096 ? "selected" : ""}>4,096 (e-means)</option></select>` })}
        ${rowHtml({ forId: "settings-lsa-sidecar", label: "Custom .qlsa Sidecar Path", desc: "Defaults to model_dir/model.qlsa when empty.", restart: "Restart", extraClass: "lsa-active-only", hidden: isLsaOff, wide: true,
          control: `<input id="settings-lsa-sidecar" class="input mono" data-setting="lsaSidecarPath" value="${escapeHtml(s.lsaSidecarPath || "")}" placeholder="Auto-detected from &lt;model_dir&gt;/model.qlsa" />` })}
        ${switchFieldHtml({ id: "settings-lsa-cross-loop", label: "Cross-Loop Block Reuse", desc: "Keep off for full-slice recall across loop visits.", attr: `data-setting-bool="lsaCrossLoopReuse"`, checked: Boolean(s.lsaCrossLoopReuse), restart: "Restart", extraClass: "lsa-active-only", hidden: isLsaOff })}
      </div>
      <p class="settings-section-footnote">GQA ≤ k+516 runs dense; k=2,048 scales adaptively (4K at 98K+, 8K at 196K+, 16K at 786K+).</p>
    </section>

    <section id="settings-sec-memory" class="metric-cell settings-section-card">
      ${sectionHeadHtml("memory", "Memory, Prefill &amp; MoE Tuning", "Unified memory residency policy, OS headroom, chunked prefill scheduling, and thermal limits.")}
      <div class="settings-mem-summary-grid" role="group" aria-label="Memory and thermal overview">
        <div class="settings-mem-card">
          <div class="settings-mem-card-head">${SETTINGS_ICONS.memory}<span class="settings-mem-card-title">Memory Policy</span></div>
          <div class="settings-mem-card-foot"><span class="settings-status-chip">${escapeHtml(memPolicyLabel)}</span></div>
        </div>
        <div class="settings-mem-card">
          <div class="settings-mem-card-head">${SETTINGS_ICONS.reserve}<span class="settings-mem-card-title">OS Reserve</span></div>
          <div class="settings-mem-card-foot"><span class="settings-status-chip mono">${escapeHtml(formatNumericSetting(osReserveVal))} GiB</span></div>
        </div>
        <div class="settings-mem-card">
          <div class="settings-mem-card-head">${SETTINGS_ICONS.thermal}<span class="settings-mem-card-title">Thermal &amp; Fan</span></div>
          <div class="settings-mem-card-foot"><span class="settings-status-chip">${escapeHtml(coolingLabel)}</span>${fanStatusText.toLowerCase() !== coolingLabel.toLowerCase() ? `<span class="settings-mem-sub mono">${escapeHtml(fanStatusText)}</span>` : ""}</div>
        </div>
      </div>
      <div class="settings-rows">
        ${rowHtml({ forId: "settings-mem-policy", label: "Memory Policy", desc: "Balance maximum resident weights against swap safety.", restart: "Restart",
          control: `<select id="settings-mem-policy" class="select" data-tuning-string="memoryPolicy" data-tuning-default="maxResident"><option value="maxResident" ${memoryPolicyVal === "maxResident" ? "selected" : ""}>Max Resident (Fastest)</option><option value="safe" ${memoryPolicyVal === "safe" ? "selected" : ""}>Safe (No Swap)</option></select>` })}
        ${rowHtml({ forId: "settings-os-reserve", label: "OS Reserve (GiB)", desc: "Unified memory left free for macOS and co-runners.", restart: "Restart",
          control: numInputHtml({ id: "settings-os-reserve", kind: "float", attr: `data-tuning-double="osReserveGiB"`, defaultVal: "8", step: "1", min: 0, max: 256, value: osReserveVal }) })}
        ${rowHtml({ forId: "settings-evict-scratch", label: "Scratch Eviction", desc: "Release temporary prefill buffers between requests.", restart: "Restart",
          control: `<select id="settings-evict-scratch" class="select" data-setting="evictPrefillScratch"><option value="auto" ${(s.evictPrefillScratch || "auto") === "auto" ? "selected" : ""}>Auto</option><option value="always" ${s.evictPrefillScratch === "always" ? "selected" : ""}>Always</option><option value="never" ${s.evictPrefillScratch === "never" ? "selected" : ""}>Never</option></select>` })}
        ${rowHtml({ forId: "settings-prefill-chunk", label: "Prefill Chunk Rows", desc: "Tokens batched per Metal prefill pass.", restart: "Restart",
          control: numInputHtml({ id: "settings-prefill-chunk", kind: "int", attr: `data-setting-int="prefillChunkSize"`, step: 32, min: 32, max: 8192, value: prefillChunkVal }) })}
        ${rowHtml({ forId: "settings-gdn-prefill", label: "GDN Prefill", desc: "Recurrent linear-attention prefill kernel mode.", restart: "Restart",
          control: `<select id="settings-gdn-prefill" class="select" data-setting="gdnPrefill"><option value="chunked" ${(s.gdnPrefill || "chunked") === "chunked" ? "selected" : ""}>Chunked (Default)</option><option value="regres" ${s.gdnPrefill === "regres" ? "selected" : ""}>Regression (Parallel)</option><option value="naive" ${s.gdnPrefill === "naive" ? "selected" : ""}>Naive (Stepwise)</option></select>` })}
        ${rowHtml({ forId: "settings-cooling-policy", label: "Cooling &amp; Fan Policy", desc: `Current status: ${escapeHtml(fanStatusText)}.`,
          control: `<select id="settings-cooling-policy" class="select" data-setting="coolingPolicy"><option value="auto" ${(s.coolingPolicy || "auto") === "auto" ? "selected" : ""}>System Auto (macOS SMC)</option><option value="proactive" ${s.coolingPolicy === "proactive" ? "selected" : ""}>Proactive Pre-Spin (Inference Ramp)</option><option value="max" ${s.coolingPolicy === "max" ? "selected" : ""}>Max Blast (100% RPM Ceiling)</option></select>` })}
      </div>
      <details class="dec-adv-disclosure settings-adv-disclosure"><summary>Advanced MoE &amp; Streaming Tuning</summary>
        <div class="settings-rows">
          ${switchFieldHtml({ id: "settings-stream-ngrams", label: "Stream PLE N-grams from SSD", attr: `data-tuning-bool="streamNgrams"`, defaultVal: "false", checked: streamNgramsVal, restart: "Restart" })}
          ${rowHtml({ forId: "settings-resident-experts", label: "Resident Experts / Layer (0 = Auto)", restart: "Restart",
            control: numInputHtml({ id: "settings-resident-experts", kind: "int", attr: `data-tuning-int="residentExpertsPerLayer"`, defaultVal: "0", step: 1, min: 0, max: 4096, value: residentExpertsVal }) })}
          ${rowHtml({ forId: "settings-moe-spec-budget", label: "MoE-Spec Verify Budget (0 = Lossless)", restart: "Restart",
            control: numInputHtml({ id: "settings-moe-spec-budget", kind: "int", attr: `data-tuning-int="moeSpecBudget"`, defaultVal: "0", step: 1, min: 0, max: 64, value: moeSpecBudgetVal }) })}
          ${switchFieldHtml({ id: "settings-expert-cache", label: "Cross-Token Expert Cache", attr: `data-tuning-bool="expertCache"`, defaultVal: "true", checked: expertCacheVal, restart: "Restart" })}
          ${switchFieldHtml({ id: "settings-cold-events", label: "Event-Pipelined Cold Expert Staging", attr: `data-tuning-bool="coldEvents"`, defaultVal: "true", checked: coldEventsVal, restart: "Restart", onchange: "handleWebColdEventsChange(this)" })}
          ${switchFieldHtml({ id: "settings-cold-overlap", label: "Overlap Resident &amp; Cold Experts", attr: `data-tuning-bool="coldEventOverlap"`, defaultVal: "true", checked: coldEventOverlapVal, disabled: !coldEventsVal, restart: "Restart" })}
          ${switchFieldHtml({ id: "settings-prefill-span-map", label: "Mapped Expert Spans per Prefill Chunk", attr: `data-tuning-bool="prefillSpanMap"`, defaultVal: "true", checked: prefillSpanMapVal, restart: "Restart" })}
        </div>
      </details>
    </section>

    <section id="settings-sec-cache" class="metric-cell settings-section-card">
      ${sectionHeadHtml("cache", "Prefix Cache, Logging &amp; Updates", "Configure Warm-RAM and Cold-SSD prefix caches, local logs, Memory Packs, and update checks.")}
      <div class="settings-rows">
        ${rowHtml({ forId: "settings-warm-ram", label: "Warm RAM Cache Limit (GiB)", desc: "Values greater than 0 enable the prefix cache.", restart: "Restart",
          control: numInputHtml({ id: "settings-warm-ram", kind: "float", attr: `data-setting-float="warmRAMLimitGB"`, step: "0.5", min: 0, value: s.warmRAMLimitGB }) })}
        ${rowHtml({ forId: "settings-max-sessions", label: "Concurrent Session Slots", desc: "Maximum parallel active prefix slots.", restart: "Restart",
          control: numInputHtml({ id: "settings-max-sessions", kind: "int", attr: `data-setting-int="maxConcurrentSessions"`, step: 1, min: 1, max: 16, value: maxSessionsVal }) })}
        ${switchFieldHtml({ id: "settings-ssd-enabled", label: "Persist Prefix Cache to Cold SSD", desc: "Spill idle Warm-RAM prefixes to disk for faster cold resumes.", attr: `data-setting-bool="ssdCacheEnabled"`, checked: ssdEnabledVal, restart: "Restart", onchange: "handleWebSsdCacheToggle(this)" })}
        ${rowHtml({ forId: "settings-ssd-limit", label: "Cold SSD Limit (GiB)", restart: "Restart",
          control: numInputHtml({ id: "settings-ssd-limit", kind: "float", attr: `data-setting-float="ssdCacheLimitGB"`, step: "0.5", min: 0, value: ssdLimitVal, disabled: !ssdEnabledVal }) })}
        ${rowHtml({ forId: "settings-cache-dir", label: "Cache Directory", restart: "Restart", wide: true,
          control: `<input id="settings-cache-dir" class="input mono" data-setting="cacheDir" value="${escapeHtml(s.cacheDir || "~/.qwg/cache")}" placeholder="~/.qwg/cache" ${ssdEnabledVal ? "" : "disabled"} />` })}
        ${rowHtml({ forId: "settings-mempack-path", label: "Codebase Memory Pack (.qwg)", desc: `<span id="settings-mempack-status" class="mono">${escapeHtml(memStatusText)}</span>`,
          noteHtml: `<span class="settings-status-chip ${mountedMem ? "is-ok" : ""}">${mountedMem ? "Mounted" : "Not Mounted"}</span>`, wide: true,
          control: `<div class="settings-inline-group"><input id="settings-mempack-path" autocomplete="off" class="input mono select-sm" value="${escapeHtml(mountedMem && mountedMem.mountedMemoryPackRoot ? mountedMem.mountedMemoryPackRoot : "")}" placeholder="/Users/.../repo" /><button type="button" class="btn btn-sm" onclick="mountMemoryPackFromSettings()">Mount .qwcache</button><button type="button" class="btn btn-sm" onclick="openSettingsMemoryPackModal()">Index / Update…</button><button type="button" class="btn btn-sm" onclick="unmountMemoryPackFromSettings()" ${mountedMem ? "" : "hidden"}>Unmount</button></div>` })}
        ${rowHtml({ forId: "settings-log-level", label: "Log Level", desc: "Verbosity written to disk and the Live Logs tab.", restart: "Restart",
          control: `<select id="settings-log-level" class="select" data-setting="logLevel"><option value="debug" ${s.logLevel === "debug" ? "selected" : ""}>Debug</option><option value="info" ${s.logLevel === "info" ? "selected" : ""}>Info</option><option value="warn" ${s.logLevel === "warn" ? "selected" : ""}>Warn</option><option value="error" ${s.logLevel === "error" ? "selected" : ""}>Error</option><option value="none" ${s.logLevel === "none" ? "selected" : ""}>None</option></select>` })}
        ${rowHtml({ forId: "settings-log-dir", label: "Log Directory", wide: true,
          control: `<input id="settings-log-dir" class="input mono" data-setting="logDir" value="${escapeHtml(s.logDir)}" />` })}
        ${rowHtml({ forId: "settings-log-file", label: "Log File Name", wide: true,
          control: `<input id="settings-log-file" class="input mono" data-setting="logFileName" value="${escapeHtml(s.logFileName)}" />` })}
        ${rowHtml({ forId: "settings-update-schedule", label: "Check Automatically", desc: "Frequency for checking signed GitHub releases.",
          control: `<select id="settings-update-schedule" class="select" data-setting="updateCheckSchedule"><option value="onLaunchAndDaily" ${(s.updateCheckSchedule || "onLaunchAndDaily") === "onLaunchAndDaily" ? "selected" : ""}>On launch &amp; daily</option><option value="daily" ${s.updateCheckSchedule === "daily" ? "selected" : ""}>Daily (every 24h)</option><option value="onLaunch" ${s.updateCheckSchedule === "onLaunch" ? "selected" : ""}>On launch only</option><option value="manual" ${s.updateCheckSchedule === "manual" ? "selected" : ""}>Manual only</option></select>` })}
      </div>
      <div id="settings-updates-host" class="update-settings-status"></div>
    </section>`;
  host.oninput = updateSettingsDirtyState;
  host.onchange = updateSettingsDirtyState;
  if (typeof renderWebUpdateSettingsCard === "function") renderWebUpdateSettingsCard();
}

async function saveLiveSettings() {
  const payload = collectSettingsDraftPayload();
  if (!payload) return;

  const status = document.getElementById("settings-status-msg");
  if (status) status.textContent = "Saving…";
  try {
    const res = await fetch(`${API_BASE}/v1/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((data.error && data.error.message) || data.message || `HTTP ${res.status}`);
    const verifyRes = await fetch(`${API_BASE}/v1/settings`).catch(() => null);
    loadedSettingsObj = (verifyRes && verifyRes.ok) ? await verifyRes.json() : payload;
    renderSettingsForm(loadedSettingsObj);
    updateSettingsDirtyState();
    if (status) status.textContent = "Saved";
    showToast("Settings saved to ~/.qwg/settings.json.");
    if (typeof syncChatWithServerSettings === "function") syncChatWithServerSettings(loadedSettingsObj);
    if (typeof fetchUpdateStatus === "function") fetchUpdateStatus();
    if (typeof loadModelsHub === "function" && typeof modelsHubPayload !== "undefined" && modelsHubPayload) loadModelsHub(false, true);
    fetchDashboard();
  } catch (err) {
    if (status) status.textContent = "Save failed";
    showToast("Failed to save settings: " + err.message, true);
  }
}

async function mountMemoryPackFromSettings() {
  const input = document.getElementById("settings-mempack-path");
  const repoPath = input ? input.value.trim() : "";
  if (!repoPath) { showToast("Enter a workspace directory containing .qwg/manifest.json.", true); return; }
  if (typeof inspectMemoryPackAndMount === "function") { await inspectMemoryPackAndMount(repoPath, { forceModal: false, fromSettings: true }); return; }
  if (typeof performDirectMemoryPackMount === "function") await performDirectMemoryPackMount(repoPath, true);
}

async function openSettingsMemoryPackModal() {
  const input = document.getElementById("settings-mempack-path");
  const chatInput = document.getElementById("chat-workspace-path");
  const repoPath = (input ? input.value.trim() : "") || (chatInput ? chatInput.value.trim() : "");
  if (!repoPath) { showToast("Enter a workspace directory path first.", true); if (input) input.focus(); return; }
  if (typeof inspectMemoryPackAndMount === "function") await inspectMemoryPackAndMount(repoPath, { forceModal: true, fromSettings: true });
}

async function unmountMemoryPackFromSettings() {
  try {
    const res = await fetch(`${API_BASE}/v1/memory/unmount`, { method: "POST", headers: { "Content-Type": "application/json" } });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((data.error && data.error.message) || data.message || `HTTP ${res.status}`);
    showToast("Unmounted active .qwcache Memory Pack.");
    await fetchDashboard();
    await loadLiveSettings();
  } catch (err) {
    showToast("Memory Pack unmount failed: " + err.message, true);
  }
}

async function revealSettingsInFinder() {
  try {
    const res = await fetch(`${API_BASE}/v1/settings/reveal`, { method: "POST", headers: { "Content-Type": "application/json" } });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch (err) {
    showToast("Reveal settings failed: " + err.message, true);
  }
}
