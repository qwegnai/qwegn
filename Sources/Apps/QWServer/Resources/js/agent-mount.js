// agent-mount.js — Lazy /v1/agent/health probe, /ui/agent/* ES module mount, and plain-chat fallback.
(function initAgentMount() {
  if (typeof document === "undefined") return;
  const agentBridgeListeners = new Set();
  const state = {
    mode: "idle",
    active: false,
    mounted: false,
    userPlainChat: false,
    mod: null,
    stylesLoaded: false,
    booting: false,
    pendingHandoff: null,
    probeTimer: null,
  };

  function el(id) { return document.getElementById(id); }
  function renderMountBar(dotClass, labelText, btnLabel, onClick) {
    const bar = el("agent-mount-bar");
    if (!bar) return;
    bar.replaceChildren();
    const left = document.createElement("span");
    left.className = "status-pill";
    const dot = document.createElement("span");
    dot.className = `dot ${dotClass}`;
    dot.setAttribute("aria-hidden", "true");
    const txt = document.createElement("span");
    txt.textContent = labelText;
    left.append(dot, txt);
    const actions = document.createElement("div");
    actions.className = "agent-mount-bar-actions";
    if (btnLabel && onClick) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-sm";
      btn.textContent = btnLabel;
      btn.addEventListener("click", onClick);
      actions.appendChild(btn);
    }
    bar.append(left, actions);
    bar.hidden = false;
  }

  function showPlainChat(mode, dotClass, labelText, btnLabel, onClick) {
    state.mode = mode;
    if (state.mounted && state.mod && typeof state.mod.unmountAgentApp === "function") {
      try { state.mod.unmountAgentApp(); } catch (_) {}
    }
    state.mounted = false;
    const root = el("agent-root"), chat = el("chat-layout");
    if (root) root.hidden = true;
    if (chat) chat.hidden = false;
    renderMountBar(dotClass, labelText, btnLabel, onClick);
    if (typeof onChatTabActivated === "function") onChatTabActivated();
  }

  function isValidAssetPath(p, ext) {
    return typeof p === "string" && p.startsWith("/ui/agent/") && !p.includes("..") && !p.includes("\\") && !p.includes("://") && p.endsWith(ext);
  }

  function buildHostBridge() {
    return Object.freeze({
      getApiBase() { return typeof API_BASE === "string" ? API_BASE : window.location.origin; },
      getDashboardSnapshot() {
        return {
          model: typeof publishedModel !== "undefined" ? publishedModel : null,
          connected: typeof isConnected !== "undefined" ? Boolean(isConnected) : false,
        };
      },
      subscribeDashboard(fn) {
        if (typeof fn !== "function") return () => {};
        agentBridgeListeners.add(fn);
        return () => agentBridgeListeners.delete(fn);
      },
      renderMarkdown(md, opts) {
        return typeof renderSmokeProbeMarkdown === "function" ? renderSmokeProbeMarkdown(md, opts) : escapeHtml(String(md || ""));
      },
      formatTokenCount(n) { return typeof formatTokenCount === "function" ? formatTokenCount(n) : String(n ?? 0); },
      showToast(msg, isError) { if (typeof showToast === "function") showToast(msg, Boolean(isError)); },
      openSwitchModelModal(role) { if (typeof openSwitchModelModal === "function") openSwitchModelModal(role); },
      openMemoryPackModal(path) {
        if (typeof inspectMemoryPackAndMount === "function") inspectMemoryPackAndMount(path, { forceModal: true });
      },
      openDecisionsWithPrefill(text, imgs) {
        if (typeof openDecisionsWithPrefill === "function") openDecisionsWithPrefill(text, imgs);
      },
      readLocalChatSessions() {
        try {
          const raw = localStorage.getItem("qwg.webui.chats.v1");
          const parsed = raw ? JSON.parse(raw) : [];
          return Array.isArray(parsed) ? parsed : [];
        } catch (_) { return []; }
      },
      async fetchFreshEngineSettings() {
        const res = await fetch(`${this.getApiBase()}/v1/settings`, { credentials: "same-origin" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      },
      async saveEngineSettings(obj) {
        const res = await fetch(`${this.getApiBase()}/v1/settings`, {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(obj),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const saved = await res.json();
        if (typeof loadedSettingsObj !== "undefined") loadedSettingsObj = saved;
        const dirtyBadge = el("settings-dirty-badge");
        if (dirtyBadge && dirtyBadge.hidden && typeof renderSettingsForm === "function") {
          renderSettingsForm(saved);
        }
        return saved;
      },
      switchToPlainChat(reason) {
        if (reason === "403-remote") {
          showPlainChat("403-remote", "dot-error", "Agent: Localhost Only (403)", null, null);
          return;
        }
        state.userPlainChat = true;
        const label = reason && reason !== "user" ? reason : "Plain Chat Mode";
        showPlainChat("plain-chat-user", "dot-active", label, "Return to Agent", () => {
          state.userPlainChat = false;
          void probeAndMount(0);
        });
      },
    });
  }

  async function mountFromManifest() {
    const res = await fetch("/ui/agent/manifest.json", { credentials: "same-origin" });
    if (!res.ok) throw new Error(`manifest HTTP ${res.status}`);
    const manifest = await res.json();
    if (!manifest || !isValidAssetPath(manifest.entry, ".js")) throw new Error("Invalid agent manifest entry");
    if (!state.stylesLoaded && Array.isArray(manifest.styles)) {
      for (const href of manifest.styles) {
        if (!isValidAssetPath(href, ".css")) throw new Error("Invalid agent stylesheet");
        if (!document.querySelector(`link[data-agent-style="${href}"]`)) {
          const link = document.createElement("link");
          link.rel = "stylesheet";
          link.href = href;
          link.dataset.agentStyle = href;
          document.head.appendChild(link);
        }
      }
      state.stylesLoaded = true;
    }
    const mod = await import(manifest.entry);
    const root = el("agent-root"), chat = el("chat-layout"), bar = el("agent-mount-bar");
    if (!root || typeof mod.mountAgentApp !== "function") throw new Error("mountAgentApp missing");
    if (bar) bar.hidden = true;
    if (chat) chat.hidden = true;
    root.hidden = false;
    state.mod = mod;
    mod.mountAgentApp(root, buildHostBridge());
    state.mounted = true;
    state.mode = "agent-online";
    if (state.pendingHandoff && typeof mod.openSmokeProbeHandoff === "function") {
      const h = state.pendingHandoff; state.pendingHandoff = null;
      mod.openSmokeProbeHandoff(h.promptText, h.probeRaw);
    }
  }

  async function probeAndMount(attempt) {
    if (!state.active || state.userPlainChat || state.booting || state.mounted) return;
    state.booting = true;
    if (attempt === 0) {
      renderMountBar("dot-warn", "Starting local agent…", "Use Plain Chat", () => {
        state.userPlainChat = true;
        showPlainChat("plain-chat-user", "dot-active", "Plain Chat Mode", "Return to Agent", () => {
          state.userPlainChat = false;
          void probeAndMount(0);
        });
      });
    }
    try {
      const res = await fetch("/v1/agent/health", { credentials: "same-origin" });
      if (res.status === 200) {
        await mountFromManifest();
        return;
      }
      if (res.status === 403) {
        showPlainChat("403-remote", "dot-error", "Agent: Localhost Only (403)", null, null);
        return;
      }
      if (res.status === 503 && attempt < 3) {
        const body = await res.json().catch(() => ({}));
        if (body && body.error && body.error.code === "AGENT_STARTING") {
          const retrySec = Number(res.headers.get("Retry-After") || "0");
          const waitMs = Math.max((attempt + 1) * 500, retrySec > 0 ? retrySec * 1000 : 0);
          state.booting = false;
          state.probeTimer = setTimeout(() => { void probeAndMount(attempt + 1); }, waitMs);
          return;
        }
      }
      showPlainChat("plain-chat-offline", "dot-muted", "Plain Chat · Agent Offline", "Retry Agent", () => { void probeAndMount(0); });
    } catch (_) {
      showPlainChat("plain-chat-offline", "dot-muted", "Plain Chat · Agent Offline", "Retry Agent", () => { void probeAndMount(0); });
    } finally {
      state.booting = false;
    }
  }

  window.onAgentTabActivated = function onAgentTabActivated() {
    state.active = true;
    if (state.mounted && state.mod && typeof state.mod.onAgentTabResumed === "function") {
      state.mod.onAgentTabResumed();
      return;
    }
    if (!state.userPlainChat) void probeAndMount(0);
  };

  window.onAgentTabDeactivated = function onAgentTabDeactivated() {
    state.active = false;
    if (state.probeTimer) { clearTimeout(state.probeTimer); state.probeTimer = null; }
    if (state.mounted && state.mod && typeof state.mod.onAgentTabPaused === "function") {
      state.mod.onAgentTabPaused();
    }
  };

  window.isAgentTabMounted = function isAgentTabMounted() { return state.mounted; };

  window.notifyAgentDashboardUpdate = function notifyAgentDashboardUpdate(model, connected) {
    const snap = { model: model || null, connected: Boolean(connected) };
    for (const fn of agentBridgeListeners) { try { fn(snap); } catch (_) {} }
  };

  window.onSmokeProbeOpenedInChat = function onSmokeProbeOpenedInChat(promptText, probeRaw) {
    if (state.mounted && state.mod && typeof state.mod.openSmokeProbeHandoff === "function") {
      state.mod.openSmokeProbeHandoff(promptText, probeRaw);
    } else if (!state.userPlainChat) {
      state.pendingHandoff = { promptText, probeRaw };
    }
  };
})();
