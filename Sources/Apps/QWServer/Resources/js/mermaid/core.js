/* Zero-dependency offline Mermaid core, text metrics, contrast guard, and SVG emitter. */
(function (root) {
  "use strict";

  const MAX_SOURCE_CHARS = 65536;
  const MAX_NODES = 300;
  const MAX_EDGES = 600;
  const MAX_CACHE_ENTRIES = 64;

  const PALETTE = {
    bg: "#0b0f16",
    surface: "#151b23",
    surfaceAlt: "#1c2430",
    clusterBg: "rgba(56, 139, 253, 0.055)",
    clusterBorder: "#364659",
    border: "#344457",
    borderStrong: "#51657d",
    ink: "#f0f6fc",
    inkMuted: "#9fb1c6",
    inkDim: "#6e8096",
    accent: "#388bfd",
    cyan: "#56d4ff",
    green: "#3fb950",
    amber: "#f0b429",
    purple: "#a371f7",
    rose: "#f85149",
    edge: "#8da2ba",
    labelBg: "#0d131c",
  };

  const SERIES_COLORS = [
    "#388bfd",
    "#56d4ff",
    "#3fb950",
    "#f0b429",
    "#a371f7",
    "#f85149",
    "#2dd4bf",
    "#fb923c",
  ];

  const SUPPORTED_HEADERS = [
    [/^(?:flowchart|graph)(?:\s|$)/i, "flowchart"],
    [/^sequenceDiagram(?:\s|$)/i, "sequenceDiagram"],
    [/^stateDiagram(?:-v2)?(?:\s|$)/i, "stateDiagram"],
    [/^classDiagram(?:\s|$)/i, "classDiagram"],
    [/^erDiagram(?:\s|$)/i, "erDiagram"],
    [/^gantt(?:\s|$)/i, "gantt"],
    [/^gitGraph(?:\s|$)/i, "gitGraph"],
    [/^pie(?:\s|$)/i, "pie"],
    [/^mindmap(?:\s|$)/i, "mindmap"],
    [/^timeline(?:\s|$)/i, "timeline"],
    [/^xychart-beta(?:\s|$)/i, "xychart-beta"],
    [/^quadrantChart(?:\s|$)/i, "quadrantChart"],
  ];

  const UNSUPPORTED_HEADERS = [
    [/^zenuml(?:\s|$)/i, "zenuml"],
    [/^(C4Context|C4Container|C4Component|C4Dynamic|C4Deployment)(?:\s|$)/i, "c4"],
    [/^sankey-beta(?:\s|$)/i, "sankey-beta"],
    [/^architecture-beta(?:\s|$)/i, "architecture-beta"],
    [/^block-beta(?:\s|$)/i, "block-beta"],
    [/^packet-beta(?:\s|$)/i, "packet-beta"],
    [/^kanban(?:\s|$)/i, "kanban"],
    [/^requirementDiagram(?:\s|$)/i, "requirementDiagram"],
    [/^radar-beta(?:\s|$)/i, "radar-beta"],
    [/^treemap-beta(?:\s|$)/i, "treemap-beta"],
    [/^journey(?:\s|$)/i, "journey"],
  ];

  const NAMED_COLORS = {
    black: "#000000", white: "#ffffff", red: "#f85149", green: "#3fb950",
    blue: "#388bfd", yellow: "#f0b429", orange: "#fb923c", purple: "#a371f7",
    pink: "#f472b6", cyan: "#56d4ff", teal: "#2dd4bf", gray: "#6e8096",
    grey: "#6e8096", lightgray: "#cbd5e1", lightgrey: "#cbd5e1",
    darkgray: "#334155", darkgrey: "#334155", transparent: "transparent", none: "none",
  };

  const renderers = Object.create(null);
  const svgCache = new Map();
  let idSeq = 0;

  function nextId(prefix) {
    idSeq += 1;
    return "qwg-mmd-" + (prefix || "id") + "-" + idSeq;
  }

  function escapeXml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function decodeMermaidEntities(str) {
    return String(str == null ? "" : str)
      .replace(/#quot;/gi, '"')
      .replace(/#amp;/gi, "&")
      .replace(/#lt;/gi, "<")
      .replace(/#gt;/gi, ">")
      .replace(/#35;/g, "#")
      .replace(/#59;/g, ";")
      .replace(/#91;/g, "[")
      .replace(/#93;/g, "]")
      .replace(/#123;/g, "{")
      .replace(/#125;/g, "}")
      .replace(/&quot;/gi, '"')
      .replace(/&lt;/gi, "<")
      .replace(/&gt;/gi, ">")
      .replace(/&amp;/gi, "&");
  }

  function stripQuotes(raw) {
    const s = String(raw == null ? "" : raw).trim();
    if (s.length >= 2 && ((s[0] === '"' && s[s.length - 1] === '"') || (s[0] === "'" && s[s.length - 1] === "'"))) {
      return s.slice(1, -1);
    }
    return s;
  }

  function normalizeLabel(raw) {
    let text = stripQuotes(raw);
    text = text.replace(/<br\s*\/?>/gi, "\n").replace(/\\n/g, "\n");
    text = decodeMermaidEntities(text);
    const lines = text.split("\n").map((l) => l.replace(/\s+/g, " ").trim());
    while (lines.length > 1 && !lines[0]) lines.shift();
    while (lines.length > 1 && !lines[lines.length - 1]) lines.pop();
    return lines.length ? lines : [""];
  }

  function measureText(text, fontSize, isMono) {
    const str = String(text || "");
    const fs = fontSize || 12.5;
    if (!str) return 0;
    let units = 0;
    for (let i = 0; i < str.length; i += 1) {
      const c = str.charCodeAt(i);
      if (isMono) {
        units += c > 0x2e7f ? 1.05 : 0.61;
      } else if (c === 32 || c === 105 || c === 108 || c === 116 || c === 102 || c === 106 || c === 114 || c === 46 || c === 44 || c === 58 || c === 59 || c === 33 || c === 124 || c === 73) {
        units += 0.34;
      } else if (c === 109 || c === 119 || c === 77 || c === 87 || c === 71 || c === 79 || c === 81 || c === 64 || c === 37) {
        units += 0.80;
      } else if (c >= 65 && c <= 90) {
        units += 0.70;
      } else if (c >= 48 && c <= 57) {
        units += 0.58;
      } else if (c > 0x2e7f) {
        units += 1.05;
      } else {
        units += 0.56;
      }
    }
    return Math.ceil(units * fs * 1.12);
  }

  function measureLines(lines, fontSize, lineHeight, isMono) {
    const arr = Array.isArray(lines) && lines.length ? lines : [""];
    const fs = fontSize || 12.5;
    const lh = lineHeight || Math.round(fs * 1.38);
    let maxW = 0;
    for (let i = 0; i < arr.length; i += 1) {
      const w = measureText(arr[i], fs, isMono);
      if (w > maxW) maxW = w;
    }
    return { width: maxW, height: arr.length * lh, lineHeight: lh };
  }

  function wrapLine(text, maxWidth, fontSize) {
    const words = String(text || "").split(/\s+/).filter(Boolean);
    if (!words.length) return [""];
    const out = [];
    let cur = words[0];
    for (let i = 1; i < words.length; i += 1) {
      const cand = cur + " " + words[i];
      if (measureText(cand, fontSize, false) <= maxWidth) {
        cur = cand;
      } else {
        out.push(cur);
        cur = words[i];
      }
    }
    out.push(cur);
    return out;
  }

  function svgText(x, y, lines, opts) {
    const o = opts || {};
    const arr = Array.isArray(lines) && lines.length ? lines : [""];
    const fs = o.fontSize || 12.5;
    const lh = o.lineHeight || Math.round(fs * 1.38);
    const fill = o.fill || PALETTE.ink;
    const anchor = o.anchor || "middle";
    const weight = o.weight ? ` font-weight="${escapeXml(o.weight)}"` : "";
    const family = o.mono
      ? "ui-monospace, Menlo, Monaco, Consolas, monospace"
      : "-apple-system, BlinkMacSystemFont, sans-serif";
    const startY = o.baseline === "top"
      ? y + fs * 0.85
      : y - ((arr.length - 1) * lh) / 2 + fs * 0.34;
    const spans = arr.map((line, idx) => {
      const dy = idx === 0 ? 0 : lh;
      return `<tspan x="${x.toFixed(1)}" dy="${dy}">${escapeXml(line)}</tspan>`;
    }).join("");
    return `<text x="${x.toFixed(1)}" y="${startY.toFixed(1)}" text-anchor="${anchor}" fill="${escapeXml(fill)}" font-family="${family}" font-size="${fs}"${weight}>${spans}</text>`;
  }

  function parseColorRgb(color) {
    const s = String(color || "").trim().toLowerCase();
    const mapped = NAMED_COLORS[s] || s;
    if (/^#[0-9a-f]{3}$/.test(mapped)) {
      return [
        parseInt(mapped[1] + mapped[1], 16),
        parseInt(mapped[2] + mapped[2], 16),
        parseInt(mapped[3] + mapped[3], 16),
      ];
    }
    if (/^#[0-9a-f]{6}$/.test(mapped)) {
      return [
        parseInt(mapped.slice(1, 3), 16),
        parseInt(mapped.slice(3, 5), 16),
        parseInt(mapped.slice(5, 7), 16),
      ];
    }
    const rgb = /^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*[\d.]+)?\s*\)$/.exec(mapped);
    if (rgb) {
      return [
        Math.min(255, Number(rgb[1])),
        Math.min(255, Number(rgb[2])),
        Math.min(255, Number(rgb[3])),
      ];
    }
    return null;
  }

  function relativeLuminance(rgb) {
    if (!rgb) return null;
    const norm = rgb.map((c) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * norm[0] + 0.7152 * norm[1] + 0.0722 * norm[2];
  }

  function sanitizeColor(raw) {
    if (!raw) return null;
    const s = String(raw).trim();
    if (!s || /[;<>()"'\\]/.test(s) && !/^rgba?\([^;<>()"'\\]+\)$/i.test(s)) {
      if (!/^rgba?\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}(?:\s*,\s*[\d.]+)?\s*\)$/i.test(s)) return null;
    }
    if (/url\s*\(/i.test(s) || /javascript:/i.test(s)) return null;
    if (/^#[0-9a-f]{3,8}$/i.test(s)) return s;
    if (/^rgba?\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}(?:\s*,\s*[\d.]+)?\s*\)$/i.test(s)) return s;
    if (NAMED_COLORS[s.toLowerCase()]) return NAMED_COLORS[s.toLowerCase()];
    return null;
  }

  function contrastInk(bgColor, explicitColor) {
    const safeExplicit = sanitizeColor(explicitColor);
    if (safeExplicit && safeExplicit !== "none" && safeExplicit !== "transparent") return safeExplicit;
    const lum = relativeLuminance(parseColorRgb(bgColor));
    if (lum !== null && lum > 0.42) return "#0d1117";
    return PALETTE.ink;
  }

  function strokeGuard(strokeColor, fallback) {
    const safe = sanitizeColor(strokeColor);
    if (!safe) return fallback || PALETTE.borderStrong;
    if (safe === "none" || safe === "transparent") return safe;
    const lum = relativeLuminance(parseColorRgb(safe));
    if (lum !== null && lum < 0.12) return "#6e8096";
    return safe;
  }

  function stripPrelude(rawSource) {
    let text = String(rawSource == null ? "" : rawSource).replace(/\r\n?/g, "\n");
    if (text.startsWith("---\n") || text.startsWith("--- ")) {
      const endFront = text.indexOf("\n---", 3);
      if (endFront !== -1) {
        const after = text.indexOf("\n", endFront + 4);
        text = after === -1 ? "" : text.slice(after + 1);
      }
    }
    text = text.replace(/%%\{[\s\S]*?\}%%/g, "");
    const lines = text.split("\n");
    const cleaned = [];
    for (let i = 0; i < lines.length; i += 1) {
      let line = lines[i];
      let inQuote = false;
      let quoteChar = "";
      let cutAt = -1;
      for (let j = 0; j < line.length - 1; j += 1) {
        const ch = line[j];
        if (inQuote) {
          if (ch === "\\" && j + 1 < line.length) { j += 1; continue; }
          if (ch === quoteChar) inQuote = false;
        } else {
          if (ch === '"' || ch === "'") { inQuote = true; quoteChar = ch; }
          else if (ch === "%" && line[j + 1] === "%") { cutAt = j; break; }
        }
      }
      if (cutAt !== -1) line = line.slice(0, cutAt);
      cleaned.push(line);
    }
    return cleaned.join("\n");
  }

  function detectDiagramType(source) {
    const cleaned = stripPrelude(source);
    const lines = cleaned.split("\n");
    let first = "";
    for (let i = 0; i < lines.length; i += 1) {
      const t = lines[i].trim();
      if (t) { first = t; break; }
    }
    if (!first) return { kind: null, supported: false, firstLine: "", cleaned };
    for (let i = 0; i < SUPPORTED_HEADERS.length; i += 1) {
      if (SUPPORTED_HEADERS[i][0].test(first)) {
        return { kind: SUPPORTED_HEADERS[i][1], supported: true, firstLine: first, cleaned };
      }
    }
    for (let i = 0; i < UNSUPPORTED_HEADERS.length; i += 1) {
      const m = UNSUPPORTED_HEADERS[i][0].exec(first);
      if (m) {
        return { kind: m[1] || UNSUPPORTED_HEADERS[i][1], supported: false, firstLine: first, cleaned };
      }
    }
    return { kind: first.split(/\s+/)[0] || "unknown", supported: false, firstLine: first, cleaned };
  }

  function fnv1a(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i += 1) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193);
    }
    return (h >>> 0).toString(16);
  }

  function wrapSvg(width, height, body, titleText) {
    const w = Math.max(160, Math.ceil(width));
    const h = Math.max(80, Math.ceil(height));
    const titleEl = titleText ? `<title>${escapeXml(titleText)}</title>` : "";
    return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="qwg-mmd-svg" role="img" aria-label="${escapeXml(titleText || "Mermaid diagram")}">${titleEl}${body}</svg>`;
  }

  function register(kind, renderer) {
    renderers[kind] = renderer;
  }

  function clearCache() {
    svgCache.clear();
  }

  function render(source) {
    const raw = String(source == null ? "" : source);
    if (!raw.trim()) {
      return { ok: false, kind: "empty", reason: "Empty diagram source" };
    }
    if (raw.length > MAX_SOURCE_CHARS) {
      return { ok: false, kind: "oversize", reason: "Diagram source exceeds size cap" };
    }
    const key = fnv1a(raw);
    if (svgCache.has(key)) {
      const hit = svgCache.get(key);
      svgCache.delete(key);
      svgCache.set(key, hit);
      return hit;
    }
    const info = detectDiagramType(raw);
    let result;
    if (!info.supported || !renderers[info.kind]) {
      result = {
        ok: false,
        kind: info.kind || "unknown",
        reason: "Unsupported diagram type — showing source",
      };
    } else {
      try {
        const rendered = renderers[info.kind](info.cleaned, info);
        if (rendered && rendered.ok && rendered.svg && !rendered.svg.includes("NaN")) {
          result = {
            ok: true,
            kind: info.kind,
            svg: rendered.svg,
            width: rendered.width,
            height: rendered.height,
          };
        } else {
          result = {
            ok: false,
            kind: info.kind,
            reason: (rendered && rendered.reason) || "Unable to parse diagram — showing source",
          };
        }
      } catch (err) {
        result = {
          ok: false,
          kind: info.kind,
          reason: (err && err.message) || "Diagram parse error — showing source",
        };
      }
    }
    if (svgCache.size >= MAX_CACHE_ENTRIES) {
      const oldestKey = svgCache.keys().next().value;
      if (oldestKey !== undefined) svgCache.delete(oldestKey);
    }
    svgCache.set(key, result);
    return result;
  }

  function renderFence(source, opts) {
    const raw = String(source == null ? "" : source);
    const o = opts || {};
    if (o.streaming && o.closed === false) {
      return `<div class="md-code-block md-mermaid-streaming"><div class="md-code-lang mono"><span>mermaid · streaming…</span><button type="button" class="md-code-copy-btn" aria-label="Copy code snippet">Copy</button></div><pre class="mono"><code>${escapeXml(raw)}</code></pre></div>`;
    }
    const res = render(raw);
    if (!res.ok) {
      const label = res.kind && res.kind !== "unknown" ? `mermaid (${escapeXml(res.kind)} · source)` : "mermaid (source)";
      return `<div class="md-code-block md-mermaid-fallback"><div class="md-code-lang mono"><span>${label}</span><button type="button" class="md-code-copy-btn" aria-label="Copy code snippet">Copy</button></div><pre class="mono"><code>${escapeXml(raw)}</code></pre></div>`;
    }
    const fenceIdx = typeof o.fenceIndex === "number" ? o.fenceIndex : 0;
    const badge = escapeXml(res.kind);
    return `<div class="md-mermaid-card" data-mermaid-idx="${fenceIdx}" data-mermaid-kind="${badge}">` +
      `<div class="md-mermaid-head mono">` +
        `<div class="md-mermaid-meta"><span>mermaid</span><span class="md-mermaid-badge">${badge}</span></div>` +
        `<div class="md-mermaid-actions">` +
          `<button type="button" class="md-mermaid-btn" data-mermaid-action="zoom-out" aria-label="Zoom out">−</button>` +
          `<button type="button" class="md-mermaid-btn" data-mermaid-action="zoom-fit" aria-label="Reset zoom">Fit</button>` +
          `<button type="button" class="md-mermaid-btn" data-mermaid-action="zoom-in" aria-label="Zoom in">+</button>` +
          `<button type="button" class="md-mermaid-btn" data-mermaid-action="toggle-source">Code</button>` +
          `<button type="button" class="md-mermaid-btn" data-mermaid-action="copy-source" aria-label="Copy diagram source">Copy</button>` +
        `</div>` +
      `</div>` +
      `<div class="md-mermaid-viewport"><div class="md-mermaid-svg-wrap" data-zoom="1" data-base-width="${Math.ceil(res.width || 400)}">${res.svg}</div></div>` +
      `<div class="md-mermaid-source" hidden><pre class="mono"><code>${escapeXml(raw)}</code></pre></div>` +
    `</div>`;
  }

  const api = {
    register,
    detectDiagramType,
    render,
    renderFence,
    clearCache,
    _: {
      MAX_NODES,
      MAX_EDGES,
      PALETTE,
      SERIES_COLORS,
      nextId,
      escapeXml,
      decodeMermaidEntities,
      stripQuotes,
      normalizeLabel,
      measureText,
      measureLines,
      wrapLine,
      svgText,
      sanitizeColor,
      contrastInk,
      strokeGuard,
      wrapSvg,
      stripPrelude,
    },
  };

  root.QWGMermaid = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
