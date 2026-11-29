/* Parsers and SVG renderers for Mermaid pie, mindmap, xychart-beta, and quadrantChart. */
(function (root) {
  "use strict";
  const M = root.QWGMermaid;
  if (!M || !M._) return;
  const U = M._;
  const P = U.PALETTE;

  function parsePie(cleaned) {
    const lines = cleaned.split("\n");
    let title = "";
    let showData = false;
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      const t = lines[i].trim();
      if (!t) continue;
      if (/\bshowData\b/i.test(t)) showData = true;
      const inlineTitle = /^pie(?:\s+showData)?\s+title\s+(.+)$/i.exec(t);
      if (inlineTitle) title = U.stripQuotes(inlineTitle[1]);
      startIdx = i + 1;
      break;
    }
    const items = [];
    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const tm = /^title\s+(.+)$/i.exec(line);
      if (tm) { title = U.stripQuotes(tm[1]); continue; }
      const itemM = /^"([^"]+)"\s*:\s*([0-9]+(?:\.[0-9]+)?)$/.exec(line);
      if (itemM) {
        const val = parseFloat(itemM[2]);
        if (Number.isFinite(val) && val > 0) items.push({ label: itemM[1], value: val });
      }
    }
    if (!items.length) return { ok: false, reason: "No valid slices found in pie chart" };

    const total = items.reduce((s, it) => s + it.value, 0);
    const radius = 92;
    const cx = 128;
    const topY = title ? 48 : 24;
    const cy = topY + radius + 8;
    const legendX = cx + radius + 34;
    const maxLegendW = items.reduce((m, it) => {
      const pct = ((it.value / total) * 100).toFixed(1) + "%";
      const txt = showData ? `${it.label} (${it.value}, ${pct})` : `${it.label} (${pct})`;
      return Math.max(m, U.measureText(txt, 11.5, false));
    }, 100);
    const totalW = legendX + maxLegendW + 34;
    const legendH = items.length * 24;
    const totalH = Math.max(cy + radius + 24, topY + legendH + 30);

    const parts = [];
    if (title) parts.push(U.svgText(totalW / 2, 22, [title], { fontSize: 14, fill: P.ink, weight: "650" }));

    let angle = -Math.PI / 2;
    for (let i = 0; i < items.length; i += 1) {
      const it = items[i];
      const color = U.SERIES_COLORS[i % U.SERIES_COLORS.length];
      const frac = it.value / total;
      const sweep = frac * Math.PI * 2;
      if (items.length === 1 || frac >= 0.9999) {
        parts.push(`<circle cx="${cx}" cy="${cy}" r="${radius}" fill="${color}" stroke="${P.bg}" stroke-width="2"/>`);
      } else {
        const x1 = cx + radius * Math.cos(angle);
        const y1 = cy + radius * Math.sin(angle);
        const x2 = cx + radius * Math.cos(angle + sweep);
        const y2 = cy + radius * Math.sin(angle + sweep);
        const large = sweep > Math.PI ? 1 : 0;
        parts.push(`<path d="M ${cx} ${cy} L ${x1.toFixed(2)} ${y1.toFixed(2)} A ${radius} ${radius} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)} Z" fill="${color}" stroke="${P.bg}" stroke-width="2"/>`);
        if (frac >= 0.06) {
          const mid = angle + sweep / 2;
          const lx = cx + radius * 0.62 * Math.cos(mid);
          const ly = cy + radius * 0.62 * Math.sin(mid);
          parts.push(U.svgText(lx, ly, [`${Math.round(frac * 100)}%`], { fontSize: 11, fill: U.contrastInk(color), weight: "700" }));
        }
      }
      angle += sweep;
      const ly = topY + 14 + i * 24;
      const pctStr = ((it.value / total) * 100).toFixed(1) + "%";
      const txt = showData ? `${it.label} (${it.value}, ${pctStr})` : `${it.label} (${pctStr})`;
      parts.push(`<rect x="${legendX}" y="${ly - 6}" width="12" height="12" rx="3" fill="${color}"/>`);
      parts.push(U.svgText(legendX + 18, ly, [txt], { fontSize: 11.5, fill: P.inkMuted, anchor: "start" }));
    }

    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), title || "Pie chart"), width: totalW, height: totalH };
  }

  function stripMindmapDelims(raw) {
    let s = raw.trim();
    const pairs = [["((", "))", "circle"], ["{{", "}}", "hex"], ["((", "))", "circle"], ["))", "((", "cloud"], ["[", "]", "rect"], ["(", ")", "round"]];
    for (let i = 0; i < pairs.length; i += 1) {
      const [o, c, shape] = pairs[i];
      if (s.startsWith(o) && s.endsWith(c) && s.length > o.length + c.length) {
        return { label: U.normalizeLabel(s.slice(o.length, s.length - c.length)), shape };
      }
    }
    return { label: U.normalizeLabel(s.replace(/^(?:root|id)\s*/, "")), shape: "round" };
  }

  function parseMindmap(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    const stack = [];
    let rootNode = null;
    for (let i = startIdx; i < lines.length; i += 1) {
      const raw = lines[i];
      if (!raw.trim() || /^\s*::icon\(/i.test(raw)) continue;
      const indent = raw.match(/^\s*/)[0].replace(/\t/g, "  ").length;
      const parsed = stripMindmapDelims(raw);
      const m = U.measureLines(parsed.label, 12, 16, false);
      const node = {
        label: parsed.label,
        shape: parsed.shape,
        w: Math.max(68, m.width + 24),
        h: Math.max(30, m.height + 14),
        children: [],
        indent,
      };
      if (!rootNode) {
        rootNode = node;
        stack.push(node);
      } else {
        while (stack.length > 1 && stack[stack.length - 1].indent >= indent) stack.pop();
        stack[stack.length - 1].children.push(node);
        stack.push(node);
      }
    }
    if (!rootNode) return { ok: false, reason: "No root node found in mindmap" };

    const gapY = 14;
    const gapX = 44;
    function measureSubtree(node, depth, branchColor) {
      node.depth = depth;
      node.color = branchColor;
      if (!node.children.length) {
        node.subH = node.h;
        return node.subH;
      }
      let sum = 0;
      for (let i = 0; i < node.children.length; i += 1) {
        const col = depth === 0 ? U.SERIES_COLORS[i % U.SERIES_COLORS.length] : branchColor;
        sum += measureSubtree(node.children[i], depth + 1, col);
      }
      sum += (node.children.length - 1) * gapY;
      node.subH = Math.max(node.h, sum);
      return node.subH;
    }
    measureSubtree(rootNode, 0, P.accent);

    let maxRight = 0;
    let maxBottom = 0;
    const nodesFlat = [];
    const edges = [];

    function placeSubtree(node, x, yTop) {
      node.x = x;
      node.cy = yTop + node.subH / 2;
      node.y = node.cy - node.h / 2;
      maxRight = Math.max(maxRight, node.x + node.w);
      maxBottom = Math.max(maxBottom, node.y + node.h);
      nodesFlat.push(node);
      if (!node.children.length) return;
      let childrenTotal = 0;
      for (let i = 0; i < node.children.length; i += 1) childrenTotal += node.children[i].subH;
      childrenTotal += (node.children.length - 1) * gapY;
      let curY = node.cy - childrenTotal / 2;
      for (let i = 0; i < node.children.length; i += 1) {
        const ch = node.children[i];
        const cx = x + node.w + gapX;
        placeSubtree(ch, cx, curY);
        edges.push({ from: node, to: ch, color: ch.color });
        curY += ch.subH + gapY;
      }
    }
    placeSubtree(rootNode, 24, 24);

    const parts = [];
    for (let i = 0; i < edges.length; i += 1) {
      const e = edges[i];
      const x1 = e.from.x + e.from.w;
      const y1 = e.from.cy;
      const x2 = e.to.x;
      const y2 = e.to.cy;
      const mx = (x1 + x2) / 2;
      parts.push(`<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${mx.toFixed(1)} ${y1.toFixed(1)}, ${mx.toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${e.color}" stroke-width="1.8" stroke-opacity="0.85"/>`);
    }
    for (let i = 0; i < nodesFlat.length; i += 1) {
      const n = nodesFlat[i];
      const rx = n.shape === "rect" ? 4 : (n.shape === "circle" ? n.h / 2 : 10);
      const fill = n.depth === 0 ? P.surfaceAlt : P.surface;
      parts.push(`<rect x="${n.x.toFixed(1)}" y="${n.y.toFixed(1)}" width="${n.w.toFixed(1)}" height="${n.h.toFixed(1)}" rx="${rx.toFixed(1)}" fill="${fill}" stroke="${n.color}" stroke-width="${n.depth === 0 ? 2 : 1.4}"/>`);
      parts.push(U.svgText(n.x + n.w / 2, n.cy, n.label, { fontSize: 12, lineHeight: 16, fill: P.ink, weight: n.depth === 0 ? "650" : "500" }));
    }

    const totalW = Math.ceil(maxRight + 24);
    const totalH = Math.ceil(maxBottom + 24);
    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), "Mindmap diagram"), width: totalW, height: totalH };
  }

  function parseArrayBracket(raw) {
    return raw.split(",").map((s) => U.stripQuotes(s.trim())).filter(Boolean);
  }

  function parseXYChart(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    let title = "";
    let xLabels = [];
    let xTitle = "";
    let yTitle = "";
    let yMin = null;
    let yMax = null;
    const series = [];

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const tm = /^title\s+(.+)$/i.exec(line);
      if (tm) { title = U.stripQuotes(tm[1]); continue; }
      const xmCat = /^x-axis\s+(?:"([^"]+)"\s*)?\[([^\]]+)\]/i.exec(line);
      if (xmCat) {
        if (xmCat[1]) xTitle = xmCat[1];
        xLabels = parseArrayBracket(xmCat[2]);
        continue;
      }
      const xmRange = /^x-axis\s+(?:"([^"]+)"\s*)?(-?\d+(?:\.\d+)?)\s*-->\s*(-?\d+(?:\.\d+)?)/i.exec(line);
      if (xmRange) {
        if (xmRange[1]) xTitle = xmRange[1];
        const a = parseFloat(xmRange[2]);
        const b = parseFloat(xmRange[3]);
        const steps = 5;
        for (let k = 0; k <= steps; k += 1) xLabels.push(String(Math.round(a + ((b - a) * k) / steps)));
        continue;
      }
      const ym = /^y-axis\s+(?:"([^"]+)"\s*)?(?:(-?\d+(?:\.\d+)?)\s*-->\s*(-?\d+(?:\.\d+)?))?/i.exec(line);
      if (ym) {
        if (ym[1]) yTitle = ym[1];
        if (ym[2] != null && ym[3] != null) { yMin = parseFloat(ym[2]); yMax = parseFloat(ym[3]); }
        continue;
      }
      const sm = /^(bar|line)\s+\[([^\]]+)\]/i.exec(line);
      if (sm) {
        const vals = sm[2].split(",").map((v) => parseFloat(v.trim())).filter((n) => Number.isFinite(n));
        if (vals.length) series.push({ kind: sm[1].toLowerCase(), values: vals });
      }
    }

    if (!series.length) return { ok: false, reason: "No bar/line series found in xychart-beta" };
    const nCats = Math.max(xLabels.length, series.reduce((m, s) => Math.max(m, s.values.length), 0));
    if (!xLabels.length) {
      for (let i = 0; i < nCats; i += 1) xLabels.push(String(i + 1));
    }

    let minV = yMin !== null ? yMin : 0;
    let maxV = yMax !== null ? yMax : -Infinity;
    for (let s = 0; s < series.length; s += 1) {
      for (let k = 0; k < series[s].values.length; k += 1) {
        const v = series[s].values[k];
        if (yMin === null && v < minV) minV = v;
        if (yMax === null && v > maxV) maxV = v;
      }
    }
    if (maxV <= minV) maxV = minV + 10;

    const plotL = 68;
    const plotT = title ? 48 : 26;
    const plotW = Math.max(360, nCats * 56);
    const plotH = 220;
    const totalW = plotL + plotW + 32;
    const totalH = plotT + plotH + (xTitle ? 62 : 44);
    const toY = (v) => plotT + plotH - ((v - minV) / (maxV - minV)) * plotH;

    const parts = [];
    if (title) parts.push(U.svgText(totalW / 2, 22, [title], { fontSize: 14, fill: P.ink, weight: "650" }));
    parts.push(`<rect x="${plotL}" y="${plotT}" width="${plotW}" height="${plotH}" fill="rgba(255,255,255,0.015)" stroke="${P.border}" stroke-width="1"/>`);

    for (let t = 0; t <= 4; t += 1) {
      const val = minV + ((maxV - minV) * t) / 4;
      const gy = toY(val);
      parts.push(`<line x1="${plotL}" y1="${gy.toFixed(1)}" x2="${plotL + plotW}" y2="${gy.toFixed(1)}" stroke="${P.border}" stroke-width="1" stroke-dasharray="3 3"/>`);
      parts.push(U.svgText(plotL - 8, gy, [Number.isInteger(val) ? String(val) : val.toFixed(1)], { fontSize: 10.5, fill: P.inkMuted, anchor: "end", mono: true }));
    }
    if (yTitle) parts.push(U.svgText(16, plotT + plotH / 2, [yTitle], { fontSize: 11, fill: P.inkMuted }));

    const barSeries = series.filter((s) => s.kind === "bar");
    const slotW = plotW / Math.max(1, nCats);
    for (let i = 0; i < nCats; i += 1) {
      const cx = plotL + (i + 0.5) * slotW;
      parts.push(U.svgText(cx, plotT + plotH + 16, [xLabels[i] || ""], { fontSize: 11, fill: P.inkMuted }));
    }
    if (xTitle) parts.push(U.svgText(plotL + plotW / 2, plotT + plotH + 38, [xTitle], { fontSize: 11.5, fill: P.ink }));

    const barGroupW = slotW * 0.64;
    const singleBarW = Math.max(8, barGroupW / Math.max(1, barSeries.length));
    const baseZeroY = toY(Math.max(minV, Math.min(maxV, 0)));

    for (let b = 0; b < barSeries.length; b += 1) {
      const col = U.SERIES_COLORS[b % U.SERIES_COLORS.length];
      const vals = barSeries[b].values;
      for (let i = 0; i < vals.length; i += 1) {
        const bx = plotL + i * slotW + (slotW - barGroupW) / 2 + b * singleBarW + 1;
        const vy = toY(vals[i]);
        const ry = Math.min(vy, baseZeroY);
        const rh = Math.max(2, Math.abs(baseZeroY - vy));
        parts.push(`<rect x="${bx.toFixed(1)}" y="${ry.toFixed(1)}" width="${Math.max(4, singleBarW - 2).toFixed(1)}" height="${rh.toFixed(1)}" rx="3" fill="${col}" fill-opacity="0.86"/>`);
      }
    }

    const lineSeries = series.filter((s) => s.kind === "line");
    for (let l = 0; l < lineSeries.length; l += 1) {
      const col = U.SERIES_COLORS[(barSeries.length + l) % U.SERIES_COLORS.length];
      const vals = lineSeries[l].values;
      const pts = [];
      for (let i = 0; i < vals.length; i += 1) {
        const px = plotL + (i + 0.5) * slotW;
        const py = toY(vals[i]);
        pts.push([px, py]);
      }
      parts.push(`<polyline points="${pts.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ")}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>`);
      for (let i = 0; i < pts.length; i += 1) {
        parts.push(`<circle cx="${pts[i][0].toFixed(1)}" cy="${pts[i][1].toFixed(1)}" r="4" fill="${col}" stroke="${P.bg}" stroke-width="1.5"/>`);
      }
    }

    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), title || "XY Chart"), width: totalW, height: totalH };
  }

  function parseQuadrant(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    let title = "";
    let xLeft = "";
    let xRight = "";
    let yBottom = "";
    let yTop = "";
    const quads = { 1: "", 2: "", 3: "", 4: "" };
    const points = [];

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const tm = /^title\s+(.+)$/i.exec(line);
      if (tm) { title = U.stripQuotes(tm[1]); continue; }
      const xm = /^x-axis\s+(.+?)\s*-->\s*(.+)$/i.exec(line);
      if (xm) { xLeft = U.stripQuotes(xm[1]); xRight = U.stripQuotes(xm[2]); continue; }
      const ym = /^y-axis\s+(.+?)\s*-->\s*(.+)$/i.exec(line);
      if (ym) { yBottom = U.stripQuotes(ym[1]); yTop = U.stripQuotes(ym[2]); continue; }
      const qm = /^quadrant-([1-4])\s+(.+)$/i.exec(line);
      if (qm) { quads[Number(qm[1])] = U.stripQuotes(qm[2]); continue; }
      const pm = /^([^:]+):\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]/.exec(line);
      if (pm) {
        const px = Math.max(0, Math.min(1, parseFloat(pm[2])));
        const py = Math.max(0, Math.min(1, parseFloat(pm[3])));
        if (Number.isFinite(px) && Number.isFinite(py)) {
          points.push({ label: U.stripQuotes(pm[1]), x: px, y: py });
        }
      }
    }

    const size = 340;
    const left = 64;
    const top = title ? 52 : 28;
    const totalW = left + size + 44;
    const totalH = top + size + 56;
    const half = size / 2;
    const parts = [];
    if (title) parts.push(U.svgText(totalW / 2, 22, [title], { fontSize: 14, fill: P.ink, weight: "650" }));

    const qRects = [
      { n: 2, x: left, y: top, fill: "rgba(56,139,253,0.08)" },
      { n: 1, x: left + half, y: top, fill: "rgba(63,185,80,0.09)" },
      { n: 3, x: left, y: top + half, fill: "rgba(248,81,73,0.07)" },
      { n: 4, x: left + half, y: top + half, fill: "rgba(240,180,41,0.08)" },
    ];
    for (let i = 0; i < qRects.length; i += 1) {
      const q = qRects[i];
      parts.push(`<rect x="${q.x}" y="${q.y}" width="${half}" height="${half}" fill="${q.fill}" stroke="${P.border}" stroke-width="1"/>`);
      if (quads[q.n]) {
        parts.push(U.svgText(q.x + half / 2, q.y + 18, [quads[q.n]], { fontSize: 11, fill: P.inkMuted, weight: "600" }));
      }
    }
    if (xLeft) parts.push(U.svgText(left + 4, top + size + 18, [xLeft], { fontSize: 11, fill: P.inkMuted, anchor: "start" }));
    if (xRight) parts.push(U.svgText(left + size - 4, top + size + 18, [xRight], { fontSize: 11, fill: P.inkMuted, anchor: "end" }));
    if (yTop) parts.push(U.svgText(left - 8, top + 14, [yTop], { fontSize: 10.5, fill: P.inkMuted, anchor: "end" }));
    if (yBottom) parts.push(U.svgText(left - 8, top + size - 8, [yBottom], { fontSize: 10.5, fill: P.inkMuted, anchor: "end" }));

    for (let i = 0; i < points.length; i += 1) {
      const pt = points[i];
      const cx = left + pt.x * size;
      const cy = top + (1 - pt.y) * size;
      const col = U.SERIES_COLORS[i % U.SERIES_COLORS.length];
      parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="${P.bg}" stroke-width="1.5"/>`);
      const anchor = pt.x > 0.78 ? "end" : (pt.x < 0.22 ? "start" : "middle");
      const lx = anchor === "end" ? cx - 9 : (anchor === "start" ? cx + 9 : cx);
      const ly = cy + (pt.y > 0.88 ? 16 : -10);
      parts.push(U.svgText(lx, ly, [pt.label], { fontSize: 11, fill: P.ink, anchor }));
    }

    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), title || "Quadrant chart"), width: totalW, height: totalH };
  }

  M.register("pie", parsePie);
  M.register("mindmap", parseMindmap);
  M.register("xychart-beta", parseXYChart);
  M.register("quadrantChart", parseQuadrant);
})(typeof globalThis !== "undefined" ? globalThis : this);
