/* Parsers and SVG renderers for Mermaid gantt, timeline, and gitGraph diagrams. */
(function (root) {
  "use strict";
  const M = root.QWGMermaid;
  if (!M || !M._) return;
  const U = M._;
  const P = U.PALETTE;

  function parseGanttDateMs(str) {
    const m = /^(\d{4})-(\d{1,2})-(\d{1,2})$/.exec(String(str || "").trim());
    if (!m) return null;
    return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  }

  function parseGanttDurationMs(str) {
    const m = /^(\d+(?:\.\d+)?)\s*(d|h|w|m)$/i.exec(String(str || "").trim());
    if (!m) return null;
    const val = parseFloat(m[1]);
    const unit = m[2].toLowerCase();
    const day = 86400000;
    if (unit === "d") return val * day;
    if (unit === "w") return val * 7 * day;
    if (unit === "h") return val * 3600000;
    if (unit === "m") return val * 60000;
    return null;
  }

  function formatShortDate(ms) {
    const d = new Date(ms);
    const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(d.getUTCDate()).padStart(2, "0");
    return `${mm}-${dd}`;
  }

  function parseGantt(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    let title = "";
    let curSection = "Tasks";
    const tasks = [];
    const byId = Object.create(null);
    let lastEndMs = Date.UTC(2026, 0, 1);

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line || /^(?:dateFormat|axisFormat|excludes|includes|tickInterval|todayMarker|weekday|click|accTitle)/i.test(line)) continue;
      const tm = /^title\s+(.+)$/i.exec(line);
      if (tm) { title = U.stripQuotes(tm[1]); continue; }
      const sm = /^section\s+(.+)$/i.exec(line);
      if (sm) { curSection = U.stripQuotes(sm[1]); continue; }

      const colon = line.indexOf(":");
      if (colon === -1) continue;
      const label = line.slice(0, colon).trim();
      const parts = line.slice(colon + 1).split(",").map((p) => p.trim()).filter(Boolean);
      const tags = new Set();
      let id = null;
      let startMs = null;
      let endMs = null;
      let durMs = null;
      let afterIds = [];

      for (let k = 0; k < parts.length; k += 1) {
        const p = parts[k];
        const low = p.toLowerCase();
        if (low === "done" || low === "active" || low === "crit" || low === "milestone") {
          tags.add(low);
        } else if (low.startsWith("after ")) {
          afterIds = p.slice(6).trim().split(/\s+/).filter(Boolean);
        } else if (parseGanttDateMs(p) !== null) {
          const d = parseGanttDateMs(p);
          if (startMs === null) startMs = d;
          else endMs = d;
        } else if (parseGanttDurationMs(p) !== null) {
          durMs = parseGanttDurationMs(p);
        } else if (!id && /^[A-Za-z0-9_.-]+$/.test(p)) {
          id = p;
        }
      }

      if (startMs === null && afterIds.length) {
        let maxAfter = 0;
        for (let a = 0; a < afterIds.length; a += 1) {
          if (byId[afterIds[a]]) maxAfter = Math.max(maxAfter, byId[afterIds[a]].endMs);
        }
        startMs = maxAfter || lastEndMs;
      }
      if (startMs === null) startMs = lastEndMs;
      if (endMs === null) endMs = startMs + (durMs !== null ? durMs : (tags.has("milestone") ? 0 : 86400000));
      if (endMs < startMs) endMs = startMs + 86400000;
      lastEndMs = endMs;

      const tObj = {
        id: id || ("task_" + tasks.length),
        label,
        section: curSection,
        tags,
        startMs,
        endMs,
      };
      tasks.push(tObj);
      if (id) byId[id] = tObj;
    }

    if (!tasks.length) return { ok: false, reason: "No tasks found in gantt diagram" };

    let minMs = Infinity;
    let maxMs = -Infinity;
    for (let i = 0; i < tasks.length; i += 1) {
      minMs = Math.min(minMs, tasks[i].startMs);
      maxMs = Math.max(maxMs, tasks[i].endMs);
    }
    if (maxMs <= minMs) maxMs = minMs + 86400000 * 5;

    const labelColW = Math.min(220, Math.max(120, tasks.reduce((m, t) => Math.max(m, U.measureText(t.label, 11.5, false) + 24), 120)));
    const chartW = 460;
    const padX = 24;
    const totalW = padX * 2 + labelColW + chartW;
    const topY = title ? 48 : 24;
    const axisH = 26;
    const rowH = 30;
    const totalH = topY + axisH + tasks.length * rowH + 22;

    const spanMs = maxMs - minMs;
    const toX = (ms) => padX + labelColW + ((ms - minMs) / spanMs) * chartW;
    const parts = [];
    if (title) {
      parts.push(U.svgText(totalW / 2, 22, [title], { fontSize: 14, fill: P.ink, weight: "650" }));
    }

    // Time grid & ticks
    const tickCount = 5;
    for (let t = 0; t <= tickCount; t += 1) {
      const ms = minMs + (spanMs * t) / tickCount;
      const tx = toX(ms);
      parts.push(`<line x1="${tx.toFixed(1)}" y1="${topY}" x2="${tx.toFixed(1)}" y2="${(totalH - 16).toFixed(1)}" stroke="${P.border}" stroke-width="1" stroke-dasharray="3 3"/>`);
      parts.push(U.svgText(tx, topY + 12, [formatShortDate(ms)], { fontSize: 10.5, fill: P.inkMuted, mono: true }));
    }

    // Group sections subtly
    const secColors = {};
    let secIdx = 0;
    for (let i = 0; i < tasks.length; i += 1) {
      const task = tasks[i];
      if (!secColors[task.section]) {
        secColors[task.section] = U.SERIES_COLORS[secIdx % U.SERIES_COLORS.length];
        secIdx += 1;
      }
      const ry = topY + axisH + i * rowH;
      if (i % 2 === 0) {
        parts.push(`<rect x="${padX}" y="${ry}" width="${(labelColW + chartW).toFixed(1)}" height="${rowH}" fill="rgba(255,255,255,0.02)"/>`);
      }
      parts.push(U.svgText(padX + 6, ry + rowH / 2, [task.label], { fontSize: 11.5, fill: P.ink, anchor: "start" }));
      const bx = toX(task.startMs);
      const bw = Math.max(8, toX(task.endMs) - bx);
      const isCrit = task.tags.has("crit");
      const isDone = task.tags.has("done");
      const isActive = task.tags.has("active");
      const fill = isCrit ? P.rose : (isDone ? P.inkDim : (isActive ? P.accent : secColors[task.section]));
      if (task.tags.has("milestone")) {
        const my = ry + rowH / 2;
        parts.push(`<polygon points="${bx.toFixed(1)},${(my - 7).toFixed(1)} ${(bx + 7).toFixed(1)},${my.toFixed(1)} ${bx.toFixed(1)},${(my + 7).toFixed(1)} ${(bx - 7).toFixed(1)},${my.toFixed(1)}" fill="${P.amber}" stroke="${P.ink}" stroke-width="1"/>`);
      } else {
        parts.push(`<rect x="${bx.toFixed(1)}" y="${(ry + 6).toFixed(1)}" width="${bw.toFixed(1)}" height="${rowH - 12}" rx="4" fill="${fill}" fill-opacity="0.86" stroke="${P.borderStrong}" stroke-width="0.8"/>`);
      }
    }

    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), title || "Gantt chart"), width: totalW, height: totalH };
  }

  function parseTimeline(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    let title = "";
    let curSection = "";
    const periods = [];
    let curPeriod = null;

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const tm = /^title\s+(.+)$/i.exec(line);
      if (tm) { title = U.stripQuotes(tm[1]); continue; }
      const sm = /^section\s+(.+)$/i.exec(line);
      if (sm) { curSection = U.stripQuotes(sm[1]); continue; }
      if (line.startsWith(":") && curPeriod) {
        line.slice(1).split(":").map((s) => s.trim()).filter(Boolean).forEach((ev) => curPeriod.events.push(ev));
        continue;
      }
      const segs = line.split(":").map((s) => s.trim());
      if (segs[0]) {
        curPeriod = { period: segs[0], section: curSection, events: segs.slice(1).filter(Boolean) };
        periods.push(curPeriod);
      }
    }

    if (!periods.length) return { ok: false, reason: "No timeline entries found" };

    const colW = 148;
    const colGap = 18;
    const padX = 28;
    const topY = title ? 56 : 28;
    const spineY = topY + 48;
    let maxEvs = 1;
    for (let i = 0; i < periods.length; i += 1) {
      if (periods[i].events.length > maxEvs) maxEvs = periods[i].events.length;
    }
    const cardH = 44;
    const cardGap = 10;
    const totalW = padX * 2 + periods.length * colW + Math.max(0, periods.length - 1) * colGap;
    const totalH = spineY + 32 + maxEvs * (cardH + cardGap) + 18;

    const parts = [];
    if (title) parts.push(U.svgText(totalW / 2, 24, [title], { fontSize: 14, fill: P.ink, weight: "650" }));
    const xStart = padX + colW / 2;
    const xEnd = padX + (periods.length - 1) * (colW + colGap) + colW / 2;
    parts.push(`<line x1="${xStart.toFixed(1)}" y1="${spineY}" x2="${xEnd.toFixed(1)}" y2="${spineY}" stroke="${P.accent}" stroke-width="2.5"/>`);

    for (let i = 0; i < periods.length; i += 1) {
      const p = periods[i];
      const cx = padX + i * (colW + colGap) + colW / 2;
      const x0 = cx - colW / 2;
      const accent = U.SERIES_COLORS[i % U.SERIES_COLORS.length];
      if (p.section && (i === 0 || periods[i - 1].section !== p.section)) {
        parts.push(U.svgText(x0 + 4, topY + 8, [p.section], { fontSize: 10.5, fill: accent, anchor: "start", weight: "600" }));
      }
      parts.push(`<rect x="${(x0 + 8).toFixed(1)}" y="${(spineY - 32).toFixed(1)}" width="${colW - 16}" height="24" rx="5" fill="${P.surfaceAlt}" stroke="${accent}" stroke-width="1.2"/>`);
      parts.push(U.svgText(cx, spineY - 20, U.wrapLine(p.period, colW - 28, 11.5).slice(0, 1), { fontSize: 11.5, fill: P.ink, weight: "600" }));
      parts.push(`<circle cx="${cx.toFixed(1)}" cy="${spineY}" r="5.5" fill="${accent}" stroke="${P.bg}" stroke-width="2"/>`);

      for (let e = 0; e < p.events.length; e += 1) {
        const ey = spineY + 22 + e * (cardH + cardGap);
        parts.push(`<line x1="${cx.toFixed(1)}" y1="${e === 0 ? spineY + 6 : ey - cardGap}" x2="${cx.toFixed(1)}" y2="${ey}" stroke="${P.borderStrong}" stroke-width="1.2"/>`);
        parts.push(`<rect x="${x0.toFixed(1)}" y="${ey}" width="${colW}" height="${cardH}" rx="6" fill="${P.surface}" stroke="${P.border}" stroke-width="1.2"/>`);
        const wrapped = U.wrapLine(p.events[e], colW - 18, 11).slice(0, 2);
        parts.push(U.svgText(cx, ey + cardH / 2, wrapped, { fontSize: 11, lineHeight: 14, fill: P.inkMuted }));
      }
    }
    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), title || "Timeline diagram"), width: totalW, height: totalH };
  }

  function parseGitGraph(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    const branches = { main: { name: "main", lane: 0, head: null, color: U.SERIES_COLORS[0] } };
    const branchOrder = ["main"];
    let curBranch = "main";
    const commits = [];
    const byId = Object.create(null);

    function addCommit(spec) {
      const idx = commits.length;
      const b = branches[curBranch];
      const id = spec.id || ("c" + (idx + 1));
      const parents = [];
      if (b.head) parents.push(b.head);
      if (spec.mergeFrom && branches[spec.mergeFrom] && branches[spec.mergeFrom].head) {
        parents.push(branches[spec.mergeFrom].head);
      }
      const c = {
        idx,
        id,
        branch: curBranch,
        lane: b.lane,
        color: b.color,
        parents,
        tag: spec.tag || "",
        type: (spec.type || "NORMAL").toUpperCase(),
      };
      commits.push(c);
      byId[id] = c;
      b.head = id;
    }

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const brM = /^branch\s+([A-Za-z0-9_./-]+)$/i.exec(line);
      if (brM) {
        const name = brM[1];
        if (!branches[name]) {
          const lane = branchOrder.length;
          branches[name] = { name, lane, head: branches[curBranch].head, color: U.SERIES_COLORS[lane % U.SERIES_COLORS.length] };
          branchOrder.push(name);
        }
        curBranch = name;
        continue;
      }
      const coM = /^(?:checkout|switch)\s+([A-Za-z0-9_./-]+)$/i.exec(line);
      if (coM) {
        if (branches[coM[1]]) curBranch = coM[1];
        continue;
      }
      const mgM = /^merge\s+([A-Za-z0-9_./-]+)(.*)$/i.exec(line);
      if (mgM && branches[mgM[1]]) {
        const idM = /id:\s*"([^"]+)"/.exec(mgM[2] || "");
        const tagM = /tag:\s*"([^"]+)"/.exec(mgM[2] || "");
        addCommit({ id: idM ? idM[1] : undefined, tag: tagM ? tagM[1] : undefined, mergeFrom: mgM[1] });
        continue;
      }
      const cpM = /^cherry-pick\s+id:\s*"([^"]+)"/i.exec(line);
      if (cpM) {
        addCommit({ id: cpM[1] + "*", tag: "cherry-pick" });
        continue;
      }
      if (/^commit\b/i.test(line)) {
        const idM = /id:\s*"([^"]+)"/.exec(line);
        const tagM = /tag:\s*"([^"]+)"/.exec(line);
        const typeM = /type:\s*(NORMAL|REVERSE|HIGHLIGHT)/i.exec(line);
        addCommit({ id: idM ? idM[1] : undefined, tag: tagM ? tagM[1] : undefined, type: typeM ? typeM[1] : "NORMAL" });
      }
    }

    if (!commits.length) return { ok: false, reason: "No commits found in gitGraph" };

    const labelColW = Math.max(90, branchOrder.reduce((m, n) => Math.max(m, U.measureText(n, 11.5, true) + 28), 90));
    const stepX = 68;
    const laneH = 44;
    const padY = 34;
    const totalW = labelColW + commits.length * stepX + 36;
    const totalH = padY * 2 + branchOrder.length * laneH + 20;
    const cxOf = (idx) => labelColW + 24 + idx * stepX;
    const cyOf = (lane) => padY + lane * laneH;

    const parts = [];
    for (let i = 0; i < branchOrder.length; i += 1) {
      const b = branches[branchOrder[i]];
      const y = cyOf(b.lane);
      parts.push(`<line x1="${labelColW - 10}" y1="${y}" x2="${(totalW - 20).toFixed(1)}" y2="${y}" stroke="${b.color}" stroke-opacity="0.22" stroke-width="1.5" stroke-dasharray="4 4"/>`);
      parts.push(`<rect x="14" y="${y - 11}" width="${labelColW - 28}" height="22" rx="11" fill="${P.surfaceAlt}" stroke="${b.color}" stroke-width="1.2"/>`);
      parts.push(U.svgText(14 + (labelColW - 28) / 2, y, [b.name], { fontSize: 11, fill: b.color, mono: true, weight: "600" }));
    }

    for (let i = 0; i < commits.length; i += 1) {
      const c = commits[i];
      const x2 = cxOf(c.idx);
      const y2 = cyOf(c.lane);
      for (let p = 0; p < c.parents.length; p += 1) {
        const par = byId[c.parents[p]];
        if (!par) continue;
        const x1 = cxOf(par.idx);
        const y1 = cyOf(par.lane);
        const mx = (x1 + x2) / 2;
        const stroke = p === 1 ? par.color : c.color;
        parts.push(`<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-width="2.2"/>`);
      }
    }

    for (let i = 0; i < commits.length; i += 1) {
      const c = commits[i];
      const cx = cxOf(c.idx);
      const cy = cyOf(c.lane);
      if (c.type === "HIGHLIGHT") {
        parts.push(`<rect x="${cx - 8}" y="${cy - 8}" width="16" height="16" rx="3" fill="${c.color}" stroke="${P.ink}" stroke-width="1.8"/>`);
      } else if (c.type === "REVERSE") {
        parts.push(`<circle cx="${cx}" cy="${cy}" r="8" fill="${P.bg}" stroke="${c.color}" stroke-width="2.5"/>`);
      } else {
        parts.push(`<circle cx="${cx}" cy="${cy}" r="7" fill="${c.color}" stroke="${P.bg}" stroke-width="2"/>`);
      }
      parts.push(U.svgText(cx, cy + 19, [c.id], { fontSize: 10, fill: P.inkMuted, mono: true }));
      if (c.tag) {
        const tw = U.measureText(c.tag, 10, true) + 12;
        parts.push(`<rect x="${(cx - tw / 2).toFixed(1)}" y="${cy - 28}" width="${tw.toFixed(1)}" height="16" rx="4" fill="${P.surfaceAlt}" stroke="${P.amber}" stroke-width="1"/>`);
        parts.push(U.svgText(cx, cy - 20, [c.tag], { fontSize: 10, fill: P.amber, mono: true }));
      }
    }
    return { ok: true, svg: U.wrapSvg(totalW, totalH, parts.join(""), "Git graph"), width: totalW, height: totalH };
  }

  M.register("gantt", parseGantt);
  M.register("timeline", parseTimeline);
  M.register("gitGraph", parseGitGraph);
})(typeof globalThis !== "undefined" ? globalThis : this);
