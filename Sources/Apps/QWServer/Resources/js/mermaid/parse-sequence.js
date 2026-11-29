/* Parser and lifeline SVG renderer for Mermaid sequenceDiagram. */
(function (root) {
  "use strict";
  const M = root.QWGMermaid;
  if (!M || !M._) return;
  const U = M._;
  const P = U.PALETTE;

  function parseSequence(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }

    const parts = [];
    const partById = Object.create(null);
    const events = [];
    const openFragments = [];
    const activeStacks = Object.create(null);
    let autonumber = false;
    let seqNum = 0;

    function ensurePart(id, label, isActor) {
      const key = String(id || "").trim();
      if (!key) return null;
      if (!partById[key]) {
        const p = {
          id: key,
          label: label ? U.normalizeLabel(label) : [key],
          isActor: Boolean(isActor),
          index: parts.length,
        };
        partById[key] = p;
        parts.push(p);
        activeStacks[key] = [];
      } else {
        if (label) partById[key].label = U.normalizeLabel(label);
        if (isActor) partById[key].isActor = true;
      }
      return partById[key];
    }

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line || /^(?:box|link|links|properties|details|accTitle)/i.test(line)) continue;
      if (/^autonumber$/i.test(line)) { autonumber = true; continue; }
      const partM = /^(?:create\s+)?(participant|actor)\s+([A-Za-z0-9_.-]+)(?:\s+as\s+(.+))?$/i.exec(line);
      if (partM) {
        ensurePart(partM[2], partM[3] || partM[2], partM[1].toLowerCase() === "actor");
        continue;
      }
      const actM = /^(activate|deactivate)\s+([A-Za-z0-9_.-]+)$/i.exec(line);
      if (actM) {
        const pid = ensurePart(actM[2]).id;
        events.push({ type: actM[1].toLowerCase(), participant: pid });
        continue;
      }
      const noteM = /^Note\s+(left of|right of|over)\s+([A-Za-z0-9_.,\s-]+?)\s*:\s*(.+)$/i.exec(line);
      if (noteM) {
        const targets = noteM[2].split(",").map((s) => ensurePart(s.trim())).filter(Boolean).map((p) => p.id);
        if (targets.length) {
          events.push({ type: "note", pos: noteM[1].toLowerCase(), targets, lines: U.normalizeLabel(noteM[3]) });
        }
        continue;
      }
      const fragStartM = /^(loop|alt|opt|par|critical|break|rect)\s*(.*)$/i.exec(line);
      if (fragStartM) {
        const frag = {
          kind: fragStartM[1].toLowerCase(),
          label: fragStartM[2].trim(),
          startRow: events.length,
          dividers: [],
          endRow: events.length,
          depth: openFragments.length,
        };
        openFragments.push(frag);
        events.push({ type: "frag_open", frag });
        continue;
      }
      const fragElseM = /^(else|and|option)\s*(.*)$/i.exec(line);
      if (fragElseM && openFragments.length) {
        const top = openFragments[openFragments.length - 1];
        top.dividers.push({ row: events.length, label: fragElseM[2].trim() });
        events.push({ type: "frag_div", frag: top, label: fragElseM[2].trim() });
        continue;
      }
      if (/^end$/i.test(line)) {
        if (openFragments.length) {
          const done = openFragments.pop();
          done.endRow = events.length;
          events.push({ type: "frag_close", frag: done });
        }
        continue;
      }
      const msgM = /^([A-Za-z0-9_.]+(?:-[A-Za-z0-9_.]+)*)\s*(-->>|->>|-->|->|--x|-x|--\)|-\))([+-])?\s*([A-Za-z0-9_.]+(?:-[A-Za-z0-9_.]+)*)\s*:\s*(.*)$/.exec(line);
      if (msgM) {
        const from = ensurePart(msgM[1]).id;
        const to = ensurePart(msgM[4]).id;
        const arrow = msgM[2];
        const actMod = msgM[3] || "";
        const msgLines = U.normalizeLabel(msgM[5] || "");
        seqNum += 1;
        if (autonumber && msgLines.length) msgLines[0] = `${seqNum}. ${msgLines[0]}`;
        events.push({
          type: "msg",
          from,
          to,
          dotted: arrow.startsWith("--"),
          head: arrow.endsWith("x") ? "cross" : (arrow.endsWith(")") ? "open" : (arrow.endsWith(">>") ? "arrow" : "open")),
          actMod,
          lines: msgLines,
        });
      }
    }

    if (!parts.length) return { ok: false, reason: "No participants found in sequenceDiagram" };
    while (openFragments.length) {
      const rem = openFragments.pop();
      rem.endRow = events.length;
      events.push({ type: "frag_close", frag: rem });
    }

    // Compute participant widths and inter-column spacings
    const partWidths = parts.map((p) => {
      const m = U.measureLines(p.label, 12.5, 17, false);
      return Math.max(88, m.width + 26);
    });
    const colGaps = Array(Math.max(0, parts.length - 1)).fill(48);
    for (let i = 0; i < events.length; i += 1) {
      const ev = events[i];
      if (ev.type === "msg" && ev.from !== ev.to) {
        const idxA = partById[ev.from].index;
        const idxB = partById[ev.to].index;
        const lo = Math.min(idxA, idxB);
        const hi = Math.max(idxA, idxB);
        const m = U.measureLines(ev.lines, 11.5, 16, false);
        const needed = m.width + 44;
        const spanCount = hi - lo;
        const perGap = Math.ceil((needed - partWidths[lo] / 2 - partWidths[hi] / 2) / spanCount);
        for (let g = lo; g < hi; g += 1) {
          if (perGap > colGaps[g]) colGaps[g] = perGap;
        }
      }
    }

    const padX = 32;
    const partX = [];
    let curX = padX;
    for (let i = 0; i < parts.length; i += 1) {
      const cx = curX + partWidths[i] / 2;
      partX.push(cx);
      curX += partWidths[i] + (i < colGaps.length ? colGaps[i] : 0);
    }
    const rightBound = curX + padX;

    const headerH = 44;
    let curY = 26 + headerH + 22;
    const rowY = [];
    const activations = [];
    const completedFrags = [];
    const seenFrags = new Set();

    for (let i = 0; i < events.length; i += 1) {
      const ev = events[i];
      rowY[i] = curY;
      if (ev.type === "activate") {
        activeStacks[ev.participant].push(curY);
        curY += 10;
      } else if (ev.type === "deactivate") {
        const st = activeStacks[ev.participant];
        if (st && st.length) {
          const y0 = st.pop();
          activations.push({ pid: ev.participant, y0, y1: Math.max(y0 + 18, curY), depth: st.length });
        }
        curY += 10;
      } else if (ev.type === "frag_open") {
        ev.frag.y0 = curY - 12;
        if (!seenFrags.has(ev.frag)) { seenFrags.add(ev.frag); completedFrags.push(ev.frag); }
        curY += 28;
      } else if (ev.type === "frag_div") {
        ev.y = curY - 8;
        curY += 24;
      } else if (ev.type === "frag_close") {
        ev.frag.y1 = curY + 8;
        curY += 20;
      } else if (ev.type === "note") {
        const m = U.measureLines(ev.lines, 11.5, 16, false);
        ev.h = Math.max(30, m.height + 14);
        ev.w = Math.max(88, m.width + 20);
        curY += ev.h + 16;
      } else if (ev.type === "msg") {
        const m = U.measureLines(ev.lines, 11.5, 16, false);
        const isSelf = ev.from === ev.to;
        const msgH = Math.max(26, m.height + (isSelf ? 32 : 18));
        if (ev.actMod === "+") activeStacks[ev.to].push(curY + m.height + 6);
        if (ev.actMod === "-") {
          const st = activeStacks[ev.from];
          if (st && st.length) {
            const y0 = st.pop();
            activations.push({ pid: ev.from, y0, y1: Math.max(y0 + 18, curY + m.height + 6), depth: st.length });
          }
        }
        ev.arrowY = curY + m.height + 6;
        curY += msgH + 14;
      }
    }

    Object.keys(activeStacks).forEach((pid) => {
      while (activeStacks[pid].length) {
        const y0 = activeStacks[pid].pop();
        activations.push({ pid, y0, y1: Math.max(y0 + 20, curY - 6), depth: activeStacks[pid].length });
      }
    });

    const bottomBoxY = curY + 12;
    const totalH = bottomBoxY + headerH + 24;
    const mkArrow = U.nextId("seq-arr");
    const mkOpen = U.nextId("seq-open");
    const mkCross = U.nextId("seq-cross");

    const defs = `<defs>` +
      `<marker id="${mkArrow}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="${P.edge}"/></marker>` +
      `<marker id="${mkOpen}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto"><path d="M 1.5 1.5 L 8.5 5 L 1.5 8.5" fill="none" stroke="${P.edge}" stroke-width="1.6" stroke-linecap="round"/></marker>` +
      `<marker id="${mkCross}" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 2 2 L 8 8 M 8 2 L 2 8" stroke="${P.rose}" stroke-width="1.7" stroke-linecap="round"/></marker>` +
      `</defs>`;

    const lifelines = parts.map((p, idx) =>
      `<line x1="${partX[idx].toFixed(1)}" y1="${(26 + headerH).toFixed(1)}" x2="${partX[idx].toFixed(1)}" y2="${bottomBoxY.toFixed(1)}" stroke="${P.borderStrong}" stroke-width="1.2" stroke-dasharray="5 4"/>`
    ).join("");

    const fragSvg = completedFrags.map((f) => {
      const inset = f.depth * 8;
      const fx = 18 + inset;
      const fw = Math.max(120, rightBound - 36 - inset * 2);
      const fh = Math.max(36, (f.y1 || curY) - (f.y0 || 80));
      const badgeText = f.kind.toUpperCase();
      const bw = U.measureText(badgeText, 10.5, true) + 18;
      let out = `<g class="qwg-mmd-fragment"><rect x="${fx.toFixed(1)}" y="${f.y0.toFixed(1)}" width="${fw.toFixed(1)}" height="${fh.toFixed(1)}" rx="5" fill="rgba(56,139,253,0.04)" stroke="${P.clusterBorder}" stroke-width="1.2"/>`;
      out += `<path d="M ${fx.toFixed(1)} ${f.y0.toFixed(1)} h ${bw.toFixed(1)} v 14 l -6 6 h ${(-(bw - 6)).toFixed(1)} Z" fill="${P.surfaceAlt}" stroke="${P.clusterBorder}" stroke-width="1"/>`;
      out += U.svgText(fx + bw / 2, f.y0 + 10, [badgeText], { fontSize: 10.5, fill: P.cyan, weight: "650", mono: true });
      if (f.label) {
        out += U.svgText(fx + bw + 10, f.y0 + 10, [`[${f.label}]`], { fontSize: 11, fill: P.inkMuted, anchor: "start" });
      }
      for (let d = 0; d < f.dividers.length; d += 1) {
        const div = f.dividers[d];
        const dy = rowY[div.row] - 8;
        out += `<line x1="${fx.toFixed(1)}" y1="${dy.toFixed(1)}" x2="${(fx + fw).toFixed(1)}" y2="${dy.toFixed(1)}" stroke="${P.clusterBorder}" stroke-width="1" stroke-dasharray="4 3"/>`;
        if (div.label) {
          out += U.svgText(fx + 10, dy + 12, [`[${div.label}]`], { fontSize: 11, fill: P.inkMuted, anchor: "start" });
        }
      }
      out += `</g>`;
      return out;
    }).join("");

    const actSvg = activations.map((a) => {
      const cx = partX[partById[a.pid].index] + a.depth * 4;
      return `<rect x="${(cx - 5).toFixed(1)}" y="${a.y0.toFixed(1)}" width="10" height="${(a.y1 - a.y0).toFixed(1)}" rx="2" fill="${P.accent}" fill-opacity="0.28" stroke="${P.accent}" stroke-width="1.2"/>`;
    }).join("");

    let maxVisualRight = rightBound;
    const eventSvg = events.map((ev, idx) => {
      if (ev.type === "msg") {
        const x1 = partX[partById[ev.from].index];
        const x2 = partX[partById[ev.to].index];
        const y = ev.arrowY;
        const dash = ev.dotted ? ' stroke-dasharray="5 4"' : "";
        const mRef = ev.head === "cross" ? mkCross : (ev.head === "open" ? mkOpen : mkArrow);
        if (ev.from === ev.to) {
          const loopW = 38;
          maxVisualRight = Math.max(maxVisualRight, x1 + loopW + 140);
          const d = `M ${x1.toFixed(1)} ${(y - 12).toFixed(1)} h ${loopW} v 22 h ${(-loopW).toFixed(1)}`;
          return `<g><path d="${d}" fill="none" stroke="${P.edge}" stroke-width="1.5"${dash} marker-end="url(#${mRef})"/>` +
            U.svgText(x1 + loopW + 8, y - 2, ev.lines, { fontSize: 11.5, lineHeight: 16, fill: P.ink, anchor: "start" }) + `</g>`;
        }
        const midX = (x1 + x2) / 2;
        const textY = rowY[idx] + 2;
        return `<g><line x1="${x1.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${P.edge}" stroke-width="1.5"${dash} marker-end="url(#${mRef})"/>` +
          U.svgText(midX, textY, ev.lines, { fontSize: 11.5, lineHeight: 16, fill: P.ink, baseline: "top" }) + `</g>`;
      }
      if (ev.type === "note") {
        const xs = ev.targets.map((pid) => partX[partById[pid].index]);
        let nx = xs[0];
        if (ev.pos === "left of") nx = xs[0] - ev.w - 16;
        else if (ev.pos === "right of") nx = xs[0] + 16;
        else {
          const minT = Math.min(...xs);
          const maxT = Math.max(...xs);
          nx = (minT + maxT) / 2 - ev.w / 2;
        }
        nx = Math.max(12, nx);
        maxVisualRight = Math.max(maxVisualRight, nx + ev.w + 20);
        const ny = rowY[idx];
        return `<g class="qwg-mmd-note"><rect x="${nx.toFixed(1)}" y="${ny.toFixed(1)}" width="${ev.w.toFixed(1)}" height="${ev.h.toFixed(1)}" rx="5" fill="${P.surfaceAlt}" stroke="${P.amber}" stroke-opacity="0.7" stroke-width="1.2"/>` +
          U.svgText(nx + ev.w / 2, ny + ev.h / 2, ev.lines, { fontSize: 11.5, lineHeight: 16, fill: P.ink }) + `</g>`;
      }
      return "";
    }).join("");

    function drawParticipantBox(p, idx, topY) {
      const cx = partX[idx];
      const w = partWidths[idx];
      if (p.isActor) {
        const headY = topY + 8;
        return `<g><circle cx="${cx.toFixed(1)}" cy="${headY.toFixed(1)}" r="6" fill="${P.surface}" stroke="${P.cyan}" stroke-width="1.5"/>` +
          `<path d="M ${cx.toFixed(1)} ${(headY + 6).toFixed(1)} v 10 M ${(cx - 8).toFixed(1)} ${(headY + 10).toFixed(1)} h 16 M ${cx.toFixed(1)} ${(headY + 16).toFixed(1)} l -6 7 M ${cx.toFixed(1)} ${(headY + 16).toFixed(1)} l 6 7" stroke="${P.cyan}" stroke-width="1.5" stroke-linecap="round"/>` +
          U.svgText(cx, topY + 37, p.label, { fontSize: 12, lineHeight: 15, fill: P.ink, weight: "600" }) + `</g>`;
      }
      return `<g><rect x="${(cx - w / 2).toFixed(1)}" y="${topY.toFixed(1)}" width="${w.toFixed(1)}" height="${headerH}" rx="6" fill="${P.surface}" stroke="${P.borderStrong}" stroke-width="1.5"/>` +
        U.svgText(cx, topY + headerH / 2, p.label, { fontSize: 12.5, lineHeight: 17, fill: P.ink, weight: "600" }) + `</g>`;
    }

    const heads = parts.map((p, i) => drawParticipantBox(p, i, 26) + drawParticipantBox(p, i, bottomBoxY)).join("");
    const totalW = Math.ceil(maxVisualRight);
    const body = defs + lifelines + fragSvg + actSvg + eventSvg + heads;
    return { ok: true, svg: U.wrapSvg(totalW, totalH, body, "Sequence diagram"), width: totalW, height: totalH };
  }

  M.register("sequenceDiagram", parseSequence);
})(typeof globalThis !== "undefined" ? globalThis : this);
