/* Shared Sugiyama layered DAG + compound cluster layout and SVG renderer. */
(function (root) {
  "use strict";
  const M = root.QWGMermaid;
  if (!M || !M._) return;
  const U = M._;
  const P = U.PALETTE;

  function computeNodeGeometry(node) {
    const padX = 16;
    const padY = 10;
    if (node.shape === "startEnd") {
      node.w = 24;
      node.h = 24;
      return;
    }
    if (node.shape === "forkBar") {
      node.w = 96;
      node.h = 10;
      return;
    }
    if (node.shape === "compartment" && Array.isArray(node.compartments)) {
      const secs = node.compartments;
      let maxW = 90;
      let totalH = 0;
      for (let i = 0; i < secs.length; i += 1) {
        const sec = secs[i];
        const fs = i === 0 ? 12.5 : 11.5;
        const lh = i === 0 ? 17 : 16;
        const m = U.measureLines(sec.lines, fs, lh, i > 0);
        sec.height = Math.max(22, m.height + 12);
        sec.fontSize = fs;
        sec.lineHeight = lh;
        if (m.width + 26 > maxW) maxW = m.width + 26;
        totalH += sec.height;
      }
      node.w = Math.max(110, maxW);
      node.h = Math.max(40, totalH);
      return;
    }
    const lines = node.lines && node.lines.length ? node.lines : [node.id];
    const m = U.measureLines(lines, 12.5, 17, false);
    let w = Math.max(56, m.width + padX * 2);
    let h = Math.max(36, m.height + padY * 2);
    if (node.shape === "diamond") {
      const side = Math.max(w * 1.32, h * 1.55);
      w = Math.ceil(side);
      h = Math.ceil(Math.max(48, side * 0.68));
    } else if (node.shape === "circle" || node.shape === "doublecircle") {
      const d = Math.ceil(Math.max(w, h) + (node.shape === "doublecircle" ? 16 : 8));
      w = d;
      h = d;
    } else if (node.shape === "hexagon" || node.shape === "parallelogram" || node.shape === "parallelogram_alt" || node.shape === "trapezoid" || node.shape === "trapezoid_alt") {
      w += 22;
    } else if (node.shape === "cylinder") {
      h += 14;
    }
    node.w = w;
    node.h = h;
  }

  function findBackEdges(nodeIds, edges) {
    const adj = Object.create(null);
    for (let i = 0; i < nodeIds.length; i += 1) adj[nodeIds[i]] = [];
    for (let i = 0; i < edges.length; i += 1) {
      const e = edges[i];
      if (e.from !== e.to && adj[e.from]) adj[e.from].push(i);
    }
    const state = Object.create(null); // 1 = visiting, 2 = done
    const backSet = new Set();
    function dfs(u) {
      state[u] = 1;
      const list = adj[u] || [];
      for (let k = 0; k < list.length; k += 1) {
        const idx = list[k];
        const v = edges[idx].to;
        if (state[v] === 1) {
          backSet.add(idx);
        } else if (!state[v]) {
          dfs(v);
        }
      }
      state[u] = 2;
    }
    for (let i = 0; i < nodeIds.length; i += 1) {
      if (!state[nodeIds[i]]) dfs(nodeIds[i]);
    }
    return backSet;
  }

  function assignRanks(nodeIds, edges, backSet) {
    const rank = Object.create(null);
    const indeg = Object.create(null);
    const out = Object.create(null);
    for (let i = 0; i < nodeIds.length; i += 1) {
      const id = nodeIds[i];
      rank[id] = 0;
      indeg[id] = 0;
      out[id] = [];
    }
    for (let i = 0; i < edges.length; i += 1) {
      const e = edges[i];
      if (e.from === e.to) continue;
      const u = backSet.has(i) ? e.to : e.from;
      const v = backSet.has(i) ? e.from : e.to;
      if (u === v || !out[u] || indeg[v] === undefined) continue;
      out[u].push(v);
      indeg[v] += 1;
    }
    const q = [];
    for (let i = 0; i < nodeIds.length; i += 1) {
      if (indeg[nodeIds[i]] === 0) q.push(nodeIds[i]);
    }
    let head = 0;
    while (head < q.length) {
      const u = q[head++];
      const nexts = out[u];
      for (let k = 0; k < nexts.length; k += 1) {
        const v = nexts[k];
        if (rank[u] + 1 > rank[v]) rank[v] = rank[u] + 1;
        indeg[v] -= 1;
        if (indeg[v] === 0) q.push(v);
      }
    }
    return rank;
  }

  function orderRanks(layers, edges, backSet, nodeById) {
    const layerOf = Object.create(null);
    const posOf = Object.create(null);
    function rebuildPos() {
      for (let r = 0; r < layers.length; r += 1) {
        for (let i = 0; i < layers[r].length; i += 1) {
          layerOf[layers[r][i]] = r;
          posOf[layers[r][i]] = i;
        }
      }
    }
    rebuildPos();
    const preds = Object.create(null);
    const succs = Object.create(null);
    Object.keys(nodeById).forEach((id) => { preds[id] = []; succs[id] = []; });
    for (let i = 0; i < edges.length; i += 1) {
      const e = edges[i];
      if (e.from === e.to) continue;
      const u = backSet.has(i) ? e.to : e.from;
      const v = backSet.has(i) ? e.from : e.to;
      if (preds[v] && succs[u]) {
        preds[v].push(u);
        succs[u].push(v);
      }
    }
    for (let sweep = 0; sweep < 4; sweep += 1) {
      const down = sweep % 2 === 0;
      const start = down ? 1 : layers.length - 2;
      const end = down ? layers.length : -1;
      const step = down ? 1 : -1;
      for (let r = start; r !== end; r += step) {
        layers[r].sort((a, b) => {
          const na = down ? preds[a] : succs[a];
          const nb = down ? preds[b] : succs[b];
          const ba = na.length ? na.reduce((s, id) => s + posOf[id], 0) / na.length : posOf[a];
          const bb = nb.length ? nb.reduce((s, id) => s + posOf[id], 0) / nb.length : posOf[b];
          if (Math.abs(ba - bb) > 0.01) return ba - bb;
          const ca = nodeById[a].clusterId || "";
          const cb = nodeById[b].clusterId || "";
          if (ca !== cb) return ca < cb ? -1 : 1;
          return posOf[a] - posOf[b];
        });
        for (let i = 0; i < layers[r].length; i += 1) posOf[layers[r][i]] = i;
      }
    }
  }

  function makeMarkerDef(id, kind, color) {
    if (kind === "arrow") {
      return `<marker id="${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="${color}"/></marker>`;
    }
    if (kind === "open") {
      return `<marker id="${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path d="M 1.5 1.5 L 8.5 5 L 1.5 8.5" fill="none" stroke="${color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>`;
    }
    if (kind === "triangle") {
      return `<marker id="${id}" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto-start-reverse"><path d="M 1.5 1.5 L 10.5 6 L 1.5 10.5 z" fill="${P.bg}" stroke="${color}" stroke-width="1.5"/></marker>`;
    }
    if (kind === "diamond_filled") {
      return `<marker id="${id}" viewBox="0 0 14 10" refX="12.5" refY="5" markerWidth="10" markerHeight="8" orient="auto-start-reverse"><path d="M 1 5 L 7 1.5 L 13 5 L 7 8.5 z" fill="${color}"/></marker>`;
    }
    if (kind === "diamond_open") {
      return `<marker id="${id}" viewBox="0 0 14 10" refX="12.5" refY="5" markerWidth="10" markerHeight="8" orient="auto-start-reverse"><path d="M 1 5 L 7 1.5 L 13 5 L 7 8.5 z" fill="${P.bg}" stroke="${color}" stroke-width="1.5"/></marker>`;
    }
    if (kind === "circle") {
      return `<marker id="${id}" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><circle cx="5" cy="5" r="3.2" fill="${P.bg}" stroke="${color}" stroke-width="1.6"/></marker>`;
    }
    if (kind === "cross") {
      return `<marker id="${id}" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 2 2 L 8 8 M 8 2 L 2 8" stroke="${color}" stroke-width="1.7" stroke-linecap="round"/></marker>`;
    }
    if (kind === "crow_one") {
      return `<marker id="${id}" viewBox="0 0 14 12" refX="12" refY="6" markerWidth="10" markerHeight="10" orient="auto-start-reverse"><path d="M 6 1.5 L 6 10.5 M 10 1.5 L 10 10.5" stroke="${color}" stroke-width="1.5"/></marker>`;
    }
    if (kind === "crow_zero_one") {
      return `<marker id="${id}" viewBox="0 0 16 12" refX="14" refY="6" markerWidth="11" markerHeight="10" orient="auto-start-reverse"><circle cx="4" cy="6" r="2.6" fill="${P.bg}" stroke="${color}" stroke-width="1.4"/><path d="M 10.5 1.5 L 10.5 10.5" stroke="${color}" stroke-width="1.5"/></marker>`;
    }
    if (kind === "crow_many") {
      return `<marker id="${id}" viewBox="0 0 16 14" refX="14" refY="7" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M 14 2 L 6 7 L 14 12 M 4 2 L 4 12" fill="none" stroke="${color}" stroke-width="1.5" stroke-linecap="round"/></marker>`;
    }
    if (kind === "crow_zero_many") {
      return `<marker id="${id}" viewBox="0 0 18 14" refX="16" refY="7" markerWidth="12" markerHeight="11" orient="auto-start-reverse"><circle cx="4" cy="7" r="2.6" fill="${P.bg}" stroke="${color}" stroke-width="1.4"/><path d="M 16 2 L 8 7 L 16 12" fill="none" stroke="${color}" stroke-width="1.5" stroke-linecap="round"/></marker>`;
    }
    return "";
  }

  function renderShape(node) {
    const x = node.cx - node.w / 2;
    const y = node.cy - node.h / 2;
    const w = node.w;
    const h = node.h;
    const st = node.style || {};
    const fill = U.sanitizeColor(st.fill) || P.surface;
    const stroke = U.strokeGuard(st.stroke, P.borderStrong);
    const sw = st.strokeWidth || 1.5;
    const dash = st.strokeDash ? ` stroke-dasharray="${U.escapeXml(st.strokeDash)}"` : "";
    const textFill = U.contrastInk(fill, st.color);
    const shapeAttr = `fill="${U.escapeXml(fill)}" stroke="${U.escapeXml(stroke)}" stroke-width="${sw}"${dash}`;
    const lines = node.lines && node.lines.length ? node.lines : [node.id];

    if (node.shape === "startEnd") {
      if (node.isEnd) {
        return `<g class="qwg-mmd-node"><circle cx="${node.cx.toFixed(1)}" cy="${node.cy.toFixed(1)}" r="11" fill="none" stroke="${P.ink}" stroke-width="1.8"/><circle cx="${node.cx.toFixed(1)}" cy="${node.cy.toFixed(1)}" r="6.5" fill="${P.ink}"/></g>`;
      }
      return `<g class="qwg-mmd-node"><circle cx="${node.cx.toFixed(1)}" cy="${node.cy.toFixed(1)}" r="9" fill="${P.ink}" stroke="${P.accent}" stroke-width="2"/></g>`;
    }
    if (node.shape === "forkBar") {
      return `<g class="qwg-mmd-node"><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${P.ink}"/></g>`;
    }
    if (node.shape === "compartment" && Array.isArray(node.compartments)) {
      let body = `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="6" ${shapeAttr}/>`;
      let curY = y;
      for (let i = 0; i < node.compartments.length; i += 1) {
        const sec = node.compartments[i];
        if (i === 0) {
          body += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${sec.height.toFixed(1)}" rx="6" fill="${P.surfaceAlt}" stroke="none"/>`;
          body += `<rect x="${x.toFixed(1)}" y="${(y + sec.height - 6).toFixed(1)}" width="${w.toFixed(1)}" height="6" fill="${P.surfaceAlt}" stroke="none"/>`;
          body += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="6" fill="none" stroke="${U.escapeXml(stroke)}" stroke-width="${sw}"/>`;
          body += U.svgText(node.cx, curY + sec.height / 2, sec.lines, {
            fontSize: sec.fontSize, lineHeight: sec.lineHeight, fill: textFill, weight: "650",
          });
        } else {
          body += `<line x1="${x.toFixed(1)}" y1="${curY.toFixed(1)}" x2="${(x + w).toFixed(1)}" y2="${curY.toFixed(1)}" stroke="${U.escapeXml(stroke)}" stroke-width="1"/>`;
          body += U.svgText(x + 12, curY + 6, sec.lines, {
            fontSize: sec.fontSize, lineHeight: sec.lineHeight, fill: P.inkMuted, anchor: "start", baseline: "top", mono: true,
          });
        }
        curY += sec.height;
      }
      return `<g class="qwg-mmd-node">${body}</g>`;
    }

    let geom = "";
    switch (node.shape) {
      case "round":
        geom = `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="8" ${shapeAttr}/>`;
        break;
      case "stadium":
        geom = `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="${(h / 2).toFixed(1)}" ${shapeAttr}/>`;
        break;
      case "subroutine":
        geom = `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="3" ${shapeAttr}/>` +
          `<line x1="${(x + 8).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(x + 8).toFixed(1)}" y2="${(y + h).toFixed(1)}" stroke="${U.escapeXml(stroke)}" stroke-width="1.2"/>` +
          `<line x1="${(x + w - 8).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(x + w - 8).toFixed(1)}" y2="${(y + h).toFixed(1)}" stroke="${U.escapeXml(stroke)}" stroke-width="1.2"/>`;
        break;
      case "cylinder": {
        const ry = 7;
        const bodyY = y + ry;
        const bodyH = Math.max(18, h - ry * 2);
        geom = `<path d="M ${x.toFixed(1)} ${bodyY.toFixed(1)} v ${bodyH.toFixed(1)} a ${(w / 2).toFixed(1)} ${ry} 0 0 0 ${w.toFixed(1)} 0 v ${(-bodyH).toFixed(1)} Z" ${shapeAttr}/>` +
          `<ellipse cx="${node.cx.toFixed(1)}" cy="${bodyY.toFixed(1)}" rx="${(w / 2).toFixed(1)}" ry="${ry}" ${shapeAttr}/>`;
        break;
      }
      case "circle":
        geom = `<circle cx="${node.cx.toFixed(1)}" cy="${node.cy.toFixed(1)}" r="${(w / 2).toFixed(1)}" ${shapeAttr}/>`;
        break;
      case "doublecircle":
        geom = `<circle cx="${node.cx.toFixed(1)}" cy="${node.cy.toFixed(1)}" r="${(w / 2).toFixed(1)}" ${shapeAttr}/>` +
          `<circle cx="${node.cx.toFixed(1)}" cy="${node.cy.toFixed(1)}" r="${(w / 2 - 5).toFixed(1)}" fill="none" stroke="${U.escapeXml(stroke)}" stroke-width="1.3"/>`;
        break;
      case "diamond": {
        const pts = `${node.cx.toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${node.cy.toFixed(1)} ${node.cx.toFixed(1)},${(y + h).toFixed(1)} ${x.toFixed(1)},${node.cy.toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      case "hexagon": {
        const ins = 12;
        const pts = `${(x + ins).toFixed(1)},${y.toFixed(1)} ${(x + w - ins).toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${node.cy.toFixed(1)} ${(x + w - ins).toFixed(1)},${(y + h).toFixed(1)} ${(x + ins).toFixed(1)},${(y + h).toFixed(1)} ${x.toFixed(1)},${node.cy.toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      case "parallelogram": {
        const sk = 12;
        const pts = `${(x + sk).toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${y.toFixed(1)} ${(x + w - sk).toFixed(1)},${(y + h).toFixed(1)} ${x.toFixed(1)},${(y + h).toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      case "parallelogram_alt": {
        const sk = 12;
        const pts = `${x.toFixed(1)},${y.toFixed(1)} ${(x + w - sk).toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${(y + h).toFixed(1)} ${(x + sk).toFixed(1)},${(y + h).toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      case "trapezoid": {
        const sk = 12;
        const pts = `${(x + sk).toFixed(1)},${y.toFixed(1)} ${(x + w - sk).toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${(y + h).toFixed(1)} ${x.toFixed(1)},${(y + h).toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      case "trapezoid_alt": {
        const sk = 12;
        const pts = `${x.toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${y.toFixed(1)} ${(x + w - sk).toFixed(1)},${(y + h).toFixed(1)} ${(x + sk).toFixed(1)},${(y + h).toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      case "asymmetric": {
        const notch = 10;
        const pts = `${x.toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${y.toFixed(1)} ${(x + w).toFixed(1)},${(y + h).toFixed(1)} ${x.toFixed(1)},${(y + h).toFixed(1)} ${(x + notch).toFixed(1)},${node.cy.toFixed(1)}`;
        geom = `<polygon points="${pts}" ${shapeAttr}/>`;
        break;
      }
      default:
        geom = `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="5" ${shapeAttr}/>`;
        break;
    }
    const labelY = node.shape === "cylinder" ? node.cy + 4 : node.cy;
    return `<g class="qwg-mmd-node">${geom}${U.svgText(node.cx, labelY, lines, { fontSize: 12.5, lineHeight: 17, fill: textFill })}</g>`;
  }

  function boundaryPort(node, targetX, targetY) {
    const dx = targetX - node.cx;
    const dy = targetY - node.cy;
    if (dx === 0 && dy === 0) return { x: node.cx, y: node.cy - node.h / 2 };
    if (node.shape === "circle" || node.shape === "doublecircle" || node.shape === "startEnd") {
      const r = node.w / 2;
      const len = Math.hypot(dx, dy) || 1;
      return { x: node.cx + (dx / len) * r, y: node.cy + (dy / len) * r };
    }
    if (node.shape === "diamond") {
      const hw = node.w / 2;
      const hh = node.h / 2;
      const t = 1 / (Math.abs(dx) / hw + Math.abs(dy) / hh || 1);
      return { x: node.cx + dx * t, y: node.cy + dy * t };
    }
    const hw = node.w / 2;
    const hh = node.h / 2;
    const sx = dx !== 0 ? hw / Math.abs(dx) : Infinity;
    const sy = dy !== 0 ? hh / Math.abs(dy) : Infinity;
    const t = Math.min(sx, sy);
    return { x: node.cx + dx * t, y: node.cy + dy * t };
  }

  function resolveClusters(clusters, nodeById) {
    const boxes = [];
    const byId = Object.create(null);
    for (let i = 0; i < clusters.length; i += 1) {
      byId[clusters[i].id] = Object.assign({ children: [], nodes: [] }, clusters[i]);
    }
    Object.keys(nodeById).forEach((id) => {
      const n = nodeById[id];
      if (n.clusterId && byId[n.clusterId]) byId[n.clusterId].nodes.push(n);
    });
    for (let i = 0; i < clusters.length; i += 1) {
      const c = byId[clusters[i].id];
      if (c.parentId && byId[c.parentId]) byId[c.parentId].children.push(c);
    }
    function measureCluster(c) {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (let i = 0; i < c.nodes.length; i += 1) {
        const n = c.nodes[i];
        minX = Math.min(minX, n.cx - n.w / 2);
        minY = Math.min(minY, n.cy - n.h / 2);
        maxX = Math.max(maxX, n.cx + n.w / 2);
        maxY = Math.max(maxY, n.cy + n.h / 2);
      }
      for (let i = 0; i < c.children.length; i += 1) {
        const cb = measureCluster(c.children[i]);
        if (cb) {
          minX = Math.min(minX, cb.x);
          minY = Math.min(minY, cb.y);
          maxX = Math.max(maxX, cb.x + cb.w);
          maxY = Math.max(maxY, cb.y + cb.h);
        }
      }
      if (!Number.isFinite(minX)) return null;
      const labelW = U.measureText(c.label || c.id, 11.5, false) + 28;
      const box = {
        id: c.id,
        label: c.label || c.id,
        x: minX - 18,
        y: minY - 32,
        w: Math.max(maxX - minX + 36, labelW),
        h: maxY - minY + 50,
      };
      box.cx = box.x + box.w / 2;
      box.cy = box.y + box.h / 2;
      boxes.push(box);
      return box;
    }
    for (let i = 0; i < clusters.length; i += 1) {
      const c = byId[clusters[i].id];
      if (!c.parentId) measureCluster(c);
    }
    return boxes;
  }

  function layoutGraph(graph) {
    const dir = (graph.direction || "TD").toUpperCase();
    const isHoriz = dir === "LR" || dir === "RL";
    const isRev = dir === "BT" || dir === "RL";
    const nodes = graph.nodes.slice(0, U.MAX_NODES);
    const nodeById = Object.create(null);
    for (let i = 0; i < nodes.length; i += 1) {
      computeNodeGeometry(nodes[i]);
      nodeById[nodes[i].id] = nodes[i];
    }
    if (!nodes.length) {
      return { ok: false, reason: "No nodes found in graph" };
    }
    const clusterSet = new Set((graph.clusters || []).map((c) => c.id));
    const clusterFirstNode = Object.create(null);
    for (let i = 0; i < nodes.length; i += 1) {
      if (nodes[i].clusterId && !clusterFirstNode[nodes[i].clusterId]) {
        clusterFirstNode[nodes[i].clusterId] = nodes[i].id;
      }
    }
    const edges = [];
    for (let i = 0; i < Math.min(graph.edges.length, U.MAX_EDGES); i += 1) {
      const e = graph.edges[i];
      const f = nodeById[e.from] ? e.from : (clusterSet.has(e.from) ? clusterFirstNode[e.from] : null);
      const t = nodeById[e.to] ? e.to : (clusterSet.has(e.to) ? clusterFirstNode[e.to] : null);
      if (f && t) edges.push(Object.assign({}, e, { from: f, to: t, origFrom: e.from, origTo: e.to }));
    }

    const nodeIds = nodes.map((n) => n.id);
    const backSet = findBackEdges(nodeIds, edges);
    const rankMap = assignRanks(nodeIds, edges, backSet);
    let maxRank = 0;
    for (let i = 0; i < nodeIds.length; i += 1) {
      if (rankMap[nodeIds[i]] > maxRank) maxRank = rankMap[nodeIds[i]];
    }
    const layers = Array.from({ length: maxRank + 1 }, () => []);
    for (let i = 0; i < nodeIds.length; i += 1) {
      layers[rankMap[nodeIds[i]]].push(nodeIds[i]);
    }
    orderRanks(layers, edges, backSet, nodeById);

    const rankGap = isHoriz ? 66 : 56;
    const crossGap = isHoriz ? 34 : 38;
    const pad = 28;
    const layerSizes = layers.map((ids) => {
      let maxPrimary = 0;
      let totalCross = 0;
      for (let i = 0; i < ids.length; i += 1) {
        const n = nodeById[ids[i]];
        maxPrimary = Math.max(maxPrimary, isHoriz ? n.w : n.h);
        totalCross += isHoriz ? n.h : n.w;
      }
      totalCross += Math.max(0, ids.length - 1) * crossGap;
      return { maxPrimary, totalCross };
    });

    const maxSpan = layerSizes.reduce((m, s) => Math.max(m, s.totalCross), 120);
    let primaryCursor = pad;
    const orderedLayers = isRev ? layers.slice().reverse() : layers;
    const orderedSizes = isRev ? layerSizes.slice().reverse() : layerSizes;
    for (let r = 0; r < orderedLayers.length; r += 1) {
      const ids = orderedLayers[r];
      const sz = orderedSizes[r];
      let crossCursor = pad + (maxSpan - sz.totalCross) / 2;
      for (let i = 0; i < ids.length; i += 1) {
        const n = nodeById[ids[i]];
        if (isHoriz) {
          n.cx = primaryCursor + sz.maxPrimary / 2;
          n.cy = crossCursor + n.h / 2;
          crossCursor += n.h + crossGap;
        } else {
          n.cx = crossCursor + n.w / 2;
          n.cy = primaryCursor + sz.maxPrimary / 2;
          crossCursor += n.w + crossGap;
        }
      }
      primaryCursor += sz.maxPrimary + rankGap;
    }

    const clusterBoxes = resolveClusters(graph.clusters || [], nodeById);
    const clusterById = Object.create(null);
    for (let i = 0; i < clusterBoxes.length; i += 1) clusterById[clusterBoxes[i].id] = clusterBoxes[i];

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < nodes.length; i += 1) {
      const n = nodes[i];
      minX = Math.min(minX, n.cx - n.w / 2);
      minY = Math.min(minY, n.cy - n.h / 2);
      maxX = Math.max(maxX, n.cx + n.w / 2);
      maxY = Math.max(maxY, n.cy + n.h / 2);
    }
    for (let i = 0; i < clusterBoxes.length; i += 1) {
      const b = clusterBoxes[i];
      minX = Math.min(minX, b.x);
      minY = Math.min(minY, b.y);
      maxX = Math.max(maxX, b.x + b.w);
      maxY = Math.max(maxY, b.y + b.h);
    }

    const defsMap = Object.create(null);
    function markerRef(kind, color) {
      if (!kind || kind === "none") return "";
      const key = kind + "|" + color;
      if (!defsMap[key]) defsMap[key] = { id: U.nextId("mk"), kind, color };
      return `url(#${defsMap[key].id})`;
    }

    let backLaneIdx = 0;
    const edgeParts = [];
    const labelParts = [];
    const pairCount = Object.create(null);
    let extraRight = 0;
    let extraBottom = 0;

    for (let i = 0; i < edges.length; i += 1) {
      const e = edges[i];
      const u = clusterById[e.origFrom] || nodeById[e.from];
      const v = clusterById[e.origTo] || nodeById[e.to];
      if (!u || !v) continue;
      const stroke = U.strokeGuard(e.color, P.edge);
      const sw = e.style === "thick" ? 2.6 : 1.5;
      const dash = e.style === "dotted" ? ' stroke-dasharray="5 4"' : "";
      const mEnd = e.arrowEnd ? ` marker-end="${markerRef(e.arrowEnd, stroke)}"` : "";
      const mStart = e.arrowStart ? ` marker-start="${markerRef(e.arrowStart, stroke)}"` : "";

      let d = "";
      let lx = 0;
      let ly = 0;
      if (e.from === e.to && u === v) {
        const sx = u.cx + u.w / 2;
        const sy = u.cy - 6;
        const ex = u.cx + u.w / 2;
        const ey = u.cy + 6;
        const loopW = 34;
        d = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${(sx + loopW).toFixed(1)} ${(sy - 22).toFixed(1)}, ${(ex + loopW).toFixed(1)} ${(ey + 22).toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}`;
        lx = sx + loopW + 6;
        ly = u.cy;
        extraRight = Math.max(extraRight, sx + loopW + 40 - maxX);
      } else if (backSet.has(i)) {
        const lane = 26 + backLaneIdx * 24;
        backLaneIdx += 1;
        if (isHoriz) {
          const yChan = maxY + lane;
          const p1 = { x: u.cx, y: u.cy + u.h / 2 };
          const p2 = { x: v.cx, y: v.cy + v.h / 2 };
          d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} C ${p1.x.toFixed(1)} ${yChan.toFixed(1)}, ${p2.x.toFixed(1)} ${yChan.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
          lx = (p1.x + p2.x) / 2;
          ly = yChan - 8;
          extraBottom = Math.max(extraBottom, lane + 28);
        } else {
          const xChan = maxX + lane;
          const p1 = { x: u.cx + u.w / 2, y: u.cy };
          const p2 = { x: v.cx + v.w / 2, y: v.cy };
          d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} C ${xChan.toFixed(1)} ${p1.y.toFixed(1)}, ${xChan.toFixed(1)} ${p2.y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
          lx = xChan - 8;
          ly = (p1.y + p2.y) / 2;
          extraRight = Math.max(extraRight, lane + 34);
        }
      } else {
        const pairKey = [e.from, e.to].sort().join("|");
        const pIdx = pairCount[pairKey] || 0;
        pairCount[pairKey] = pIdx + 1;
        const offset = pIdx === 0 ? 0 : (pIdx % 2 === 1 ? 1 : -1) * Math.ceil(pIdx / 2) * 18;
        const p1 = boundaryPort(u, v.cx, v.cy);
        const p2 = boundaryPort(v, u.cx, u.cy);
        if (isHoriz) {
          const mx = (p1.x + p2.x) / 2;
          d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} C ${mx.toFixed(1)} ${(p1.y + offset).toFixed(1)}, ${mx.toFixed(1)} ${(p2.y + offset).toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
          lx = mx;
          ly = (p1.y + p2.y) / 2 + offset * 0.75;
        } else {
          const my = (p1.y + p2.y) / 2;
          d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} C ${(p1.x + offset).toFixed(1)} ${my.toFixed(1)}, ${(p2.x + offset).toFixed(1)} ${my.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
          lx = (p1.x + p2.x) / 2 + offset * 0.75;
          ly = my;
        }
      }

      edgeParts.push(`<path d="${d}" fill="none" stroke="${U.escapeXml(stroke)}" stroke-width="${sw}"${dash}${mStart}${mEnd}/>`);
      if (e.label && e.label.length) {
        const lm = U.measureLines(e.label, 11, 15, false);
        const lw = lm.width + 12;
        const lh = lm.height + 6;
        labelParts.push(
          `<g class="qwg-mmd-edge-label"><rect x="${(lx - lw / 2).toFixed(1)}" y="${(ly - lh / 2).toFixed(1)}" width="${lw.toFixed(1)}" height="${lh.toFixed(1)}" rx="4" fill="${P.labelBg}" stroke="${P.border}" stroke-width="1"/>` +
          U.svgText(lx, ly, e.label, { fontSize: 11, lineHeight: 15, fill: P.inkMuted }) +
          `</g>`
        );
        extraRight = Math.max(extraRight, lx + lw / 2 - maxX + 10);
      }
    }

    const clusterParts = clusterBoxes.map((b) =>
      `<g class="qwg-mmd-cluster"><rect x="${b.x.toFixed(1)}" y="${b.y.toFixed(1)}" width="${b.w.toFixed(1)}" height="${b.h.toFixed(1)}" rx="8" fill="${P.clusterBg}" stroke="${P.clusterBorder}" stroke-width="1.2" stroke-dasharray="5 3"/>` +
      U.svgText(b.x + 12, b.y + 8, [b.label], { fontSize: 11.5, lineHeight: 15, fill: P.cyan, anchor: "start", baseline: "top", weight: "600" }) +
      `</g>`
    );

    const nodeParts = nodes.map(renderShape);
    const defsXml = Object.keys(defsMap).map((k) => {
      const m = defsMap[k];
      return makeMarkerDef(m.id, m.kind, m.color);
    }).join("");

    const shiftX = pad - minX;
    const shiftY = pad - minY;
    const totalW = Math.ceil((maxX - minX) + pad * 2 + extraRight);
    const totalH = Math.ceil((maxY - minY) + pad * 2 + extraBottom);
    const inner = `<defs>${defsXml}</defs><g transform="translate(${shiftX.toFixed(1)}, ${shiftY.toFixed(1)})">${clusterParts.join("")}${edgeParts.join("")}${nodeParts.join("")}${labelParts.join("")}</g>`;
    return { ok: true, svg: U.wrapSvg(totalW, totalH, inner, graph.title || "Graph diagram"), width: totalW, height: totalH };
  }

  U.layoutGraph = layoutGraph;
})(typeof globalThis !== "undefined" ? globalThis : this);
