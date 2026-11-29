/* Parsers for flowchart/graph, stateDiagram, classDiagram, and erDiagram. */
(function (root) {
  "use strict";
  const M = root.QWGMermaid;
  if (!M || !M._) return;
  const U = M._;

  function parseStylePairs(str) {
    const out = {};
    const parts = String(str || "").split(",");
    for (let i = 0; i < parts.length; i += 1) {
      const idx = parts[i].indexOf(":");
      if (idx === -1) continue;
      const k = parts[i].slice(0, idx).trim();
      const v = parts[i].slice(idx + 1).trim();
      if (k === "fill" || k === "stroke" || k === "color") {
        const safe = U.sanitizeColor(v);
        if (safe) out[k] = safe;
      } else if (k === "stroke-width") {
        const n = parseFloat(v);
        if (Number.isFinite(n) && n > 0 && n <= 8) out.strokeWidth = n;
      } else if (k === "stroke-dasharray" && /^[\d.\s,]+$/.test(v)) {
        out.strokeDash = v;
      }
    }
    return out;
  }

  function parseNodeToken(rawToken) {
    let tok = String(rawToken || "").trim();
    let clsName = null;
    const clsMatch = /^(.*?):::([A-Za-z0-9_-]+)$/.exec(tok);
    if (clsMatch) {
      tok = clsMatch[1].trim();
      clsName = clsMatch[2];
    }
    const idMatch = /^([A-Za-z0-9_.-]+)/.exec(tok);
    if (!idMatch) return null;
    const id = idMatch[1];
    const rest = tok.slice(id.length).trim();
    if (!rest) return { id, clsName, hasShape: false };

    const shapeSpecs = [
      ["(((", ")))", "doublecircle"],
      ["([", "])", "stadium"],
      ["[[", "]]", "subroutine"],
      ["[(", ")]", "cylinder"],
      ["((", "))", "circle"],
      ["{{", "}}", "hexagon"],
      ["[/", "/]", "parallelogram"],
      ["[\\", "\\]", "parallelogram_alt"],
      ["[/", "\\]", "trapezoid"],
      ["[\\", "/]", "trapezoid_alt"],
      ["[", "]", "rect"],
      ["(", ")", "round"],
      ["{", "}", "diamond"],
      [">", "]", "asymmetric"],
    ];
    for (let i = 0; i < shapeSpecs.length; i += 1) {
      const [open, close, shape] = shapeSpecs[i];
      if (rest.startsWith(open) && rest.endsWith(close) && rest.length >= open.length + close.length) {
        const inner = rest.slice(open.length, rest.length - close.length);
        return { id, clsName, hasShape: true, shape, lines: U.normalizeLabel(inner) };
      }
    }
    return { id, clsName, hasShape: false };
  }

  function splitFlowEdgeChain(line) {
    // Scan outside quotes/brackets for edge operators (`-->`, `-.->`, `==>`, `---`, etc.)
    const ops = [];
    let i = 0;
    let inQuote = false;
    let qChar = "";
    let depth = 0;
    while (i < line.length) {
      const ch = line[i];
      if (inQuote) {
        if (ch === "\\" && i + 1 < line.length) { i += 2; continue; }
        if (ch === qChar) inQuote = false;
        i += 1;
        continue;
      }
      if (ch === '"' || ch === "'") { inQuote = true; qChar = ch; i += 1; continue; }
      if (ch === "[" || ch === "(" || ch === "{") { depth += 1; i += 1; continue; }
      if (ch === "]" || ch === ")" || ch === "}") { depth = Math.max(0, depth - 1); i += 1; continue; }
      if (depth === 0) {
        const slice = line.slice(i);
        const m = /^(<-->|<-\.->|<==>|--+o|--+x|o--+o|x--+x|--+>|-\.+->|==+>|---+|-\.+-|===+)(?:\|([^|]*)\|)?/.exec(slice) ||
          /^(--\s+[^-][^>]*?\s+-->|-\.\s+[^.]*?\s+\.->|==\s+[^=]*?\s+==>)/.exec(slice);
        if (m) {
          ops.push({ index: i, raw: m[0], op: m[1], pipeLabel: m[2] != null ? m[2] : null });
          i += m[0].length;
          continue;
        }
      }
      i += 1;
    }
    if (!ops.length) return null;
    const segments = [];
    let cursor = 0;
    for (let k = 0; k < ops.length; k += 1) {
      segments.push(line.slice(cursor, ops[k].index).trim());
      cursor = ops[k].index + ops[k].raw.length;
    }
    segments.push(line.slice(cursor).trim());
    return { segments, ops };
  }

  function decodeEdgeOp(opObj) {
    const raw = opObj.op || opObj.raw;
    let style = "solid";
    let arrowEnd = "none";
    let arrowStart = "none";
    let inlineLabel = opObj.pipeLabel || "";
    const inlineMatch = /^(?:--\s+(.*?)\s+-->|-\.\s+(.*?)\s+\.->|==\s+(.*?)\s+==>)$/.exec(raw);
    if (inlineMatch) {
      inlineLabel = inlineMatch[1] || inlineMatch[2] || inlineMatch[3] || "";
      style = raw.startsWith("-.") ? "dotted" : (raw.startsWith("==") ? "thick" : "solid");
      arrowEnd = "arrow";
      return { style, arrowStart, arrowEnd, label: inlineLabel ? U.normalizeLabel(inlineLabel) : null };
    }
    if (raw.includes(".")) style = "dotted";
    else if (raw.includes("=")) style = "thick";
    if (raw.startsWith("<")) arrowStart = "arrow";
    else if (raw.startsWith("o")) arrowStart = "circle";
    else if (raw.startsWith("x")) arrowStart = "cross";
    if (raw.endsWith(">")) arrowEnd = "arrow";
    else if (raw.endsWith("o")) arrowEnd = "circle";
    else if (raw.endsWith("x")) arrowEnd = "cross";
    return { style, arrowStart, arrowEnd, label: inlineLabel ? U.normalizeLabel(inlineLabel) : null };
  }

  function splitAmpersand(seg) {
    const parts = [];
    let cur = "";
    let inQuote = false;
    let qChar = "";
    let depth = 0;
    for (let i = 0; i < seg.length; i += 1) {
      const ch = seg[i];
      if (inQuote) {
        cur += ch;
        if (ch === "\\" && i + 1 < seg.length) { cur += seg[++i]; continue; }
        if (ch === qChar) inQuote = false;
      } else {
        if (ch === '"' || ch === "'") { inQuote = true; qChar = ch; cur += ch; }
        else if (ch === "[" || ch === "(" || ch === "{") { depth += 1; cur += ch; }
        else if (ch === "]" || ch === ")" || ch === "}") { depth = Math.max(0, depth - 1); cur += ch; }
        else if (ch === "&" && depth === 0) { parts.push(cur.trim()); cur = ""; }
        else cur += ch;
      }
    }
    if (cur.trim()) parts.push(cur.trim());
    return parts;
  }

  function parseFlowchart(cleaned) {
    const lines = cleaned.split("\n");
    let direction = "TD";
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      const t = lines[i].trim();
      if (!t) continue;
      const hm = /^(?:flowchart|graph)(?:\s+(TD|TB|BT|LR|RL))?/i.exec(t);
      if (hm && hm[1]) direction = hm[1].toUpperCase();
      startIdx = i + 1;
      break;
    }

    const nodeMap = Object.create(null);
    const nodes = [];
    const edges = [];
    const clusters = [];
    const clusterStack = [];
    const classDefs = Object.create(null);
    const nodeClasses = Object.create(null);
    const nodeStyles = Object.create(null);

    function ensureNode(tokObj) {
      if (!tokObj || !tokObj.id) return null;
      const id = tokObj.id;
      const currentCluster = clusterStack.length ? clusterStack[clusterStack.length - 1] : null;
      if (!nodeMap[id]) {
        const n = {
          id,
          shape: tokObj.hasShape ? tokObj.shape : "rect",
          lines: tokObj.hasShape ? tokObj.lines : [id],
          clusterId: currentCluster,
        };
        nodeMap[id] = n;
        nodes.push(n);
      } else {
        if (tokObj.hasShape) {
          nodeMap[id].shape = tokObj.shape;
          nodeMap[id].lines = tokObj.lines;
        }
        if (currentCluster && !nodeMap[id].clusterId) {
          nodeMap[id].clusterId = currentCluster;
        }
      }
      if (tokObj.clsName) nodeClasses[id] = tokObj.clsName;
      return nodeMap[id];
    }

    for (let i = startIdx; i < lines.length; i += 1) {
      const rawLine = lines[i].trim();
      if (!rawLine) continue;
      const stmts = rawLine.split(";").map((s) => s.trim()).filter(Boolean);
      for (let s = 0; s < stmts.length; s += 1) {
        const line = stmts[s];
        if (/^(?:click|linkStyle|accTitle|accDescr)\b/i.test(line)) continue;
        const dirM = /^direction\s+(TD|TB|BT|LR|RL)\b/i.exec(line);
        if (dirM && !clusterStack.length) { direction = dirM[1].toUpperCase(); continue; }
        if (/^direction\s+/i.test(line)) continue;
        const subM = /^subgraph\s+(.+)$/i.exec(line);
        if (subM) {
          const rest = subM[1].trim();
          const bracketM = /^([A-Za-z0-9_.-]+)\s*\[(.+)\]$/.exec(rest);
          let cid, clabel;
          if (bracketM) { cid = bracketM[1]; clabel = U.stripQuotes(bracketM[2]); }
          else {
            const sp = rest.indexOf(" ");
            if (sp !== -1 && /^[A-Za-z0-9_.-]+$/.test(rest.slice(0, sp))) {
              cid = rest.slice(0, sp);
              clabel = U.stripQuotes(rest.slice(sp + 1));
            } else {
              cid = rest.replace(/[^A-Za-z0-9_.-]/g, "_") || ("sub_" + clusters.length);
              clabel = U.stripQuotes(rest);
            }
          }
          clusters.push({ id: cid, label: clabel, parentId: clusterStack.length ? clusterStack[clusterStack.length - 1] : null });
          clusterStack.push(cid);
          continue;
        }
        if (/^end$/i.test(line)) {
          if (clusterStack.length) clusterStack.pop();
          continue;
        }
        const cdM = /^classDef\s+([A-Za-z0-9_-]+)\s+(.+)$/i.exec(line);
        if (cdM) { classDefs[cdM[1]] = parseStylePairs(cdM[2]); continue; }
        const cM = /^class\s+([A-Za-z0-9_,.-]+)\s+([A-Za-z0-9_-]+)$/i.exec(line);
        if (cM) {
          cM[1].split(",").forEach((id) => { const k = id.trim(); if (k) nodeClasses[k] = cM[2]; });
          continue;
        }
        const stM = /^style\s+([A-Za-z0-9_.-]+)\s+(.+)$/i.exec(line);
        if (stM) { nodeStyles[stM[1]] = parseStylePairs(stM[2]); continue; }

        const chain = splitFlowEdgeChain(line);
        if (chain) {
          for (let k = 0; k < chain.ops.length; k += 1) {
            const leftToks = splitAmpersand(chain.segments[k]).map(parseNodeToken).filter(Boolean);
            const rightToks = splitAmpersand(chain.segments[k + 1]).map(parseNodeToken).filter(Boolean);
            leftToks.forEach(ensureNode);
            rightToks.forEach(ensureNode);
            const spec = decodeEdgeOp(chain.ops[k]);
            for (let li = 0; li < leftToks.length; li += 1) {
              for (let ri = 0; ri < rightToks.length; ri += 1) {
                edges.push({
                  from: leftToks[li].id,
                  to: rightToks[ri].id,
                  label: spec.label,
                  style: spec.style,
                  arrowStart: spec.arrowStart,
                  arrowEnd: spec.arrowEnd,
                });
              }
            }
          }
        } else {
          splitAmpersand(line).forEach((seg) => {
            const tok = parseNodeToken(seg);
            if (tok) ensureNode(tok);
          });
        }
      }
    }

    for (let i = 0; i < nodes.length; i += 1) {
      const n = nodes[i];
      const clsStyle = nodeClasses[n.id] ? classDefs[nodeClasses[n.id]] : null;
      const ownStyle = nodeStyles[n.id] || null;
      if (clsStyle || ownStyle) n.style = Object.assign({}, clsStyle || {}, ownStyle || {});
    }
    return U.layoutGraph({ direction, nodes, edges, clusters });
  }

  function parseState(cleaned) {
    const lines = cleaned.split("\n");
    let direction = "TD";
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    const nodeMap = Object.create(null);
    const nodes = [];
    const edges = [];
    const clusters = [];
    const clusterStack = [];
    let endCounter = 0;

    function resolveStateId(raw, isTarget) {
      const s = raw.trim();
      if (s === "[*]") {
        const id = isTarget ? ("__end_" + (++endCounter) + "__") : "__start__";
        if (!nodeMap[id]) {
          nodeMap[id] = {
            id,
            shape: "startEnd",
            isEnd: isTarget,
            lines: [isTarget ? "End" : "Start"],
            clusterId: clusterStack.length ? clusterStack[clusterStack.length - 1] : null,
          };
          nodes.push(nodeMap[id]);
        }
        return id;
      }
      if (!nodeMap[s]) {
        nodeMap[s] = {
          id: s,
          shape: "round",
          lines: [s],
          clusterId: clusterStack.length ? clusterStack[clusterStack.length - 1] : null,
        };
        nodes.push(nodeMap[s]);
      }
      return s;
    }

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line || /^(?:note|end note|classDef|class|style|accTitle)/i.test(line)) continue;
      const dirM = /^direction\s+(TD|TB|BT|LR|RL)\b/i.exec(line);
      if (dirM) { direction = dirM[1].toUpperCase(); continue; }
      if (line === "}") { if (clusterStack.length) clusterStack.pop(); continue; }
      const compM = /^state\s+(?:"([^"]+)"\s+as\s+)?([A-Za-z0-9_.-]+)\s*\{$/i.exec(line);
      if (compM) {
        const cid = compM[2];
        clusters.push({ id: cid, label: compM[1] || cid, parentId: clusterStack.length ? clusterStack[clusterStack.length - 1] : null });
        clusterStack.push(cid);
        continue;
      }
      const forkM = /^state\s+([A-Za-z0-9_.-]+)\s+<<(fork|join|choice)>>$/i.exec(line);
      if (forkM) {
        const id = forkM[1];
        const kind = forkM[2].toLowerCase();
        nodeMap[id] = {
          id,
          shape: kind === "choice" ? "diamond" : "forkBar",
          lines: kind === "choice" ? ["?"] : [""],
          clusterId: clusterStack.length ? clusterStack[clusterStack.length - 1] : null,
        };
        nodes.push(nodeMap[id]);
        continue;
      }
      const asM = /^state\s+"([^"]+)"\s+as\s+([A-Za-z0-9_.-]+)$/i.exec(line);
      if (asM) {
        const id = resolveStateId(asM[2], false);
        nodeMap[id].lines = U.normalizeLabel(asM[1]);
        continue;
      }
      const edgeM = /^(\[\*\]|[A-Za-z0-9_.-]+)\s*(-->|->)\s*(\[\*\]|[A-Za-z0-9_.-]+)(?:\s*:\s*(.+))?$/.exec(line);
      if (edgeM) {
        const u = resolveStateId(edgeM[1], false);
        const v = resolveStateId(edgeM[3], true);
        edges.push({ from: u, to: v, label: edgeM[4] ? U.normalizeLabel(edgeM[4]) : null, style: "solid", arrowStart: "none", arrowEnd: "arrow" });
        continue;
      }
      const descM = /^([A-Za-z0-9_.-]+)\s*:\s*(.+)$/.exec(line);
      if (descM) {
        const id = resolveStateId(descM[1], false);
        nodeMap[id].lines = U.normalizeLabel(descM[2]);
      }
    }
    return U.layoutGraph({ direction, nodes, edges, clusters, title: "State diagram" });
  }

  function parseClass(cleaned) {
    const lines = cleaned.split("\n");
    let direction = "TD";
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    const clsMap = Object.create(null);
    const clsList = [];
    const edges = [];
    let currentClass = null;

    function ensureClass(name, label) {
      const id = name.trim();
      if (!clsMap[id]) {
        clsMap[id] = { id, title: label || id, stereotype: null, fields: [], methods: [] };
        clsList.push(clsMap[id]);
      } else if (label) {
        clsMap[id].title = label;
      }
      return clsMap[id];
    }

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line || /^(?:note|namespace)\b/i.test(line)) continue;
      const dirM = /^direction\s+(TD|TB|BT|LR|RL)\b/i.exec(line);
      if (dirM) { direction = dirM[1].toUpperCase(); continue; }
      if (currentClass) {
        if (line === "}") { currentClass = null; continue; }
        const stM = /^<<([^>]+)>>$/.exec(line);
        if (stM) { currentClass.stereotype = "<<" + stM[1] + ">>"; continue; }
        if (line.includes("(")) currentClass.methods.push(line);
        else currentClass.fields.push(line);
        continue;
      }
      const openM = /^class\s+([A-Za-z0-9_~.-]+)(?:\s*\["([^"]+)"\])?\s*\{?$/.exec(line);
      if (openM) {
        const c = ensureClass(openM[1], openM[2]);
        if (line.endsWith("{")) currentClass = c;
        continue;
      }
      const relM = /^([A-Za-z0-9_~.-]+)\s*(?:"([^"]*)"\s*)?(<\|--|--\|>|<\|\.\.|\.\.\|>|\*--|--\*|o--|--o|<--|-->|<\.\.|\.\.>|--|\.\.)\s*(?:"([^"]*)"\s*)?([A-Za-z0-9_~.-]+)(?:\s*:\s*(.+))?$/.exec(line);
      if (relM) {
        const u = ensureClass(relM[1]).id;
        const v = ensureClass(relM[5]).id;
        const op = relM[3];
        const style = op.includes(".") ? "dotted" : "solid";
        let arrowStart = "none";
        let arrowEnd = "none";
        if (op.startsWith("<|")) arrowStart = "triangle";
        else if (op.startsWith("<")) arrowStart = "open";
        else if (op.startsWith("*")) arrowStart = "diamond_filled";
        else if (op.startsWith("o")) arrowStart = "diamond_open";
        if (op.endsWith("|>")) arrowEnd = "triangle";
        else if (op.endsWith(">")) arrowEnd = "open";
        else if (op.endsWith("*")) arrowEnd = "diamond_filled";
        else if (op.endsWith("o")) arrowEnd = "diamond_open";
        const lbl = [relM[2], relM[6], relM[4]].filter(Boolean).join(" · ");
        edges.push({ from: u, to: v, label: lbl ? U.normalizeLabel(lbl) : null, style, arrowStart, arrowEnd });
        continue;
      }
      const memM = /^([A-Za-z0-9_~.-]+)\s*:\s*(.+)$/.exec(line);
      if (memM) {
        const c = ensureClass(memM[1]);
        const member = memM[2].trim();
        if (member.startsWith("<<") && member.endsWith(">>")) c.stereotype = member;
        else if (member.includes("(")) c.methods.push(member);
        else c.fields.push(member);
      }
    }

    const nodes = clsList.map((c) => {
      const header = c.stereotype ? [c.stereotype, c.title] : [c.title];
      const compartments = [{ lines: header }];
      if (c.fields.length) compartments.push({ lines: c.fields });
      if (c.methods.length) compartments.push({ lines: c.methods });
      return { id: c.id, shape: "compartment", compartments, lines: header };
    });
    return U.layoutGraph({ direction, nodes, edges, clusters: [], title: "Class diagram" });
  }

  function decodeCrowFoot(sym) {
    if (!sym) return "none";
    if (sym === "||") return "crow_one";
    if (sym === "|o" || sym === "o|") return "crow_zero_one";
    if (sym === "}|" || sym === "|{") return "crow_many";
    if (sym === "}o" || sym === "o{") return "crow_zero_many";
    return "none";
  }

  function parseER(cleaned) {
    const lines = cleaned.split("\n");
    let startIdx = 0;
    for (let i = 0; i < lines.length; i += 1) {
      if (lines[i].trim()) { startIdx = i + 1; break; }
    }
    const entMap = Object.create(null);
    const entList = [];
    const edges = [];
    let curEnt = null;

    function ensureEntity(name) {
      const id = name.trim();
      if (!entMap[id]) {
        entMap[id] = { id, attrs: [] };
        entList.push(entMap[id]);
      }
      return entMap[id];
    }

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      if (curEnt) {
        if (line === "}") { curEnt = null; continue; }
        curEnt.attrs.push(line.replace(/"[^"]*"/g, "").trim().replace(/\s+/g, " "));
        continue;
      }
      const openM = /^([A-Za-z0-9_.-]+)\s*\{$/.exec(line);
      if (openM) { curEnt = ensureEntity(openM[1]); continue; }
      const relM = /^([A-Za-z0-9_.-]+)\s+([|o}{]{2})(--|\.\.)([|o}{]{2})\s+([A-Za-z0-9_.-]+)(?:\s*:\s*(.+))?$/.exec(line);
      if (relM) {
        const u = ensureEntity(relM[1]).id;
        const v = ensureEntity(relM[5]).id;
        edges.push({
          from: u,
          to: v,
          label: relM[6] ? U.normalizeLabel(relM[6]) : null,
          style: relM[3] === ".." ? "dotted" : "solid",
          arrowStart: decodeCrowFoot(relM[2]),
          arrowEnd: decodeCrowFoot(relM[4]),
        });
      }
    }

    const nodes = entList.map((e) => {
      const compartments = [{ lines: [e.id] }];
      if (e.attrs.length) compartments.push({ lines: e.attrs });
      return { id: e.id, shape: "compartment", compartments, lines: [e.id] };
    });
    return U.layoutGraph({ direction: "LR", nodes, edges, clusters: [], title: "ER diagram" });
  }

  M.register("flowchart", parseFlowchart);
  M.register("stateDiagram", parseState);
  M.register("classDiagram", parseClass);
  M.register("erDiagram", parseER);
})(typeof globalThis !== "undefined" ? globalThis : this);
