/* Zero-dependency offline lexical syntax highlighter for WebUI Chat & Smoke Probe code fences. */
(function (root) {
  "use strict";

  const MAX_HIGHLIGHT_CHARS = 65536;

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function span(cls, text) {
    if (!text) return "";
    return cls ? `<span class="${cls}">${escHtml(text)}</span>` : escHtml(text);
  }

  const LANG_ALIASES = {
    c: "c", h: "c",
    cpp: "cpp", "c++": "cpp", cc: "cpp", cxx: "cpp", hpp: "cpp",
    metal: "metal",
    swift: "swift",
    rust: "rust", rs: "rust",
    go: "go", golang: "go",
    js: "js", javascript: "js", mjs: "js", jsx: "js",
    ts: "ts", typescript: "ts", tsx: "ts",
    java: "java", kt: "kotlin", kotlin: "kotlin",
    cs: "csharp", csharp: "csharp",
    objc: "objc", "objective-c": "objc", m: "objc", mm: "objc",
    py: "python", python: "python",
    sh: "bash", bash: "bash", zsh: "bash", shell: "bash",
    rb: "ruby", ruby: "ruby",
    yaml: "yaml", yml: "yaml",
    toml: "toml",
    makefile: "makefile", make: "makefile",
    dockerfile: "dockerfile", docker: "dockerfile",
    json: "json", jsonc: "json",
    html: "html", xml: "html", svg: "html",
    css: "css", scss: "css",
    sql: "sql", postgres: "sql", postgresql: "sql", sqlite: "sql", mysql: "sql",
    diff: "diff", patch: "diff",
  };

  function toSet(words) {
    const s = Object.create(null);
    const arr = words.split(" ");
    for (let i = 0; i < arr.length; i += 1) {
      if (arr[i]) s[arr[i]] = true;
    }
    return s;
  }

  const C_COMMON_KW = "if else for while do switch case default break continue return goto struct union enum typedef sizeof static const volatile extern inline register";
  const CPP_ONLY_KW = "class typename template public private protected virtual override final constexpr consteval constinit noexcept nullptr true false new delete using namespace operator explicit mutable friend this try catch throw concept requires co_await co_yield co_return alignas alignof decltype static_assert static_cast reinterpret_cast const_cast dynamic_cast auto";
  const METAL_KW = C_COMMON_KW + " " + CPP_ONLY_KW + " kernel vertex fragment constant device threadgroup threadgroup_imageblock thread mesh object";
  const SWIFT_KW = "import struct class enum protocol extension actor func init deinit var let typealias associatedtype if else switch case default for while repeat do guard defer break continue return throw throws rethrows try catch async await in where is as Any Self self super static mutating nonmutating private fileprivate internal public open final override required convenience weak unowned true false nil some any";
  const RUST_KW = "fn let mut const static pub crate mod use impl trait struct enum type where if else match loop while for in break continue return async await move unsafe ref as dyn true false Self self super";
  const GO_KW = "package import func var const type struct interface map chan if else switch case default select for range go defer return break continue fallthrough goto true false nil";
  const JS_KW = "import export from default function async await return if else switch case default for while do break continue try catch finally throw new delete typeof instanceof in of class extends super this var let const true false null undefined void yield";
  const TS_KW = JS_KW + " type interface enum implements private public protected readonly abstract declare namespace keyof infer satisfies";
  const JAVA_KW = "package import public private protected static final abstract synchronized volatile transient native strictfp class interface enum extends implements if else switch case default for while do break continue return try catch finally throw throws new instanceof super this void true false null";
  const KOTLIN_KW = "package import fun val var class interface object data sealed enum open abstract override final inner companion if else when for while do break continue return try catch finally throw as is in out by where true false null this super suspend inline";
  const CSHARP_KW = "using namespace public private protected internal static readonly const virtual override abstract sealed partial class struct interface enum record if else switch case default for foreach while do break continue return try catch finally throw new typeof sizeof is as in out ref async await var true false null this base";

  const C_TYPES = toSet("void char short int long float double signed unsigned bool size_t ssize_t ptrdiff_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t uintptr_t intptr_t half float2 float3 float4 half2 half3 half4 int2 int3 int4 uint uint2 uint3 uint4 string String Int UInt Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float Double Bool Character Optional Result Array Dictionary Set Data URL UUID Error Sendable i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 str Vec Option Box Arc Rc int8 int16 int32 int64 uint8 uint16 uint32 uint64 float32 float64 rune byte any error boolean number object symbol bigint Promise Record Partial");

  const C_FAMILY = {
    c: { kw: toSet(C_COMMON_KW + " true false NULL") },
    cpp: { kw: toSet(C_COMMON_KW + " " + CPP_ONLY_KW) },
    metal: { kw: toSet(METAL_KW) },
    objc: { kw: toSet(C_COMMON_KW + " id Class SEL IMP BOOL YES NO nil Nil self super interface implementation end property synthesize dynamic protocol optional required try catch throw finally autoreleasepool") },
    swift: { kw: toSet(SWIFT_KW) },
    rust: { kw: toSet(RUST_KW) },
    go: { kw: toSet(GO_KW) },
    js: { kw: toSet(JS_KW) },
    ts: { kw: toSet(TS_KW) },
    java: { kw: toSet(JAVA_KW) },
    kotlin: { kw: toSet(KOTLIN_KW) },
    csharp: { kw: toSet(CSHARP_KW) },
  };

  const HASH_KW = {
    python: toSet("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case"),
    bash: toSet("if then else elif fi case esac for select while until do done in function time coproc local export readonly declare typeset unset return exit break continue shift source alias true false"),
    ruby: toSet("BEGIN END alias and begin break case class def defined? do else elsif end ensure false for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield require require_relative"),
    yaml: toSet("true false null yes no on off"),
    toml: toSet("true false"),
    makefile: toSet("ifeq ifneq ifdef ifndef else endif include export unexport vpath define endef"),
    dockerfile: toSet("FROM RUN CMD LABEL MAINTAINER EXPOSE ENV ADD COPY ENTRYPOINT VOLUME USER WORKDIR ARG ONBUILD STOPSIGNAL HEALTHCHECK SHELL AS"),
  };

  const HASH_TYPES = toSet("int float str bool list dict tuple set bytes bytearray object type Exception ValueError TypeError KeyError RuntimeError Optional List Dict Any Union Path");
  const SQL_KW = toSet("SELECT FROM WHERE AND OR NOT IN IS NULL AS ON JOIN INNER LEFT RIGHT FULL OUTER CROSS GROUP BY HAVING ORDER ASC DESC LIMIT OFFSET UNION ALL DISTINCT INSERT INTO VALUES UPDATE SET DELETE CREATE ALTER DROP TABLE INDEX VIEW TRIGGER PRIMARY KEY FOREIGN REFERENCES DEFAULT CHECK CONSTRAINT UNIQUE CASE WHEN THEN ELSE END EXISTS BETWEEN LIKE ILIKE RETURNING WITH RECURSIVE BEGIN COMMIT ROLLBACK PRAGMA EXPLAIN");

  function normalizeLang(raw) {
    const k = String(raw || "").trim().toLowerCase();
    return LANG_ALIASES[k] || null;
  }

  function isIdentStart(ch) {
    const c = ch.charCodeAt(0);
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
  }

  function isIdentCont(ch) {
    const c = ch.charCodeAt(0);
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 95;
  }

  function isDigit(ch) {
    const c = ch.charCodeAt(0);
    return c >= 48 && c <= 57;
  }

  function scanQuoted(src, i, quote, allowEsc) {
    let j = i + 1;
    while (j < src.length) {
      if (allowEsc && src[j] === "\\" && j + 1 < src.length) {
        j += 2;
        continue;
      }
      if (src[j] === quote) {
        j += 1;
        break;
      }
      if (quote !== "`" && src[j] === "\n") break;
      j += 1;
    }
    return j;
  }

  function scanNumber(src, i) {
    let j = i;
    if (src[j] === "0" && j + 1 < src.length && (src[j + 1] === "x" || src[j + 1] === "X" || src[j + 1] === "b" || src[j + 1] === "B" || src[j + 1] === "o" || src[j + 1] === "O")) {
      j += 2;
      while (j < src.length && /[0-9a-fA-F_']/.test(src[j])) j += 1;
    } else {
      while (j < src.length && /[0-9_']/.test(src[j])) j += 1;
      if (j < src.length && src[j] === "." && j + 1 < src.length && isDigit(src[j + 1])) {
        j += 1;
        while (j < src.length && /[0-9_']/.test(src[j])) j += 1;
      }
      if (j < src.length && (src[j] === "e" || src[j] === "E")) {
        let k = j + 1;
        if (k < src.length && (src[k] === "+" || src[k] === "-")) k += 1;
        if (k < src.length && isDigit(src[k])) {
          j = k;
          while (j < src.length && /[0-9_']/.test(src[j])) j += 1;
        }
      }
    }
    while (j < src.length && /[uUlLfF]/.test(src[j])) j += 1;
    return j;
  }

  function isNextParen(src, idx) {
    let j = idx;
    while (j < src.length && (src[j] === " " || src[j] === "\t")) j += 1;
    return j < src.length && src[j] === "(";
  }

  function highlightCFamily(src, lang) {
    const spec = C_FAMILY[lang];
    const out = [];
    let i = 0;
    let atLineStart = true;
    while (i < src.length) {
      const ch = src[i];
      if (ch === "\n") { out.push("\n"); i += 1; atLineStart = true; continue; }
      if (ch === " " || ch === "\t" || ch === "\r") { out.push(ch); i += 1; continue; }

      if (ch === "/" && i + 1 < src.length && src[i + 1] === "/") {
        const nl = src.indexOf("\n", i);
        const end = nl === -1 ? src.length : nl;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (ch === "/" && i + 1 < src.length && src[i + 1] === "*") {
        const close = src.indexOf("*/", i + 2);
        const end = close === -1 ? src.length : close + 2;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (ch === "#" && atLineStart && (lang === "c" || lang === "cpp" || lang === "metal" || lang === "objc" || lang === "swift" || lang === "csharp")) {
        const nl = src.indexOf("\n", i);
        const end = nl === -1 ? src.length : nl;
        const line = src.slice(i, end);
        const incM = /^(\s*#\s*include\s+)(<[^>]+>|"[^"]+")(.*)$/.exec(line);
        if (incM) {
          out.push(span("hl-prep", incM[1]) + span("hl-str", incM[2]) + (incM[3] ? escHtml(incM[3]) : ""));
        } else {
          out.push(span("hl-prep", line));
        }
        i = end;
        atLineStart = false;
        continue;
      }
      if (ch === "#" && lang === "rust" && i + 1 < src.length && src[i + 1] === "[") {
        const close = src.indexOf("]", i + 2);
        const end = close === -1 ? src.length : close + 1;
        out.push(span("hl-prep", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (ch === "@" && i + 1 < src.length && isIdentStart(src[i + 1])) {
        let j = i + 2;
        while (j < src.length && isIdentCont(src[j])) j += 1;
        out.push(span("hl-prep", src.slice(i, j)));
        i = j;
        atLineStart = false;
        continue;
      }
      if (ch === '"' || ch === "'" || (ch === "`" && (lang === "js" || lang === "ts" || lang === "go"))) {
        const end = scanQuoted(src, i, ch, !(lang === "go" && ch === "`"));
        out.push(span("hl-str", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (isDigit(ch) || (ch === "." && i + 1 < src.length && isDigit(src[i + 1]))) {
        const end = scanNumber(src, i);
        out.push(span("hl-num", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (isIdentStart(ch)) {
        let j = i + 1;
        while (j < src.length && isIdentCont(src[j])) j += 1;
        const word = src.slice(i, j);
        let cls = "";
        if (spec.kw[word]) cls = "hl-kw";
        else if (C_TYPES[word] || word.endsWith("_t") || (/^[A-Z][A-Za-z0-9_]*$/.test(word) && !/^[A-Z0-9_]+$/.test(word))) cls = "hl-ty";
        else if (isNextParen(src, j)) cls = "hl-fn";
        out.push(span(cls, word));
        i = j;
        atLineStart = false;
        continue;
      }
      out.push(escHtml(ch));
      i += 1;
      atLineStart = false;
    }
    return out.join("");
  }

  function highlightHashLang(src, lang) {
    const kw = HASH_KW[lang] || HASH_KW.python;
    const isConfig = lang === "yaml" || lang === "toml";
    const out = [];
    let i = 0;
    let atLineStart = true;
    while (i < src.length) {
      const ch = src[i];
      if (ch === "\n") { out.push("\n"); i += 1; atLineStart = true; continue; }
      if (ch === " " || ch === "\t" || ch === "\r") { out.push(ch); i += 1; continue; }
      if (ch === "#") {
        const nl = src.indexOf("\n", i);
        const end = nl === -1 ? src.length : nl;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (lang === "python" && (src.startsWith('"""', i) || src.startsWith("'''", i))) {
        const q3 = src.slice(i, i + 3);
        const close = src.indexOf(q3, i + 3);
        const end = close === -1 ? src.length : close + 3;
        out.push(span("hl-str", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (ch === '"' || ch === "'" || (ch === "`" && lang === "bash")) {
        const end = scanQuoted(src, i, ch, ch !== "'" || lang !== "bash");
        out.push(span("hl-str", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if ((ch === "@" && lang === "python" && atLineStart) || (ch === "$" && lang === "bash")) {
        let j = i + 1;
        if (ch === "$" && j < src.length && src[j] === "{") {
          const close = src.indexOf("}", j + 1);
          j = close === -1 ? j + 1 : close + 1;
        } else {
          while (j < src.length && (isIdentCont(src[j]) || src[j] === ".")) j += 1;
        }
        out.push(span("hl-prep", src.slice(i, j)));
        i = j;
        atLineStart = false;
        continue;
      }
      if (isConfig && atLineStart) {
        const nl = src.indexOf("\n", i);
        const lineEnd = nl === -1 ? src.length : nl;
        const line = src.slice(i, lineEnd);
        if (lang === "toml" && /^\[+[^\]]+\]+$/.test(line.trim())) {
          out.push(span("hl-prep", line));
          i = lineEnd;
          atLineStart = false;
          continue;
        }
        const km = /^(-?\s*[A-Za-z0-9_.-]+)(\s*[:=])/.exec(line);
        if (km) {
          out.push(span("hl-key", km[1]) + escHtml(km[2]));
          i += km[0].length;
          atLineStart = false;
          continue;
        }
      }
      if (isDigit(ch)) {
        const end = scanNumber(src, i);
        out.push(span("hl-num", src.slice(i, end)));
        i = end;
        atLineStart = false;
        continue;
      }
      if (isIdentStart(ch)) {
        let j = i + 1;
        while (j < src.length && isIdentCont(src[j])) j += 1;
        const word = src.slice(i, j);
        let cls = "";
        if (kw[word]) cls = "hl-kw";
        else if (lang === "python" && HASH_TYPES[word]) cls = "hl-ty";
        else if (!isConfig && isNextParen(src, j)) cls = "hl-fn";
        out.push(span(cls, word));
        i = j;
        atLineStart = false;
        continue;
      }
      out.push(escHtml(ch));
      i += 1;
      atLineStart = false;
    }
    return out.join("");
  }

  function highlightJson(src) {
    const out = [];
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (ch === "/" && i + 1 < src.length && (src[i + 1] === "/" || src[i + 1] === "*")) {
        const end = src[i + 1] === "/" ? (src.indexOf("\n", i) === -1 ? src.length : src.indexOf("\n", i)) : (src.indexOf("*/", i + 2) === -1 ? src.length : src.indexOf("*/", i + 2) + 2);
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        continue;
      }
      if (ch === '"') {
        const end = scanQuoted(src, i, '"', true);
        let k = end;
        while (k < src.length && (src[k] === " " || src[k] === "\t")) k += 1;
        const isKey = k < src.length && src[k] === ":";
        out.push(span(isKey ? "hl-key" : "hl-str", src.slice(i, end)));
        i = end;
        continue;
      }
      if ((ch === "-" && i + 1 < src.length && isDigit(src[i + 1])) || isDigit(ch)) {
        let j = ch === "-" ? i + 1 : i;
        while (j < src.length && /[0-9.eE+-]/.test(src[j])) j += 1;
        out.push(span("hl-num", src.slice(i, j)));
        i = j;
        continue;
      }
      if (isIdentStart(ch)) {
        let j = i + 1;
        while (j < src.length && isIdentCont(src[j])) j += 1;
        const word = src.slice(i, j);
        out.push(span(word === "true" || word === "false" || word === "null" ? "hl-kw" : "", word));
        i = j;
        continue;
      }
      out.push(escHtml(ch));
      i += 1;
    }
    return out.join("");
  }

  function highlightHtml(src) {
    const out = [];
    let i = 0;
    while (i < src.length) {
      if (src.startsWith("<!--", i)) {
        const close = src.indexOf("-->", i + 4);
        const end = close === -1 ? src.length : close + 3;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        continue;
      }
      if (src[i] === "<") {
        const close = src.indexOf(">", i + 1);
        if (close === -1) { out.push(escHtml(src.slice(i))); break; }
        const inner = src.slice(i + 1, close);
        const tagM = /^(\/?)([A-Za-z][A-Za-z0-9:_-]*)([\s\S]*?)(\/?)$/.exec(inner);
        if (!tagM) {
          out.push(span("hl-prep", src.slice(i, close + 1)));
        } else {
          const attrRe = /([A-Za-z_:][A-Za-z0-9_.:-]*)(=)("[^"]*"|'[^']*')/g;
          const attrSrc = tagM[3];
          let attrs = "";
          let last = 0;
          let am;
          while ((am = attrRe.exec(attrSrc)) !== null) {
            if (am.index > last) attrs += escHtml(attrSrc.slice(last, am.index));
            attrs += span("hl-ty", am[1]) + escHtml(am[2]) + span("hl-str", am[3]);
            last = am.index + am[0].length;
          }
          if (last < attrSrc.length) attrs += escHtml(attrSrc.slice(last));
          out.push(escHtml("<" + tagM[1]) + span("hl-kw", tagM[2]) + attrs + escHtml(tagM[4] + ">"));
        }
        i = close + 1;
        continue;
      }
      const next = src.indexOf("<", i);
      const end = next === -1 ? src.length : next;
      out.push(escHtml(src.slice(i, end)));
      i = end;
    }
    return out.join("");
  }

  function highlightCss(src) {
    const out = [];
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (ch === "/" && i + 1 < src.length && src[i + 1] === "*") {
        const close = src.indexOf("*/", i + 2);
        const end = close === -1 ? src.length : close + 2;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        continue;
      }
      if (ch === '"' || ch === "'") {
        const end = scanQuoted(src, i, ch, true);
        out.push(span("hl-str", src.slice(i, end)));
        i = end;
        continue;
      }
      if (ch === "@" && i + 1 < src.length && isIdentStart(src[i + 1])) {
        let j = i + 2;
        while (j < src.length && (isIdentCont(src[j]) || src[j] === "-")) j += 1;
        out.push(span("hl-prep", src.slice(i, j)));
        i = j;
        continue;
      }
      if (ch === "#" && i + 1 < src.length && /[0-9a-fA-F]/.test(src[i + 1])) {
        let j = i + 1;
        while (j < src.length && /[0-9a-fA-F]/.test(src[j])) j += 1;
        out.push(span("hl-num", src.slice(i, j)));
        i = j;
        continue;
      }
      if (isDigit(ch)) {
        let j = i;
        while (j < src.length && /[0-9.a-zA-Z%]/.test(src[j])) j += 1;
        out.push(span("hl-num", src.slice(i, j)));
        i = j;
        continue;
      }
      if (isIdentStart(ch) || (ch === "-" && i + 1 < src.length && src[i + 1] === "-")) {
        let j = i + 1;
        while (j < src.length && (isIdentCont(src[j]) || src[j] === "-")) j += 1;
        const word = src.slice(i, j);
        let k = j;
        while (k < src.length && (src[k] === " " || src[k] === "\t")) k += 1;
        const cls = k < src.length && src[k] === ":" ? "hl-key" : "";
        out.push(span(cls, word));
        i = j;
        continue;
      }
      out.push(escHtml(ch));
      i += 1;
    }
    return out.join("");
  }

  function highlightSql(src) {
    const out = [];
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (ch === "-" && i + 1 < src.length && src[i + 1] === "-") {
        const nl = src.indexOf("\n", i);
        const end = nl === -1 ? src.length : nl;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        continue;
      }
      if (ch === "/" && i + 1 < src.length && src[i + 1] === "*") {
        const close = src.indexOf("*/", i + 2);
        const end = close === -1 ? src.length : close + 2;
        out.push(span("hl-com", src.slice(i, end)));
        i = end;
        continue;
      }
      if (ch === "'" || ch === '"') {
        const end = scanQuoted(src, i, ch, true);
        out.push(span(ch === "'" ? "hl-str" : "hl-ty", src.slice(i, end)));
        i = end;
        continue;
      }
      if (isDigit(ch)) {
        const end = scanNumber(src, i);
        out.push(span("hl-num", src.slice(i, end)));
        i = end;
        continue;
      }
      if (isIdentStart(ch)) {
        let j = i + 1;
        while (j < src.length && isIdentCont(src[j])) j += 1;
        const word = src.slice(i, j);
        out.push(span(SQL_KW[word.toUpperCase()] ? "hl-kw" : "", word));
        i = j;
        continue;
      }
      out.push(escHtml(ch));
      i += 1;
    }
    return out.join("");
  }

  function highlightDiff(src) {
    return src.split("\n").map((line) => {
      if (line.startsWith("@@")) return span("hl-prep", line);
      if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("diff ") || line.startsWith("index ")) return span("hl-com", line);
      if (line.startsWith("+")) return span("hl-add", line);
      if (line.startsWith("-")) return span("hl-del", line);
      return escHtml(line);
    }).join("\n");
  }

  function highlight(code, rawLang) {
    const src = String(code == null ? "" : code);
    if (!src || src.length > MAX_HIGHLIGHT_CHARS) return null;
    const lang = normalizeLang(rawLang);
    if (!lang) return null;
    if (C_FAMILY[lang]) return highlightCFamily(src, lang);
    if (HASH_KW[lang]) return highlightHashLang(src, lang);
    if (lang === "json") return highlightJson(src);
    if (lang === "html") return highlightHtml(src);
    if (lang === "css") return highlightCss(src);
    if (lang === "sql") return highlightSql(src);
    if (lang === "diff") return highlightDiff(src);
    return null;
  }

  root.QWGHighlight = {
    highlight,
    normalizeLang,
    supportedLanguages: Object.keys(LANG_ALIASES),
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
