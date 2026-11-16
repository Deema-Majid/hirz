// Hirz offline runtime: Arabic normalizer (with character offset map), the exact TF-IDF +
// logistic-regression scorer, and the explanation engine. Pure JavaScript, no dependencies,
// works in Node and in the browser. It reproduces the Python model to within 1e-6 (a Node
// parity test enforces this). All tables come from the exported model.json; nothing here is
// hand-copied from Python except the folding *logic*, which the parity test pins down.

// ----------------------------------------------------------------- normalizer

// Build fast lookup structures from the export's normalizer tables.
export function buildNormalizer(nz) {
  const invisible = new Set(nz.invisible);
  const strip = new Set(nz.strip_chars);
  const ranges = nz.strip_ranges;
  const replace = new Map(Object.entries(nz.replace));
  const inRanges = (cp) => {
    for (let k = 0; k < ranges.length; k++) {
      if (cp >= ranges[k][0] && cp <= ranges[k][1]) return true;
    }
    return false;
  };
  return { invisible, strip, replace, inRanges };
}

// Normalize text. Returns { text, offsetMap, edits }. Iterates by CODE POINT so indices match
// Python's str indexing (astral chars included). offsetMap[j] = original code-point index that
// produced text[j]. edits record removals/replacements anchored to the original.
export function normalize(text, nm) {
  const cps = Array.from(text); // code points
  const out = [];
  const offsets = [];
  const edits = [];
  for (let i = 0; i < cps.length; i++) {
    const ch = cps[i];
    const cp = ch.codePointAt(0);
    if (nm.invisible.has(cp)) {
      edits.push({ index: i, char: ch, replacement: "", category: "invisible" });
      continue;
    }
    if (nm.strip.has(cp)) {
      edits.push({ index: i, char: ch, replacement: "", category: "tatweel" });
      continue;
    }
    if (nm.inRanges(cp)) {
      edits.push({ index: i, char: ch, replacement: "", category: "diacritic" });
      continue;
    }
    const rep = nm.replace.get(ch);
    if (rep !== undefined) {
      out.push(rep);
      offsets.push(i);
      edits.push({ index: i, char: ch, replacement: rep, category: categoryOf(ch) });
      continue;
    }
    out.push(ch);
    offsets.push(i);
  }
  return { text: out.join(""), offsetMap: offsets, edits, origLen: cps.length };
}

// Category of a replaced char, for explanation labels only.
function categoryOf(ch) {
  const cp = ch.codePointAt(0);
  if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06f0 && cp <= 0x06f9)) return "digit";
  // Arabic letter variants fold to Arabic letters; homoglyphs fold to ASCII Latin.
  if (/[؀-ۿ]/.test(ch)) return "letter_variant";
  return "homoglyph";
}

// ----------------------------------------------------------------- tokenization

const WS = /[\s\u001c\u001d\u001e\u001f\u0085]+/u; // Python str.split() whitespace set
const WORD_RE = /[\p{L}\p{N}_]+/gu; // emulates Python (?u)\b\w+\b

// sklearn char_wb n-grams over code points, words padded with a space.
export function charWbNgrams(text, minN, maxN) {
  const out = [];
  const words = text.split(WS);
  for (const raw of words) {
    if (raw.length === 0) continue;
    const w = Array.from(" " + raw + " "); // code points
    const wl = w.length;
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      out.push(w.slice(offset, offset + n).join(""));
      while (offset + n < wl) {
        offset += 1;
        out.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break; // short word counted once
    }
  }
  return out;
}

// sklearn word n-grams (joined by a single space).
export function wordNgrams(text, minN, maxN) {
  const toks = text.match(WORD_RE) || [];
  if (maxN === 1) return toks.slice();
  const out = minN === 1 ? toks.slice() : [];
  const start = minN === 1 ? 2 : minN;
  const nOrig = toks.length;
  for (let n = start; n <= Math.min(maxN + 1, nOrig + 1) - 1; n++) {
    for (let i = 0; i + n <= nOrig; i++) {
      out.push(toks.slice(i, i + n).join(" "));
    }
  }
  return out;
}

// ----------------------------------------------------------------- scoring

export function loadModel(exp) {
  const nm = buildNormalizer(exp.normalizer);
  const blocks = {};
  for (const name of ["char", "word"]) {
    const b = exp.blocks[name];
    const feat = new Map();
    for (let i = 0; i < b.ngram.length; i++) feat.set(b.ngram[i], [b.idf[i], b.coef[i]]);
    blocks[name] = { feat, ngram: b.ngram_range };
  }
  return { exp, nm, blocks, intercept: exp.intercept };
}

function blockLogit(ngrams, feat) {
  const counts = new Map();
  for (const g of ngrams) {
    if (feat.has(g)) counts.set(g, (counts.get(g) || 0) + 1);
  }
  if (counts.size === 0) return 0.0;
  let norm = 0.0;
  const vals = new Map();
  for (const [g, c] of counts) {
    const v = c * feat.get(g)[0];
    vals.set(g, v);
    norm += v * v;
  }
  norm = Math.sqrt(norm);
  if (norm === 0.0) return 0.0;
  let s = 0.0;
  for (const [g, v] of vals) s += (v / norm) * feat.get(g)[1];
  return s;
}

export function logit(model, text) {
  const nt = normalize(text, model.nm).text;
  const c = model.blocks.char;
  const w = model.blocks.word;
  return (
    model.intercept +
    blockLogit(charWbNgrams(nt, c.ngram[0], c.ngram[1]), c.feat) +
    blockLogit(wordNgrams(nt, w.ngram[0], w.ngram[1]), w.feat)
  );
}

export function score(model, text) {
  return 1.0 / (1.0 + Math.exp(-logit(model, text)));
}

// ----------------------------------------------------------------- explanation

function spansForCharNgram(ng, ntText, offsetMap, origLen) {
  const core = ng.replace(/^ +| +$/g, "");
  if (core.length === 0) return [];
  const spans = [];
  let start = 0;
  // index by code point to match offsetMap
  const nt = Array.from(ntText);
  const coreArr = Array.from(core);
  for (let i = 0; i + coreArr.length <= nt.length; i++) {
    let ok = true;
    for (let k = 0; k < coreArr.length; k++) {
      if (nt[i + k] !== coreArr[k]) { ok = false; break; }
    }
    if (ok && i >= start) {
      const j = i + coreArr.length;
      const oStart = i < offsetMap.length ? offsetMap[i] : origLen;
      const oEnd = j - 1 < offsetMap.length ? offsetMap[j - 1] + 1 : origLen;
      spans.push([oStart, oEnd]);
    }
  }
  return spans;
}

function spansForWordToken(tok, ntText, offsetMap, origLen) {
  const spans = [];
  const nt = Array.from(ntText);
  WORD_RE.lastIndex = 0;
  let m;
  // Re-tokenize with positions over code points.
  let cpIdx = 0;
  const joined = nt; // code-point array
  // simple scan for maximal word runs
  let i = 0;
  while (i < joined.length) {
    if (/[\p{L}\p{N}_]/u.test(joined[i])) {
      let j = i;
      while (j < joined.length && /[\p{L}\p{N}_]/u.test(joined[j])) j++;
      const run = joined.slice(i, j).join("");
      if (run === tok) {
        const oStart = i < offsetMap.length ? offsetMap[i] : origLen;
        const oEnd = j - 1 < offsetMap.length ? offsetMap[j - 1] + 1 : origLen;
        spans.push([oStart, oEnd]);
      }
      i = j;
    } else {
      i++;
    }
  }
  return spans;
}

export function explain(model, text, topK = 12) {
  const nz = normalize(text, model.nm);
  const nt = nz.text;
  const contribs = [];
  const blocks = [
    ["char", charWbNgrams(nt, model.blocks.char.ngram[0], model.blocks.char.ngram[1]), model.blocks.char.feat],
    ["word", wordNgrams(nt, model.blocks.word.ngram[0], model.blocks.word.ngram[1]), model.blocks.word.feat],
  ];
  for (const [bname, ngrams, feat] of blocks) {
    const counts = new Map();
    for (const g of ngrams) if (feat.has(g)) counts.set(g, (counts.get(g) || 0) + 1);
    if (counts.size === 0) continue;
    let norm = 0.0;
    const vals = new Map();
    for (const [g, c] of counts) {
      const v = c * feat.get(g)[0];
      vals.set(g, v);
      norm += v * v;
    }
    norm = Math.sqrt(norm);
    if (norm === 0.0) continue;
    for (const [g, v] of vals) {
      const contribution = (v / norm) * feat.get(g)[1];
      let spans;
      if (bname === "char") {
        spans = spansForCharNgram(g, nt, nz.offsetMap, nz.origLen);
      } else {
        spans = [];
        for (const tok of g.split(" ")) {
          spans = spans.concat(spansForWordToken(tok, nt, nz.offsetMap, nz.origLen));
        }
      }
      contribs.push({ block: bname, ngram: g, contribution, spans });
    }
  }
  contribs.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  const logitVal = contribs.reduce((s, c) => s + c.contribution, 0) + model.intercept;
  const removed = nz.edits.map((e) => ({
    index: e.index, char: e.char, replacement: e.replacement, category: e.category,
  }));
  return {
    logit: logitVal,
    proba: 1.0 / (1.0 + Math.exp(-logitVal)),
    intercept: model.intercept,
    top: contribs.slice(0, topK).map((c) => ({
      block: c.block,
      ngram: c.ngram,
      contribution: c.contribution,
      direction: c.contribution > 0 ? "raise" : "lower",
      label: c.contribution > 0 ? "رفع الخطر" : "خفّض الخطر",
      spans: c.spans,
    })),
    removed_obfuscation: removed,
    normalized: nt,
  };
}
