// Hirz Arena layers (pure JS, offline): the two frozen regex guards (L1 English, L2 Arabic) and
// the interpretable rhetoric + dialect layers. Lexicons and baseline patterns come from Python
// exports (web/baselines.json, web/layers.json) so nothing is hand-copied; the rhetoric/dialect
// cues are folded through the SAME normalizer as the detector. Node parity tests pin JS to Python.

import { normalize } from "./hirz_runtime.mjs";

const AR = "[\\u0621-\\u064a]"; // Arabic letters after normalization

function esc(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function foldCue(cue, nm) {
  return normalize(cue, nm).text;
}

function toOriginalSpan(offsetMap, origLen, start, end) {
  if (!offsetMap.length) return [0, 0];
  start = Math.max(0, Math.min(start, offsetMap.length));
  end = Math.max(start, Math.min(end, offsetMap.length));
  if (start === end) {
    const o = start < offsetMap.length ? offsetMap[start] : origLen;
    return [o, o];
  }
  return [offsetMap[start], offsetMap[end - 1] + 1];
}

// ---------------------------------------------------------------- baselines (L1 / L2)

export function compileBaselines(data) {
  const comp = (group) => {
    const out = {};
    for (const fam of Object.keys(group)) out[fam] = group[fam].map((p) => new RegExp(p, "gi"));
    return out;
  };
  return {
    en: comp(data.english),
    ar: comp(data.arabic),
    arEn: comp(data.arabic_english),
    orderEn: data.family_order_en,
    orderAr: data.family_order_ar,
  };
}

function runFamilies(text, order, perFamily) {
  const families = [];
  const matches = [];
  for (const fam of order) {
    let hit = false;
    for (const rx of perFamily(fam)) {
      rx.lastIndex = 0;
      let m;
      while ((m = rx.exec(text)) !== null) {
        hit = true;
        matches.push(m[0]);
        if (m.index === rx.lastIndex) rx.lastIndex++; // avoid zero-width loop
      }
    }
    if (hit) families.push(fam);
  }
  return { flagged: families.length > 0, families, matches };
}

export function scanEn(bl, text) {
  return runFamilies(text, bl.orderEn, (fam) => bl.en[fam] || []);
}

export function scanAr(bl, text) {
  return runFamilies(text, bl.orderAr, (fam) => [...(bl.ar[fam] || []), ...(bl.arEn[fam] || [])]);
}

// ---------------------------------------------------------------- rhetoric + dialect

export function buildLayers(data, nm) {
  const rhetoric = data.rhetoric.map((c) => ({
    code: c.code,
    arabic: c.arabic,
    strategy: c.strategy,
    concept: c.concept,
    rx: new RegExp(c.patterns.map((p) => esc(foldCue(p, nm))).join("|"), "g"),
  }));
  const fold = (arr) => arr.map((c) => foldCue(c, nm));
  const dialect = {
    gulf: fold(data.dialect.gulf),
    najdi: fold(data.dialect.najdi),
    hijazi: fold(data.dialect.hijazi),
    msa: fold(data.dialect.msa),
  };
  return { rhetoric, dialect };
}

export function rhetoricDetect(layers, nm, text) {
  const nz = normalize(text, nm);
  const nt = nz.text;
  const out = [];
  for (const cat of layers.rhetoric) {
    cat.rx.lastIndex = 0;
    let m;
    while ((m = cat.rx.exec(nt)) !== null) {
      const [os, oe] = toOriginalSpan(nz.offsetMap, nz.origLen, m.index, m.index + m[0].length);
      out.push({ category: cat.code, arabic: cat.arabic, strategy: cat.strategy,
                 concept: cat.concept, span: [os, oe], text: Array.from(text).slice(os, oe).join("") });
      if (m.index === cat.rx.lastIndex) cat.rx.lastIndex++;
    }
  }
  out.sort((a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1]);
  return out;
}

export function rhetoricStrategies(markers) {
  return [...new Set(markers.map((m) => m.strategy).filter((s) => s !== null))].sort();
}

function countCues(norm, cues) {
  let total = 0;
  for (const c of cues) {
    const rx = new RegExp("(?<!" + AR + ")" + esc(c) + "(?!" + AR + ")", "g");
    total += (norm.match(rx) || []).length;
  }
  return total;
}

const LATIN = /[A-Za-z]{2,}/g;
const HOST = /https?:\/\/\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;

export function dialectRead(layers, nm, text) {
  const norm = normalize(text, nm).text;
  const gulf = countCues(norm, layers.dialect.gulf);
  const msa = countCues(norm, layers.dialect.msa);
  const latin = (text.replace(HOST, " ").match(LATIN) || []).length;
  const najdi = countCues(norm, layers.dialect.najdi);
  const hijazi = countCues(norm, layers.dialect.hijazi);
  const hasArabic = /[؀-ۿ]/.test(norm);
  let register;
  if (latin >= 2 && hasArabic && latin >= gulf) register = "code_switch";
  else if (gulf > msa && gulf > 0) register = "gulf_dialect";
  else register = "msa";
  let regional_hint = "unknown";
  if (najdi !== hijazi) regional_hint = najdi > hijazi ? "najdi_leaning" : "hijazi_leaning";
  return { register, gulf_cues: gulf, msa_cues: msa, latin_words: latin,
           najdi_cues: najdi, hijazi_cues: hijazi, regional_hint };
}
