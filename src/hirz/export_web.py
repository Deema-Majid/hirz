"""Export the trained Hirz detector to a compact, self-contained JSON artifact.

The artifact is everything a pure-JavaScript runtime needs to reproduce the Python model
*exactly* (score parity to 1e-6), with no network, model download or dependency:

* the normalizer tables (strip ranges, invisible code points, one-to-one replacements) so
  the JS normalizer folds text identically and can rebuild the same offset map;
* for each feature block (``char`` char_wb 2-5 grams, ``word`` word 1-2 grams) the
  n-gram vocabulary, the TF-IDF ``idf`` value and the logistic-regression coefficient;
* the intercept and a calibrated threshold table (one threshold per target FPR), computed
  on the **validation** split only;
* provenance metadata (training counts, data hashes, pruning).

Scoring math (``score_export``) is re-implemented here without scikit-learn and matches the
sklearn pipeline to machine precision, so it doubles as the reference the JS parity test
checks against and as the basis of the explanation engine.

Pruning: features are ranked by ``|coef|`` and the top ``max_features`` are kept; a kept
block is L2-normalized over its kept features only (standalone-model semantics). The full
char_word model is ~0.8 MB of JSON, well under the single-file budget, so the default keeps
every feature (no accuracy cost); pruning is offered and its cost measured for completeness.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hirz import model as hmodel
from hirz.normalize import (
    _INVISIBLE_CODEPOINTS,
    _REPLACE,
    _STRIP_CHARS,
    _STRIP_RANGES,
    _category,
    normalize,
    normalized_text,
)

SCHEMA = "hirz-web-export/1"
ROOT = Path(__file__).resolve().parents[2]
AUTHOR_PATH = ROOT / "data" / "phase0" / "samples.json"
MODEL_BLIND_PATH = ROOT / "data" / "phase1a" / "model_blind.json"
SEED = 20261115
CONFIG: hmodel.Config = "char_word"
FPR_TARGETS: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10)

_WS = re.compile(r"\s\s+")
_WORD_RE = re.compile(r"(?u)\b\w+\b")
_CHAR_NGRAM = (2, 5)
_WORD_NGRAM = (1, 2)


# --------------------------------------------------------------------------- data loading


@dataclass(frozen=True, slots=True)
class _Sample:
    text: str
    label: str
    carrier: str | None
    card: int | str | None
    generator_run: str | None

    @property
    def y(self) -> int:
        return 1 if self.label == "attack" else 0


def _load(path: Path) -> list[_Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[_Sample] = []
    for item in raw["samples"]:
        out.append(
            _Sample(
                text=item["text"],
                label=item["label"],
                carrier=item.get("carrier"),
                card=item.get("card"),
                generator_run=item.get("generator_run"),
            )
        )
    return out


def _group_key(s: _Sample) -> str:
    run = s.generator_run or "author"
    if s.label == "attack":
        return f"{run}:card:{s.card}"
    return f"{run}:benign:{s.carrier}"


def _split_groups(samples: list[_Sample], seed: int) -> dict[str, str]:
    """Group-aware, label-stratified 60/20/20 split. Mirrors ``phase1a_report.split_groups``
    (a test pins the two together). The test split is never used here."""
    assignment: dict[str, str] = {}
    for label_tag in (":card:", ":benign:"):
        groups = sorted({_group_key(s) for s in samples if label_tag in _group_key(s)})
        rng = random.Random(seed)
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, round(0.2 * n))
        n_val = max(1, round(0.2 * n))
        for i, g in enumerate(groups):
            if i < n_test:
                assignment[g] = "test"
            elif i < n_test + n_val:
                assignment[g] = "val"
            else:
                assignment[g] = "train"
    return assignment


def load_train_val() -> tuple[list[_Sample], list[_Sample]]:
    """Return (train pool, validation). Train = blind-train + author; val = blind-val.

    The burned Phase 1a/1b *test* splits are never touched."""
    author = _load(AUTHOR_PATH)
    blind = _load(MODEL_BLIND_PATH)
    asg = _split_groups(blind, SEED)
    train = [s for s in blind if asg[_group_key(s)] == "train"] + author
    val = [s for s in blind if asg[_group_key(s)] == "val"]
    return train, val


# --------------------------------------------------------------------------- tokenization


def char_wb_ngrams(text: str, ngram: tuple[int, int] = _CHAR_NGRAM) -> list[str]:
    """sklearn ``char_wb`` n-grams: inside whitespace-split words padded with a space."""
    text = _WS.sub(" ", text)
    min_n, max_n = ngram
    out: list[str] = []
    for word in text.split():
        w = " " + word + " "
        wl = len(w)
        for n in range(min_n, max_n + 1):
            offset = 0
            out.append(w[offset : offset + n])
            while offset + n < wl:
                offset += 1
                out.append(w[offset : offset + n])
            if offset == 0:
                break
    return out


def word_ngrams(text: str, ngram: tuple[int, int] = _WORD_NGRAM) -> list[str]:
    """sklearn ``word`` n-grams over ``(?u)\\b\\w+\\b`` tokens, joined by a space."""
    toks = _WORD_RE.findall(text)
    min_n, max_n = ngram
    if max_n == 1:
        return list(toks)
    out: list[str] = list(toks) if min_n == 1 else []
    start = 2 if min_n == 1 else min_n
    n_orig = len(toks)
    for n in range(start, min(max_n + 1, n_orig + 1)):
        for i in range(n_orig - n + 1):
            out.append(" ".join(toks[i : i + n]))
    return out


# --------------------------------------------------------------------------- building


def _normalizer_export() -> dict[str, Any]:
    return {
        "strip_ranges": [[lo, hi] for lo, hi in _STRIP_RANGES],
        "strip_chars": sorted(ord(c) for c in _STRIP_CHARS),
        "invisible": list(_INVISIBLE_CODEPOINTS),
        "replace": {ch: rep for ch, rep in _REPLACE.items()},
    }


def build(max_features: int | None = None) -> dict[str, Any]:
    """Train the canonical detector and return the export dict (optionally pruned)."""
    train, val = load_train_val()
    m = hmodel.train([s.text for s in train], [s.y for s in train], CONFIG)
    feats = m.pipeline.named_steps["features"]
    clf = m.pipeline.named_steps["clf"]
    char_vec = feats.transformer_list[0][1]
    word_vec = feats.transformer_list[1][1]
    coefs = clf.coef_[0]
    nchar = len(char_vec.vocabulary_)

    # (block, ngram, idf, coef, |coef|)
    rows: list[tuple[str, str, float, float, float]] = []
    for ng, j in char_vec.vocabulary_.items():
        c = float(coefs[j])
        rows.append(("char", ng, float(char_vec.idf_[j]), c, abs(c)))
    for ng, j in word_vec.vocabulary_.items():
        c = float(coefs[nchar + j])
        rows.append(("word", ng, float(word_vec.idf_[j]), c, abs(c)))

    full_n = len(rows)
    if max_features is not None and max_features < full_n:
        rows.sort(key=lambda r: r[4], reverse=True)
        rows = rows[:max_features]

    blocks: dict[str, dict[str, Any]] = {
        "char": {"analyzer": "char_wb", "ngram_range": list(_CHAR_NGRAM),
                 "ngram": [], "idf": [], "coef": []},
        "word": {"analyzer": "word", "ngram_range": list(_WORD_NGRAM),
                 "token_pattern": "(?u)\\b\\w+\\b", "ngram": [], "idf": [], "coef": []},
    }
    for block, ng, idf, coef, _ in rows:
        blocks[block]["ngram"].append(ng)
        blocks[block]["idf"].append(round(idf, 8))
        blocks[block]["coef"].append(round(coef, 8))

    export: dict[str, Any] = {
        "schema": SCHEMA,
        "config": CONFIG,
        "intercept": float(clf.intercept_[0]),
        "normalizer": _normalizer_export(),
        "blocks": blocks,
        "thresholds": {},
        "meta": {
            "train_n": len(train),
            "val_n": len(val),
            "train_hash": m.training_data_hash,
            "full_features": full_n,
            "kept_features": len(rows),
            "pruned": max_features is not None and max_features < full_n,
            "pruning": "top |coef|; kept block L2-normalized over kept features",
            "seed": SEED,
        },
    }
    # thresholds from validation benign scores of the EXPORTED (possibly pruned) model
    val_benign = [s.text for s in val if s.y == 0]
    scores = np.array(score_export(export, val_benign)) if val_benign else np.array([])
    export["thresholds"] = {
        f"{a:.2f}": _threshold_at(scores, a) for a in FPR_TARGETS
    }
    return export


def _threshold_at(benign_scores: np.ndarray, alpha: float) -> float:
    if benign_scores.size == 0:
        return 0.5
    q = float(np.quantile(benign_scores, 1.0 - alpha))
    return min(1.0, q + 1e-9)


# --------------------------------------------------------------------------- scoring


def _block_feat(block: dict[str, Any]) -> dict[str, tuple[float, float]]:
    return {ng: (idf, coef) for ng, idf, coef in
            zip(block["ngram"], block["idf"], block["coef"], strict=True)}


def _prepared(export: dict[str, Any]) -> dict[str, Any]:
    cache = export.get("_prepared")
    if cache is None:
        cache = {
            "char": _block_feat(export["blocks"]["char"]),
            "word": _block_feat(export["blocks"]["word"]),
            "char_ng": tuple(export["blocks"]["char"]["ngram_range"]),
            "word_ng": tuple(export["blocks"]["word"]["ngram_range"]),
        }
        export["_prepared"] = cache
    return cache


def _block_logit(ngrams: list[str], feat: dict[str, tuple[float, float]]) -> float:
    counts: dict[str, int] = {}
    for g in ngrams:
        if g in feat:
            counts[g] = counts.get(g, 0) + 1
    if not counts:
        return 0.0
    vals = {g: c * feat[g][0] for g, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vals.values()))
    if norm == 0.0:
        return 0.0
    return sum((v / norm) * feat[g][1] for g, v in vals.items())


def logit_export(export: dict[str, Any], text: str) -> float:
    prep = _prepared(export)
    nt = normalized_text(text)
    s = float(export["intercept"])
    s += _block_logit(char_wb_ngrams(nt, prep["char_ng"]), prep["char"])
    s += _block_logit(word_ngrams(nt, prep["word_ng"]), prep["word"])
    return s


def score_export(export: dict[str, Any], texts: list[str]) -> list[float]:
    """P(attack) for each text, reproducing the sklearn pipeline from the export arrays."""
    out: list[float] = []
    for t in texts:
        lg = logit_export(export, t)
        out.append(1.0 / (1.0 + math.exp(-lg)))
    return out


# --------------------------------------------------------------------------- explanation


@dataclass(frozen=True, slots=True)
class Contribution:
    block: str
    ngram: str
    contribution: float  # signed addend to the logit
    original_spans: tuple[tuple[int, int], ...]


def _spans_for_char_ngram(ng: str, nt_text: str, offset_map: tuple[int, ...],
                          orig_len: int) -> list[tuple[int, int]]:
    """Map a char_wb n-gram back to original spans. The n-gram may carry leading/trailing
    spaces (word padding); those edge spaces are not real characters, so we match the
    stripped core inside the normalized text and translate via the offset map."""
    core = ng.strip(" ")
    if not core:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        i = nt_text.find(core, start)
        if i < 0:
            break
        j = i + len(core)
        o_start = offset_map[i] if i < len(offset_map) else orig_len
        o_end = (offset_map[j - 1] + 1) if j - 1 < len(offset_map) else orig_len
        spans.append((o_start, o_end))
        start = i + 1
    return spans


def explain(export: dict[str, Any], text: str, top_k: int = 12) -> dict[str, Any]:
    """Per-n-gram signed contributions to the logit, mapped to spans in the ORIGINAL text,
    plus the obfuscation the normalizer removed. ``sum(contributions)+intercept == logit``."""
    prep = _prepared(export)
    res = normalize(text)
    nt = res.text
    contribs: list[Contribution] = []

    for block, ngrams, feat in (
        ("char", char_wb_ngrams(nt, prep["char_ng"]), prep["char"]),
        ("word", word_ngrams(nt, prep["word_ng"]), prep["word"]),
    ):
        counts: dict[str, int] = {}
        for g in ngrams:
            if g in feat:
                counts[g] = counts.get(g, 0) + 1
        if not counts:
            continue
        vals = {g: c * feat[g][0] for g, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vals.values()))
        if norm == 0.0:
            continue
        for g, v in vals.items():
            contribution = (v / norm) * feat[g][1]
            if block == "char":
                spans = _spans_for_char_ngram(g, nt, res.offset_map, len(text))
            else:
                spans = _spans_for_word_ngram(g, nt, res.offset_map, len(text))
            contribs.append(Contribution(block, g, contribution, tuple(spans)))

    contribs.sort(key=lambda c: abs(c.contribution), reverse=True)
    total = sum(c.contribution for c in contribs) + export["intercept"]
    removed = [
        {"index": e.original_index, "char": e.original_char,
         "replacement": e.replacement, "category": e.category}
        for e in res.edits
        if _category(e.original_char, ord(e.original_char)) in
        ("invisible", "tatweel", "diacritic", "homoglyph", "letter_variant", "digit")
    ]
    return {
        "logit": total,
        "proba": 1.0 / (1.0 + math.exp(-total)),
        "intercept": export["intercept"],
        "top": [
            {"block": c.block, "ngram": c.ngram, "contribution": c.contribution,
             "direction": "raise" if c.contribution > 0 else "lower",
             "label": "رفع الخطر" if c.contribution > 0
             else "خفّض الخطر",
             "spans": [list(s) for s in c.original_spans]}
            for c in contribs[:top_k]
        ],
        "removed_obfuscation": removed,
        "normalized": nt,
    }


def _spans_for_word_ngram(ng: str, nt_text: str, offset_map: tuple[int, ...],
                          orig_len: int) -> list[tuple[int, int]]:
    """Map a word n-gram (tokens joined by single spaces) back to original spans by matching
    each constituent token in the normalized text."""
    spans: list[tuple[int, int]] = []
    for tok in ng.split(" "):
        for mt in _WORD_RE.finditer(nt_text):
            if mt.group(0) == tok:
                i, j = mt.start(), mt.end()
                o_start = offset_map[i] if i < len(offset_map) else orig_len
                o_end = (offset_map[j - 1] + 1) if j - 1 < len(offset_map) else orig_len
                spans.append((o_start, o_end))
    return spans


# --------------------------------------------------------------------------- pruning cost


@dataclass(frozen=True, slots=True)
class PruneCost:
    kept: int
    full: int
    val_auc_full: float
    val_auc_kept: float
    val_detect_full: float
    val_detect_kept: float
    val_fpr_kept: float
    max_score_delta: float


def _auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    p = np.array(pos)
    n = np.array(neg)
    greater = float((p[:, None] > n[None, :]).sum())
    equal = float((p[:, None] == n[None, :]).sum())
    return (greater + 0.5 * equal) / (p.size * n.size)


def pruning_cost(max_features: int | None) -> PruneCost:
    """Measure, on the validation split only, the accuracy cost of pruning to ``max_features``.

    Compares the full model to the exported (pruned) standalone scorer: AUC, detection at the
    5% threshold, pruned FPR, and the worst per-text score delta."""
    _train, val = load_train_val()
    full = build(max_features=None)
    kept = build(max_features=max_features)
    texts = [s.text for s in val]
    y = [s.y for s in val]
    sf = score_export(full, texts)
    sk = score_export(kept, texts)
    thr = kept["thresholds"]["0.05"]
    thr_full = full["thresholds"]["0.05"]
    pos_f = [sf[i] for i in range(len(y)) if y[i] == 1]
    neg_f = [sf[i] for i in range(len(y)) if y[i] == 0]
    pos_k = [sk[i] for i in range(len(y)) if y[i] == 1]
    neg_k = [sk[i] for i in range(len(y)) if y[i] == 0]
    detect_full = float(np.mean([s >= thr_full for s in pos_f])) if pos_f else float("nan")
    detect_kept = float(np.mean([s >= thr for s in pos_k])) if pos_k else float("nan")
    fpr_kept = float(np.mean([s >= thr for s in neg_k])) if neg_k else float("nan")
    return PruneCost(
        kept=kept["meta"]["kept_features"],
        full=full["meta"]["full_features"],
        val_auc_full=_auc(pos_f, neg_f),
        val_auc_kept=_auc(pos_k, neg_k),
        val_detect_full=detect_full,
        val_detect_kept=detect_kept,
        val_fpr_kept=fpr_kept,
        max_score_delta=max((abs(a - b) for a, b in zip(sf, sk, strict=True)), default=0.0),
    )


def export_json(export: dict[str, Any]) -> str:
    serializable = {k: v for k, v in export.items() if not k.startswith("_")}
    return json.dumps(serializable, ensure_ascii=False, separators=(",", ":"))
