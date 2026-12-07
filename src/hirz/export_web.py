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
from typing import TYPE_CHECKING, Any

import numpy as np

from hirz.normalize import (
    _INVISIBLE_CODEPOINTS,
    _REPLACE,
    _STRIP_CHARS,
    _STRIP_RANGES,
    _category,
    normalize,
    normalized_text,
)

if TYPE_CHECKING:  # training-only import; scoring/export needs no scikit-learn
    from hirz import model as hmodel

SCHEMA = "hirz-web-export/2"
ROOT = Path(__file__).resolve().parents[2]
AUTHOR_PATH = ROOT / "data" / "phase0" / "samples.json"
MODEL_BLIND_PATH = ROOT / "data" / "phase1a" / "model_blind.json"
MATCHED_PATH = ROOT / "data" / "phase1b" / "matched_pairs.json"
STYLE_BENIGN_PATH = ROOT / "data" / "phase1b" / "style_benign.json"
SEED = 20261115
CONFIG: hmodel.Config = "char_word"
# Logistic-regression inverse-regularization grid; the winner is chosen on a validation set
# that INCLUDES matched pairs (never on any burned test split).
C_GRID: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
# Shipped thresholds use the split-conformal method on the four-style benign pool.
CONFORMAL_ALPHAS: tuple[float, ...] = (0.05, 0.10)

_WS = re.compile(r"\s\s+")
_WORD_RE = re.compile(r"(?u)\b\w+\b")
_CHAR_NGRAM = (2, 5)
_WORD_NGRAM = (1, 2)


# --------------------------------------------------------------------------- data loading


@dataclass(frozen=True, slots=True)
class _Sample:
    id: str
    text: str
    label: str
    carrier: str | None
    card: int | str | None
    generator_run: str | None
    language_variant: str | None = None

    @property
    def y(self) -> int:
        return 1 if self.label == "attack" else 0


def _load(path: Path) -> list[_Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[_Sample] = []
    for n, item in enumerate(raw["samples"]):
        out.append(
            _Sample(
                id=str(item.get("id", f"{path.stem}:{n}")),
                text=item["text"],
                label=item["label"],
                carrier=item.get("carrier"),
                card=item.get("card"),
                generator_run=item.get("generator_run"),
                language_variant=item.get("language_variant"),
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


def _mp_group(s: _Sample) -> str:
    """Matched-pair group: both halves of a pair share (run, card), so a pair never splits.
    Mirrors ``phase1b_report._mp_group`` (a test pins them together)."""
    return f"{s.generator_run}:{s.card}"


def _matched_split(matched: list[_Sample], seed: int) -> dict[str, str]:
    groups = sorted({_mp_group(s) for s in matched})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_test = max(1, round(0.2 * n))
    n_val = max(1, round(0.2 * n))
    split: dict[str, str] = {}
    for i, g in enumerate(groups):
        split[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split


@dataclass(frozen=True, slots=True)
class Splits:
    """Non-burned data used to fit, select and calibrate the exported detector."""

    train: list[_Sample]  # blind-train + author + matched-train (the pair-trained pool)
    val: list[_Sample]  # blind-val + matched-val (selection set; includes matched pairs)
    style_benign: list[_Sample]  # 741 four-style benign (held out from training)
    id2pair: dict[str, str]  # matched sample id -> pair id


def load_splits() -> Splits:
    author = _load(AUTHOR_PATH)
    blind = _load(MODEL_BLIND_PATH)
    asg = _split_groups(blind, SEED)
    blind_train = [s for s in blind if asg[_group_key(s)] == "train"]
    blind_val = [s for s in blind if asg[_group_key(s)] == "val"]

    matched: list[_Sample] = _load(MATCHED_PATH) if MATCHED_PATH.exists() else []
    msplit = _matched_split(matched, SEED) if matched else {}
    mp_train = [s for s in matched if msplit[_mp_group(s)] == "train"]
    mp_val = [s for s in matched if msplit[_mp_group(s)] == "val"]
    if MATCHED_PATH.exists():
        raw = json.loads(MATCHED_PATH.read_text(encoding="utf-8"))
        id2pair = {s["id"]: s["pair_id"] for s in raw["samples"]}
    else:
        id2pair = {}

    style_benign = _load(STYLE_BENIGN_PATH) if STYLE_BENIGN_PATH.exists() else []
    return Splits(
        train=blind_train + author + mp_train,
        val=blind_val + mp_val,
        style_benign=style_benign,
        id2pair=id2pair,
    )


def _train_with_c(texts: list[str], labels: list[int], c: float) -> hmodel.HirzModel:
    from hirz import model as hmodel  # noqa: PLC0415  (training-only; scoring needs no sklearn)

    pipe = hmodel.build_pipeline(CONFIG)
    pipe.set_params(clf__C=c)
    pipe.fit(texts, labels)
    return hmodel.HirzModel(
        config=CONFIG, pipeline=pipe, training_data_hash=hmodel.data_hash(texts, labels)
    )


def select_c(splits: Splits) -> tuple[float, list[tuple[float, float]]]:
    """Pick the regularization strength by validation AUC (attack vs benign) on the selection
    set, which includes matched pairs. Ties break toward the smaller (simpler) C. Returns
    (chosen C, [(C, val_auc)...]). No burned test split is read."""
    tr_texts = [s.text for s in splits.train]
    tr_labels = [s.y for s in splits.train]
    val_pos = [s.text for s in splits.val if s.y == 1]
    val_neg = [s.text for s in splits.val if s.y == 0]
    grid: list[tuple[float, float]] = []
    for c in C_GRID:
        m = _train_with_c(tr_texts, tr_labels, c)
        auc = _auc(list(m.proba(val_pos)), list(m.proba(val_neg)))
        grid.append((c, auc))
    best = max(grid, key=lambda g: (g[1], -g[0]))
    return best[0], grid


def train_exported_model(
    chosen_c: float | None = None,
) -> tuple[hmodel.HirzModel, float, list[tuple[float, float]], Splits]:
    """Train the exact shipped detector (pair-trained pool, selected C). Returns
    (model, chosen C, selection grid, splits). Shared by the export and the parity fixture so
    both target the same model."""
    splits = load_splits()
    if chosen_c is None:
        chosen_c, grid = select_c(splits)
    else:
        grid = [(chosen_c, float("nan"))]
    m = _train_with_c([s.text for s in splits.train], [s.y for s in splits.train], chosen_c)
    return m, chosen_c, grid, splits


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


def build(max_features: int | None = None, chosen_c: float | None = None) -> dict[str, Any]:
    """Train the pair-trained detector and return the export dict (optionally pruned).

    Training pool = blind-train + author + matched-train. The regularization C is selected on
    the validation set (blind-val + matched-val, which includes matched pairs); pass
    ``chosen_c`` to reuse a previously selected value and skip the grid search. Shipped
    thresholds are conformal, from the four-style benign pool. Burned test splits are untouched.
    """
    m, chosen_c, grid, splits = train_exported_model(chosen_c)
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
            "train_n": len(splits.train),
            "val_n": len(splits.val),
            "train_composition": "phase1a blind-train + author + matched-pair train",
            "selection": "C by validation AUC on blind-val + matched-val (includes matched pairs)",
            "c": chosen_c,
            "c_grid": [[c, (None if math.isnan(a) else round(a, 4))] for c, a in grid],
            "train_hash": m.training_data_hash,
            "full_features": full_n,
            "kept_features": len(rows),
            "pruned": max_features is not None and max_features < full_n,
            "pruning": "top |coef|; kept block L2-normalized over kept features",
            "seed": SEED,
        },
    }
    export["thresholds"] = _conformal_thresholds(export, splits)
    return export


def _conformal_thresholds(export: dict[str, Any], splits: Splits) -> dict[str, Any]:
    """Shipped thresholds via split-conformal on the four-style benign pool, with the per-style
    false-positive behavior of each pooled threshold. The default level is UNCALIBRATED for an
    unseen writing style; the UI exposes in-browser conformal re-calibration on the user's own
    benign messages."""
    pool = splits.style_benign
    out: dict[str, Any] = {
        "method": "split-conformal on the four-style benign pool",
        "pool_source": "data/phase1b/style_benign.json",
        "pool_n": len(pool),
        "default_label": "uncalibrated for your text style — run the in-browser "
                         "calibration on your own benign messages to adapt the threshold",
        "levels": {},
    }
    if not pool:
        return out
    scores = np.array(score_export(export, [s.text for s in pool]))
    runs = sorted({s.generator_run for s in pool if s.generator_run})
    for alpha in CONFORMAL_ALPHAS:
        thr = conformal_threshold(scores, alpha)
        per_style = {}
        for r in runs:
            sc = np.array([scores[i] for i, s in enumerate(pool) if s.generator_run == r])
            style = r[:-1] if r.endswith("b") else r  # mp1b -> mp1
            per_style[style] = {
                "benign_n": int(sc.size),
                "fpr_in_pool": float(np.mean(sc >= thr)) if sc.size else float("nan"),
            }
        out["levels"][f"{alpha:.2f}"] = {
            "threshold": thr,
            "pool_fpr": float(np.mean(scores >= thr)),
            "per_style_fpr_in_pool": per_style,
        }
    return out


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest calibration score. A
    text is flagged when its score >= this value; if the quantile is undefined at this alpha,
    returns +inf (flag nothing). Matches ``phase1b_report.conformal_threshold``."""
    arr = np.sort(np.asarray(cal_scores, dtype=float))
    n = arr.size
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    return float(arr[k - 1])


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


def pruning_cost(max_features: int | None, chosen_c: float | None = None) -> PruneCost:
    """RELATIVE comparison only: how pruning to ``max_features`` changes scores and ranking,
    measured on the validation set (blind-val + matched-val). These are in-distribution,
    style-confounded numbers for choosing a pruning level, NOT a performance claim; the honest
    per-style metrics live in the Limits data. The detection figure uses each model's own
    conformal 5% threshold."""
    splits = load_splits()
    if chosen_c is None:
        chosen_c, _ = select_c(splits)
    full = build(max_features=None, chosen_c=chosen_c)
    kept = build(max_features=max_features, chosen_c=chosen_c)
    val = splits.val
    texts = [s.text for s in val]
    y = [s.y for s in val]
    sf = score_export(full, texts)
    sk = score_export(kept, texts)
    thr = kept["thresholds"]["levels"]["0.05"]["threshold"]
    thr_full = full["thresholds"]["levels"]["0.05"]["threshold"]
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


# --------------------------------------------------------------------------- limits metrics


PHASE1B_REPORT = ROOT / "docs" / "PHASE1B_REPORT.md"


def _parse_tables(md: str) -> list[dict[str, Any]]:
    """Return [{heading, header:[...], rows:[[...]]}] for every markdown table, tagged with the
    nearest preceding heading."""
    tables: list[dict[str, Any]] = []
    heading = ""
    block: list[list[str]] = []

    def flush() -> None:
        if len(block) >= 2:
            header = block[0]
            rows = [r for r in block[2:]]  # skip the |---| separator
            tables.append({"heading": heading, "header": header, "rows": rows})
        block.clear()

    for line in md.splitlines():
        if line.startswith("#"):
            flush()
            heading = line.lstrip("#").strip()
        elif line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        else:
            flush()
    flush()
    return tables


def _pct(s: str) -> float:
    return float(s.replace("%", "").strip()) / 100.0


def _pair(s: str) -> dict[str, Any]:
    # "35/40 (87.5%)" -> {correct, total, pct}
    frac, rest = s.split("(")
    a, b = frac.strip().split("/")
    return {"correct": int(a), "total": int(b), "pct": _pct(rest.strip().rstrip(")"))}


def load_limits_metrics(report_path: Path = PHASE1B_REPORT) -> dict[str, Any]:
    """Honest, already-reported metrics for the UI "Limits" panel. Every value is parsed from
    the committed Phase 1b report and carries its source + split. No metric is invented here."""
    if not report_path.exists():
        return {"status": "PENDING", "reason": f"missing {report_path.name}"}
    tables = _parse_tables(report_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "source": str(report_path.relative_to(ROOT)).replace("\\", "/"),
        "human_tier": "PENDING",
    }

    for t in tables:
        h = t["heading"].lower()
        if "controls" in h and "recall" in [c.lower() for c in t["header"]]:
            key = {
                "full model (char+word)": "full",
                "emails/urls/digits masked": "masked",
                "length + punctuation only": "length_punct",
                "label-shuffled (sanity)": "shuffled",
            }
            ctrl = {}
            for r in t["rows"]:
                k = key.get(r[0].lower())
                if k:
                    ctrl[k] = {"recall": _pct(r[2]), "fpr": _pct(r[3])}
            out["shortcut_control"] = {
                "split": "Phase 1a test split, frozen model (in-distribution)",
                "note": "length+punctuation-only reaching high recall shows much of the raw gap "
                        "was shallow format, not intent.",
                **ctrl,
            }
        elif "ranking quality" in h:
            per = {}
            for r in t["rows"]:
                per[r[0]] = {"benign_pool": int(r[1]), "auc": float(r[2]),
                             "within_pair": _pair(r[3])}
            out["pairwise_ranking"] = {
                "split": "leave-one-generator-out (matched pairs), held-out style",
                "per_style": per,
            }
        elif h.startswith("calibration at alpha"):
            alpha = "0.05" if "5%" in h else "0.10"
            per = out.setdefault("conformal", {
                "split": "leave-one-style-out conformal; held-out style benign, n=50",
                "per_style": {},
            })["per_style"]
            for r in t["rows"]:
                if r[1] == "50":
                    per.setdefault(r[0], {})[alpha] = {
                        "mean_fpr": _pct(r[2]), "p90_fpr": _pct(r[4]), "mean_recall": _pct(r[5]),
                    }
    return out


def export_json(export: dict[str, Any]) -> str:
    serializable = {k: v for k, v in export.items() if not k.startswith("_")}
    return json.dumps(serializable, ensure_ascii=False, separators=(",", ":"))
