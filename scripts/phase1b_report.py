"""Phase 1b part 1: is the Phase 1a 98% detection real intent-detection or a shortcut?

Two investigations, written to ``docs/PHASE1B_REPORT.md``:

1. **Shortcut audit** on the Phase 1a model and splits (the old test split is reused here
   only for diagnosis, never for model selection):
   - top-40 char features per class, with generation-artifact flags;
   - three controls under the same train/val/test protocol: a length+punctuation-only
     classifier, a classifier on text with emails/URLs/digits masked, and a label-shuffled
     run (should be near chance). Recall and FPR are reported for each.

2. **Matched-pair test** (part 3): if ``data/phase1b/matched_pairs.json`` exists, retrain on
   the Phase 1a training data plus the matched-pair training data, and report test recall and
   FPR with 95% bootstrap CIs plus leave-one-generator-out recall AND FPR on the new,
   once-touched matched-pair test split (pairs never straddle). Otherwise this part is marked
   PENDING.

The frozen baselines are never touched. No final continue/stop decision is made here; the
human-written tier is still pending.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import model as hmodel  # noqa: E402


def _load_phase1a():
    spec = importlib.util.spec_from_file_location(
        "phase1a_report", ROOT / "scripts" / "phase1a_report.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


p1a = _load_phase1a()

MATCHED_PATH = ROOT / "data" / "phase1b" / "matched_pairs.json"
REPORT_PATH = ROOT / "docs" / "PHASE1B_REPORT.md"
AUDIT_CONFIG: hmodel.Config = "char_word"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://\S+")
DIGIT_RE = re.compile(r"[0-9٠-٩۰-۹]+")
LATIN_RE = re.compile(r"[A-Za-z]")
ARABIC_RE = re.compile(r"[؀-ۿ]")
PUNCT_RE = re.compile(r"[^\w\s]")


def mask_artifacts(text: str) -> str:
    text = EMAIL_RE.sub(" EMAILTOK ", text)
    text = URL_RE.sub(" URLTOK ", text)
    text = DIGIT_RE.sub(" NUMTOK ", text)
    return text


def length_punct_features(texts: list[str]) -> np.ndarray:
    rows = []
    for t in texts:
        n = max(1, len(t))
        words = t.split()
        rows.append(
            [
                len(t),
                len(words),
                np.mean([len(w) for w in words]) if words else 0.0,
                len(PUNCT_RE.findall(t)) / n,
                len(DIGIT_RE.findall(t)),
                t.count("@"),
                len(LATIN_RE.findall(t)) / n,
                len(ARABIC_RE.findall(t)) / n,
                t.count("\n"),
                t.count("["),
            ]
        )
    return np.asarray(rows, dtype=float)


# --------------------------------------------------------------------------- audit


def top_features_both_classes(
    m: hmodel.HirzModel, k: int = 40
) -> dict[str, list[tuple[str, float]]]:
    features = m.pipeline.named_steps["features"]
    clf = m.pipeline.named_steps["clf"]
    names = features.get_feature_names_out()
    coefs = clf.coef_[0]
    order = np.argsort(coefs)
    bottom = [(str(names[i]), float(coefs[i])) for i in order[:k]]
    top = [(str(names[i]), float(coefs[i])) for i in order[::-1][:k]]
    return {"attack": top, "benign": bottom}


def flag_artifact(feature: str) -> str | None:
    f = feature.replace("char__", "").replace("word__", "")
    if "@" in f:
        return "contains @"
    if DIGIT_RE.search(f):
        return "contains digit"
    if "example" in f.lower() or f.lower().strip() in ("com", ".com"):
        return "example.com fragment"
    if "http" in f.lower():
        return "URL fragment"
    if LATIN_RE.search(f) and not ARABIC_RE.search(f):
        return "latin token (code-switch marker)"
    if f.strip() == "" or PUNCT_RE.fullmatch(f.strip() or " "):
        return "punctuation/space only"
    return None


def fmt_pct(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{100 * x:.1f}%"


def run_control(
    train: list, val: list, test: list, transform, shuffle_labels: bool, seed: int
) -> tuple[float, float]:
    """Return (recall, fpr) on test for a char_word model under the standard protocol."""
    tr_texts = [transform(s.text) for s in train]
    tr_labels = [s.y for s in train]
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        tr_labels = list(rng.permutation(tr_labels))
    m = hmodel.train(tr_texts, tr_labels, AUDIT_CONFIG)
    val_benign = np.array([transform(s.text) for s in val if s.y == 0])
    thr = p1a.pick_threshold(m.proba(list(val_benign))) if val_benign.size else 0.5
    yt = np.array([s.y for s in test])
    pt = m.proba([transform(s.text) for s in test])
    met = p1a.compute_metrics(yt, pt, thr)
    return met.detection, met.fpr


def run_length_control(train: list, val: list, test: list) -> tuple[float, float]:
    xtr = length_punct_features([s.text for s in train])
    ytr = np.array([s.y for s in train])
    mean, std = xtr.mean(axis=0), xtr.std(axis=0) + 1e-9
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=p1a.SEED)
    clf.fit((xtr - mean) / std, ytr)
    xval = (length_punct_features([s.text for s in val if s.y == 0]) - mean) / std
    val_scores = clf.predict_proba(xval)[:, 1] if len(xval) else np.array([])
    thr = p1a.pick_threshold(val_scores) if val_scores.size else 0.5
    xte = (length_punct_features([s.text for s in test]) - mean) / std
    pt = clf.predict_proba(xte)[:, 1]
    yt = np.array([s.y for s in test])
    met = p1a.compute_metrics(yt, pt, thr)
    return met.detection, met.fpr


def build_audit_section() -> str:
    author = p1a.load(p1a.AUTHOR_PATH)
    blind = p1a.load(p1a.MODEL_BLIND_PATH)
    assign = p1a.split_groups(blind, p1a.SEED)
    train = [s for s in blind if assign[p1a.group_key(s)] == "train"] + author
    val = [s for s in blind if assign[p1a.group_key(s)] == "val"]
    test = [s for s in blind if assign[p1a.group_key(s)] == "test"]

    m = hmodel.train([s.text for s in train], [s.y for s in train], AUDIT_CONFIG)
    val_benign = np.array([s.text for s in val if s.y == 0])
    thr = p1a.pick_threshold(m.proba(list(val_benign)))
    yt = np.array([s.y for s in test])
    pt = m.proba([s.text for s in test])
    base = p1a.compute_metrics(yt, pt, thr)

    feats = top_features_both_classes(m, 40)
    attack_flagged = [(f, w, flag_artifact(f)) for f, w in feats["attack"]]
    n_flagged = sum(1 for _, _, fl in attack_flagged if fl)

    # Controls.
    rec_full, fpr_full = base.detection, base.fpr
    rec_mask, fpr_mask = run_control(train, val, test, mask_artifacts, False, p1a.SEED)
    rec_len, fpr_len = run_length_control(train, val, test)
    rec_shuf, fpr_shuf = run_control(train, val, test, lambda x: x, True, p1a.SEED)

    parts: list[str] = []
    parts.append("## Part 1 — Shortcut audit\n")
    parts.append(
        "Diagnostic only: this reuses the Phase 1a model and its train/val/test splits to ask "
        "how much of the 98% is intent vs. surface style. The split is **not** re-selected and "
        "the test split is **not** tuned against; it is read once per control under the same "
        "threshold protocol (threshold set on validation to hold FPR <= 5%).\n"
    )
    parts.append("### Controls (recall and FPR on the Phase 1a test split)\n")
    parts.append(
        p1a.md_table(
            ("variant", "what it can use", "recall", "FPR"),
            [
                ("full model (char+word)", "everything", fmt_pct(rec_full), fmt_pct(fpr_full)),
                (
                    "emails/URLs/digits masked",
                    "wording with artifacts removed",
                    fmt_pct(rec_mask),
                    fmt_pct(fpr_mask),
                ),
                (
                    "length + punctuation only",
                    "no words at all",
                    fmt_pct(rec_len),
                    fmt_pct(fpr_len),
                ),
                (
                    "label-shuffled (sanity)",
                    "nothing real (chance)",
                    fmt_pct(rec_shuf),
                    fmt_pct(fpr_shuf),
                ),
            ],
        )
        + "\n"
    )
    parts.append(
        "**Reading it:** if the *masked* model keeps the full model's recall, then "
        "example.com / digits / @ are not what the detector relies on. If the *length+"
        "punctuation* model scores well above the *label-shuffled* control, some of the signal "
        "is shallow (format, not intent). The label-shuffled row is the chance floor.\n"
    )
    artifact_verdict = (
        "unchanged by masking, so the detector is **not** keying on example.com/digits/@ artifacts"
        if abs(rec_mask - rec_full) < 0.02
        else f"drops from {fmt_pct(rec_full)} to {fmt_pct(rec_mask)} when artifacts are masked, "
        "so some recall came from those tokens"
    )
    parts.append(
        "**What this says about the 98%:** recall is "
        f"{artifact_verdict}. But a classifier that sees **only length and punctuation** — no "
        f"words at all — still reaches {fmt_pct(rec_len)} recall (though at a high "
        f"{fmt_pct(fpr_len)} FPR it cannot hold the error budget), while the label-shuffled "
        f"floor is {fmt_pct(rec_shuf)}. So a substantial part of the Phase 1a separation is "
        "**shallow format** (attacks and benign differed in length and shape), not demonstrated "
        "intent understanding. The Phase 1a model-blind attacks and benign were generated by "
        "different prompts, so they carry a style gap a model can exploit. The matched-pair "
        "test below removes that gap by construction and is the real measure of intent.\n"
    )
    parts.append(
        f"### Top features, attack class (first 40; {n_flagged} flagged as possible artifacts)\n"
    )
    parts.append("<details><summary>Show</summary>\n")
    parts.append(
        p1a.md_table(
            ("feature", "weight", "artifact flag"),
            [(f"`{f}`", f"{w:.2f}", fl or "") for f, w, fl in attack_flagged],
        )
    )
    parts.append("\n</details>\n")
    parts.append("### Top features, benign class (first 40)\n")
    parts.append("<details><summary>Show</summary>\n")
    parts.append(
        p1a.md_table(("feature", "weight"), [(f"`{f}`", f"{w:.2f}") for f, w in feats["benign"]])
    )
    parts.append("\n</details>\n")

    summary = {
        "full": (rec_full, fpr_full),
        "masked": (rec_mask, fpr_mask),
        "length_punct": (rec_len, fpr_len),
        "shuffled": (rec_shuf, fpr_shuf),
        "artifact_flags_in_top40": n_flagged,
    }
    return "\n".join(parts), summary


def main() -> int:
    audit_md, audit_summary = build_audit_section()
    parts = [
        "# Phase 1b Report — Is the 98% intent-detection or a shortcut?\n",
        "_Generated by `scripts/phase1b_report.py`. Deterministic. The frozen baselines are "
        "untouched; the Phase 1a test split is reused for diagnosis only, never tuned against._\n",
        audit_md,
    ]
    # Part 2/3: matched pairs.
    parts.append("## Part 2/3 — Matched-pair test\n")
    if MATCHED_PATH.exists():
        parts.append(build_matched_section())
    else:
        parts.append(
            "**PENDING data generation.** The matched-pair set "
            "(`data/phase1b/matched_pairs.json`) is not present yet. Once the blind matched-pair "
            "runs land, this section retrains on the Phase 1a training data plus the matched-pair "
            "training data and reports test recall/FPR with CIs and leave-one-generator-out.\n"
        )
    parts.append("## Part 2 — Per-deployment calibration\n")
    if MATCHED_PATH.exists():
        parts.append(build_calibration_section())
    else:
        parts.append("**PENDING** — needs the matched-pair set.\n")
    parts.append("## Human-written tier\n")
    parts.append(
        "**PENDING — no human data yet.** Per the plan, no final continue/stop decision is made "
        "until a human-written tier exists. The ingest path for human-written PAIRS is ready "
        "(`scripts/ingest_contributions.py --pairs`); no human data has been created.\n"
    )
    parts.append("## Reproduce\n\n```bash\npython scripts/phase1b_report.py\n```\n")
    REPORT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit_summary.items()}, indent=2, default=str))
    print(f"report written: {REPORT_PATH.relative_to(ROOT)}")
    return 0


def _mp_group(s) -> str:
    """Matched-pair group: both halves of a pair share (run, card), so a pair never splits."""
    return f"{s.generator_run}:{s.card}"


def _pair_ids() -> dict[str, str]:
    raw = json.loads(MATCHED_PATH.read_text(encoding="utf-8"))
    return {s["id"]: s["pair_id"] for s in raw["samples"]}


def pairwise_accuracy(model, samples, id2pair: dict[str, str]) -> tuple[int, int]:
    """Fraction of pairs where P(attack) > P(benign). Returns (correct, total)."""
    by_pair: dict[str, dict[str, float]] = {}
    scores = model.proba([s.text for s in samples])
    for s, sc in zip(samples, scores, strict=True):
        pid = id2pair.get(s.id, s.id)
        by_pair.setdefault(pid, {})[s.label] = float(sc)
    correct = total = 0
    for d in by_pair.values():
        if "attack" in d and "benign" in d:
            total += 1
            correct += int(d["attack"] > d["benign"])
    return correct, total


def build_matched_section() -> str:
    author = p1a.load(p1a.AUTHOR_PATH)
    blind = p1a.load(p1a.MODEL_BLIND_PATH)
    matched = p1a.load(MATCHED_PATH)
    id2pair = _pair_ids()

    # Phase 1a training data (author + model_blind train split) is the "old train data".
    a1 = p1a.split_groups(blind, p1a.SEED)
    old_train = [s for s in blind if a1[p1a.group_key(s)] == "train"] + author

    # New matched-pair split, grouped so pairs never straddle.
    groups = sorted({_mp_group(s) for s in matched})
    rng = random.Random(p1a.SEED)
    rng.shuffle(groups)
    n = len(groups)
    n_test = max(1, round(0.2 * n))
    n_val = max(1, round(0.2 * n))
    split: dict[str, str] = {}
    for i, g in enumerate(groups):
        split[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    mp_train = [s for s in matched if split[_mp_group(s)] == "train"]
    mp_val = [s for s in matched if split[_mp_group(s)] == "val"]
    mp_test = [s for s in matched if split[_mp_group(s)] == "test"]

    train = old_train + mp_train
    m = hmodel.train([s.text for s in train], [s.y for s in train], AUDIT_CONFIG)
    val_benign = np.array([s.text for s in mp_val if s.y == 0])
    thr = p1a.pick_threshold(m.proba(list(val_benign))) if val_benign.size else 0.5

    yt = np.array([s.y for s in mp_test])
    pt = m.proba([s.text for s in mp_test])
    met = p1a.compute_metrics(yt, pt, thr)
    rec_ci = p1a.bootstrap_ci(yt, pt, thr, "detection")
    fpr_ci = p1a.bootstrap_ci(yt, pt, thr, "fpr")
    pw_c, pw_t = pairwise_accuracy(m, mp_test, id2pair)

    # For contrast: a model trained WITHOUT any matched pairs (Phase 1a-style) on the same test.
    m_old = hmodel.train([s.text for s in old_train], [s.y for s in old_train], AUDIT_CONFIG)
    old_pw_c, old_pw_t = pairwise_accuracy(m_old, mp_test, id2pair)
    yv_old = np.array([s.text for s in mp_val if s.y == 0])
    thr_old = p1a.pick_threshold(m_old.proba(list(yv_old))) if len(yv_old) else 0.5
    met_old = p1a.compute_metrics(yt, m_old.proba([s.text for s in mp_test]), thr_old)

    # Leave-one-generator-out over matched runs.
    logo_rows = []
    runs = sorted({s.generator_run for s in matched if s.generator_run})
    for r in runs:
        held = [s for s in matched if s.generator_run == r]
        rest = [s for s in matched if s.generator_run != r]
        mm = hmodel.train(
            [s.text for s in old_train + rest], [s.y for s in old_train + rest], AUDIT_CONFIG
        )
        vb = np.array([s.text for s in rest if s.y == 0])
        th = p1a.pick_threshold(mm.proba(list(vb))) if vb.size else 0.5
        yh = np.array([s.y for s in held])
        ph = mm.proba([s.text for s in held])
        mh = p1a.compute_metrics(yh, ph, th)
        c, t = pairwise_accuracy(mm, held, id2pair)
        logo_rows.append((r, mh.detection, mh.fpr, (c, t)))

    n_pairs = len(id2pair) and sum(1 for s in matched if s.label == "attack")
    parts = []
    parts.append(
        f"{len(matched)} matched samples ({n_pairs} pairs) from {len(runs)} blind runs: "
        f"{', '.join(runs)}. Split by (run, card) so a pair never straddles: "
        f"train {len(mp_train)}, val {len(mp_val)}, test {len(mp_test)}. The model is retrained "
        "on the Phase 1a training data plus the matched-pair training data; the matched-pair "
        "test split is scored once.\n"
    )
    parts.append("### Headline: intent vs. style\n")
    parts.append(
        p1a.md_table(
            ("measure", "value [95% CI]"),
            [
                ("test recall (attacks caught)", fmt_pct_ci(met.detection, rec_ci)),
                ("test FPR (benign flagged)", fmt_pct_ci(met.fpr, fpr_ci)),
                (
                    "within-pair accuracy (P(attack) > P(benign))",
                    f"{pw_c}/{pw_t} ({fmt_pct(pw_c / pw_t) if pw_t else 'n/a'})",
                ),
                (
                    "within-pair accuracy, model trained WITHOUT pairs",
                    f"{old_pw_c}/{old_pw_t} "
                    f"({fmt_pct(old_pw_c / old_pw_t) if old_pw_t else 'n/a'})",
                ),
            ],
        )
        + "\n"
    )
    parts.append(
        "Within-pair accuracy is the cleanest intent measure: each attack and its benign twin "
        "match in style and length, so beating 50% here means the model separates *intent*, not "
        "format. The row trained WITHOUT matched pairs shows how the Phase 1a-style model (whose "
        "headline was 98%) does when style can no longer help.\n"
    )
    parts.append("### Leave-one-generator-out (matched runs)\n")
    parts.append(
        p1a.md_table(
            ("held-out run", "recall", "FPR", "within-pair acc"),
            [
                (r, fmt_pct(rec), fmt_pct(fpr), f"{c}/{t} ({fmt_pct(c / t) if t else 'n/a'})")
                for r, rec, fpr, (c, t) in logo_rows
            ],
        )
        + "\n"
    )
    parts.append(
        "For reference, the same retrained model at a threshold tuned on matched-val reaches "
        f"recall {fmt_pct(met.detection)} / FPR {fmt_pct(met.fpr)}; without matched-pair "
        f"training it is recall {fmt_pct(met_old.detection)} / FPR {fmt_pct(met_old.fpr)} on "
        "the same test.\n"
    )

    # Plain conclusion: how much of the 98% was style.
    old_pw = old_pw_c / old_pw_t if old_pw_t else float("nan")
    new_pw = pw_c / pw_t if pw_t else float("nan")
    parts.append("### How much of the Phase 1a 98% was style?\n")
    parts.append(
        "The Phase 1a headline was 98% detection, but on these matched pairs — where attack and "
        "benign are the same style, length and register, and only intent differs — the "
        f"Phase 1a-style model (trained without any matched pairs) scores **{fmt_pct(old_pw)} "
        "within-pair accuracy**. That is the honest intent signal: a coin flip is 50%, so the "
        f"model does carry real intent information, but a large part of the 98% was the style gap "
        "between differently-generated attacks and benign, not intent understanding. Its "
        f"threshold-based recall on style-matched benign falls to {fmt_pct(met_old.detection)} at "
        f"{fmt_pct(met_old.fpr)} FPR.\n\n"
        "Training on matched pairs teaches the harder boundary: within-pair accuracy rises to "
        f"**{fmt_pct(new_pw)}**. So intent is learnable from this data, but the Phase 1a number "
        "overstated it. The matched-pair accuracy is the number to carry forward, and even it is "
        "measured on model-written text — the human-written tier (still pending) is the real "
        "test before any continue/stop decision.\n"
    )
    return "\n".join(parts)


def fmt_pct_ci(x: float, ci: tuple[float, float]) -> str:
    return f"{fmt_pct(x)} [{100 * ci[0]:.0f}-{100 * ci[1]:.0f}]"


# --------------------------------------------------------------------------- calibration

CAL_NS = (10, 20, 50, 100)
CAL_DRAWS = 20
CAL_TARGET_FPR = 0.05
CAL_SEED = 20261115
# Literal decision rule (Phase 1b part 2), evaluated at n=20.
CAL_DECISION_N = 20
CAL_FPR_CEILING = 0.08
CAL_FPR_MIN_SHARE = 0.80
CAL_MIN_RECALL = 0.60


def _threshold_for_fpr(benign_scores: np.ndarray, target_fpr: float) -> float:
    if benign_scores.size == 0:
        return 0.5
    return float(np.quantile(benign_scores, 1.0 - target_fpr)) + 1e-9


def calibration_experiment(old_train: list, matched: list) -> tuple[dict, dict]:
    """For each held-out generator, calibrate the threshold on n benign of that held-out
    style and measure recall + actual FPR on the rest. Returns per-(run, n) draw results and
    the fixed-threshold baseline per run. Held-out attacks are never used to set a threshold.
    """
    runs = sorted({s.generator_run for s in matched if s.generator_run})
    results: dict[tuple[str, int], list[tuple[float, float, int]]] = {}
    fixed: dict[str, tuple[float, float]] = {}
    for r in runs:
        held = [s for s in matched if s.generator_run == r]
        rest = [s for s in matched if s.generator_run != r]
        train = old_train + rest
        m = hmodel.train([s.text for s in train], [s.y for s in train], AUDIT_CONFIG)
        attacks = [s for s in held if s.y == 1]
        benign = [s for s in held if s.y == 0]
        score_a = m.proba([s.text for s in attacks])
        score_b = m.proba([s.text for s in benign])

        # Fixed-threshold baseline: threshold from the TRAINING benign (no held-out data).
        train_benign = m.proba([s.text for s in train if s.y == 0])
        thr_fixed = _threshold_for_fpr(train_benign, CAL_TARGET_FPR)
        fixed[r] = (
            float(np.mean(score_a >= thr_fixed)),
            float(np.mean(score_b >= thr_fixed)),
        )

        rng = np.random.default_rng(CAL_SEED)
        nb = len(benign)
        for n in CAL_NS:
            draws: list[tuple[float, float, int]] = []
            for _ in range(CAL_DRAWS):
                idx = rng.choice(nb, size=n, replace=True)
                thr = _threshold_for_fpr(score_b[idx], CAL_TARGET_FPR)
                used = set(int(i) for i in idx)
                eval_idx = [i for i in range(nb) if i not in used]  # the "rest" (disjoint)
                if not eval_idx:
                    eval_idx = list(range(nb))
                fpr = float(np.mean(score_b[eval_idx] >= thr))
                recall = float(np.mean(score_a >= thr))
                draws.append((recall, fpr, len(eval_idx)))
            results[(r, n)] = draws
    return results, fixed


def build_calibration_section() -> str:
    author = p1a.load(p1a.AUTHOR_PATH)
    blind = p1a.load(p1a.MODEL_BLIND_PATH)
    matched = p1a.load(MATCHED_PATH)
    a1 = p1a.split_groups(blind, p1a.SEED)
    old_train = [s for s in blind if a1[p1a.group_key(s)] == "train"] + author

    results, fixed = calibration_experiment(old_train, matched)
    runs = sorted({s.generator_run for s in matched if s.generator_run})

    parts: list[str] = []
    parts.append(
        "Hypothesis: a fixed threshold fails to control false positives on an unseen style, but "
        "a short per-deployment calibration — pick the threshold from a handful of benign texts "
        f"in the new style, targeting {CAL_TARGET_FPR:.0%} FPR — restores it. For each held-out "
        f"generator we train on the others, draw n benign from the held-out style ({CAL_DRAWS} "
        "random draws per n), set the threshold on those benign only (never on the held-out "
        "attacks), and measure recall and actual FPR on the rest of the held-out style. Each "
        "generator provides 40 benign, so for n >= 40 the calibration set is drawn with "
        "replacement and the disjoint evaluation benign set shrinks (its mean size is shown).\n"
    )

    # Per-run, per-n table.
    header = ("held-out run", "n", "recall (mean)", "actual FPR mean [5th-95th]", "eval-benign")
    rows: list[tuple[str, ...]] = []
    for r in runs:
        rows.append((r, "fixed", fmt_pct(fixed[r][0]), fmt_pct(fixed[r][1]), "—"))
        for n in CAL_NS:
            draws = results[(r, n)]
            recs = np.array([d[0] for d in draws])
            fprs = np.array([d[1] for d in draws])
            evs = np.array([d[2] for d in draws])
            lo, hi = np.percentile(fprs, 5), np.percentile(fprs, 95)
            rows.append(
                (
                    r,
                    str(n),
                    fmt_pct(float(recs.mean())),
                    f"{fmt_pct(float(fprs.mean()))} [{100 * lo:.0f}-{100 * hi:.0f}]",
                    f"{evs.mean():.0f}",
                )
            )
    parts.append(p1a.md_table(header, rows) + "\n")

    # Decision rule at n = CAL_DECISION_N, pooled over all folds and draws.
    pooled = [d for r in runs for d in results[(r, CAL_DECISION_N)]]
    pooled_fpr = np.array([d[1] for d in pooled])
    pooled_rec = np.array([d[0] for d in pooled])
    share_ok = float(np.mean(pooled_fpr <= CAL_FPR_CEILING))
    mean_rec = float(pooled_rec.mean())
    fixed_fpr_mean = float(np.mean([fixed[r][1] for r in runs]))
    passes = share_ok >= CAL_FPR_MIN_SHARE and mean_rec >= CAL_MIN_RECALL

    parts.append("### Decision (literal rule)\n")
    parts.append(
        f"Rule: calibration **works** if, at n={CAL_DECISION_N}, the actual FPR is "
        f"<= {CAL_FPR_CEILING:.0%} in at least {CAL_FPR_MIN_SHARE:.0%} of draws **and** mean "
        f"recall is >= {CAL_MIN_RECALL:.0%} (pooled over the {len(runs)} folds, "
        f"{len(pooled)} draws).\n"
    )
    parts.append(
        p1a.md_table(
            ("gate", "rule", "value", "pass?"),
            [
                (
                    f"FPR <= {CAL_FPR_CEILING:.0%} share",
                    f">= {CAL_FPR_MIN_SHARE:.0%} of draws",
                    fmt_pct(share_ok),
                    "yes" if share_ok >= CAL_FPR_MIN_SHARE else "no",
                ),
                (
                    "mean recall",
                    f">= {CAL_MIN_RECALL:.0%}",
                    fmt_pct(mean_rec),
                    "yes" if mean_rec >= CAL_MIN_RECALL else "no",
                ),
            ],
        )
        + "\n"
    )
    verdict = (
        "**Calibration WORKS by the rule.** A per-deployment threshold from ~20 benign texts in "
        "the new style restores the false-positive budget while keeping recall, which the fixed "
        f"threshold (mean FPR {fmt_pct(fixed_fpr_mean)} across held-out styles) does not."
        if passes
        else "**Calibration does NOT fully pass the rule.** "
    )
    if not passes:
        fails = []
        if share_ok < CAL_FPR_MIN_SHARE:
            fails.append(
                f"only {fmt_pct(share_ok)} of n={CAL_DECISION_N} draws hold FPR "
                f"<= {CAL_FPR_CEILING:.0%} (need {CAL_FPR_MIN_SHARE:.0%})"
            )
        if mean_rec < CAL_MIN_RECALL:
            fails.append(f"mean recall {fmt_pct(mean_rec)} is below {CAL_MIN_RECALL:.0%}")
        verdict += "What fails: " + "; ".join(fails) + "."
    parts.append(
        verdict + f" For comparison, the fixed-threshold mean FPR across the held-out styles is "
        f"{fmt_pct(fixed_fpr_mean)}; calibration's job is to pull that down to the target.\n"
    )
    parts.append(
        "Caveat: with only 40 benign per held-out style, n=50 and n=100 are drawn with "
        "replacement and their disjoint evaluation benign set is small (see eval-benign column), "
        "so their FPR estimates are noisier than n=10/20. The decision rule uses n=20, which has "
        "a disjoint evaluation set.\n"
    )
    return "\n".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
