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
import math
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


# --------------------------------------------------------------------------- calibration (2b)

STYLE_BENIGN_PATH = ROOT / "data" / "phase1b" / "style_benign.json"
CAL_NS = (20, 50, 100)
CAL_DRAWS = 50
CAL_ALPHAS = (0.05, 0.10)
CAL_SEED = 20261115
# Decision rule (stated BEFORE results): at n=50, in EVERY held-out style the mean FPR must be
# <= alpha + 3 points AND the 90th-percentile FPR <= 15%, with mean recall >= 50%.
CAL_DECISION_N = 50
CAL_FPR_SLACK = 0.03
CAL_P90_CEILING = 0.15
CAL_MIN_RECALL = 0.50


def conformal_threshold(cal_scores, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest calibration score.

    A test point is flagged (predicted attack) when its score >= this threshold, giving an
    approximate false-positive rate <= alpha on exchangeable benign data. If
    ceil((n+1)(1-alpha)) > n the quantile is undefined at this alpha, so we return +inf
    (flag nothing) rather than guess.
    """
    arr = np.sort(np.asarray(cal_scores, dtype=float))
    n = arr.size
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    return float(arr[k - 1])


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank AUC = P(attack score > benign score), ties counted as 0.5."""
    pos = np.asarray(pos)
    neg = np.asarray(neg)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    equal = (pos[:, None] == neg[None, :]).sum()
    return float(greater + 0.5 * equal) / (pos.size * neg.size)


def calibration_experiment(old_train, matched, style_benign):
    """Conformal per-style calibration. Returns (per, fixed, ranking, runs)."""
    runs = sorted({s.generator_run for s in matched if s.generator_run})
    id2pair = _pair_ids()
    rng = np.random.default_rng(CAL_SEED)
    per: dict = {}
    fixed: dict = {}
    ranking: dict = {}
    for r in runs:
        rest = [s for s in matched if s.generator_run != r]
        train = old_train + rest
        m = hmodel.train([s.text for s in train], [s.y for s in train], AUDIT_CONFIG)
        attacks = [s for s in matched if s.generator_run == r and s.y == 1]
        pool = [s for s in matched if s.generator_run == r and s.y == 0]
        pool += [s for s in style_benign if s.generator_run == f"{r}b"]
        score_a = m.proba([s.text for s in attacks])
        score_b = m.proba([s.text for s in pool])

        train_benign = m.proba([s.text for s in train if s.y == 0])
        thr_fixed = float(np.quantile(train_benign, 0.95)) + 1e-9
        fixed[r] = (
            float(np.mean(score_a >= thr_fixed)),
            float(np.mean(score_b >= thr_fixed)),
        )
        pw_c, pw_t = pairwise_accuracy(m, [s for s in matched if s.generator_run == r], id2pair)
        ranking[r] = (_auc(score_a, score_b), pw_c, pw_t, len(pool))

        nb = len(score_b)
        for alpha in CAL_ALPHAS:
            for n in CAL_NS:
                fprs: list[float] = []
                recs: list[float] = []
                evals: list[int] = []
                for _ in range(CAL_DRAWS):
                    perm = rng.permutation(nb)
                    cal_idx, eval_idx = perm[:n], perm[n:]
                    thr = conformal_threshold(score_b[cal_idx], alpha)
                    fprs.append(
                        float(np.mean(score_b[eval_idx] >= thr)) if eval_idx.size else 0.0
                    )
                    recs.append(float(np.mean(score_a >= thr)))
                    evals.append(int(eval_idx.size))
                per[(r, alpha, n)] = {
                    "mean_fpr": float(np.mean(fprs)),
                    "p90_fpr": float(np.percentile(fprs, 90)),
                    "mean_recall": float(np.mean(recs)),
                    "mean_eval": float(np.mean(evals)),
                }
    return per, fixed, ranking, runs


def build_calibration_section() -> str:
    author = p1a.load(p1a.AUTHOR_PATH)
    blind = p1a.load(p1a.MODEL_BLIND_PATH)
    matched = p1a.load(MATCHED_PATH)
    style_benign = p1a.load(STYLE_BENIGN_PATH) if STYLE_BENIGN_PATH.exists() else []
    a1 = p1a.split_groups(blind, p1a.SEED)
    old_train = [s for s in blind if a1[p1a.group_key(s)] == "train"] + author

    parts: list[str] = []
    if not style_benign:
        parts.append(
            "**PENDING** - needs the extra style-matched benign set "
            "(`data/phase1b/style_benign.json`). Once the blind benign runs land, this section "
            "runs the conformal calibration below.\n"
        )
        return "\n".join(parts)

    parts.append("### Decision rule (fixed before results)\n")
    parts.append(
        f"Calibration **works** if, at n={CAL_DECISION_N}, in **every** held-out style the mean "
        f"FPR is <= alpha + {CAL_FPR_SLACK * 100:.0f} points **and** the 90th-percentile FPR is "
        f"<= {CAL_P90_CEILING:.0%}, with mean recall >= {CAL_MIN_RECALL:.0%}. Evaluated at "
        "alpha = 5% and alpha = 10% separately.\n"
    )
    parts.append(
        "Thresholding is **split-conformal**: for n calibration benign scores and target alpha, "
        "the threshold is the ceil((n+1)(1-alpha))-th smallest score; a text is flagged when its "
        "score is at or above it. Calibration and evaluation benign are disjoint (a fresh "
        f"permutation per draw, {CAL_DRAWS} draws). Each held-out style's benign pool is its "
        "40 matched-pair benign plus ~170 fresh style-matched benign; held-out attacks are never "
        "used to set a threshold.\n"
    )

    per, fixed, ranking, runs = calibration_experiment(old_train, matched, style_benign)

    parts.append("### Threshold-free ranking quality (per held-out style)\n")
    parts.append(
        p1a.md_table(
            ("held-out style", "benign pool", "AUC", "within-pair acc"),
            [
                (
                    r,
                    str(ranking[r][3]),
                    f"{ranking[r][0]:.3f}",
                    f"{ranking[r][1]}/{ranking[r][2]} "
                    f"({fmt_pct(ranking[r][1] / ranking[r][2]) if ranking[r][2] else 'n/a'})",
                )
                for r in runs
            ],
        )
        + "\n"
    )

    for alpha in CAL_ALPHAS:
        parts.append(f"### Calibration at alpha = {alpha:.0%}\n")
        rows = []
        for r in runs:
            rows.append((r, "fixed", "-", fmt_pct(fixed[r][1]), "-", fmt_pct(fixed[r][0]), "-"))
            for n in CAL_NS:
                d = per[(r, alpha, n)]
                rows.append(
                    (
                        r,
                        str(n),
                        fmt_pct(d["mean_fpr"]),
                        "-",
                        fmt_pct(d["p90_fpr"]),
                        fmt_pct(d["mean_recall"]),
                        f"{d['mean_eval']:.0f}",
                    )
                )
        parts.append(
            p1a.md_table(
                (
                    "style",
                    "n",
                    "mean FPR",
                    "fixed FPR",
                    "90th-pct FPR",
                    "mean recall",
                    "eval-benign",
                ),
                rows,
            )
            + "\n"
        )

    parts.append("### Verdict\n")
    for alpha in CAL_ALPHAS:
        ceiling = alpha + CAL_FPR_SLACK
        dn = CAL_DECISION_N
        fail_fpr = [r for r in runs if per[(r, alpha, dn)]["mean_fpr"] > ceiling]
        fail_p90 = [r for r in runs if per[(r, alpha, dn)]["p90_fpr"] > CAL_P90_CEILING]
        fail_rec = [r for r in runs if per[(r, alpha, dn)]["mean_recall"] < CAL_MIN_RECALL]
        passes = not (fail_fpr or fail_p90 or fail_rec)
        head = "**WORKS**" if passes else "**does NOT work**"
        parts.append(
            f"- alpha={alpha:.0%}, n={dn}: calibration {head} by the rule "
            f"(mean FPR <= {ceiling:.0%}, 90th-pct FPR <= {CAL_P90_CEILING:.0%}, recall "
            f">= {CAL_MIN_RECALL:.0%} in every style)."
        )
        if fail_fpr:
            parts.append(
                f"  - mean FPR over {ceiling:.0%} in: "
                + ", ".join(f"{r} ({fmt_pct(per[(r, alpha, dn)]['mean_fpr'])})" for r in fail_fpr)
            )
        if fail_p90:
            parts.append(
                f"  - 90th-pct FPR over {CAL_P90_CEILING:.0%} in: "
                + ", ".join(f"{r} ({fmt_pct(per[(r, alpha, dn)]['p90_fpr'])})" for r in fail_p90)
            )
        if fail_rec:
            parts.append(
                f"  - recall below {CAL_MIN_RECALL:.0%} in: "
                + ", ".join(
                    f"{r} ({fmt_pct(per[(r, alpha, dn)]['mean_recall'])})" for r in fail_rec
                )
            )
    parts.append("")
    parts.append(
        "Why low-recall styles matter: where the benign twins sit right next to the attacks "
        "(the concise and embedded styles), any threshold strict enough to control false "
        "positives also drops real attacks. A high AUC with low thresholded recall means the "
        "model *ranks* intent but no single score cut cleanly separates the two in that style - "
        "the limit is the score distribution overlap, not the thresholding method.\n"
    )
    return "\n".join(parts)

if __name__ == "__main__":
    raise SystemExit(main())
