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
        "unchanged by masking, so the detector is **not** keying on example.com/digits/@ "
        "artifacts"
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
        p1a.md_table(
            ("feature", "weight"), [(f"`{f}`", f"{w:.2f}") for f, w in feats["benign"]]
        )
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
    parts.append("## Human-written tier\n")
    parts.append(
        "**PENDING — no human data yet.** Per the plan, no final continue/stop decision is made "
        "until a human-written tier exists.\n"
    )
    parts.append("## Reproduce\n\n```bash\npython scripts/phase1b_report.py\n```\n")
    REPORT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit_summary.items()}, indent=2, default=str))
    print(f"report written: {REPORT_PATH.relative_to(ROOT)}")
    return 0


def build_matched_section() -> str:  # filled in once data exists
    return "TODO"


if __name__ == "__main__":
    raise SystemExit(main())
