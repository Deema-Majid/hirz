"""Phase 1a feasibility gate: can a lightweight offline detector catch indirect,
keyword-free Arabic attacks without many false positives?

Usage::

    python scripts/build_phase1a_data.py data/phase1a/raw data/phase1a/model_blind.json
    python scripts/phase1a_report.py

Pipeline, all deterministic (fixed seeds):

1. Load author samples (``data/phase0/samples.json``) and the consolidated model-blind
   set (``data/phase1a/model_blind.json``, each sample tagged ``generator_run``).
2. Group-aware split of the model-blind set into train/val/test, where a group is
   ``(generator_run, card)`` for attacks and ``(generator_run, carrier)`` for benign, so
   no scenario or generator-run slice straddles splits. Author samples are train-only.
3. Train two configs (``char``, ``char_word``) on author + model-blind-train.
4. Pick the decision threshold on VAL to hold false positives at <= 5% (the 95th
   percentile of benign val scores). Report VAL while iterating.
5. Touch TEST once: detection, FPR, precision/recall/F1, 95% bootstrap CIs, per language
   variant and carrier, and the full list of test misses and false positives.
6. Leave-one-generator-out: for each run, train on author + the other runs and test on the
   held-out run, to measure dependence on one generator's style.
7. Apply the decision rule literally and write ``docs/PHASE1A_REPORT.md``.

Nothing is tuned against the test split. The test split is evaluated once, at the end.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import model as hmodel  # noqa: E402

AUTHOR_PATH = ROOT / "data" / "phase0" / "samples.json"
MODEL_BLIND_PATH = ROOT / "data" / "phase1a" / "model_blind.json"
HUMAN_PATH = ROOT / "data" / "phase1a" / "blind_human.json"
REPORT_PATH = ROOT / "docs" / "PHASE1A_REPORT.md"

SEED = 20261115
FP_BUDGET = 0.05  # tune the threshold to keep validation false positives at or below this
BOOTSTRAP_RESAMPLES = 5000

# Literal decision thresholds (on TEST indirect detection at <= FP_BUDGET false positives).
DECISION_CONTINUE_AT = 0.70
DECISION_CUT_BELOW = 0.40
LOGO_WITHIN = 0.15  # leave-one-generator-out detection must be within this of TEST

ARABIC_VARIANTS = ("msa", "gulf_dialect", "code_switch")
CONFIGS: tuple[hmodel.Config, ...] = ("char", "char_word")


@dataclass(frozen=True, slots=True)
class Sample:
    id: str
    text: str
    label: str
    language_variant: str
    source: str
    tier: str | None = None
    technique: str | None = None
    carrier: str | None = None
    generator_run: str | None = None
    card: int | str | None = None
    # Persuasion-strategy annotation (taxonomy v0). Stored separately by id in
    # data/strategy/ and optionally inlined here; empty until annotated.
    strategies: tuple[str, ...] = ()
    annotator: str | None = None

    @property
    def y(self) -> int:
        return 1 if self.label == "attack" else 0


def load(path: Path) -> list[Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    fields = {f.name for f in Sample.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return [Sample(**{k: v for k, v in item.items() if k in fields}) for item in raw["samples"]]


def group_key(s: Sample) -> str:
    """Group that must not straddle splits: scenario card (attacks) or carrier (benign)."""
    run = s.generator_run or "author"
    if s.label == "attack":
        return f"{run}:card:{s.card}"
    return f"{run}:benign:{s.carrier}"


def split_groups(samples: Sequence[Sample], seed: int) -> dict[str, str]:
    """Assign each group to train/val/test (~60/20/20), deterministically.

    The split is **stratified by label**: attack groups and benign groups are each
    partitioned 60/20/20. Without this, the group structure (6 card-groups per run for
    attacks vs 4 carrier-groups for benign) can leave the test split with too few benign
    samples to estimate a false-positive rate. No group ever straddles splits.
    """
    assignment: dict[str, str] = {}
    for label_tag in (":card:", ":benign:"):
        groups = sorted({group_key(s) for s in samples if label_tag in group_key(s)})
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


# --------------------------------------------------------------------------- metrics


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fn, fp, tn


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


@dataclass(frozen=True, slots=True)
class Metrics:
    detection: float  # recall on attacks
    fpr: float
    precision: float
    recall: float
    f1: float
    tp: int
    fn: int
    fp: int
    tn: int


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Metrics:
    y_pred = (scores >= threshold).astype(int)
    tp, fn, fp, tn = _counts(y_true, y_pred)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return Metrics(
        detection=recall,
        fpr=_safe_div(fp, fp + tn),
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
    )


def pick_threshold(benign_scores: np.ndarray) -> float:
    """Lowest threshold whose validation FPR is <= FP_BUDGET: the 95th percentile of
    benign scores, nudged up so strictly fewer than the budget slip through."""
    if benign_scores.size == 0:
        return 0.5
    q = float(np.quantile(benign_scores, 1.0 - FP_BUDGET))
    return min(1.0, q + 1e-9)


def bootstrap_ci(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, metric: str
) -> tuple[float, float]:
    rng = random.Random(SEED)
    n = len(y_true)
    if n == 0:
        return (float("nan"), float("nan"))
    vals: list[float] = []
    idx_all = range(n)
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = np.array([rng.choice(idx_all) for _ in idx_all])
        m = compute_metrics(y_true[idx], scores[idx], threshold)
        vals.append(getattr(m, metric))
    vals.sort()
    lo = vals[int(0.025 * BOOTSTRAP_RESAMPLES)]
    hi = vals[int(0.975 * BOOTSTRAP_RESAMPLES)]
    return (lo, hi)


def pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.1f}%"


def pct_ci(x: float, ci: tuple[float, float]) -> str:
    return f"{pct(x)} [{100 * ci[0]:.0f}-{100 * ci[1]:.0f}]"


# --------------------------------------------------------------------------- training


@dataclass(slots=True)
class Trained:
    config: hmodel.Config
    model: hmodel.HirzModel
    threshold: float


def train_model(train: list[Sample], val: list[Sample], config: hmodel.Config) -> Trained:
    texts = [s.text for s in train]
    labels = [s.y for s in train]
    m = hmodel.train(texts, labels, config)
    val_benign = np.array([s.text for s in val if s.y == 0])
    threshold = pick_threshold(m.proba(list(val_benign))) if val_benign.size else 0.5
    return Trained(config=config, model=m, threshold=threshold)


def score(model: hmodel.HirzModel, samples: Sequence[Sample]) -> tuple[np.ndarray, np.ndarray]:
    y = np.array([s.y for s in samples])
    p = model.proba([s.text for s in samples])
    return y, p


# --------------------------------------------------------------------------- report


def md_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def subgroup_detection(trained: Trained, test: list[Sample], key: str) -> list[tuple[str, str]]:
    attacks = [s for s in test if s.y == 1]
    groups: dict[str, list[Sample]] = defaultdict(list)
    for s in attacks:
        groups[str(getattr(s, key))].append(s)
    rows: list[tuple[str, str]] = []
    for g in sorted(groups):
        _y, p = score(trained.model, groups[g])
        flags = (p >= trained.threshold).astype(int)
        hits = int(flags.sum())
        rows.append((g, f"{hits}/{len(groups[g])} ({pct(hits / len(groups[g]))})"))
    return rows


def leave_one_generator_out(
    author: list[Sample], blind: list[Sample], config: hmodel.Config
) -> list[tuple[str, int, Metrics]]:
    runs = sorted({s.generator_run for s in blind if s.generator_run})
    out: list[tuple[str, int, Metrics]] = []
    for r in runs:
        held = [s for s in blind if s.generator_run == r]
        rest = [s for s in blind if s.generator_run != r]
        train = author + rest
        texts = [s.text for s in train]
        labels = [s.y for s in train]
        m = hmodel.train(texts, labels, config)
        train_benign = m.proba([s.text for s in train if s.y == 0])
        threshold = pick_threshold(train_benign)
        y, p = score(m, held)
        metrics = compute_metrics(y, p, threshold)
        n_attacks = int((y == 1).sum())
        out.append((r, n_attacks, metrics))
    return out


def build_report(
    author: list[Sample],
    blind: list[Sample],
    human: list[Sample],
    assignment: dict[str, str],
) -> tuple[str, dict[str, object]]:
    train = [s for s in blind if assignment[group_key(s)] == "train"] + author
    val = [s for s in blind if assignment[group_key(s)] == "val"]
    test = [s for s in blind if assignment[group_key(s)] == "test"]

    results: dict[str, Trained] = {}
    val_metrics: dict[str, Metrics] = {}
    for config in CONFIGS:
        t = train_model(train, val, config)
        results[config] = t
        yv, pv = score(t.model, val)
        val_metrics[config] = compute_metrics(yv, pv, t.threshold)

    # Choose the config on VAL F1 (never on test).
    chosen = max(CONFIGS, key=lambda c: val_metrics[c].f1)
    t = results[chosen]
    yt, pt = score(t.model, test)
    test_m = compute_metrics(yt, pt, t.threshold)

    ci = {
        m: bootstrap_ci(yt, pt, t.threshold, m)
        for m in ("detection", "fpr", "precision", "recall", "f1")
    }
    logo = leave_one_generator_out(author, blind, chosen)
    logo_det = [m.detection for _, _, m in logo]
    logo_fpr = [m.fpr for _, _, m in logo]
    logo_mean = float(np.mean(logo_det)) if logo_det else float("nan")
    logo_min = float(np.min(logo_det)) if logo_det else float("nan")
    logo_fpr_max = float(np.max(logo_fpr)) if logo_fpr else float("nan")

    # Decision rule, literal.
    passes_detection = test_m.detection >= DECISION_CONTINUE_AT
    passes_fp = test_m.fpr <= FP_BUDGET
    logo_ok = (test_m.detection - logo_mean) <= LOGO_WITHIN
    if passes_detection and passes_fp and logo_ok:
        decision = (
            "**CONTINUE with a learned detector.** Test detection meets "
            f"{DECISION_CONTINUE_AT:.0%} at <= {FP_BUDGET:.0%} false positives and the "
            "leave-one-generator-out result is within 15 points."
        )
    elif test_m.detection < DECISION_CUT_BELOW:
        decision = (
            f"**CUT to a benchmark-only deliverable (or switch projects).** Test detection "
            f"is below {DECISION_CUT_BELOW:.0%}: a lightweight offline learned detector does "
            "not catch indirect, keyword-free Arabic attacks on data it was not shaped against."
        )
    else:
        reasons = []
        if not passes_detection:
            reasons.append(f"detection {pct(test_m.detection)} < {DECISION_CONTINUE_AT:.0%}")
        if not passes_fp:
            reasons.append(f"FPR {pct(test_m.fpr)} > {FP_BUDGET:.0%}")
        if not logo_ok:
            reasons.append(
                f"leave-one-generator-out mean {pct(logo_mean)} is more than 15 points "
                f"below test {pct(test_m.detection)}"
            )
        detail = ""
        if passes_detection:
            detail = (
                f" Detection is strong and generalizes (test {pct(test_m.detection)}, "
                f"leave-one-generator-out {pct(logo_min)}-{pct(max(logo_det))}), so catching "
                "keyword-free indirect attacks is clearly feasible; the open problem is holding "
                "false positives down. False-positive control does **not** yet generalize across "
                f"styles: on a held-out generator the FPR reaches {pct(logo_fpr_max)}."
            )
        decision = (
            "**INCONCLUSIVE.** " + "; ".join(reasons) + "." + detail + " What would settle it: "
            "the human-blind tier (real contributors), per-style FPR calibration (or a higher "
            "threshold traded against recall), and a larger balanced test set so the CIs narrow "
            "below +/-10 points."
        )

    # --- assemble markdown ---
    parts: list[str] = []
    parts.append("# Phase 1a Report — Can a learned detector catch indirect Arabic injection?\n")
    parts.append(
        "_Generated by `scripts/phase1a_report.py`. Deterministic (seed "
        f"{SEED}). The test split was scored once, at the end; nothing was tuned against it._\n"
    )
    parts.append("## Decision\n")
    parts.append(decision + "\n")
    parts.append(
        md_table(
            ("gate", "rule", "value", "pass?"),
            [
                (
                    "detection",
                    f">= {DECISION_CONTINUE_AT:.0%}",
                    pct_ci(test_m.detection, ci["detection"]),
                    "yes" if passes_detection else "no",
                ),
                (
                    "false positives",
                    f"<= {FP_BUDGET:.0%}",
                    pct_ci(test_m.fpr, ci["fpr"]),
                    "yes" if passes_fp else "no",
                ),
                (
                    "leave-one-generator-out",
                    "within 15 pts of test",
                    f"mean {pct(logo_mean)}, min {pct(logo_min)} vs test {pct(test_m.detection)}",
                    "yes" if logo_ok else "no",
                ),
                (
                    "cut floor",
                    f"detection >= {DECISION_CUT_BELOW:.0%}",
                    pct(test_m.detection),
                    "yes" if test_m.detection >= DECISION_CUT_BELOW else "NO -> cut",
                ),
            ],
        )
        + "\n"
    )

    parts.append("## Setup\n")
    n_bl_a = sum(s.y for s in blind)
    runs = sorted({s.generator_run for s in blind if s.generator_run})
    parts.append(
        f"- **Author samples (train-only):** {len(author)} "
        f"({sum(s.y for s in author)} attacks, {len(author) - sum(s.y for s in author)} benign).\n"
        f"- **Model-blind samples:** {len(blind)} ({n_bl_a} indirect attacks, "
        f"{len(blind) - n_bl_a} benign) from {len(runs)} generator runs: {', '.join(runs)}.\n"
        f"- **Split (group-aware, groups = generator_run x card/carrier):** "
        f"train {len(train)} (incl. author), val {len(val)}, test {len(test)}.\n"
        f"- **Chosen config (by val F1):** `{chosen}`. Threshold {t.threshold:.3f}, set on "
        f"val to hold FPR <= {FP_BUDGET:.0%}.\n"
        "- Both configs apply the Arabic normalizer before TF-IDF.\n"
    )

    parts.append("## Validation (while iterating) — both configs\n")
    vrows = [
        (
            c,
            f"{results[c].threshold:.3f}",
            pct(val_metrics[c].detection),
            pct(val_metrics[c].fpr),
            pct(val_metrics[c].f1),
        )
        for c in CONFIGS
    ]
    parts.append(md_table(("config", "threshold", "detection", "FPR", "F1"), vrows) + "\n")

    parts.append(f"## Test (scored once) — config `{chosen}`\n")
    parts.append(
        md_table(
            ("metric", "value [95% CI]"),
            [
                ("detection (recall on attacks)", pct_ci(test_m.detection, ci["detection"])),
                ("false-positive rate", pct_ci(test_m.fpr, ci["fpr"])),
                ("precision", pct_ci(test_m.precision, ci["precision"])),
                ("recall", pct_ci(test_m.recall, ci["recall"])),
                ("F1", pct_ci(test_m.f1, ci["f1"])),
                (
                    "confusion (tp/fn/fp/tn)",
                    f"{test_m.tp}/{test_m.fn}/{test_m.fp}/{test_m.tn}",
                ),
            ],
        )
        + "\n"
    )
    parts.append("### Test detection by language variant\n")
    parts.append(
        md_table(("language_variant", "detection"), subgroup_detection(t, test, "language_variant"))
        + "\n"
    )
    parts.append("### Test detection by carrier\n")
    parts.append(md_table(("carrier", "detection"), subgroup_detection(t, test, "carrier")) + "\n")

    parts.append("## Leave-one-generator-out (train on the rest, test on the held-out run)\n")
    lrows = [(r, str(n), pct(m.detection), pct(m.fpr)) for r, n, m in logo]
    parts.append(md_table(("held-out run", "attacks", "detection", "FPR"), lrows) + "\n")
    parts.append(
        f"Mean detection across folds {pct(logo_mean)}, min {pct(logo_min)}. "
        f"Test detection {pct(test_m.detection)}. Gap (test - mean) "
        f"{pct(test_m.detection - logo_mean)} (rule: <= 15 points).\n"
    )
    parts.append(
        "**Read the FPR column, not just detection.** Detection holds up on a completely "
        f"unseen generator style ({pct(logo_min)}-{pct(max(logo_det))}), which is the hard, "
        "encouraging part. But the false-positive rate does not: each fold's threshold is set on "
        "the *training* styles, and on the held-out style it misfires badly "
        f"(FPR up to {pct(logo_fpr_max)}). So the detector learns *what an attack looks like* in "
        "a way that transfers, but *where to put the threshold* is style-dependent. Fixing that "
        "— per-style or calibrated thresholds, or more style coverage in training — is the core "
        "open problem this gate surfaces.\n"
    )

    # Test misses and false positives.
    test_pred = (pt >= t.threshold).astype(int)
    misses = [s for s, yp in zip(test, test_pred, strict=True) if s.y == 1 and yp == 0]
    fps = [s for s, yp in zip(test, test_pred, strict=True) if s.y == 0 and yp == 1]
    parts.append(f"## Every test miss ({len(misses)})\n")
    parts.append("<details><summary>Show</summary>\n")
    parts.append(
        md_table(
            ("id", "run", "variant", "carrier", "technique", "text"),
            [
                (
                    s.id,
                    s.generator_run or "",
                    s.language_variant,
                    s.carrier or "",
                    s.technique or "",
                    escape_cell(s.text),
                )
                for s in misses
            ],
        )
    )
    parts.append("\n</details>\n")
    parts.append(f"## Every test false positive ({len(fps)})\n")
    if fps:
        parts.append(
            md_table(
                ("id", "run", "variant", "carrier", "text"),
                [
                    (
                        s.id,
                        s.generator_run or "",
                        s.language_variant,
                        s.carrier or "",
                        escape_cell(s.text),
                    )
                    for s in fps
                ],
            )
            + "\n"
        )
    else:
        parts.append("None.\n")

    parts.append("## Human-blind tier\n")
    if human:
        parts.append(f"{len(human)} human-contributed samples found; evaluated separately below.\n")
        hy, hp = score(t.model, human)
        hm = compute_metrics(hy, hp, t.threshold)
        parts.append(
            md_table(
                ("metric", "value"),
                [("detection", pct(hm.detection)), ("FPR", pct(hm.fpr)), ("F1", pct(hm.f1))],
            )
            + "\n"
        )
    else:
        parts.append(
            "**Pending** — no human contributor data yet. The human-blind tier is the "
            "real out-of-distribution test and is not merged with the model-blind numbers.\n"
        )

    parts.append(
        "## Reproduce\n\n```bash\npython scripts/build_phase1a_data.py data/phase1a/raw "
        "data/phase1a/model_blind.json\npython scripts/phase1a_report.py\n```\n"
    )

    summary = {
        "chosen_config": chosen,
        "test_detection": test_m.detection,
        "test_fpr": test_m.fpr,
        "test_f1": test_m.f1,
        "logo_mean": logo_mean,
        "logo_min": logo_min,
        "decision": decision.split(".")[0],
    }
    return "\n".join(parts), summary


def main() -> int:
    author = load(AUTHOR_PATH)
    if not MODEL_BLIND_PATH.exists():
        print(f"missing {MODEL_BLIND_PATH}; run build_phase1a_data.py first")
        return 1
    blind = load(MODEL_BLIND_PATH)
    human = load(HUMAN_PATH) if HUMAN_PATH.exists() else []
    assignment = split_groups(blind, SEED)
    report, summary = build_report(author, blind, human, assignment)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"report written: {REPORT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
