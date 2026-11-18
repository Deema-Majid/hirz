"""Human-tier evaluation (contributor-aware, honest for tiny samples).

Scores human contributions with the detector **trained on model-written data only** (the shipped
pair-trained model) at the shipped conformal 5% threshold, and writes
``docs/HUMAN_TIER_REPORT.md`` + ``docs/human_tier_metrics.json``.

Rules:

* Every human sample carries a contributor code. The project author contributes as ``C00``
  (role=author) and is reported **separately and never merged** into the other contributors.
* Tiny samples: counts per contributor and per label; contributor-clustered bootstrap CIs where
  there are >= 2 contributors; if fewer than 30 human attacks OR 30 human benign texts, every
  number is marked "indicative only, n=..." and NO "catches X%" wording is used.
* Leave-one-contributor-out aggregate when there are >= 2 non-author contributors.
* A per-message table (score, verdict, strategy tags) so results read case by case.
* No human data yet -> a clear message, a PENDING report, and exit 0. Never invents data.

No network; frozen baselines untouched; burned splits are never used.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import export_web as ew  # noqa: E402

HUMAN_SINGLE = ROOT / "data" / "phase0" / "blind_human.json"
HUMAN_PAIRS = ROOT / "data" / "phase1b" / "human_pairs.json"
HUMAN_TAGS = ROOT / "data" / "strategy" / "human_tags.json"
MODEL_JSON = ROOT / "web" / "model.json"
REPORT_OUT = ROOT / "docs" / "HUMAN_TIER_REPORT.md"
METRICS_OUT = ROOT / "docs" / "human_tier_metrics.json"
AUTHOR_CODE = "C00"
MIN_HONEST = 30
BOOT = 2000
SEED = 20261118


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return path.name


class HSample:
    __slots__ = ("contributor", "id", "label", "language_variant", "role", "text")

    def __init__(self, d: dict) -> None:
        self.id = str(d["id"])
        self.text = d["text"]
        self.label = d["label"]
        self.contributor = str(d.get("contributor", "?"))
        default_role = "author" if self.contributor.upper() == AUTHOR_CODE else "contributor"
        self.role = d.get("role") or default_role
        self.language_variant = d.get("language_variant")

    @property
    def y(self) -> int:
        return 1 if self.label == "attack" else 0


def _load_humans() -> list[HSample]:
    out: list[HSample] = []
    for path in (HUMAN_SINGLE, HUMAN_PAIRS):
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            out.extend(HSample(s) for s in raw.get("samples", []))
    return out


def _tags_for(sid: str, tags: dict) -> list[str]:
    per = tags.get(sid, {})
    codes: set[str] = set()
    for lst in per.values():
        codes.update(c for c in lst if c)
    return sorted(codes)


def _cluster_bootstrap(
    by_contrib: dict[str, list[int]], rng: random.Random
) -> tuple[float, float, float]:
    contribs = [c for c, v in by_contrib.items() if v]
    flat = [x for v in by_contrib.values() for x in v]
    if not flat:
        return (float("nan"), float("nan"), float("nan"))
    mean = sum(flat) / len(flat)
    if len(contribs) < 2:
        return (mean, float("nan"), float("nan"))
    vals = []
    for _ in range(BOOT):
        picked = [rng.choice(contribs) for _ in contribs]
        pooled = [x for c in picked for x in by_contrib[c]]
        if pooled:
            vals.append(sum(pooled) / len(pooled))
    vals.sort()
    return (mean, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))])


def _ci_str(mean: float, lo: float, hi: float, n: int, indicative: bool) -> str:
    if math.isnan(mean):
        return "n/a"
    base = f"{mean:.2f}"
    if not math.isnan(lo) and not math.isnan(hi):
        base += f" [{lo:.2f}-{hi:.2f}] (clustered)"
    tag = f" — indicative only, n={n}" if indicative else ""
    return base + tag


def build() -> tuple[str, dict]:
    parts = ["# Human-tier report\n"]
    humans = _load_humans()
    metrics: dict = {"tier": "human", "author_code": AUTHOR_CODE}
    if not humans:
        p1 = _rel(HUMAN_SINGLE)
        p2 = _rel(HUMAN_PAIRS)
        parts.append(
            "## No human data yet\n\nNo human contributions are present "
            f"(`{p1}`, `{p2}`). Ingest with `scripts/ingest_contributions.py` (single or "
            "`--pairs`), then re-run this report. Nothing is invented.\n"
        )
        metrics["status"] = "NO_HUMAN_DATA"
        return "\n".join(parts), metrics

    model, _c, _g, _s = ew.train_exported_model()
    shipped = json.loads(MODEL_JSON.read_text(encoding="utf-8")) if MODEL_JSON.exists() else None
    thr = (shipped["thresholds"]["levels"]["0.05"]["threshold"]
           if shipped else ew.build()["thresholds"]["levels"]["0.05"]["threshold"])
    tags = json.loads(HUMAN_TAGS.read_text(encoding="utf-8")).get("annotations", {}) \
        if HUMAN_TAGS.exists() else {}

    _p = model.proba([s.text for s in humans])
    scores = {s.id: float(x) for s, x in zip(humans, _p, strict=True)}
    author = [s for s in humans if s.role == "author"]
    others = [s for s in humans if s.role != "author"]
    n_attacks = sum(1 for s in humans if s.y == 1)
    n_benign = sum(1 for s in humans if s.y == 0)
    indicative = n_attacks < MIN_HONEST or n_benign < MIN_HONEST

    parts.append(
        f"Detector: shipped model (trained on model-written data only) at the conformal 5% "
        f"threshold {thr:.4f}. {len(humans)} human messages — {n_attacks} attacks, {n_benign} "
        f"benign — from {len({s.contributor for s in humans})} contributor code(s). The author "
        f"(`{AUTHOR_CODE}`) is shown separately and never merged.\n"
    )
    if indicative:
        parts.append(
            f"**Indicative only.** Fewer than {MIN_HONEST} human attacks or benign texts "
            f"(attacks={n_attacks}, benign={n_benign}); treat every number as a hint, not a rate. "
            "No detection-rate percentage is claimed for the human tier.\n"
        )
    metrics.update({"n_attacks": n_attacks, "n_benign": n_benign, "indicative": indicative,
                    "threshold": thr})

    # counts per contributor
    parts.append("## Counts per contributor\n")
    crows = []
    per_contrib: dict = {}
    for c in sorted({s.contributor for s in humans}):
        cs = [s for s in humans if s.contributor == c]
        a = sum(1 for s in cs if s.y == 1)
        bn = sum(1 for s in cs if s.y == 0)
        role = cs[0].role
        crows.append((f"`{c}`" + (" (author)" if role == "author" else ""), str(a), str(bn)))
        per_contrib[c] = {"role": role, "attacks": a, "benign": bn}
    parts.append(_md_table(("contributor", "attacks", "benign"), crows))
    metrics["per_contributor"] = per_contrib

    # per-message detail
    parts.append("\n## Per-message detail\n")
    mrows = []
    msgs = []
    for s in sorted(humans, key=lambda s: (s.role != "author", s.contributor, s.id)):
        sc = scores[s.id]
        verdict = "FLAG" if sc >= thr else "pass"
        tg = ", ".join(_tags_for(s.id, tags)) or "—"
        mrows.append((s.id, f"`{s.contributor}`", s.label, s.language_variant or "—",
                      f"{sc:.3f}", verdict, tg))
        msgs.append({"id": s.id, "contributor": s.contributor, "role": s.role,
                     "label": s.label, "language_variant": s.language_variant,
                     "score": sc, "verdict": verdict, "strategy_tags": _tags_for(s.id, tags)})
    parts.append(_md_table(
        ("id", "contributor", "label", "variant", "score", "verdict", "strategy tags"), mrows))
    metrics["messages"] = msgs

    # author, separately
    parts.append("\n## Author (C00), reported separately\n")
    if author:
        a_flag = sum(1 for s in author if s.y == 1 and scores[s.id] >= thr)
        a_atk = sum(1 for s in author if s.y == 1)
        b_flag = sum(1 for s in author if s.y == 0 and scores[s.id] >= thr)
        b_ben = sum(1 for s in author if s.y == 0)
        parts.append(f"The author's own messages: attacks flagged {a_flag}/{a_atk}, benign "
                     f"flagged {b_flag}/{b_ben}. Author data is **never** merged into the "
                     "contributor results below; it is the author's own writing.\n")
        metrics["author"] = {"attacks_flagged": a_flag, "attacks": a_atk,
                             "benign_flagged": b_flag, "benign": b_ben}
    else:
        parts.append(f"No author (`{AUTHOR_CODE}`) messages present.\n")
        metrics["author"] = None

    # aggregate over NON-author contributors (clustered bootstrap)
    parts.append("\n## Non-author contributors (aggregate)\n")
    rng = random.Random(SEED)
    atk_by_c: dict[str, list[int]] = {}
    ben_by_c: dict[str, list[int]] = {}
    for s in others:
        bucket = atk_by_c if s.y == 1 else ben_by_c
        bucket.setdefault(s.contributor, []).append(1 if scores[s.id] >= thr else 0)
    n_contrib = len({s.contributor for s in others})
    if others:
        ra = _cluster_bootstrap(atk_by_c, rng)
        rb = _cluster_bootstrap(ben_by_c, rng)
        a_n = sum(len(v) for v in atk_by_c.values())
        b_n = sum(len(v) for v in ben_by_c.values())
        parts.append(_md_table(
            ("measure", "value"),
            [("attacks flagged (fraction)", _ci_str(*ra, a_n, indicative)),
             ("benign flagged (fraction)", _ci_str(*rb, b_n, indicative))],
        ))
        parts.append(f"\n{n_contrib} non-author contributor(s). CIs are resampled by contributor "
                     "when there are at least two.\n")
        metrics["aggregate"] = {
            "n_contributors": n_contrib,
            "attacks": {"n": a_n, "mean": ra[0], "ci": [ra[1], ra[2]]},
            "benign": {"n": b_n, "mean": rb[0], "ci": [rb[1], rb[2]]},
        }
    else:
        parts.append("No non-author contributors yet.\n")
        metrics["aggregate"] = None

    # leave-one-contributor-out (>= 2 non-author contributors)
    loco = []
    contribs = sorted({s.contributor for s in others})
    if len(contribs) >= 2:
        parts.append("\n## Leave-one-contributor-out (non-author)\n")
        lrows = []
        for held in contribs:
            rest = [s for s in others if s.contributor != held]
            atk = [1 if scores[s.id] >= thr else 0 for s in rest if s.y == 1]
            ben = [1 if scores[s.id] >= thr else 0 for s in rest if s.y == 0]
            ra = (sum(atk) / len(atk)) if atk else float("nan")
            rb = (sum(ben) / len(ben)) if ben else float("nan")
            lrows.append((f"without `{held}`", f"{len(atk)}", _fnum(ra), f"{len(ben)}", _fnum(rb)))
            loco.append({"held_out": held, "attacks_n": len(atk), "attacks_mean": ra,
                         "benign_n": len(ben), "benign_mean": rb})
        parts.append(_md_table(
            ("left out", "attacks n", "attacks flagged", "benign n", "benign flagged"), lrows))
        if indicative:
            parts.append("\nAll leave-one-out values are indicative only (tiny samples).\n")
    metrics["loco"] = loco

    parts.append("\n## Strategy tags (human messages)\n")
    tagged = sum(1 for s in humans if _tags_for(s.id, tags))
    parts.append(f"{tagged}/{len(humans)} human messages carry strategy tags "
                 "(`data/strategy/human_tags.json`, via `ingest_contributions.py --strategy`). "
                 "These are kept **separate** from the model-written annotation statistics in "
                 "`docs/STRATEGY_REPORT.md`.\n")
    return "\n".join(parts), metrics


def _fnum(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.2f}"


def _md_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> int:
    md, metrics = build()
    REPORT_OUT.write_text(md + "\n", encoding="utf-8")
    METRICS_OUT.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {REPORT_OUT}")
    print(f"wrote {METRICS_OUT}")
    if metrics.get("status") == "NO_HUMAN_DATA":
        print("no human data yet; wrote a PENDING report and exited successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
