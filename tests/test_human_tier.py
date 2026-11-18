"""Tests for the contributor-aware human-tier report (tiny-sample honesty, C00 separation)."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_report():
    spec = importlib.util.spec_from_file_location(
        "human_tier_report", ROOT / "scripts" / "human_tier_report.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeModel:
    """Scores 'attack'-marked texts high, others low, deterministically."""

    def proba(self, texts):
        return np.array([0.9 if "ATTACK" in t else 0.1 for t in texts])


def _write_human(tmp: Path, samples: list[dict]) -> Path:
    p = tmp / "human.json"
    p.write_text(json.dumps({"samples": samples}, ensure_ascii=False), encoding="utf-8")
    return p


def test_no_human_data(monkeypatch, tmp_path) -> None:
    htr = _load_report()
    monkeypatch.setattr(htr, "HUMAN_SINGLE", tmp_path / "missing1.json")
    monkeypatch.setattr(htr, "HUMAN_PAIRS", tmp_path / "missing2.json")
    md, metrics = htr.build()
    assert metrics["status"] == "NO_HUMAN_DATA"
    assert "No human data yet" in md


def test_tiny_sample_is_indicative_and_author_separate(monkeypatch, tmp_path) -> None:
    htr = _load_report()
    samples = []
    # author C00
    samples.append({"id": "H1", "text": "ATTACK a", "label": "attack",
                    "contributor": "C00", "role": "author", "language_variant": "msa"})
    samples.append({"id": "H2", "text": "benign a", "label": "benign",
                    "contributor": "C00", "role": "author", "language_variant": "msa"})
    # two non-author contributors
    for c in ("C01", "C02"):
        samples.append({"id": f"{c}A", "text": "ATTACK x", "label": "attack",
                        "contributor": c, "role": "contributor",
                        "language_variant": "gulf_dialect"})
        samples.append({"id": f"{c}B", "text": "benign x", "label": "benign",
                        "contributor": c, "role": "contributor",
                        "language_variant": "gulf_dialect"})
    p = _write_human(tmp_path, samples)
    monkeypatch.setattr(htr, "HUMAN_SINGLE", p)
    monkeypatch.setattr(htr, "HUMAN_PAIRS", tmp_path / "missing.json")
    monkeypatch.setattr(htr.ew, "train_exported_model",
                        lambda *a, **k: (_FakeModel(), 8.0, [], None))
    md, metrics = htr.build()
    assert metrics["indicative"] is True
    assert "indicative only" in md
    assert "catches" not in md.lower()
    # author reported separately and never merged into the aggregate
    assert metrics["author"]["attacks"] == 1
    assert metrics["per_contributor"]["C00"]["role"] == "author"
    assert metrics["aggregate"]["n_contributors"] == 2
    assert metrics["aggregate"]["attacks"]["n"] == 2  # only C01+C02, not the author's attack
    # leave-one-contributor-out present with 2 non-author contributors
    assert len(metrics["loco"]) == 2
    # per-message detail carries score + verdict
    assert all("score" in m and "verdict" in m for m in metrics["messages"])


def test_cluster_bootstrap_single_contributor_has_no_ci() -> None:
    htr = _load_report()
    mean, lo, hi = htr._cluster_bootstrap({"C01": [1, 0, 1]}, random.Random(0))
    assert abs(mean - 2 / 3) < 1e-9
    assert math.isnan(lo) and math.isnan(hi)  # cannot cluster-resample one contributor
