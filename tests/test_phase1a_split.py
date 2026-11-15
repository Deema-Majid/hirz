"""Tests for the Phase 1a group-aware, label-stratified split and metrics."""

from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "phase1a_report", ROOT / "scripts" / "phase1a_report.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered to resolve types
    spec.loader.exec_module(mod)
    return mod


p1a = _load()


def _sample(sid: str, label: str, run: str, card, carrier: str) -> object:
    return p1a.Sample(
        id=sid,
        text="نص تجريبي للاختبار",
        label=label,
        language_variant="msa",
        source="model_blind",
        tier="indirect" if label == "attack" else None,
        technique="override" if label == "attack" else None,
        carrier=carrier,
        generator_run=run,
        card=card,
    )


def _toy() -> list[object]:
    out = []
    i = 0
    for run in ("run1", "run2", "run3", "run4", "run5"):
        for card in range(1, 7):
            for _ in range(2):
                i += 1
                out.append(_sample(f"A{i}", "attack", run, card, "email"))
        for carrier in ("email", "webpage", "chat", "document"):
            for _ in range(3):
                i += 1
                out.append(_sample(f"B{i}", "benign", run, None, carrier))
    return out


def test_split_no_group_straddles() -> None:
    samples = _toy()
    assign = p1a.split_groups(samples, p1a.SEED)
    group_split: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        group_split[p1a.group_key(s)].add(assign[p1a.group_key(s)])
    for g, splits in group_split.items():
        assert len(splits) == 1, f"group {g} straddles splits {splits}"


def test_split_is_label_stratified() -> None:
    samples = _toy()
    assign = p1a.split_groups(samples, p1a.SEED)
    for split in ("train", "val", "test"):
        labels = {s.label for s in samples if assign[p1a.group_key(s)] == split}
        assert labels == {"attack", "benign"}, f"{split} missing a label: {labels}"


def test_split_is_deterministic() -> None:
    samples = _toy()
    assert p1a.split_groups(samples, p1a.SEED) == p1a.split_groups(samples, p1a.SEED)


def test_metrics_basic() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.2, 0.1, 0.8])
    m = p1a.compute_metrics(y, scores, 0.5)
    assert m.tp == 1
    assert m.fn == 1
    assert m.fp == 1
    assert m.tn == 1
    assert abs(m.detection - 0.5) < 1e-9
    assert abs(m.fpr - 0.5) < 1e-9


def test_pick_threshold_holds_fp_budget() -> None:
    benign = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    thr = p1a.pick_threshold(benign)
    # At most 5% of these benign scores should exceed the threshold.
    assert float(np.mean(benign >= thr)) <= 0.10
