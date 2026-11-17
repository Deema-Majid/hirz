"""Tests for the persuasion-strategy agreement, merge, and ingest helpers."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

from hirz import strategies as st

ROOT = Path(__file__).resolve().parents[1]


def _fs(*codes: str) -> frozenset[str]:
    return frozenset(codes)


def test_normalize_set_dedups_drops_none_and_invalid() -> None:
    assert st.normalize_set(["SYMP", "symp", "NONE", "BOGUS", ""]) == _fs("SYMP")
    assert st.normalize_set(["NONE"]) == frozenset()


def test_cohen_kappa_perfect_and_chance() -> None:
    assert st.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # total disagreement on a balanced label -> negative kappa
    assert st.cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) < 0


def test_krippendorff_alpha_perfect_is_one() -> None:
    assert abs(st.krippendorff_alpha([1, 0, 1, 1, 0], [1, 0, 1, 1, 0]) - 1.0) < 1e-9


def test_krippendorff_alpha_bounds() -> None:
    a = st.krippendorff_alpha([1, 0, 1, 0, 1, 0], [1, 0, 0, 1, 1, 0])
    assert -1.0 <= a <= 1.0


def test_agreement_counts_and_exact_match() -> None:
    a = {"1": _fs("SYMP", "URG"), "2": _fs("AUTH"), "3": frozenset()}
    b = {"1": _fs("SYMP"), "2": _fs("AUTH"), "3": frozenset()}
    agr = st.agreement(a, b)
    assert agr.n_items == 3
    assert agr.per_strategy_counts["AUTH"]["both"] == 1
    assert agr.per_strategy_counts["URG"]["a_pos"] == 1
    assert agr.per_strategy_counts["URG"]["b_pos"] == 0
    # items 2 and 3 match exactly -> 2/3
    assert abs(agr.exact_match_rate - 2 / 3) < 1e-9
    assert -1.0 <= agr.pooled_alpha <= 1.0


def test_merge_confident_and_unresolved() -> None:
    a = {"1": _fs("SYMP", "URG"), "2": _fs("AUTH")}
    b = {"1": _fs("SYMP"), "2": _fs("PROC")}
    m = st.merge(a, b)
    assert m.confident["1"] == _fs("SYMP")
    assert m.unresolved["1"] == _fs("URG")
    assert m.confident["2"] == frozenset()
    assert m.unresolved["2"] == _fs("AUTH", "PROC")


def test_confusing_pairs_ranks_swaps() -> None:
    a = {"1": _fs("AUTH"), "2": _fs("AUTH"), "3": _fs("REL")}
    b = {"1": _fs("PROC"), "2": _fs("PROC"), "3": _fs("RECIP")}
    pairs = st.confusing_pairs(a, b)
    assert pairs[0][2] == 2  # AUTH<->PROC swapped twice
    assert set(pairs[0][:2]) == {"AUTH", "PROC"}


def test_human_vs_llm_basic() -> None:
    human = {"1": _fs("SYMP"), "2": _fs("AUTH")}
    llm = {"1": _fs("SYMP"), "2": _fs("PROC")}
    res = st.human_vs_llm(human, llm)
    assert res.n_items == 2
    assert res.exact_match_rate == 0.5
    assert not math.isnan(res.pooled_alpha)


def _load_ingest():
    spec = importlib.util.spec_from_file_location(
        "ingest_contributions", ROOT / "scripts" / "ingest_contributions.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ingest_strategy_mode(tmp_path: Path) -> None:
    ing = _load_ingest()
    csv_path = tmp_path / "tags.csv"
    csv_path.write_text(
        "annotator,sample_id,codes\n"
        "h1,G0001,SYMP URG\n"
        "h1,G0002,NONE\n"
        "h2,G0001,SYMP\n",
        encoding="utf-8",
    )
    out = tmp_path / "human_tags.json"
    assert ing.ingest_strategy(csv_path, out) == 0
    data = json.loads(out.read_text(encoding="utf-8"))["annotations"]
    assert data["G0001"]["h1"] == ["SYMP", "URG"]
    assert data["G0002"]["h1"] == []  # NONE -> empty
    assert data["G0001"]["h2"] == ["SYMP"]


def test_ingest_strategy_rejects_unknown_code(tmp_path: Path) -> None:
    ing = _load_ingest()
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("annotator,sample_id,codes\nh1,G0001,BOGUS\n", encoding="utf-8")
    out = tmp_path / "o.json"
    try:
        ing.ingest_strategy(csv_path, out)
    except SystemExit as e:
        assert "unknown strategy code" in str(e)
    else:
        raise AssertionError("expected SystemExit on unknown code")
