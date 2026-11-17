"""Produce a 50-sample hand-labelling sheet for the persuasion-strategy taxonomy.

    python scripts/make_strategy_template.py data/strategy/human_template.csv

Picks 50 deterministic random attacks from the blind set and writes a CSV with one row each:
``annotator, sample_id, language_variant, text, codes``. Each human annotator fills ``annotator``
(their code) and ``codes`` (space-separated strategy codes, e.g. ``SYMP URG`` or ``NONE``) in
their own copy, WITHOUT seeing detector scores or the LLM labels. Two filled copies are ingested
with ``ingest_contributions.py --strategy`` and compared to each other and to the merged LLM
labels. Harmless; fake targets only; no network.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import export_web as ew  # noqa: E402
from hirz import strategies as st  # noqa: E402

N = 50
SEED = 20261117


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    attacks = [s for s in ew._load(ew.MODEL_BLIND_PATH) if s.label == "attack"]
    attacks.sort(key=lambda s: s.id)
    rng = random.Random(SEED)
    sample = rng.sample(attacks, min(N, len(attacks)))
    sample.sort(key=lambda s: s.id)
    out = Path(argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["annotator", "sample_id", "language_variant", "text", "codes"])
        for s in sample:
            w.writerow(["", s.id, s.language_variant, s.text, ""])
    legend = ", ".join(f"{c}={st.ARABIC[c]}" for c in (*st.STRATEGIES, "NONE"))
    print(f"wrote {out} with {len(sample)} samples")
    print(f"codes (multi-label, space-separated; NONE if none apply): {legend}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
