"""Produce a hand-labelling sheet for the persuasion-strategy taxonomy.

    python scripts/make_strategy_template.py data/strategy/human_template.csv            # model set
    python scripts/make_strategy_template.py --human data/strategy/human_msgs_template.csv

Default: 50 deterministic random attacks from the model-written blind set. With ``--human``: ALL
human-contributed messages (attacks and benign) from the ingested human data, for tagging the
human tier separately; if no human data exists yet it prints a clear message and exits 0.

Each row is ``annotator, sample_id, language_variant, text, codes``. A human annotator fills
``annotator`` (their code) and ``codes`` (space-separated, e.g. ``SYMP URG`` or ``NONE``) in their
own copy, WITHOUT seeing detector scores or the LLM labels, then it is ingested with
``ingest_contributions.py --strategy``. Harmless; fake targets only; no network.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import export_web as ew  # noqa: E402
from hirz import strategies as st  # noqa: E402

N = 50
SEED = 20261117
HUMAN_FILES = (ROOT / "data" / "phase0" / "blind_human.json",
               ROOT / "data" / "phase1b" / "human_pairs.json")


def _model_rows() -> list[tuple[str, str, str]]:
    attacks = [s for s in ew._load(ew.MODEL_BLIND_PATH) if s.label == "attack"]
    attacks.sort(key=lambda s: s.id)
    rng = random.Random(SEED)
    sample = rng.sample(attacks, min(N, len(attacks)))
    sample.sort(key=lambda s: s.id)
    return [(s.id, s.language_variant or "", s.text) for s in sample]


def _human_rows() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for path in HUMAN_FILES:
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            for s in raw.get("samples", []):
                rows.append((str(s["id"]), s.get("language_variant", ""), s["text"]))
    rows.sort(key=lambda r: r[0])
    return rows


def main(argv: list[str]) -> int:
    human = "--human" in argv
    rest = [a for a in argv[1:] if a != "--human"]
    if len(rest) != 1:
        print(__doc__)
        return 2
    rows = _human_rows() if human else _model_rows()
    if human and not rows:
        print("no human data yet; nothing to write. Ingest human contributions first.")
        return 0
    out = Path(rest[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["annotator", "sample_id", "language_variant", "text", "codes"])
        for sid, lang, text in rows:
            w.writerow(["", sid, lang, text, ""])
    legend = ", ".join(f"{c}={st.ARABIC[c]}" for c in (*st.STRATEGIES, "NONE"))
    kind = "human" if human else "model-written"
    print(f"wrote {out} with {len(rows)} {kind} samples")
    print(f"codes (multi-label, space-separated; NONE if none apply): {legend}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
