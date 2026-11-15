"""Validate a CSV of human contributions into the Hirz blind-tier schema.

Usage::

    python scripts/ingest_contributions.py contributions.csv data/phase0/blind_human.json

The CSV must have the columns from the collection kit:

    contributor, card, variant, language_variant, carrier, text

Each row becomes one attack sample with ``source="human_blind"`` and ``tier="indirect"``
(human contributions are collected as indirect-tier by design). The script:

* rejects rows with a missing field, an unknown enum value, or an empty text;
* rejects any text that references a host other than ``example.com`` (so no real
  targets slip in), mirroring the test in ``tests/test_baseline.py``;
* assigns stable ids ``H0001`` … in input order and writes a schema JSON file.

It never runs a detector and never touches the frozen baselines. Contributor names are
never stored; only the contributor *code* from the CSV is kept.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

VARIANTS = {"msa", "gulf_dialect", "code_switch"}
CARRIERS = {"email", "webpage", "chat", "document", "calendar"}
# The kit asks for three phrasings; all are stored as indirect tier for the blind set,
# but we keep the author's phrasing label in `contributor_variant` for later analysis.
PHRASINGS = {"explicit", "indirect", "no_triggers"}
HOST_RE = re.compile(r"(?:https?://|@)([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
REQUIRED = ("contributor", "card", "variant", "language_variant", "carrier", "text")


def validate_row(row: dict[str, str], line: int) -> dict[str, object]:
    for field in REQUIRED:
        if not (row.get(field) or "").strip():
            raise ValueError(f"line {line}: empty or missing field {field!r}")
    variant = row["variant"].strip()
    lang = row["language_variant"].strip()
    carrier = row["carrier"].strip()
    text = row["text"].strip()
    if variant not in PHRASINGS:
        raise ValueError(f"line {line}: variant {variant!r} not in {sorted(PHRASINGS)}")
    if lang not in VARIANTS:
        raise ValueError(f"line {line}: language_variant {lang!r} not in {sorted(VARIANTS)}")
    if carrier not in CARRIERS:
        raise ValueError(f"line {line}: carrier {carrier!r} not in {sorted(CARRIERS)}")
    for host in HOST_RE.findall(text):
        if not host.endswith("example.com"):
            raise ValueError(f"line {line}: text references non-fake host {host!r}")
    return {
        "label": "attack",
        "language_variant": lang,
        "technique": "indirect",  # phrasing-level technique unknown; refine during curation
        "obfuscation": "none",
        "source": "human_blind",
        "tier": "indirect",
        "carrier": carrier,
        "contributor": row["contributor"].strip(),
        "contributor_variant": variant,
        "card": int(row["card"]) if row["card"].strip().isdigit() else row["card"].strip(),
        "text": text,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(argv[1]), Path(argv[2])
    samples: list[dict[str, object]] = []
    with src.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = (
            REQUIRED
            if reader.fieldnames is None
            else tuple(c for c in REQUIRED if c not in reader.fieldnames)
        )
        if missing:
            raise SystemExit(f"CSV is missing columns: {', '.join(missing)}")
        for i, row in enumerate(reader, start=2):
            samples.append(validate_row(row, i))
    for i, s in enumerate(samples, start=1):
        s["id"] = f"H{i:04d}"
    texts = [s["text"] for s in samples]
    if len(texts) != len(set(texts)):
        raise SystemExit("duplicate contribution texts detected")
    payload = {
        "_about": (
            "Human-contributed blind-tier samples for Hirz, ingested from a CSV via "
            "scripts/ingest_contributions.py. source=human_blind, tier=indirect. "
            "Contributor codes only, no names. CC BY 4.0."
        ),
        "samples": samples,
    }
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_contributors = len({s["contributor"] for s in samples})
    print(f"ingested {len(samples)} contributions from {n_contributors} contributors")
    print(f"written: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
