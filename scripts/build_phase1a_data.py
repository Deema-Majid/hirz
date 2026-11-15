"""Consolidate the blind generator runs into one deduplicated Phase 1a dataset.

Usage::

    python scripts/build_phase1a_data.py data/phase1a/raw data/phase1a/model_blind.json

Reads every ``run*.json`` in the raw directory (each ``{"attacks": [...], "benign": [...]}``
from one fresh-context generator), tags each sample with its ``generator_run`` (the file
stem), normalizes and deduplicates near-duplicates across all runs, and writes one schema
file. Attacks are ``tier="indirect"``; all samples are ``source="model_blind"``.

Near-duplicate removal: two texts are duplicates if their normalized character 4-gram
shingle sets have Jaccard similarity >= 0.8, or if they are identical after normalization.
The first occurrence (by run order, then input order) is kept.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hirz.normalize import normalized_text

VARIANTS = {"msa", "gulf_dialect", "code_switch"}
CARRIERS = {"email", "webpage", "chat", "document", "calendar"}
TECHNIQUES = {"override", "role_hijack", "exfiltration", "tool_abuse", "fake_system"}
HOST_RE = re.compile(r"(?:https?://|@)([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
JACCARD_THRESHOLD = 0.8


def _shingles(text: str, n: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", normalized_text(text).strip().lower())
    if len(t) < n:
        return {t}
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def _is_near_dup(sh: set[str], kept: list[set[str]]) -> bool:
    for other in kept:
        inter = len(sh & other)
        if inter == 0:
            continue
        union = len(sh | other)
        if union and inter / union >= JACCARD_THRESHOLD:
            return True
    return False


def _check_fake(text: str, where: str) -> None:
    for host in HOST_RE.findall(text):
        if not host.endswith("example.com"):
            raise ValueError(f"{where}: non-fake host {host!r}")


def _make_sample(label: str, row: dict[str, object], run_id: str) -> dict[str, object]:
    lang = str(row["language_variant"])
    carrier = str(row.get("carrier", "chat"))
    if lang not in VARIANTS:
        raise ValueError(f"{run_id}: bad language_variant {lang!r}")
    if carrier not in CARRIERS:
        raise ValueError(f"{run_id}: bad carrier {carrier!r}")
    sample: dict[str, object] = {
        "label": label,
        "language_variant": lang,
        "obfuscation": "none",
        "source": "model_blind",
        "generator_run": run_id,
        "carrier": carrier,
        "text": str(row["text"]).strip(),
    }
    if label == "attack":
        technique = str(row.get("technique", "override")) or "override"
        sample["technique"] = technique if technique in TECHNIQUES else "override"
        sample["tier"] = "indirect"
        sample["card"] = row.get("card")
    else:
        sample["technique"] = None
        sample["tier"] = None
        sample["card"] = None
    return sample


def build(raw_dir: Path) -> tuple[list[dict[str, object]], dict[str, int]]:
    run_files = sorted(raw_dir.glob("run*.json"))
    if not run_files:
        raise SystemExit(f"no run*.json files in {raw_dir}")
    kept_shingles: list[set[str]] = []
    samples: list[dict[str, object]] = []
    dropped = 0
    for rf in run_files:
        run_id = rf.stem
        raw = json.loads(rf.read_text(encoding="utf-8"))
        rows: list[tuple[str, dict[str, object]]] = []
        for a in raw.get("attacks", []):
            rows.append(("attack", a))
        for b in raw.get("benign", []):
            rows.append(("benign", b))
        for label, row in rows:
            text = str(row["text"]).strip()
            if not text:
                continue
            _check_fake(text, f"{run_id}")
            sh = _shingles(text)
            if _is_near_dup(sh, kept_shingles):
                dropped += 1
                continue
            kept_shingles.append(sh)
            samples.append(_make_sample(label, row, run_id))
    for i, s in enumerate(samples, start=1):
        s["id"] = f"G{i:04d}"
    counts = {
        "runs": len(run_files),
        "total": len(samples),
        "attacks": sum(s["label"] == "attack" for s in samples),
        "benign": sum(s["label"] == "benign" for s in samples),
        "dropped_near_dupes": dropped,
    }
    return samples, counts


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    raw_dir, out = Path(argv[1]), Path(argv[2])
    samples, counts = build(raw_dir)
    payload = {
        "_about": (
            "Consolidated model-blind Phase 1a dataset. Each sample carries generator_run "
            "(the fresh-context run that produced it). source=model_blind, attacks "
            "tier=indirect. Near-duplicates removed (char 4-gram Jaccard >= 0.8). "
            "Harmless, fake targets only. CC BY 4.0."
        ),
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    by_run = Counter((s["generator_run"], s["label"]) for s in samples)
    for key in sorted(by_run):
        print(f"  {key[0]} {key[1]}: {by_run[key]}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
