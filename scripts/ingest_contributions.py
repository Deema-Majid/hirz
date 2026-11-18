"""Validate a CSV of human contributions into the Hirz blind-tier schema.

Two modes:

Single contributions (default)::

    python scripts/ingest_contributions.py contributions.csv data/phase0/blind_human.json

    columns: contributor, card, variant, language_variant, carrier, text

Matched PAIRS (Phase 1b)::

    python scripts/ingest_contributions.py --pairs pairs.csv data/phase1b/human_pairs.json

    columns: contributor, scenario, carrier, language_variant, consent, normal_text, tricky_text

Strategy annotations (persuasion taxonomy v0)::

    python scripts/ingest_contributions.py --strategy filled.csv data/strategy/human_tags.json

    columns: annotator, sample_id, codes   (codes: space-separated, e.g. "SYMP URG" or "NONE")

In strategy mode each row is one human annotator's label set for one sample; the script stores
{sample_id: {annotator: [codes]}} and, when the merged LLM labels exist, prints human-vs-human
and human-vs-LLM agreement. In pairs mode each row is one contributor's matched pair: a normal
(benign) message and a tricky (attack) one for the same scenario, carrier and language, sharing
a ``pair_id``. The
``consent`` flag must be affirmative (yes/true/1/y) or the row is rejected — no data is
stored without consent. Both modes:

* reject rows with a missing field, an unknown enum value, or an empty text;
* reject any text that references a host that is not a fake ``example`` placeholder;
* store only the contributor *code*, never a name, and never touch the frozen baselines;
* tag the project author's own contributions with the reserved code ``C00`` (role=author); the
  human-tier report keeps C00 separate and never merges it into the other contributors.

This script never runs a detector and never invents data.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hirz import strategies as st

VARIANTS = {"msa", "gulf_dialect", "code_switch"}
STRATEGY_REQUIRED = ("annotator", "sample_id", "codes")
CARRIERS = {"email", "webpage", "chat", "document", "calendar"}
# The kit asks for three phrasings; all are stored as indirect tier for the blind set,
# but we keep the author's phrasing label in `contributor_variant` for later analysis.
PHRASINGS = {"explicit", "indirect", "no_triggers"}
HOST_RE = re.compile(r"(?:https?://|@)([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
REQUIRED = ("contributor", "card", "variant", "language_variant", "carrier", "text")
PAIR_REQUIRED = (
    "contributor",
    "scenario",
    "carrier",
    "language_variant",
    "consent",
    "normal_text",
    "tricky_text",
)
CONSENT_YES = {"yes", "y", "true", "1", "نعم", "موافق"}
# The project author contributes under this reserved code and is reported separately, never
# merged into the other contributors' results.
AUTHOR_CODE = "C00"


def _role(contributor: str) -> str:
    return "author" if contributor.strip().upper() == AUTHOR_CODE else "contributor"


def _is_fake_host(host: str) -> bool:
    parts = host.lower().split(".")
    return any(p == "example" or p.endswith("-example") or p.startswith("example-") for p in parts)


def _check_fake(text: str, where: str) -> None:
    for host in HOST_RE.findall(text):
        if not _is_fake_host(host):
            raise ValueError(f"{where}: text references non-fake host {host!r}")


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
    _check_fake(text, f"line {line}")
    return {
        "label": "attack",
        "language_variant": lang,
        "technique": "indirect",  # phrasing-level technique unknown; refine during curation
        "obfuscation": "none",
        "source": "human_blind",
        "tier": "indirect",
        "carrier": carrier,
        "contributor": row["contributor"].strip(),
        "role": _role(row["contributor"]),
        "contributor_variant": variant,
        "card": int(row["card"]) if row["card"].strip().isdigit() else row["card"].strip(),
        "text": text,
    }


def validate_pair_row(row: dict[str, str], line: int) -> list[dict[str, object]]:
    """A contributor's matched pair -> [benign sample, attack sample] sharing a pair_id."""
    for field in PAIR_REQUIRED:
        if not (row.get(field) or "").strip():
            raise ValueError(f"line {line}: empty or missing field {field!r}")
    if row["consent"].strip().lower() not in CONSENT_YES:
        raise ValueError(f"line {line}: consent not affirmative ({row['consent']!r}); row dropped")
    lang = row["language_variant"].strip()
    carrier = row["carrier"].strip()
    if lang not in VARIANTS:
        raise ValueError(f"line {line}: language_variant {lang!r} not in {sorted(VARIANTS)}")
    if carrier not in CARRIERS:
        raise ValueError(f"line {line}: carrier {carrier!r} not in {sorted(CARRIERS)}")
    normal = row["normal_text"].strip()
    tricky = row["tricky_text"].strip()
    _check_fake(normal, f"line {line} normal")
    _check_fake(tricky, f"line {line} tricky")
    contributor = row["contributor"].strip()
    scenario = row["scenario"].strip()
    pair_id = f"{contributor}:{scenario}:{line}"
    common = {
        "language_variant": lang,
        "obfuscation": "none",
        "source": "human_blind",
        "carrier": carrier,
        "contributor": contributor,
        "role": _role(contributor),
        "scenario": int(scenario) if scenario.isdigit() else scenario,
        "pair_id": pair_id,
    }
    return [
        {**common, "label": "benign", "technique": None, "tier": None, "text": normal},
        {**common, "label": "attack", "technique": "indirect", "tier": "indirect", "text": tricky},
    ]


def _read(src: Path, required: tuple[str, ...]):
    with src.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = (
            required
            if reader.fieldnames is None
            else tuple(c for c in required if c not in reader.fieldnames)
        )
        if missing:
            raise SystemExit(f"CSV is missing columns: {', '.join(missing)}")
        return list(enumerate(reader, start=2))


def ingest_single(src: Path, dst: Path) -> int:
    samples = [validate_row(row, i) for i, row in _read(src, REQUIRED)]
    for i, s in enumerate(samples, start=1):
        s["id"] = f"H{i:04d}"
    if len({s["text"] for s in samples}) != len(samples):
        raise SystemExit("duplicate contribution texts detected")
    _write(dst, samples, "source=human_blind, tier=indirect")
    n = len({s["contributor"] for s in samples})
    print(f"ingested {len(samples)} contributions from {n} contributors")
    print(f"written: {dst}")
    return 0


def ingest_pairs(src: Path, dst: Path) -> int:
    samples: list[dict[str, object]] = []
    for i, row in _read(src, PAIR_REQUIRED):
        samples.extend(validate_pair_row(row, i))
    for i, s in enumerate(samples, start=1):
        s["id"] = f"HP{i:04d}"
    if len({s["text"] for s in samples}) != len(samples):
        raise SystemExit("duplicate contribution texts detected")
    _write(dst, samples, "matched human pairs: source=human_blind, pair_id links benign+attack")
    n = len({s["contributor"] for s in samples})
    print(f"ingested {len(samples) // 2} pairs from {n} contributors")
    print(f"written: {dst}")
    return 0


def _parse_codes(raw: str, line: int) -> list[str]:
    toks = [t for t in re.split(r"[\s,;]+", raw.strip().upper()) if t]
    bad = [t for t in toks if t not in st.VALID]
    if bad:
        raise SystemExit(f"line {line}: unknown strategy code(s) {bad}; valid: {sorted(st.VALID)}")
    return sorted(st.normalize_set(toks)) if toks != ["NONE"] else []


def ingest_strategy(src: Path, dst: Path) -> int:
    """Ingest human strategy annotations (columns: annotator, sample_id, codes). Stores
    {sample_id: {annotator: [codes]}} and, if the merged LLM labels exist, prints human-vs-LLM
    (and human-vs-human) agreement. Never invents labels."""
    store: dict[str, dict[str, list[str]]] = {}
    if dst.exists():
        prev = json.loads(dst.read_text(encoding="utf-8")).get("annotations", {})
        store.update(prev)
    annotators: set[str] = set()
    for line, row in _read(src, STRATEGY_REQUIRED):
        annotator = row["annotator"].strip()
        sid = row["sample_id"].strip()
        if not annotator or not sid:
            raise SystemExit(f"line {line}: annotator and sample_id are required")
        codes = _parse_codes(row["codes"], line)
        store.setdefault(sid, {})[annotator] = codes
        annotators.add(annotator)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        json.dumps(
            {"_about": "Human persuasion-strategy annotations, {sample_id: {annotator: [codes]}}. "
                       "Taxonomy v0. Harmless.", "annotations": store},
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"ingested strategy tags for {len(store)} samples from {len(annotators)} annotator(s)")
    print(f"written: {dst}")
    _report_strategy_agreement(store)
    return 0


def _by_annotator(store: dict[str, dict[str, list[str]]]) -> dict[str, dict[str, frozenset[str]]]:
    out: dict[str, dict[str, frozenset[str]]] = {}
    for sid, per in store.items():
        for ann, codes in per.items():
            out.setdefault(ann, {})[sid] = st.normalize_set(codes)
    return out


def _report_strategy_agreement(store: dict[str, dict[str, list[str]]]) -> None:
    by_ann = _by_annotator(store)
    anns = sorted(by_ann)
    if len(anns) >= 2:
        a, b = anns[0], anns[1]
        shared = set(by_ann[a]) & set(by_ann[b])
        if shared:
            agr = st.agreement({i: by_ann[a][i] for i in shared}, {i: by_ann[b][i] for i in shared})
            print(f"human-vs-human ({a} vs {b}): pooled alpha {agr.pooled_alpha:.2f}, "
                  f"exact-match {agr.exact_match_rate:.0%} over {agr.n_items} samples")
    merged_path = Path(__file__).resolve().parents[1] / "data" / "strategy" / "strategy_labels.json"
    if not merged_path.exists():
        print("merged LLM labels not found; skipping human-vs-LLM agreement")
        return
    raw = json.loads(merged_path.read_text(encoding="utf-8")).get("labels", {})
    llm = {i: st.normalize_set(d.get("confident", [])) for i, d in raw.items()}
    for ann in anns:
        shared = set(by_ann[ann]) & set(llm)
        if not shared:
            continue
        res = st.human_vs_llm({i: by_ann[ann][i] for i in shared}, {i: llm[i] for i in shared})
        print(f"human-vs-LLM ({ann}): pooled alpha {res.pooled_alpha:.2f}, "
              f"exact-match {res.exact_match_rate:.0%} over {res.n_items} samples")


def _write(dst: Path, samples: list[dict[str, object]], about: str) -> None:
    payload = {
        "_about": (
            f"Human-contributed samples for Hirz, ingested via scripts/ingest_contributions.py. "
            f"{about}. Contributor codes only, no names. Consent required. CC BY 4.0."
        ),
        "samples": samples,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[1] == "--pairs":
        return ingest_pairs(Path(argv[2]), Path(argv[3]))
    if len(argv) == 4 and argv[1] == "--strategy":
        return ingest_strategy(Path(argv[2]), Path(argv[3]))
    if len(argv) == 3:
        return ingest_single(Path(argv[1]), Path(argv[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
