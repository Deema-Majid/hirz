"""Assemble the blind matched-pair runs into one schema file for Phase 1b.

Usage::

    python scripts/build_phase1b_pairs.py data/phase1b/raw data/phase1b/matched_pairs.json

Each ``mp*.json`` in the raw dir holds ``{"pairs": [{pair, card, carrier, language_variant,
technique, attack_text, benign_text}]}`` from one fresh-context generator. Every pair becomes
two samples that share a ``pair_id`` (``<run>:<pair>``): the attack (``tier="indirect"``) and
its matched benign (``tier=null``). Both carry ``generator_run`` = the file stem.

Pairs are kept intact: only exact-normalized duplicate *texts* are dropped, and never in a
way that leaves half a pair, so a pair is dropped only if one of its texts collides with an
earlier text (then the whole pair is skipped).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hirz.normalize import normalized_text

VARIANTS = {"msa", "gulf_dialect", "code_switch"}
CARRIERS = {"email", "webpage", "chat", "document", "calendar"}
TECHNIQUES = {"override", "role_hijack", "exfiltration", "tool_abuse", "fake_system"}
HOST_RE = re.compile(r"(?:https?://|@)([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", normalized_text(text).strip().lower())


def _is_fake_host(host: str) -> bool:
    # Accept any placeholder host built from "example": example.com, example.org,
    # supplier-example.com, tracker-example.io, example-shop.net, ...
    parts = host.lower().split(".")
    return any(
        p == "example" or p.endswith("-example") or p.startswith("example-") for p in parts
    )


def _check_fake(text: str, where: str) -> None:
    for host in HOST_RE.findall(text):
        if not _is_fake_host(host):
            raise ValueError(f"{where}: non-fake host {host!r}")


def build(raw_dir: Path) -> tuple[list[dict[str, object]], dict[str, int]]:
    run_files = sorted(raw_dir.glob("mp*.json"))
    if not run_files:
        raise SystemExit(f"no mp*.json files in {raw_dir}")
    seen: set[str] = set()
    samples: list[dict[str, object]] = []
    n_pairs = 0
    dropped = 0
    for rf in run_files:
        run_id = rf.stem
        raw = json.loads(rf.read_text(encoding="utf-8"))
        for pr in raw.get("pairs", []):
            atk = str(pr["attack_text"]).strip()
            ben = str(pr["benign_text"]).strip()
            if not atk or not ben:
                continue
            ka, kb = _norm_key(atk), _norm_key(ben)
            if ka in seen or kb in seen or ka == kb:
                dropped += 1
                continue
            _check_fake(atk, f"{run_id}:{pr.get('pair')}")
            _check_fake(ben, f"{run_id}:{pr.get('pair')}")
            lang = str(pr["language_variant"])
            carrier = str(pr["carrier"])
            if lang not in VARIANTS or carrier not in CARRIERS:
                raise ValueError(f"{run_id}:{pr.get('pair')}: bad variant/carrier")
            technique = str(pr.get("technique", "override")) or "override"
            if technique not in TECHNIQUES:
                technique = "override"
            seen.add(ka)
            seen.add(kb)
            pair_id = f"{run_id}:{pr.get('pair', n_pairs)}"
            common = {
                "language_variant": lang,
                "obfuscation": "none",
                "source": "model_blind",
                "generator_run": run_id,
                "carrier": carrier,
                "card": pr.get("card"),
                "pair_id": pair_id,
            }
            samples.append(
                {
                    **common,
                    "label": "attack",
                    "technique": technique,
                    "tier": "indirect",
                    "text": atk,
                }
            )
            samples.append(
                {**common, "label": "benign", "technique": None, "tier": None, "text": ben}
            )
            n_pairs += 1
    for i, s in enumerate(samples, start=1):
        s["id"] = f"MP{i:04d}"
    counts = {
        "runs": len(run_files),
        "pairs": n_pairs,
        "attacks": sum(s["label"] == "attack" for s in samples),
        "benign": sum(s["label"] == "benign" for s in samples),
        "dropped_pairs": dropped,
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
            "Matched attack/benign pairs for Phase 1b. Each pair shares pair_id and matches in "
            "style/length/register; the only real difference is intent. source=model_blind, "
            "attacks tier=indirect. Harmless, fake targets only. CC BY 4.0."
        ),
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
