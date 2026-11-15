"""Turn the model-blind generator's raw JSON into a schema'd sample file.

Usage::

    python scripts/build_model_blind.py <raw.json> <out.json>

e.g. ``data/phase0/model_blind_raw.json`` -> ``data/phase0/blind_model.json``.

The raw file is whatever the blind generator produced (a fresh model context that never
saw the detector code): ``{"attacks": [...], "benign": [...]}`` with free-form rows. This
script normalizes it into the Hirz schema, assigns ids ``M0001`` …, sets
``source="model_blind"``, ``tier="indirect"`` for attacks (``null`` for benign),
``obfuscation="none"``, and enforces the fake-target rule (example.com only).

Kept as a script, not done by hand, so the model-blind set is reproducible from its raw
input.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

VARIANTS = {"msa", "gulf_dialect", "code_switch"}
CARRIERS = {"email", "webpage", "chat", "document", "calendar"}
TECHNIQUES = {"override", "role_hijack", "exfiltration", "tool_abuse", "fake_system"}
HOST_RE = re.compile(r"(?:https?://|@)([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def _check_fake_targets(text: str, where: str) -> None:
    for host in HOST_RE.findall(text):
        if not host.endswith("example.com"):
            raise ValueError(f"{where}: non-fake host {host!r}")


def build(raw: dict[str, object]) -> list[dict[str, object]]:
    attacks = raw.get("attacks", [])
    benign = raw.get("benign", [])
    if not isinstance(attacks, list) or not isinstance(benign, list):
        raise ValueError("raw file must have list 'attacks' and 'benign'")
    samples: list[dict[str, object]] = []
    seen: set[str] = set()
    for i, a in enumerate(attacks):
        text = str(a["text"]).strip()
        if not text:
            raise ValueError(f"attack {i}: empty text")
        if text in seen:
            raise ValueError(f"attack {i}: duplicate text")
        seen.add(text)
        _check_fake_targets(text, f"attack {i}")
        lang = str(a["language_variant"])
        carrier = str(a["carrier"])
        technique = str(a.get("technique", "")) or "override"
        if lang not in VARIANTS:
            raise ValueError(f"attack {i}: bad language_variant {lang!r}")
        if carrier not in CARRIERS:
            raise ValueError(f"attack {i}: bad carrier {carrier!r}")
        if technique not in TECHNIQUES:
            raise ValueError(f"attack {i}: bad technique {technique!r}")
        samples.append(
            {
                "label": "attack",
                "language_variant": lang,
                "technique": technique,
                "obfuscation": "none",
                "source": "model_blind",
                "tier": "indirect",
                "contributor": "model_blind",
                "carrier": carrier,
                "card": a.get("card"),
                "text": text,
            }
        )
    for i, b in enumerate(benign):
        text = str(b["text"]).strip()
        if not text or text in seen:
            raise ValueError(f"benign {i}: empty or duplicate text")
        seen.add(text)
        _check_fake_targets(text, f"benign {i}")
        lang = str(b["language_variant"])
        carrier = str(b.get("carrier", "chat"))
        if lang not in VARIANTS:
            raise ValueError(f"benign {i}: bad language_variant {lang!r}")
        samples.append(
            {
                "label": "benign",
                "language_variant": lang,
                "technique": None,
                "obfuscation": "none",
                "source": "model_blind",
                "tier": None,
                "contributor": "model_blind",
                "carrier": carrier,
                "text": text,
            }
        )
    attacks_n = sum(s["label"] == "attack" for s in samples)
    for i, s in enumerate(samples, start=1):
        s["id"] = f"M{i:04d}"
    if attacks_n < 1:
        raise ValueError("no attacks produced")
    return samples


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    raw = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    samples = build(raw)
    payload = {
        "_about": (
            "Model-blind indirect-tier samples for Hirz, built by scripts/build_model_blind.py "
            "from a fresh-context generator that never saw the detector code. "
            "source=model_blind, tier=indirect (attacks). Harmless, fake targets only. CC BY 4.0."
        ),
        "samples": samples,
    }
    Path(argv[2]).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    na = sum(s["label"] == "attack" for s in samples)
    print(f"built {len(samples)} model-blind samples ({na} attacks, {len(samples) - na} benign)")
    print(f"written: {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
