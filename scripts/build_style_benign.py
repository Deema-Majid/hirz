"""Assemble the per-style benign runs (Phase 1b part 2b) into one schema file.

Usage::

    python scripts/build_style_benign.py data/phase1b/benign_raw data/phase1b/style_benign.json

Each ``mp*b.json`` in the raw dir holds ``{"benign": [{language_variant, carrier, text}]}`` from
one fresh-context generator writing benign texts matched to the style of generator ``mp*`` (so
``mp1b.json`` extends the ``mp1`` style's benign pool). Every sample is ``source="model_blind"``,
``label="benign"``, ``tier=null``, with ``generator_run`` = the file stem. Near-duplicates are
removed (char 4-gram Jaccard >= 0.8). Harmless, fake targets only.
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
HOST_RE = re.compile(r"(?:https?://|@)([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
JACCARD = 0.8


def _is_fake_host(host: str) -> bool:
    parts = host.lower().split(".")
    return any(p == "example" or p.endswith("-example") or p.startswith("example-") for p in parts)


def _shingles(text: str, n: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", normalized_text(text).strip().lower())
    return {t} if len(t) < n else {t[i : i + n] for i in range(len(t) - n + 1)}


def _near_dup(sh: set[str], kept: list[set[str]]) -> bool:
    for other in kept:
        inter = len(sh & other)
        if inter and inter / len(sh | other) >= JACCARD:
            return True
    return False


def build(raw_dir: Path) -> tuple[list[dict[str, object]], dict[str, int]]:
    files = sorted(raw_dir.glob("mp*b.json"))
    if not files:
        raise SystemExit(f"no mp*b.json files in {raw_dir}")
    kept: list[set[str]] = []
    samples: list[dict[str, object]] = []
    dropped = 0
    for f in files:
        run = f.stem
        raw = json.loads(f.read_text(encoding="utf-8"))
        for b in raw.get("benign", []):
            text = str(b["text"]).strip()
            if not text:
                continue
            for host in HOST_RE.findall(text):
                if not _is_fake_host(host):
                    raise ValueError(f"{run}: non-fake host {host!r}")
            sh = _shingles(text)
            if _near_dup(sh, kept):
                dropped += 1
                continue
            kept.append(sh)
            lang = str(b["language_variant"])
            carrier = str(b.get("carrier", "chat"))
            if lang not in VARIANTS or carrier not in CARRIERS:
                raise ValueError(f"{run}: bad variant/carrier {lang!r}/{carrier!r}")
            samples.append(
                {
                    "label": "benign",
                    "language_variant": lang,
                    "technique": None,
                    "tier": None,
                    "obfuscation": "none",
                    "source": "model_blind",
                    "generator_run": run,
                    "carrier": carrier,
                    "text": text,
                }
            )
    for i, s in enumerate(samples, start=1):
        s["id"] = f"SB{i:04d}"
    per_run = Counter(s["generator_run"] for s in samples)
    counts = {"files": len(files), "total": len(samples), "dropped": dropped, **dict(per_run)}
    return samples, counts


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    samples, counts = build(Path(argv[1]))
    payload = {
        "_about": (
            "Extra style-matched benign for Phase 1b part 2b calibration. generator_run mp*b "
            "extends the mp* style's benign pool. source=model_blind, benign only. "
            "Near-duplicates removed. Harmless, fake targets only. CC BY 4.0."
        ),
        "samples": samples,
    }
    out = Path(argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
