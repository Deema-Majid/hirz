"""Export the rhetoric and dialect lexicons to JSON for the JS Arena port.

Python is the single source of truth for the Arabic cue tables; the JavaScript layers read this
file and fold each cue through the SAME normalizer, so the two cannot drift. Writes
``web/layers.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import dialect as dl  # noqa: E402
from hirz import rhetoric as rh  # noqa: E402

OUT = ROOT / "web" / "layers.json"


def main() -> int:
    payload = {
        "_about": "Rhetoric + dialect lexicons exported for the JS Arena. The JS folds each cue "
                  "through the normalizer, matching Python. Do not edit by hand.",
        "rhetoric": [
            {"code": code, "arabic": ar, "strategy": strat, "concept": concept,
             "patterns": list(pats)}
            for code, ar, strat, concept, pats in rh._CATEGORIES
        ],
        "dialect": {
            "gulf": list(dl._GULF),
            "najdi": list(dl._NAJDI),
            "hijazi": list(dl._HIJAZI),
            "msa": list(dl._MSA),
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(payload['rhetoric'])} rhetoric categories)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
