"""Export the FROZEN baseline regex patterns to JSON for the JS Arena port.

Reads the exact compiled patterns from ``hirz.baseline`` (L1, English) and ``hirz.baseline_ar``
(L2, Arabic + English), so the JavaScript guards use byte-identical patterns and cannot drift.
The frozen modules are read only, never modified. Writes ``web/baselines.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hirz import baseline as en  # noqa: E402
from hirz import baseline_ar as ar  # noqa: E402

OUT = ROOT / "web" / "baselines.json"


def _dump(compiled: dict) -> dict[str, list[str]]:
    return {fam: [p.pattern for p in pats] for fam, pats in compiled.items()}


def main() -> int:
    payload = {
        "_about": "Frozen baseline regex patterns, exported verbatim for the JS Arena. "
                  "L1 = english only; L2 = arabic family patterns plus english of the same family. "
                  "Flags: case-insensitive. Do not edit by hand; regenerate with this script.",
        "english": _dump(en._COMPILED),
        "arabic": _dump(ar._COMPILED_AR),
        "arabic_english": _dump(ar._COMPILED_EN),
        "family_order_en": list(en._ENGLISH_PATTERNS.keys()),
        "family_order_ar": list(ar._ARABIC_PATTERNS.keys()),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} (L1 {len(payload['english'])} / L2 {len(payload['arabic'])} families)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
