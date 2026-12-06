"""Assemble the self-contained, offline ``web/arena.html`` from the template and the JS modules.

Inlines the runtime (``hirz_runtime.mjs``) + the layers (``hirz_layers.mjs``) + the data
(``model.json``, ``baselines.json``, ``layers.json``) into one file that works by double-click,
with no network and no build step for the end user. Regenerate after changing any of those.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def _module(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    src = re.sub(r'^\s*import\s.*?;\s*$', "", src, flags=re.MULTILINE)  # drop imports
    src = src.replace("export function", "function").replace("export const", "const")
    return src


def main() -> int:
    runtime = _module(WEB / "hirz_runtime.mjs")
    layers = _module(WEB / "hirz_layers.mjs")
    model = json.loads((WEB / "model.json").read_text(encoding="utf-8"))
    baselines = json.loads((WEB / "baselines.json").read_text(encoding="utf-8"))
    layers_data = json.loads((WEB / "layers.json").read_text(encoding="utf-8"))

    def _c(name: str, obj: object) -> str:
        return f"const {name}=" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + ";\n"

    data_js = _c("HIRZ_MODEL", model) + _c("BASELINES", baselines) + _c("LAYERS_DATA", layers_data)
    inline = "// --- inlined runtime ---\n" + runtime + "\n// --- inlined layers ---\n" + layers + \
             "\n// --- inlined data ---\n" + data_js

    template = (WEB / "arena_app.html").read_text(encoding="utf-8")
    if "/*__HIRZ_INLINE__*/" not in template:
        print("template marker missing")
        return 1
    out = template.replace("/*__HIRZ_INLINE__*/", inline)
    (WEB / "arena.html").write_text(out, encoding="utf-8")
    kib = len(out.encode("utf-8")) / 1024
    print(f"wrote {WEB / 'arena.html'} ({kib:.0f} KiB, single-file offline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
