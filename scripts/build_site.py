"""Assemble the self-contained ``web/index.html`` (the integrated Hirz site + live analyzer)
from ``web/site_app.html`` and the JS engine. Inlines the runtime, layers and data so the page
works offline. Regenerate after changing the template, the model, or the layers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def _module(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    src = re.sub(r"^\s*import\s.*?;\s*$", "", src, flags=re.MULTILINE)
    return src.replace("export function", "function").replace("export const", "const")


def _const(name: str, obj: object) -> str:
    return f"const {name}=" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + ";\n"


def main() -> int:
    runtime = _module(WEB / "hirz_runtime.mjs")
    layers = _module(WEB / "hirz_layers.mjs")
    data = (
        _const("HIRZ_MODEL", json.loads((WEB / "model.json").read_text(encoding="utf-8")))
        + _const("BASELINES", json.loads((WEB / "baselines.json").read_text(encoding="utf-8")))
        + _const("LAYERS_DATA", json.loads((WEB / "layers.json").read_text(encoding="utf-8")))
    )
    inline = ("// --- runtime ---\n" + runtime + "\n// --- layers ---\n" + layers
              + "\n// --- data ---\n" + data)
    template = (WEB / "site_app.html").read_text(encoding="utf-8")
    if "/*__HIRZ_INLINE__*/" not in template:
        print("template marker missing")
        return 1
    out = template.replace("/*__HIRZ_INLINE__*/", inline)
    (WEB / "index.html").write_text(out, encoding="utf-8")
    kib = len(out.encode("utf-8")) / 1024
    print(f"wrote {WEB / 'index.html'} ({kib:.0f} KiB, single-file offline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
