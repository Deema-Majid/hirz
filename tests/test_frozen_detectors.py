"""Enforce the Phase 0c freeze: the two baselines must not change.

The checksums were recorded when the `phase0b-frozen` tag was created. If a baseline file
changes, this test fails on purpose — unfreezing is a deliberate act that should also update
`data/phase0/FROZEN_DETECTORS.sha256` with a commit that explains why.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS = ROOT / "data" / "phase0" / "FROZEN_DETECTORS.sha256"


def _parse() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        out.append((digest, name.lstrip("*").strip()))
    return out


@pytest.mark.parametrize(("digest", "name"), _parse())
def test_frozen_detector_unchanged(digest: str, name: str) -> None:
    # Hash LF-normalized content so the test is stable across CRLF/LF checkouts.
    data = (ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == digest, (
        f"{name} changed since the Phase 0c freeze. If this is intended, update "
        "data/phase0/FROZEN_DETECTORS.sha256 in the same commit and say why."
    )
