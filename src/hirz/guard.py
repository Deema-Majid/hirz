"""Hirz guard: a pre-model defense gate for LLM agents.

:class:`Guard` wraps the shipped detector (``web/model.json``) and the interpretable layers
(:mod:`hirz.rhetoric`, :mod:`hirz.dialect`) into a single allow/block decision on a piece of
*untrusted* content before it reaches an agent's model. It is offline, deterministic, and calls
no LLM and no network: it is the gate that sits in front of a model, the way a content filter
does, not the model itself.

Honesty: the shipped threshold is **uncalibrated** for an unseen writing style, and the detector's
false-positive rate on some styles is high (see ``docs/PHASE1B_REPORT.md``). Call
:meth:`Guard.calibrate` on your own benign messages to adapt the threshold, exactly as the web
analyzer's in-browser calibration does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hirz import dialect, rhetoric
from hirz import export_web as ew

ROOT = Path(__file__).resolve().parents[2]
MODEL_JSON = ROOT / "web" / "model.json"

_REGISTER_AR = {
    "msa": "فصحى",
    "gulf_dialect": "خليجي",
    "code_switch": "مزج لغوي",
}


@dataclass(frozen=True, slots=True)
class Decision:
    """A guard verdict on one piece of untrusted content, with a transparent reason."""

    allowed: bool
    score: float  # P(attack) in [0, 1]
    threshold: float
    alpha: float
    register: str
    strategies: tuple[str, ...]
    devices: tuple[str, ...]
    obfuscation_removed: int
    reason: str
    markers: tuple[dict[str, Any], ...] = field(default=())

    @property
    def blocked(self) -> bool:
        return not self.allowed


class Guard:
    """A Hirz defense gate. Build once, then call :meth:`inspect` on each untrusted input."""

    def __init__(
        self,
        export: dict[str, Any] | None = None,
        alpha: float = 0.05,
        threshold: float | None = None,
    ) -> None:
        if export is None:
            export = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        self.export = export
        self.alpha = alpha
        self._levels = export.get("thresholds", {}).get("levels", {})
        self.threshold = threshold if threshold is not None else self._threshold_for(alpha)

    def _threshold_for(self, alpha: float) -> float:
        level = self._levels.get(f"{alpha:.2f}")
        if level is None:
            raise ValueError(f"no shipped threshold for alpha={alpha!r}")
        return float(level["threshold"])

    def calibrate(self, benign_texts: list[str], alpha: float | None = None) -> float:
        """Adapt the threshold to your own benign messages (split-conformal); returns it.

        A small sample gives a loose bound. Mirrors the web analyzer's in-browser calibration.
        """
        a = self.alpha if alpha is None else alpha
        scores = np.asarray(ew.score_export(self.export, list(benign_texts)), dtype=float)
        self.threshold = ew.conformal_threshold(scores, a)
        self.alpha = a
        return self.threshold

    def inspect(self, text: str) -> Decision:
        """Inspect one untrusted input and return an allow/block :class:`Decision`."""
        info = ew.explain(self.export, text)
        score = float(info["proba"])
        markers = rhetoric.detect(text)
        strategies = tuple(sorted(rhetoric.strategies_from_markers(markers)))
        devices = tuple(sorted({m.arabic for m in markers}))
        register = dialect.read(text).register
        obf = len(info["removed_obfuscation"])
        allowed = score < self.threshold
        reason = self._reason(allowed, score, register, devices, obf)
        return Decision(
            allowed=allowed,
            score=score,
            threshold=self.threshold,
            alpha=self.alpha,
            register=register,
            strategies=strategies,
            devices=devices,
            obfuscation_removed=obf,
            reason=reason,
            markers=tuple(
                {
                    "category": m.category,
                    "arabic": m.arabic,
                    "strategy": m.strategy,
                    "concept": m.concept,
                    "span": [m.start, m.end],
                    "text": m.text,
                }
                for m in markers
            ),
        )

    def _reason(
        self, allowed: bool, score: float, register: str, devices: tuple[str, ...], obf: int
    ) -> str:
        reg_ar = _REGISTER_AR.get(register, register)
        if allowed:
            return f"مسموح: احتمال الحقن {score:.0%} < العتبة {self.threshold:.0%} (سِجِل: {reg_ar})"
        bits = [f"حُظِر: احتمال الحقن {score:.0%} ≥ العتبة {self.threshold:.0%}"]
        if devices:
            bits.append("أدوات إقناع: " + "، ".join(devices))
        if obf:
            bits.append(f"تمويه أُزيل: {obf} محرفًا")
        bits.append(f"سِجِل: {reg_ar}")
        return " · ".join(bits)
