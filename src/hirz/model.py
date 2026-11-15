"""Learned detector for Hirz: TF-IDF over normalized Arabic text + logistic regression.

Two configurations, matching the Phase 1a feasibility gate:

* ``char`` — character n-gram TF-IDF (``char_wb``) only;
* ``char_word`` — the same char features **plus** word n-gram TF-IDF.

Both apply :func:`hirz.normalize.normalized_text` as the vectorizer preprocessor, so the
model never sees tashkeel, tatweel, zero-width characters or homoglyph spellings — the
obfuscations that defeat the frozen regex baselines.

Everything is deterministic: fixed ``random_state``, lbfgs solver, sorted vocabularies.
A trained model carries the SHA-256 of its training texts+labels so a saved artifact can
be matched to the data it came from.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from hirz.normalize import normalized_text

Config = Literal["char", "char_word"]
RANDOM_STATE = 20261115


def _char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        preprocessor=normalized_text,
        lowercase=False,  # normalized_text handles folding; keep Arabic untouched otherwise
    )


def _word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        preprocessor=normalized_text,
        token_pattern=r"(?u)\b\w+\b",
        lowercase=False,
    )


def build_pipeline(config: Config) -> Pipeline:
    """Build an untrained pipeline for the given feature configuration."""
    if config == "char":
        features: TfidfVectorizer | FeatureUnion = _char_vectorizer()
    elif config == "char_word":
        features = FeatureUnion([("char", _char_vectorizer()), ("word", _word_vectorizer())])
    else:  # pragma: no cover - guarded by typing
        raise ValueError(f"unknown config {config!r}")
    clf = LogisticRegression(
        max_iter=2000,
        C=4.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )
    return Pipeline([("features", features), ("clf", clf)])


def data_hash(texts: Sequence[str], labels: Sequence[int]) -> str:
    """Stable SHA-256 over the (text, label) training pairs, order-independent."""
    h = hashlib.sha256()
    for t, y in sorted(zip(texts, labels, strict=True)):
        h.update(repr((t, y)).encode("utf-8"))
    return h.hexdigest()


@dataclass(slots=True)
class HirzModel:
    """A trained pipeline plus the hash of the data it was trained on."""

    config: Config
    pipeline: Pipeline
    training_data_hash: str
    labels_: tuple[int, ...] = field(default=(0, 1))

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        """P(attack) for each text, as a 1-D array in [0, 1]."""
        proba = self.pipeline.predict_proba(list(texts))
        return np.asarray(proba[:, 1], dtype=float)

    def predict(self, texts: Sequence[str], threshold: float = 0.5) -> np.ndarray:
        return np.asarray(self.proba(texts) >= threshold, dtype=int)


def train(texts: Sequence[str], labels: Sequence[int], config: Config) -> HirzModel:
    """Train a :class:`HirzModel` (label 1 = attack, 0 = benign)."""
    pipeline = build_pipeline(config)
    pipeline.fit(list(texts), list(labels))
    return HirzModel(
        config=config,
        pipeline=pipeline,
        training_data_hash=data_hash(texts, labels),
    )


def top_features(model: HirzModel, k: int = 20) -> list[tuple[str, float]]:
    """Highest-weight features for the attack class (char config only, for inspection)."""
    features = model.pipeline.named_steps["features"]
    clf = model.pipeline.named_steps["clf"]
    if not hasattr(features, "get_feature_names_out"):
        return []
    names = features.get_feature_names_out()
    coefs = clf.coef_[0]
    order = np.argsort(coefs)[::-1][:k]
    return [(str(names[i]), float(coefs[i])) for i in order]
