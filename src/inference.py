"""Prediction pipeline used by main.py (no terminal I/O in this module).

The classifier is built from saved artifacts only; it never trains and never refits the
vectorizer. Preprocessing is created with the same ``build_preprocessor`` factory that
training uses, from the ``preprocessing.json`` saved with the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from . import LABELS
from .artifact_manager import ArtifactManager, LoadedArtifacts
from .preprocessing import TOKEN_PATTERN, PreprocessResult, build_preprocessor

MAX_INPUT_CHARS = 1000
_TOKEN_RE = re.compile(TOKEN_PATTERN)


class InvalidInputError(ValueError):
    """The user's input cannot be classified (empty, not text, too long, ...)."""


def validate_input(text: object, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Return the input unchanged if usable, otherwise raise InvalidInputError."""
    if not isinstance(text, str):
        raise InvalidInputError(f"Input must be text, got {type(text).__name__}.")
    if "\x00" in text:
        raise InvalidInputError("Input contains an invalid null character.")
    if not text.strip():
        raise InvalidInputError("Input is empty. Please type a sentence.")
    if len(text) > max_chars:
        raise InvalidInputError(f"Input is too long ({len(text)} characters; maximum {max_chars}).")
    return text


@dataclass
class PredictionResult:
    original: str
    normalized: str
    preprocessed: str
    label: Optional[str]                      # None when the model has no evidence (see status)
    probabilities: Dict[str, float]
    status: str                               # "ok" | "no_known_features"
    n_known_features: int = 0
    unknown_tokens: List[str] = field(default_factory=list)
    replacements: List[str] = field(default_factory=list)
    note: str = ""


class SentimentClassifier:
    """Normalise -> preprocess -> vectorize -> MultinomialNB.predict / predict_proba."""

    def __init__(self, artifacts: LoadedArtifacts) -> None:
        self.artifacts = artifacts
        self.model = artifacts.model
        self.vectorizer = artifacts.vectorizer
        self.metadata = artifacts.metadata
        self.preprocessor = build_preprocessor(artifacts.preprocessing_config, artifacts.dictionary_path)
        self._classes = [str(c) for c in self.model.classes_]
        self._ngram_min = self.vectorizer.ngram_range[0]

    @classmethod
    def from_artifact_dir(cls, artifact_dir: Union[str, Path]) -> "SentimentClassifier":
        return cls(ArtifactManager(artifact_dir).load())

    # ------------------------------------------------------------------ helpers
    def _ordered(self, proba_row: Sequence[float]) -> Dict[str, float]:
        by_class = dict(zip(self._classes, (float(p) for p in proba_row)))
        return {label: by_class[label] for label in LABELS if label in by_class}

    def _unknown_tokens(self, tokens: Sequence[str]) -> List[str]:
        if self._ngram_min != 1:   # unigrams are not in the vocabulary, so the notion does not apply
            return []
        vocab = self.vectorizer.vocabulary_
        seen, unknown = set(), []
        for t in tokens:
            if t not in vocab and t not in seen:
                seen.add(t)
                unknown.append(t)
        return unknown

    # ---------------------------------------------------------------- prediction
    def predict(self, text: str) -> PredictionResult:
        text = validate_input(text)
        pre: PreprocessResult = self.preprocessor.process(text)
        replacements = [f"{r.original}->{r.replacement}" for r in (pre.normalization.replacements if pre.normalization else [])]

        if not pre.preprocessed.strip():
            priors = self._ordered(np.exp(self.model.class_log_prior_))
            return PredictionResult(
                text, pre.normalized, pre.preprocessed, None, priors, "no_known_features",
                replacements=replacements,
                note="Nothing is left after preprocessing (only punctuation, numbers, links or similar), "
                     "so there is nothing to classify. The numbers shown are only the class priors.",
            )

        X = self.vectorizer.transform([pre.preprocessed])     # NEVER fit here
        unknown = self._unknown_tokens(pre.tokens)
        if X.nnz == 0:
            priors = self._ordered(np.exp(self.model.class_log_prior_))
            return PredictionResult(
                text, pre.normalized, pre.preprocessed, None, priors, "no_known_features",
                n_known_features=0, unknown_tokens=unknown, replacements=replacements,
                note="None of the words in this input exist in the model's vocabulary (out-of-vocabulary). "
                     "With no matching features, Multinomial Naive Bayes can only fall back on the class priors, "
                     "which say nothing about this sentence, so no sentiment is reported.",
            )

        proba = self.model.predict_proba(X)[0]
        label = str(self.model.predict(X)[0])
        note = ""
        if unknown:
            note = ("Words not in the model vocabulary were ignored: " + ", ".join(unknown)
                    + ". The result is based only on the known words.")
        return PredictionResult(
            text, pre.normalized, pre.preprocessed, label, self._ordered(proba), "ok",
            n_known_features=int(X.nnz), unknown_tokens=unknown, replacements=replacements, note=note,
        )

    def predict_labels(self, texts: Sequence[str]) -> List[str]:
        """Batch prediction of labels (used for model comparison; no validation of each text)."""
        cleaned = self.preprocessor.transform_many(texts)
        return [str(p) for p in self.model.predict(self.vectorizer.transform(cleaned))]
