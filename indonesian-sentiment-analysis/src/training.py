"""Training pipeline: preprocessing of a cleaned dataset, splitting, vectorizers,
Multinomial Naive Bayes tuning (validation set only) and evaluation.

The notebook and ``retrain.py`` call the same functions, so experiments are reproducible
in both places.
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from . import LABELS
from .preprocessing import TOKEN_PATTERN, PreprocessingConfig, Preprocessor

FEATURE_KINDS = ("count", "tfidf")


@dataclass
class TrainingConfig:
    """Everything that defines an experiment (saved into model_metadata.json)."""

    seed: int = 42
    test_size: float = 0.15
    val_size: float = 0.15
    feature_kinds: Tuple[str, ...] = FEATURE_KINDS
    ngram_grid: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 2))
    alpha_grid: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0)
    fit_prior_grid: Tuple[bool, ...] = (True, False)
    min_df: int = 2
    max_df: float = 1.0
    class_prior: Optional[Tuple[float, ...]] = None  # order = sorted class names; None = learn from data
    dataset_id: str = "unspecified"
    dataset_source: str = "unspecified"
    dataset_license: str = "UNVERIFIED - check the dataset source"
    is_synthetic_demo: bool = False


# -------------------------------------------------------------------- data preparation
@dataclass
class PreparedData:
    data: pd.DataFrame            # columns: source_row, text, label, clean_text
    removed: pd.DataFrame
    decision_log: List[Dict[str, Any]]


def prepare_for_training(clean_df: pd.DataFrame, preprocessor: Preprocessor) -> PreparedData:
    """Preprocess text, then remove rows that would be harmful AFTER preprocessing.

    * empty result of preprocessing -> removed (nothing to learn from)
    * same preprocessed text with different labels -> all copies removed (ambiguous)
    * same preprocessed text with the same label -> first kept. This matters for
      leakage: two raw texts that differ only by slang/case would otherwise land in
      different splits while being identical to the model.
    """
    df = clean_df.copy()
    df["clean_text"] = preprocessor.transform_many(df["text"])
    log: List[Dict[str, Any]] = []
    removed_parts = []

    empty = df["clean_text"].str.strip() == ""
    log.append({"issue": "empty_after_preprocessing", "count": int(empty.sum()), "action": "drop",
                "rationale": "No tokens remain, so the sample cannot contribute features."})
    if empty.any():
        removed_parts.append(df[empty].assign(reason="empty_after_preprocessing"))
    df = df[~empty]

    n_lab = df.groupby("clean_text")["label"].nunique()
    conflict_keys = set(n_lab[n_lab > 1].index)
    conflict = df["clean_text"].isin(conflict_keys)
    log.append({"issue": "conflicting_after_preprocessing", "count": int(conflict.sum()), "action": "drop all copies",
                "rationale": "Texts identical after preprocessing carry different labels."})
    if conflict.any():
        removed_parts.append(df[conflict].assign(reason="conflicting_after_preprocessing"))
    df = df[~conflict]

    dup = df.duplicated(subset=["clean_text"], keep="first")
    log.append({"issue": "duplicate_after_preprocessing", "count": int(dup.sum()), "action": "drop (keep first)",
                "rationale": "Prevents identical model inputs from appearing in train and test."})
    if dup.any():
        removed_parts.append(df[dup].assign(reason="duplicate_after_preprocessing"))
    df = df[~dup]

    removed = pd.concat(removed_parts, ignore_index=True) if removed_parts else pd.DataFrame(
        columns=list(df.columns) + ["reason"])
    return PreparedData(df.reset_index(drop=True), removed, log)


def split_data(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.15,
    val_size: float = 0.15,
    label_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation/test split (default 70/15/15), done BEFORE any vectorizer is fitted."""
    counts = df[label_col].value_counts()
    if len(counts) < 2:
        raise ValueError(f"Need at least 2 classes to train, found: {counts.to_dict()}")
    if counts.min() < 4:
        raise ValueError(
            f"Smallest class has only {counts.min()} samples; a stratified three-way split needs at least 4 per class. "
            f"Distribution: {counts.to_dict()}"
        )
    trainval, test = train_test_split(df, test_size=test_size, stratify=df[label_col], random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(trainval, test_size=rel_val, stratify=trainval[label_col], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ------------------------------------------------------------------------ vectorizers
def make_vectorizer(kind: str, ngram_range: Tuple[int, int] = (1, 1), min_df: int = 1, max_df: float = 1.0):
    """Create an UNFITTED vectorizer. ``lowercase=False`` because case folding is the
    preprocessor's (configurable) job, not a hidden second preprocessing step."""
    if kind not in FEATURE_KINDS:
        raise ValueError(f"kind must be one of {FEATURE_KINDS}, got {kind!r}")
    cls = CountVectorizer if kind == "count" else TfidfVectorizer
    return cls(token_pattern=TOKEN_PATTERN, lowercase=False, ngram_range=tuple(ngram_range), min_df=min_df, max_df=max_df)


# ---------------------------------------------------------------------------- metrics
def compute_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> Dict[str, Any]:
    """All metrics required by the specification, from real predictions."""
    labels = list(labels)
    kw = dict(labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", **kw)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", **kw)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", **kw)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", **kw)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", **kw)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", **kw)),
        "classification_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "n_samples": int(len(y_true)),
    }


# ----------------------------------------------------------------------------- tuning
@dataclass
class ExperimentResult:
    kind: str
    best_params: Dict[str, Any]
    tuning_table: pd.DataFrame
    vectorizer: Any
    model: MultinomialNB
    val_metrics: Dict[str, Any]
    test_metrics: Optional[Dict[str, Any]] = None
    train_seconds: float = 0.0
    n_features: int = 0


def tune_and_fit(
    kind: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    cfg: TrainingConfig,
    text_col: str = "clean_text",
    label_col: str = "label",
) -> ExperimentResult:
    """Grid-search ngram_range x alpha x fit_prior on the VALIDATION set, then return the
    best configuration fitted on the training set only. The test set is never touched here."""
    started = time.perf_counter()
    rows = []
    best_key = None
    best_payload = None
    for ngram in cfg.ngram_grid:
        vec = make_vectorizer(kind, ngram, cfg.min_df, cfg.max_df)
        X_train = vec.fit_transform(train[text_col])          # fitted on TRAIN only
        X_val = vec.transform(val[text_col])
        for fit_prior in cfg.fit_prior_grid:
            for alpha in cfg.alpha_grid:
                nb = MultinomialNB(alpha=alpha, fit_prior=fit_prior,
                                   class_prior=list(cfg.class_prior) if cfg.class_prior else None)
                nb.fit(X_train, train[label_col])
                pred = nb.predict(X_val)
                m = compute_metrics(val[label_col], pred)
                rows.append({"ngram_range": ngram, "alpha": alpha, "fit_prior": fit_prior,
                             "n_features": X_train.shape[1], "val_accuracy": m["accuracy"], "val_f1_macro": m["f1_macro"]})
                # deterministic: higher macro-F1, then higher accuracy, then first encountered
                key = (m["f1_macro"], m["accuracy"])
                if best_key is None or key > best_key:
                    best_key, best_payload = key, (ngram, alpha, fit_prior, vec, nb, m)
    ngram, alpha, fit_prior, vec, nb, m = best_payload
    table = pd.DataFrame(rows).sort_values(["val_f1_macro", "val_accuracy"], ascending=False, kind="stable").reset_index(drop=True)
    return ExperimentResult(
        kind=kind,
        best_params={"ngram_range": list(ngram), "alpha": alpha, "fit_prior": fit_prior,
                     "min_df": cfg.min_df, "max_df": cfg.max_df},
        tuning_table=table, vectorizer=vec, model=nb, val_metrics=m,
        train_seconds=time.perf_counter() - started, n_features=len(vec.vocabulary_),
    )


def evaluate_on(result: ExperimentResult, df: pd.DataFrame, text_col: str = "clean_text", label_col: str = "label") -> Dict[str, Any]:
    X = result.vectorizer.transform(df[text_col])
    return compute_metrics(df[label_col], result.model.predict(X))


def select_best_kind(results: Dict[str, "ExperimentResult"]) -> str:
    """Pick the feature representation with the best VALIDATION macro-F1 (accuracy breaks ties)."""
    return max(results, key=lambda k: (results[k].val_metrics["f1_macro"], results[k].val_metrics["accuracy"]))


def run_experiments(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cfg: TrainingConfig) -> Dict[str, Any]:
    """Run Experiment A (Count) and B (TF-IDF).

    The final model is chosen by VALIDATION macro-F1 only. Test metrics are computed
    afterwards for reporting; they are never used for any decision.
    """
    results = {kind: tune_and_fit(kind, train, val, cfg) for kind in cfg.feature_kinds}
    best_kind = select_best_kind(results)
    for r in results.values():
        r.test_metrics = evaluate_on(r, test)
    return {"results": results, "best_kind": best_kind}


def comparison_table(results: Dict[str, ExperimentResult], split: str = "test") -> pd.DataFrame:
    """Report table (spec section 12) built only from measured values."""
    names = {"count": "CountVectorizer", "tfidf": "TF-IDF"}
    rows = []
    for kind, r in results.items():
        m = r.test_metrics if split == "test" else r.val_metrics
        rows.append({"Model": "Naive Bayes", "Feature Representation": names[kind],
                     "Accuracy": m["accuracy"], "Precision Macro": m["precision_macro"],
                     "Recall Macro": m["recall_macro"], "F1 Macro": m["f1_macro"]})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- metadata
def library_versions() -> Dict[str, str]:
    import joblib
    import scipy
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}


def build_metadata(
    result: ExperimentResult,
    cfg: TrainingConfig,
    preprocessing: PreprocessingConfig,
    dataset_hash: Optional[str],
    split_sizes: Dict[str, int],
    class_distribution: Dict[str, int],
) -> Dict[str, Any]:
    """Metadata stored with the artifacts. All numbers come from the actual run."""
    model = result.model
    return {
        "model_name": "indonesian-sentiment-multinomial-nb",
        "algorithm": "sklearn.naive_bayes.MultinomialNB",
        "dataset_identifier": cfg.dataset_id,
        "dataset_source": cfg.dataset_source,
        "dataset_license": cfg.dataset_license,
        "dataset_sha256": dataset_hash,
        "is_synthetic_demo": cfg.is_synthetic_demo,
        "training_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_extraction": {"kind": result.kind, "class": type(result.vectorizer).__name__,
                               "n_features": result.n_features, "token_pattern": TOKEN_PATTERN},
        "preprocessing_config": preprocessing.to_dict(),
        "class_labels": [str(c) for c in model.classes_],
        "hyperparameters": {**result.best_params, "class_prior": list(cfg.class_prior) if cfg.class_prior else None},
        "random_seed": cfg.seed,
        "split_sizes": split_sizes,
        "class_distribution_after_cleaning": class_distribution,
        "metrics": {
            "selection_split": "validation",
            "validation": {k: v for k, v in result.val_metrics.items() if k != "classification_report"},
            "test": {k: v for k, v in (result.test_metrics or {}).items() if k != "classification_report"},
        },
        "library_versions": library_versions(),
    }
