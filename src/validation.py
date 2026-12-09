"""Dataset loading, validation and logged cleaning.

Nothing is deleted silently: :func:`clean_dataset` returns the cleaned data, a table of
every removed record with its reason, and a decision log that states what was done and
why. Validation itself (:func:`validate_dataset`) never modifies the data.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import pandas as pd

from . import LABELS

REQUIRED_COLUMNS = ("text", "label")


class DatasetValidationError(ValueError):
    """Raised when a dataset cannot be loaded or is structurally unusable."""


# --------------------------------------------------------------------------- loading
def load_dataset(
    path: Union[str, Path],
    sep: str = ",",
    has_header: bool = True,
    names: Optional[Sequence[str]] = None,
    encoding: str = "utf-8",
    quoting: int = csv.QUOTE_MINIMAL,
) -> pd.DataFrame:
    """Load a labelled CSV/TSV into a DataFrame with the columns ``text`` and ``label``.

    All values are read as strings and only truly empty fields become NaN, so words such
    as "NA" in a review are not mistaken for missing values.

    * ``has_header=False`` + ``names=("text", "label")`` loads header-less files (e.g. SmSA .tsv).
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetValidationError(
            f"Dataset file not found: {path}. Place a CSV with columns 'text,label' there "
            f"(see README, section 'Dataset acquisition')."
        )
    kwargs = dict(sep=sep, dtype=str, keep_default_na=False, na_values=[""], encoding=encoding, quoting=quoting)
    if not has_header:
        kwargs["header"] = None
        kwargs["names"] = list(names or REQUIRED_COLUMNS)
    try:
        df = pd.read_csv(path, **kwargs)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DatasetValidationError(
            f"Cannot parse {path} (sep={sep!r}, header={has_header}): {exc}. "
            f"Check the delimiter, quoting and file encoding."
        ) from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"Dataset must contain the columns {list(REQUIRED_COLUMNS)}; missing {missing}; found {list(df.columns)}"
        )
    return df[list(REQUIRED_COLUMNS)].copy()


# ------------------------------------------------------------------------ validation
def _text_key(value) -> Optional[str]:
    """Key used to detect duplicates/conflicts: lower-cased, whitespace-collapsed text."""
    if not isinstance(value, str):
        return None
    return " ".join(value.lower().split())


@dataclass
class ValidationReport:
    n_rows: int
    flags: pd.DataFrame                      # one boolean column per issue, aligned with the input index
    issue_counts: Dict[str, int]
    class_distribution: Dict[str, int]
    imbalance_ratio: Optional[float]
    is_imbalanced: bool
    label_case_normalised: int
    min_chars: int
    imbalance_threshold: float

    @property
    def n_flagged_rows(self) -> int:
        return int(self.flags.any(axis=1).sum())

    def to_text(self) -> str:
        lines = [f"Rows: {self.n_rows}", "Issues:"]
        for name, count in self.issue_counts.items():
            lines.append(f"  - {name}: {count}")
        lines.append("Class distribution (valid labels only):")
        total = sum(self.class_distribution.values()) or 1
        for lab, cnt in self.class_distribution.items():
            lines.append(f"  - {lab}: {cnt} ({cnt / total:.1%})")
        if self.imbalance_ratio is not None:
            verdict = "IMBALANCED" if self.is_imbalanced else "roughly balanced"
            lines.append(f"Imbalance ratio (largest/smallest class): {self.imbalance_ratio:.2f} -> {verdict}")
        if self.label_case_normalised:
            lines.append(f"Labels with different capitalisation/whitespace (accepted after normalising): {self.label_case_normalised}")
        return "\n".join(lines)


def validate_dataset(
    df: pd.DataFrame,
    min_chars: int = 3,
    imbalance_threshold: float = 1.5,
    allowed_labels: Sequence[str] = LABELS,
) -> ValidationReport:
    """Run all dataset checks. Never modifies ``df``."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(f"Missing required columns: {missing_cols}")

    text = df["text"]
    label = df["label"]

    text_missing = text.isna()
    label_missing = label.isna()
    text_wrong_type = text.map(lambda v: (not isinstance(v, str)) and not pd.isna(v))
    label_wrong_type = label.map(lambda v: (not isinstance(v, str)) and not pd.isna(v))
    text_empty = text.map(lambda v: isinstance(v, str) and v.strip() == "")

    label_norm = label.map(lambda v: v.strip().lower() if isinstance(v, str) else None)
    label_case_normalised = int(((label != label_norm) & label_norm.notna() & label.map(lambda v: isinstance(v, str))).sum())
    label_invalid = label_norm.notna() & ~label_norm.isin(list(allowed_labels)) & (label_norm != "")
    label_empty = label.map(lambda v: isinstance(v, str) and v.strip() == "")

    keys = text.map(_text_key)
    base_ok = ~(text_missing | text_wrong_type | text_empty | label_missing | label_wrong_type | label_empty | label_invalid)
    too_short = text.map(lambda v: isinstance(v, str) and 0 < len(v.strip()) < min_chars)

    probe = pd.DataFrame({"key": keys, "label": label_norm})[base_ok]
    # Conflicting labels: the same normalised text carries more than one valid label.
    n_labels_per_key = probe.groupby("key")["label"].nunique()
    conflicting_keys = set(n_labels_per_key[n_labels_per_key > 1].index)
    conflicting = pd.Series(False, index=df.index)
    conflicting.loc[probe.index] = probe["key"].isin(conflicting_keys)
    # Exact duplicates: same normalised text AND same label; the first occurrence is not flagged.
    duplicate = pd.Series(False, index=df.index)
    dup_mask = probe.duplicated(subset=["key", "label"], keep="first") & ~probe["key"].isin(conflicting_keys)
    duplicate.loc[probe.index] = dup_mask

    flags = pd.DataFrame(
        {
            "missing_text": text_missing,
            "empty_text": text_empty,
            "missing_label": label_missing | label_empty,
            "invalid_label": label_invalid,
            "wrong_data_type": text_wrong_type | label_wrong_type,
            "too_short": too_short,
            "duplicate": duplicate,
            "conflicting_label": conflicting,
        },
        index=df.index,
    )

    valid_labels = label_norm[base_ok & ~too_short]
    dist = {lab: int((valid_labels == lab).sum()) for lab in allowed_labels}
    counts = [c for c in dist.values() if c > 0]
    ratio = (max(counts) / min(counts)) if counts else None
    return ValidationReport(
        n_rows=len(df),
        flags=flags,
        issue_counts={k: int(v.sum()) for k, v in flags.items()},
        class_distribution=dist,
        imbalance_ratio=ratio,
        is_imbalanced=bool(ratio is not None and ratio >= imbalance_threshold),
        label_case_normalised=label_case_normalised,
        min_chars=min_chars,
        imbalance_threshold=imbalance_threshold,
    )


# ---------------------------------------------------------------------------- cleaning
_DECISIONS = {
    "missing_text": ("drop", "A sample without text carries no information."),
    "empty_text": ("drop", "Whitespace-only text carries no information."),
    "missing_label": ("drop", "Supervised learning needs a label; inventing one would be fabrication."),
    "invalid_label": ("drop", "The label is not one of positive/neutral/negative; guessing a mapping could be wrong."),
    "wrong_data_type": ("drop", "Non-string text/label values indicate a corrupted row."),
    "too_short": ("drop", "Texts below the minimum length are almost always noise or truncated rows."),
    "duplicate": ("drop (keep first)", "Duplicates over-weight a sample and leak between train/validation/test splits."),
    "conflicting_label": ("drop all copies", "The same text has different labels; the correct label is unknowable without re-annotation."),
}


@dataclass
class CleaningResult:
    clean: pd.DataFrame
    removed: pd.DataFrame
    decision_log: List[Dict[str, object]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Kept {len(self.clean)} rows, removed {len(self.removed)} rows."]
        acted = [d for d in self.decision_log if d["count"]]
        if not acted:
            lines.append("  No data-quality problems were found, so no cleaning decision was needed.")
        for d in acted:
            lines.append(f"  - {d['issue']}: {d['count']} rows -> {d['action']}. Reason: {d['rationale']}")
        return "\n".join(lines)


def clean_dataset(df: pd.DataFrame, report: Optional[ValidationReport] = None, min_chars: int = 3) -> CleaningResult:
    """Apply the documented cleaning decisions and log every removal.

    The returned ``clean`` frame has normalised labels (strip + lower-case) and stripped text,
    and keeps the original row index in the column ``source_row``.
    """
    report = report or validate_dataset(df, min_chars=min_chars)
    flags = report.flags
    drop_mask = flags.any(axis=1)

    reasons = flags.apply(lambda row: ",".join(c for c in flags.columns if row[c]), axis=1)
    removed = df[drop_mask].copy()
    removed.insert(0, "source_row", removed.index)
    removed["reason"] = reasons[drop_mask]

    clean = df[~drop_mask].copy()
    clean["text"] = clean["text"].str.strip()
    clean["label"] = clean["label"].str.strip().str.lower()
    clean.insert(0, "source_row", clean.index)
    clean = clean.reset_index(drop=True)

    log = []
    for issue, count in report.issue_counts.items():
        action, why = _DECISIONS[issue]
        log.append({"issue": issue, "count": int(count), "action": action if count else "no action needed", "rationale": why})
    if report.is_imbalanced:
        log.append({
            "issue": "class_imbalance",
            "count": int(report.imbalance_ratio or 0),
            "action": "kept as is (no resampling)",
            "rationale": "Imbalance is reported and handled at evaluation time with macro-averaged metrics; "
                         "fit_prior is tuned on the validation set.",
        })
    return CleaningResult(clean=clean, removed=removed.reset_index(drop=True), decision_log=log)
