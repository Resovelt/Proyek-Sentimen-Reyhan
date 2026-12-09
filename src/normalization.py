"""Dictionary-based normalization of informal Indonesian (slang) text.

Design rules (see the project specification, section 6):

* The dictionary lives in an external CSV file with the columns ``slang,standard``.
* Only *complete tokens* are replaced (never substrings), so ``gak`` inside
  ``gakpapa`` is untouched.
* Replacement is a single deterministic pass: ``a -> b`` and ``b -> c`` never chain.
* Word order is preserved and the original text is never modified in place.
* Negation is never removed: a dictionary that maps a negation word
  (tidak, bukan, belum, jangan, tak) to something without a negation is rejected.
* Capitalised words in the middle of a sentence are treated as possible proper
  nouns and are not replaced (configurable).
* Runs of three or more identical letters (``bagusss``, ``bangeeet``) are collapsed
  to one letter. Runs of exactly two letters are left alone because Indonesian has
  legitimate double letters (``maaf``, ``saat``). Collapsing can be switched off.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

NEGATION_WORDS = frozenset({"tidak", "bukan", "belum", "jangan", "tak"})

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)
_SINGLE_TOKEN_RE = re.compile(r"^\w+$", re.UNICODE)


class DictionaryError(ValueError):
    """Raised when the slang dictionary file is missing or invalid."""


@dataclass(frozen=True)
class Replacement:
    """One token that was changed by the normalizer."""

    token_index: int
    original: str
    replacement: str
    reason: str  # "dictionary" | "repeat_collapse" | "repeat_collapse+dictionary"


@dataclass
class NormalizationResult:
    """Normalized text plus diagnostics."""

    original: str
    normalized: str
    replacements: List[Replacement] = field(default_factory=list)
    n_tokens: int = 0

    @property
    def n_replaced(self) -> int:
        return len(self.replacements)

    @property
    def n_unchanged(self) -> int:
        return self.n_tokens - self.n_replaced

    def summary(self) -> str:
        if not self.replacements:
            return f"{self.n_tokens} tokens, nothing replaced"
        parts = ", ".join(f"{r.original}->{r.replacement}" for r in self.replacements)
        return f"{self.n_tokens} tokens, {self.n_replaced} replaced: {parts}"


def _validate_mapping(mapping: Dict[str, str]) -> Dict[str, str]:
    """Normalise keys/values and enforce the dictionary rules. Returns a clean copy."""
    clean: Dict[str, str] = {}
    for raw_key, raw_value in mapping.items():
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            raise DictionaryError(f"Dictionary entries must be strings: {raw_key!r} -> {raw_value!r}")
        key = raw_key.strip().lower()
        value = " ".join(raw_value.strip().lower().split())
        if not key or not value:
            raise DictionaryError(f"Empty slang or standard value: {raw_key!r} -> {raw_value!r}")
        if not _SINGLE_TOKEN_RE.match(key):
            raise DictionaryError(
                f"Slang key must be a single word (letters/digits only): {raw_key!r}"
            )
        if key in clean:
            raise DictionaryError(f"Duplicate slang key after normalisation: {key!r}")
        if key in NEGATION_WORDS and not (set(value.split()) & NEGATION_WORDS):
            raise DictionaryError(
                f"Entry {key!r} -> {value!r} would remove a negation word; refusing to load."
            )
        clean[key] = value
    return clean


class SlangNormalizer:
    """Replace informal Indonesian tokens with standard ones using a dictionary."""

    def __init__(
        self,
        mapping: Dict[str, str],
        collapse_repeats: bool = True,
        protect_proper_nouns: bool = True,
        source_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._mapping = _validate_mapping(mapping)
        self.collapse_repeats = collapse_repeats
        self.protect_proper_nouns = protect_proper_nouns
        self.source_path = Path(source_path) if source_path is not None else None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_csv(
        cls,
        path: Union[str, Path],
        collapse_repeats: bool = True,
        protect_proper_nouns: bool = True,
    ) -> "SlangNormalizer":
        """Load and validate ``slang,standard`` CSV. Raises DictionaryError on any problem."""
        path = Path(path)
        if not path.is_file():
            raise DictionaryError(f"Slang dictionary not found: {path}")
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise DictionaryError(f"Cannot parse slang dictionary {path}: {exc}") from exc
        if list(df.columns) != ["slang", "standard"]:
            raise DictionaryError(
                f"Slang dictionary must have exactly the columns 'slang,standard'; found {list(df.columns)}"
            )
        if df.isna().any().any():
            bad = df[df.isna().any(axis=1)].index.tolist()[:10]
            raise DictionaryError(f"Missing values in slang dictionary (data rows {bad})")
        keys = df["slang"].str.strip().str.lower()
        dupes = sorted(set(keys[keys.duplicated()]))
        if dupes:
            raise DictionaryError(f"Duplicate slang keys: {dupes[:10]}")
        mapping = dict(zip(df["slang"], df["standard"]))
        return cls(mapping, collapse_repeats, protect_proper_nouns, source_path=path)

    def reload(self) -> None:
        """Re-read the CSV this normalizer was loaded from (supports dictionary updates)."""
        if self.source_path is None:
            raise DictionaryError("This normalizer was not loaded from a file; nothing to reload.")
        fresh = SlangNormalizer.from_csv(self.source_path, self.collapse_repeats, self.protect_proper_nouns)
        self._mapping = fresh._mapping

    # ------------------------------------------------------------------ updates
    def add_entries(self, new_entries: Dict[str, str], overwrite: bool = False) -> None:
        """Add entries in memory. Existing keys are only replaced if overwrite=True."""
        checked = _validate_mapping(new_entries)
        clashes = [k for k in checked if k in self._mapping and self._mapping[k] != checked[k]]
        if clashes and not overwrite:
            raise DictionaryError(f"Keys already exist with a different value: {clashes[:10]}")
        merged = dict(self._mapping)
        merged.update(checked)
        self._mapping = _validate_mapping(merged)

    def to_csv(self, path: Union[str, Path]) -> None:
        pd.DataFrame(sorted(self._mapping.items()), columns=["slang", "standard"]).to_csv(
            path, index=False, encoding="utf-8"
        )

    @property
    def mapping(self) -> Dict[str, str]:
        return dict(self._mapping)

    def __len__(self) -> int:
        return len(self._mapping)

    # ------------------------------------------------------------ normalization
    def _is_proper_noun_candidate(self, token: str, sentence_start: bool) -> bool:
        return (
            self.protect_proper_nouns
            and not sentence_start
            and len(token) > 1
            and token[0].isupper()
            and token[1:].islower()
        )

    def _normalize_token(self, token: str, sentence_start: bool):
        key = token.lower()
        mapped = self._mapping.get(key)
        maps_to_negation = mapped is not None and bool(set(mapped.split()) & NEGATION_WORDS)
        # Proper-noun protection never applies to negations: losing "Gak" would flip the sentiment.
        if not maps_to_negation and self._is_proper_noun_candidate(token, sentence_start):
            return token, None
        if key in self._mapping:
            return self._mapping[key], "dictionary"
        if self.collapse_repeats:
            collapsed = _REPEAT_RE.sub(r"\1", key)
            if collapsed != key:
                if collapsed in self._mapping:
                    return self._mapping[collapsed], "repeat_collapse+dictionary"
                return collapsed, "repeat_collapse"
        return token, None

    def normalize_with_diagnostics(self, text: str) -> NormalizationResult:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        replacements: List[Replacement] = []
        counter = {"i": 0}

        def _sub(match: "re.Match[str]") -> str:
            idx = counter["i"]
            counter["i"] += 1
            before_raw = text[: match.start()]
            before = before_raw.rstrip()
            sentence_start = (not before) or before[-1] in ".!?" or "\n" in before_raw[len(before):]
            token = match.group(0)
            new, reason = self._normalize_token(token, sentence_start)
            if reason is not None and new != token:
                replacements.append(Replacement(idx, token, new, reason))
            return new

        normalized = _WORD_RE.sub(_sub, text)
        return NormalizationResult(text, normalized, replacements, counter["i"])

    def normalize(self, text: str) -> str:
        """Return the normalized text only."""
        return self.normalize_with_diagnostics(text).normalized
