"""The ONE preprocessing implementation used by training, retraining and inference.

``main.py`` and the notebook both call :func:`build_preprocessor`; nothing else in the
project re-implements any of these steps.

Pipeline order (every step is configurable through :class:`PreprocessingConfig`):

1. Unicode normalisation (NFKC)
2. URL / mention / hashtag handling
3. Slang normalisation          -> this is the "Normalized Text" shown by main.py
4. Case folding
5. Emoji handling, number handling, removal of unnecessary characters
6. Whitespace normalisation + tokenisation
7. Optional stop-word removal  (negations and intensifiers are always protected)
8. Optional stemming           (Sastrawi, imported lazily)

Only operations that are known not to destroy sentiment are enabled by default:
stop-word removal and stemming are OFF unless the experiment turns them on, because
words such as ``tidak``/``sangat`` carry sentiment and stemming merges word forms.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from .normalization import NEGATION_WORDS, NormalizationResult, SlangNormalizer

_EMOJI_CLASS = "\U0001F000-\U0001FAFF☀-➿⬀-⯿"
EMOJI_RE = re.compile(f"[{_EMOJI_CLASS}]")
_INVISIBLE_RE = re.compile("[️‍​]")

#: Tokenizer shared by the preprocessor and by the CountVectorizer/TfidfVectorizer.
TOKEN_PATTERN = rf"(?u)\b\w+\b|[{_EMOJI_CLASS}]"
_TOKEN_RE = re.compile(TOKEN_PATTERN)

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_NUMBER_RE = re.compile(r"\d+")

#: Words that must never be removed as stop-words: negations and intensifiers/modifiers.
PROTECTED_WORDS = frozenset(NEGATION_WORDS) | frozenset(
    {"kurang", "sangat", "sekali", "banget", "paling", "lebih", "agak", "cukup",
     "terlalu", "tanpa", "hanya", "sedikit", "nggak", "gak", "enggak"}
)

#: Small conservative Indonesian stop-word list (function words only).
_STOPWORDS_RAW = {
    "yang", "di", "ke", "dari", "dan", "atau", "ini", "itu", "untuk", "pada", "dengan",
    "dalam", "adalah", "ialah", "oleh", "para", "tersebut", "sebuah", "suatu", "si",
    "sang", "pun", "lah", "kah", "dg", "dgn", "yg", "nya", "saja", "juga", "akan",
    "ada", "ya", "sih", "deh", "dong", "kok", "nah", "lalu", "kemudian", "serta",
    "bahwa", "sebagai", "seperti", "karena", "sehingga", "agar", "supaya",
}
STOPWORDS = frozenset(_STOPWORDS_RAW - PROTECTED_WORDS)

_ALLOWED = {
    "url_handling": {"remove", "token", "keep"},
    "mention_handling": {"remove", "token", "keep"},
    "hashtag_handling": {"keep_text", "remove", "keep"},
}


@dataclass
class PreprocessingConfig:
    """All preprocessing switches. Stored as ``preprocessing.json`` next to the model."""

    unicode_form: Optional[str] = "NFKC"
    case_folding: bool = True
    url_handling: str = "remove"
    mention_handling: str = "remove"
    hashtag_handling: str = "keep_text"
    normalize_slang: bool = True
    collapse_repeats: bool = True
    protect_proper_nouns: bool = True
    keep_emoji: bool = False
    remove_numbers: bool = False
    remove_special_chars: bool = True
    remove_stopwords: bool = False
    stemming: bool = False
    min_token_length: int = 1

    def __post_init__(self) -> None:
        for name, allowed in _ALLOWED.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}, got {getattr(self, name)!r}")
        if self.unicode_form not in (None, "NFC", "NFD", "NFKC", "NFKD"):
            raise ValueError(f"Invalid unicode_form: {self.unicode_form!r}")
        if not isinstance(self.min_token_length, int) or self.min_token_length < 1:
            raise ValueError("min_token_length must be an integer >= 1")

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "PreprocessingConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown preprocessing options: {sorted(unknown)}")
        return cls(**data)  # type: ignore[arg-type]


@dataclass
class PreprocessResult:
    original: str
    normalized: str          # after URL/mention/hashtag + slang normalisation, case preserved
    preprocessed: str        # final space-joined tokens fed to the vectorizer
    tokens: List[str] = field(default_factory=list)
    normalization: Optional[NormalizationResult] = None


class Preprocessor:
    """Stateless (apart from caches) text preprocessor."""

    def __init__(self, config: PreprocessingConfig, normalizer: Optional[SlangNormalizer] = None) -> None:
        self.config = config
        if config.normalize_slang and normalizer is None:
            raise ValueError("config.normalize_slang is True but no SlangNormalizer was supplied")
        self.normalizer = normalizer if config.normalize_slang else None
        if self.normalizer is not None:
            self.normalizer.collapse_repeats = config.collapse_repeats
            self.normalizer.protect_proper_nouns = config.protect_proper_nouns
        self._stem_cache: Dict[str, str] = {}
        self._stemmer = None

    # ------------------------------------------------------------------ stemming
    def _stem(self, token: str) -> str:
        if token in PROTECTED_WORDS or not token.isalpha():
            return token
        cached = self._stem_cache.get(token)
        if cached is not None:
            return cached
        if self._stemmer is None:
            try:
                from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise ImportError(
                    "Stemming requires PySastrawi: pip install PySastrawi"
                ) from exc
            self._stemmer = StemmerFactory().create_stemmer()
        stemmed = self._stemmer.stem(token)
        self._stem_cache[token] = stemmed
        return stemmed

    # ------------------------------------------------------------------- process
    def process(self, text: str) -> PreprocessResult:
        """Run the full pipeline and return every intermediate representation."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        cfg = self.config
        work = text

        # 1. Unicode
        if cfg.unicode_form:
            work = unicodedata.normalize(cfg.unicode_form, work)

        # 2. URL / mention / hashtag
        if cfg.url_handling == "remove":
            work = _URL_RE.sub(" ", work)
        elif cfg.url_handling == "token":
            work = _URL_RE.sub(" url ", work)
        if cfg.mention_handling == "remove":
            work = _MENTION_RE.sub(" ", work)
        elif cfg.mention_handling == "token":
            work = _MENTION_RE.sub(" mention ", work)
        if cfg.hashtag_handling == "keep_text":
            work = _HASHTAG_RE.sub(r"\1", work)
        elif cfg.hashtag_handling == "remove":
            work = _HASHTAG_RE.sub(" ", work)

        # 3. Slang normalisation (case preserved so proper nouns can be protected)
        norm_result: Optional[NormalizationResult] = None
        if self.normalizer is not None:
            norm_result = self.normalizer.normalize_with_diagnostics(work)
            work = norm_result.normalized
        normalized = " ".join(work.split())

        # 4. Case folding
        if cfg.case_folding:
            work = work.casefold()

        # 5. Emoji, numbers, special characters
        work = _INVISIBLE_RE.sub("", work)
        if cfg.keep_emoji:
            work = EMOJI_RE.sub(lambda m: f" {m.group(0)} ", work)
        else:
            work = EMOJI_RE.sub(" ", work)
        if cfg.remove_numbers:
            work = _NUMBER_RE.sub(" ", work)
        if cfg.remove_special_chars:
            keep = _EMOJI_CLASS if cfg.keep_emoji else ""
            work = re.sub(rf"[^\w\s{keep}]|_", " ", work)

        # 6. Whitespace + tokenisation (same pattern the vectorizers use)
        tokens = _TOKEN_RE.findall(work)
        if cfg.min_token_length > 1:
            tokens = [t for t in tokens if len(t) >= cfg.min_token_length or EMOJI_RE.match(t)]

        # 7. Stop-words (protected words are never removed)
        if cfg.remove_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]

        # 8. Stemming
        if cfg.stemming:
            tokens = [self._stem(t) for t in tokens]
            tokens = [t for t in tokens if t]

        return PreprocessResult(text, normalized, " ".join(tokens), tokens, norm_result)

    def __call__(self, text: str) -> str:
        return self.process(text).preprocessed

    def transform_many(self, texts: Iterable[str]) -> List[str]:
        return [self.process(t).preprocessed for t in texts]


def build_preprocessor(
    config: Union[PreprocessingConfig, Dict[str, object]],
    slang_dictionary_path: Optional[Union[str, Path]] = None,
) -> Preprocessor:
    """Factory used by BOTH training and inference, guaranteeing identical logic."""
    if isinstance(config, dict):
        config = PreprocessingConfig.from_dict(config)
    normalizer = None
    if config.normalize_slang:
        if slang_dictionary_path is None:
            raise ValueError("slang_dictionary_path is required when normalize_slang is enabled")
        normalizer = SlangNormalizer.from_csv(
            slang_dictionary_path,
            collapse_repeats=config.collapse_repeats,
            protect_proper_nouns=config.protect_proper_nouns,
        )
    return Preprocessor(config, normalizer)
