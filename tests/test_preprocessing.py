import pytest

from src.preprocessing import (
    PROTECTED_WORDS,
    STOPWORDS,
    TOKEN_PATTERN,
    PreprocessingConfig,
    Preprocessor,
    build_preprocessor,
)


def make(slang_csv, **kw):
    return build_preprocessor(PreprocessingConfig(**kw), slang_csv)


def test_defaults_do_not_enable_stopwords_or_stemming():
    cfg = PreprocessingConfig()
    assert cfg.remove_stopwords is False and cfg.stemming is False


def test_pipeline_stages(slang_csv):
    r = make(slang_csv).process("Pelayanannya bagus bgt!!! cek https://x.co @budi #mantap")
    assert r.normalized.startswith("Pelayanannya bagus banget!!!")      # case preserved after slang step
    assert r.preprocessed == "pelayanannya bagus banget cek mantap"


def test_url_mention_hashtag_options(slang_csv):
    text = "lihat https://a.b/c @ani #seru"
    assert make(slang_csv, url_handling="token", mention_handling="token").process(text).preprocessed == "lihat url mention seru"
    assert make(slang_csv, hashtag_handling="remove").process(text).preprocessed == "lihat"
    assert make(slang_csv, url_handling="remove", mention_handling="remove").process(text).preprocessed == "lihat seru"


def test_case_folding_toggle(slang_csv):
    assert make(slang_csv, case_folding=False, normalize_slang=False).process("Bagus Sekali").preprocessed == "Bagus Sekali"
    assert make(slang_csv).process("Bagus Sekali").preprocessed == "bagus sekali"


def test_negations_survive_stopword_removal(slang_csv):
    p = make(slang_csv, remove_stopwords=True)
    out = p.process("ini tidak bagus dan bukan yang sangat murah belum jangan").tokens
    for w in ("tidak", "bukan", "sangat", "belum", "jangan"):
        assert w in out
    assert "yang" not in out and "dan" not in out


def test_stopword_list_never_contains_protected_words():
    assert not (STOPWORDS & PROTECTED_WORDS)


def test_slang_normalisation_can_be_turned_off(slang_csv):
    assert make(slang_csv, normalize_slang=False).process("gak bagus").preprocessed == "gak bagus"
    # no dictionary needed when normalisation is off
    assert build_preprocessor(PreprocessingConfig(normalize_slang=False)).process("gak bagus").preprocessed == "gak bagus"


def test_normalize_slang_requires_dictionary():
    with pytest.raises(ValueError):
        build_preprocessor(PreprocessingConfig(normalize_slang=True))


def test_emoji_handling(slang_csv):
    assert make(slang_csv).process("bagus 😊").tokens == ["bagus"]
    assert make(slang_csv, keep_emoji=True).process("bagus😊 sekali").tokens == ["bagus", "😊", "sekali"]


def test_numbers(slang_csv):
    assert "50rb" in make(slang_csv).process("harga 50rb 2 buah").tokens
    assert make(slang_csv, remove_numbers=True).process("harga 2 buah").tokens == ["harga", "buah"]


def test_unicode_normalisation(slang_csv):
    assert make(slang_csv).process("ＢＡＧＵＳ").preprocessed == "bagus"       # full-width letters (NFKC)


def test_invalid_config_values():
    with pytest.raises(ValueError):
        PreprocessingConfig(url_handling="delete")
    with pytest.raises(ValueError):
        PreprocessingConfig(min_token_length=0)
    with pytest.raises(ValueError):
        PreprocessingConfig.from_dict({"nonexistent": 1})


def test_config_roundtrip():
    cfg = PreprocessingConfig(remove_stopwords=True, keep_emoji=True)
    assert PreprocessingConfig.from_dict(cfg.to_dict()) == cfg


def test_non_string_rejected(slang_csv):
    with pytest.raises(TypeError):
        make(slang_csv).process(123)


def test_stemming_optional(slang_csv):
    pytest.importorskip("Sastrawi")
    p = make(slang_csv, stemming=True)
    assert p.process("tidak memuaskan").tokens[0] == "tidak"      # negation is never stemmed
    assert p.process("pelayanannya").preprocessed != "pelayanannya"


def test_tokenizer_pattern_matches_vectorizer(pipeline_run):
    run, _ = pipeline_run
    vec = run.experiments["results"]["tfidf"].vectorizer
    assert vec.token_pattern == TOKEN_PATTERN and vec.lowercase is False


def test_training_inference_consistency(pipeline_run, artifact_dir):
    """Preprocessing rebuilt from the SAVED config must equal the preprocessing used in training."""
    from src.artifact_manager import ArtifactManager
    from src.inference import SentimentClassifier
    from tests.conftest import SLANG_CSV

    run, _ = pipeline_run
    training_pre = build_preprocessor(run.preprocessing, SLANG_CSV)
    clf = SentimentClassifier(ArtifactManager(artifact_dir).load())
    samples = list(run.test["text"]) + ["Gak bagus bgt!!!", "pelayanannya   OK banget 😊", "cek http://x.id @a #b"]
    for s in samples:
        assert training_pre.process(s).preprocessed == clf.preprocessor.process(s).preprocessed


def test_main_py_has_no_private_preprocessing():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    for forbidden in ("casefold", "re.sub", "unicodedata", "StemmerFactory", ".fit("):
        assert forbidden not in src
