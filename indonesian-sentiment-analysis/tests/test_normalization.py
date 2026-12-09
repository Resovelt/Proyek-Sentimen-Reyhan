import pytest

from src.normalization import DictionaryError, SlangNormalizer


@pytest.fixture()
def norm(slang_csv):
    return SlangNormalizer.from_csv(slang_csv)


def test_basic_replacements(norm):
    assert norm.normalize("gak bagus bgt") == "tidak bagus banget"
    assert norm.normalize("skrg udh blm sampai") == "sekarang sudah belum sampai"


def test_whole_tokens_only(norm):
    assert norm.normalize("gakpapa") == "gakpapa"
    assert norm.normalize("ngga") == "tidak"
    assert norm.normalize("agak") == "agak"          # contains 'gak' but is a different word


def test_word_order_and_punctuation_preserved(norm):
    assert norm.normalize("Pelayanannya bagus bgt!") == "Pelayanannya bagus banget!"
    assert norm.normalize("udh, blm?") == "sudah, belum?"


def test_negation_is_preserved_and_never_dropped(norm):
    for text in ["gak", "gk bagus", "nggak enak", "Gak enak", "tidak bagus", "bukan itu", "jangan beli", "belum sampai"]:
        out = norm.normalize(text).lower()
        assert any(n in out.split() for n in ("tidak", "bukan", "jangan", "belum")), (text, out)


def test_capitalised_negation_mid_sentence_is_still_normalised(norm):
    assert norm.normalize("Hari ini Gak enak") == "Hari ini tidak enak"


def test_proper_noun_protection(norm):
    assert norm.normalize("kami ke Udh kemarin") == "kami ke Udh kemarin"     # capitalised mid-sentence: protected
    assert norm.normalize("Udh sampai") == "sudah sampai"                      # sentence start: normalised
    assert norm.normalize("Bagus. Udh sampai") == "Bagus. sudah sampai"        # after a full stop: sentence start


def test_repeated_characters(norm):
    assert norm.normalize("bagusss") == "bagus"
    assert norm.normalize("bangeeeet") == "banget"
    assert norm.normalize("maaf saat ini") == "maaf saat ini"                 # legitimate double letters kept


def test_repeat_collapse_can_be_disabled(slang_csv):
    n = SlangNormalizer.from_csv(slang_csv, collapse_repeats=False)
    assert n.normalize("bagusss") == "bagusss"


def test_unknown_words_pass_through(norm):
    assert norm.normalize("xyzzy qwerty") == "xyzzy qwerty"


def test_deterministic_and_original_preserved(norm):
    text = "gak bagus bgt"
    r1, r2 = norm.normalize_with_diagnostics(text), norm.normalize_with_diagnostics(text)
    assert r1.normalized == r2.normalized
    assert r1.original == text


def test_diagnostics(norm):
    r = norm.normalize_with_diagnostics("gak bagus bgt")
    assert r.n_tokens == 3 and r.n_replaced == 2 and r.n_unchanged == 1
    assert [(x.original, x.replacement) for x in r.replacements] == [("gak", "tidak"), ("bgt", "banget")]


def test_non_string_input_rejected(norm):
    with pytest.raises(TypeError):
        norm.normalize(None)


def test_no_chaining():
    n = SlangNormalizer({"a1": "b1", "b1": "c1"})
    assert n.normalize("a1") == "b1"


# --- dictionary validation
def _write(tmp_path, content):
    p = tmp_path / "d.csv"
    p.write_text(content, encoding="utf-8")
    return p


def test_missing_file(tmp_path):
    with pytest.raises(DictionaryError, match="not found"):
        SlangNormalizer.from_csv(tmp_path / "nope.csv")


def test_wrong_columns(tmp_path):
    with pytest.raises(DictionaryError, match="columns"):
        SlangNormalizer.from_csv(_write(tmp_path, "a,b\nx,y\n"))


def test_missing_values(tmp_path):
    with pytest.raises(DictionaryError, match="Missing"):
        SlangNormalizer.from_csv(_write(tmp_path, "slang,standard\ngak,\n"))


def test_duplicate_keys(tmp_path):
    with pytest.raises(DictionaryError, match="Duplicate"):
        SlangNormalizer.from_csv(_write(tmp_path, "slang,standard\ngak,tidak\nGAK,tidak\n"))


def test_dictionary_that_removes_negation_is_rejected():
    with pytest.raises(DictionaryError, match="negation"):
        SlangNormalizer({"tidak": "ya"})


def test_multiword_key_rejected():
    with pytest.raises(DictionaryError, match="single word"):
        SlangNormalizer({"tdk bisa": "tidak bisa"})


def test_update_and_reload(tmp_path):
    p = _write(tmp_path, "slang,standard\ngak,tidak\n")
    n = SlangNormalizer.from_csv(p)
    assert n.normalize("mantap bgt") == "mantap bgt"
    p.write_text("slang,standard\ngak,tidak\nbgt,banget\n", encoding="utf-8")
    n.reload()
    assert n.normalize("mantap bgt") == "mantap banget"
    n.add_entries({"skrg": "sekarang"})
    assert n.normalize("skrg") == "sekarang"
    with pytest.raises(DictionaryError):
        n.add_entries({"gak": "bukan"})          # conflicting redefinition without overwrite
