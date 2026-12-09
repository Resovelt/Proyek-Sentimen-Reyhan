import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import main as app
from src.artifact_manager import ArtifactManager
from src.inference import InvalidInputError, SentimentClassifier, validate_input

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clf(artifact_dir):
    return SentimentClassifier(ArtifactManager(artifact_dir).load())


def test_uses_multinomial_nb(clf):
    from sklearn.naive_bayes import MultinomialNB
    assert type(clf.model) is MultinomialNB


def test_prediction_fields_and_probabilities(clf):
    r = clf.predict("Pelayanannya bagus banget!")
    assert r.status == "ok" and r.label in {"positive", "neutral", "negative"}
    assert list(r.probabilities) == ["positive", "neutral", "negative"]
    assert abs(sum(r.probabilities.values()) - 1.0) < 1e-9
    assert r.original == "Pelayanannya bagus banget!"                 # original preserved
    assert r.label == max(r.probabilities, key=r.probabilities.get)   # label agrees with predict_proba


def test_probabilities_match_the_model_directly(clf):
    r = clf.predict("gak bagus bgt")
    X = clf.vectorizer.transform([r.preprocessed])
    direct = dict(zip(clf.model.classes_, clf.model.predict_proba(X)[0]))
    for k, v in r.probabilities.items():
        assert v == pytest.approx(float(direct[k]))


def test_slang_and_negation_flow_through(clf):
    r = clf.predict("gak bagus bgt")
    assert r.normalized == "tidak bagus banget" and "tidak" in r.preprocessed.split()
    assert "gak->tidak" in r.replacements


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 42, "a\x00b", "x" * 5000])
def test_invalid_input_rejected(clf, bad):
    with pytest.raises(InvalidInputError):
        clf.predict(bad)


def test_out_of_vocabulary_input_gives_no_invented_sentiment(clf):
    r = clf.predict("xyzzy qwertyuiop")
    assert r.label is None and r.status == "no_known_features"
    assert "out-of-vocabulary" in r.note
    priors = np.exp(clf.model.class_log_prior_)
    assert sum(r.probabilities.values()) == pytest.approx(1.0)
    assert r.probabilities["neutral"] == pytest.approx(float(priors[list(clf.model.classes_).index("neutral")]))


def test_symbol_only_input_is_undetermined(clf):
    r = clf.predict("!!! ???")
    assert r.label is None and r.status == "no_known_features"


def test_partial_oov_reports_ignored_words(clf):
    r = clf.predict("bagus sekali xylokata")
    assert r.status == "ok" and "xylokata" in r.unknown_tokens and "xylokata" in r.note


def test_prediction_never_refits_or_changes_the_vectorizer(clf):
    before = dict(clf.vectorizer.vocabulary_)
    clf.predict("kata baru sekali yang belum pernah dilihat")
    assert clf.vectorizer.vocabulary_ == before


def test_validate_input_passthrough():
    assert validate_input("halo") == "halo"


# ------------------------------------------------------------------ interactive loop
def scripted(inputs):
    it = iter(inputs)
    outputs = []

    def _input(prompt=""):
        outputs.append(prompt)
        value = next(it)
        if isinstance(value, BaseException):
            raise value
        return value

    return _input, outputs


def run_loop(clf, inputs):
    input_fn, prompts = scripted(inputs)
    out = []
    code = app.run_interactive(clf, input_fn, out.append)
    return code, "\n".join(out), prompts


def test_loop_continues_until_exit(clf):
    code, text, prompts = run_loop(clf, ["Pelayanannya bagus banget!", "gak bagus", "paket sampai hari senin", "exit"])
    assert code == 0 and text.count("CLASSIFICATION RESULT") == 3 and prompts.count("> ") == 4
    assert text.count("Enter another sentence:") == 3 and text.rstrip().endswith("Goodbye.")


def test_exit_is_case_insensitive_and_trimmed(clf):
    code, text, _ = run_loop(clf, ["  EXIT  "])
    assert code == 0 and "CLASSIFICATION RESULT" not in text


def test_loop_survives_empty_and_invalid_input(clf):
    code, text, _ = run_loop(clf, ["", "   ", "x" * 5000, "bagus sekali", "exit"])
    assert code == 0 and text.count("Invalid input") == 3 and text.count("CLASSIFICATION RESULT") == 1


def test_loop_handles_ctrl_c_and_eof(clf):
    assert run_loop(clf, [KeyboardInterrupt()])[0] == 0
    assert run_loop(clf, [EOFError()])[0] == 0


def test_loop_survives_unexpected_exceptions(clf, monkeypatch):
    calls = {"n": 0}
    real = clf.predict

    def flaky(text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(text)

    monkeypatch.setattr(clf, "predict", flaky)
    code, text, _ = run_loop(clf, ["bagus", "bagus sekali", "exit"])
    assert code == 0 and "Unexpected error" in text and text.count("CLASSIFICATION RESULT") == 1


def test_result_format_contains_all_required_sections(clf):
    text = app.format_result(clf.predict("Pelayanannya bagus bgt!"))
    for section in ("Original Text:", "Normalized Text:", "Preprocessed Text:", "Algorithm:", "Multinomial Naive Bayes",
                    "Predicted Sentiment:", "Class Probability:", "Positive:", "Neutral:", "Negative:"):
        assert section in text
    assert "Pelayanannya bagus banget!" in text


def test_oov_result_is_labelled_undetermined(clf):
    text = app.format_result(clf.predict("xyzzy"))
    assert "UNDETERMINED" in text and "NOT a prediction" in text


def test_banner(clf):
    banner = app.format_banner(clf)
    for line in ("INDONESIAN SENTIMENT ANALYSIS SYSTEM", "Algorithm: Multinomial Naive Bayes", "Model Status: Loaded",
                 "Vectorizer Status: Loaded", "Normalization Dictionary: Loaded", "System initialized successfully.", "exit"):
        assert line in banner
    assert "SYNTHETIC" in banner


# ------------------------------------------------------------ real process, real stdin
def test_main_missing_artifacts_exits_cleanly(tmp_path, capsys):
    assert app.main(["--artifacts-dir", str(tmp_path / "nothing")]) == 1
    assert "Cannot start" in capsys.readouterr().out


def test_end_to_end_subprocess_interactive(artifact_dir):
    """`python main.py` reads the sentence from the terminal (stdin), not from an argument."""
    stdin = "Pelayanannya bagus bgt!\n\ngak bagus\nxyzzy\nexit\n"
    proc = subprocess.run([sys.executable, str(ROOT / "main.py"), "--artifacts-dir", str(artifact_dir)],
                          input=stdin, capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "System initialized successfully." in out
    assert out.count("CLASSIFICATION RESULT") == 3
    assert "Invalid input" in out and "UNDETERMINED" in out and out.rstrip().endswith("Goodbye.")
    assert out.index("Input sentence:") < out.index("CLASSIFICATION RESULT")


def test_main_runs_from_a_different_working_directory(artifact_dir, tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "main.py"), "--artifacts-dir", str(artifact_dir)],
                          input="exit\n", capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert proc.returncode == 0 and "Goodbye." in proc.stdout
