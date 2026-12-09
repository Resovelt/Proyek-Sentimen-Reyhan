import csv

import numpy as np
import pandas as pd
import pytest

from src.training import make_vectorizer, split_data
from src.validation import DatasetValidationError, clean_dataset, load_dataset, validate_dataset


def test_load_valid_csv(demo_df):
    assert list(demo_df.columns) == ["text", "label"] and len(demo_df) == 360


def test_load_missing_file(tmp_path):
    with pytest.raises(DatasetValidationError, match="not found"):
        load_dataset(tmp_path / "none.csv")


def test_load_missing_columns(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("sentence,sentiment\na,positive\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="text"):
        load_dataset(p)


def test_load_headerless_tsv_with_quotes(tmp_path):
    p = tmp_path / "x.tsv"
    p.write_text('dia bilang "bagus"\tpositive\nbiasa saja\tneutral\n', encoding="utf-8")
    df = load_dataset(p, sep="\t", has_header=False, quoting=csv.QUOTE_NONE)
    assert df.shape == (2, 2) and df.loc[0, "text"] == 'dia bilang "bagus"'


def test_na_text_is_not_treated_as_missing(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("text,label\nNA,neutral\n,neutral\n", encoding="utf-8")
    df = load_dataset(p)
    assert df.loc[0, "text"] == "NA" and pd.isna(df.loc[1, "text"])


def bad_df():
    return pd.DataFrame({
        "text": ["bagus sekali", None, "   ", "ok", "bagus sekali", "Bagus  Sekali", "enak", "enak", "biasa saja", "sangat jelek", 123, "keren banget"],
        "label": ["positive", "positive", "neutral", "negative", "positive", "positive", "positive", "negative", "unknown", None, "positive", " Positive "],
    })


def test_validation_detects_every_issue():
    rep = validate_dataset(bad_df(), min_chars=3)
    c = rep.issue_counts
    assert c["missing_text"] == 1
    assert c["empty_text"] == 1
    assert c["too_short"] == 1                  # "ok"
    assert c["invalid_label"] == 1              # "unknown"
    assert c["missing_label"] == 1
    assert c["wrong_data_type"] == 1            # 123
    assert c["duplicate"] == 2                  # rows 4 and 5 duplicate row 0 (case/whitespace-insensitive)
    assert c["conflicting_label"] == 2          # "enak" positive vs negative
    assert rep.label_case_normalised == 1


def test_class_distribution_and_imbalance():
    df = pd.DataFrame({"text": [f"kalimat nomor {i}" for i in range(12)], "label": ["positive"] * 9 + ["neutral"] * 2 + ["negative"]})
    rep = validate_dataset(df)
    assert rep.class_distribution == {"positive": 9, "neutral": 2, "negative": 1}
    assert rep.is_imbalanced and rep.imbalance_ratio == 9.0
    assert "IMBALANCED" in rep.to_text()


def test_cleaning_is_logged_not_silent():
    df = bad_df()
    res = clean_dataset(df)
    assert len(res.clean) + len(res.removed) == len(df)
    assert set(res.removed.columns) >= {"source_row", "text", "label", "reason"}
    assert (res.removed["reason"].str.len() > 0).all()
    assert any(d["issue"] == "duplicate" and d["count"] == 2 for d in res.decision_log)
    assert set(res.clean["label"]) <= {"positive", "neutral", "negative"}
    # first occurrence of the duplicate is kept; conflicting texts are all removed
    assert "enak" not in set(res.clean["text"])


def test_stratified_split_proportions_and_disjointness(demo_df):
    df = demo_df.assign(clean_text=demo_df["text"])
    tr, va, te = split_data(df, seed=7)
    n = len(df)
    assert abs(len(te) / n - 0.15) < 0.02 and abs(len(va) / n - 0.15) < 0.02
    for part in (tr, va, te):
        shares = part["label"].value_counts(normalize=True)
        assert (abs(shares - 1 / 3) < 0.05).all()
    assert not (set(tr["text"]) & set(te["text"])) and not (set(tr["text"]) & set(va["text"])) and not (set(va["text"]) & set(te["text"]))
    tr2, _, _ = split_data(df, seed=7)
    assert tr["text"].tolist() == tr2["text"].tolist()          # reproducible


def test_split_rejects_tiny_classes():
    df = pd.DataFrame({"text": list("abcdefg"), "label": ["positive"] * 5 + ["neutral"] * 2})
    with pytest.raises(ValueError):
        split_data(df)


def test_vectorizer_is_fitted_on_training_data_only():
    train = pd.Series(["bagus sekali", "bagus murah"])
    val = pd.Series(["kata_rahasia_validasi bagus"])
    vec = make_vectorizer("tfidf").fit(train)
    assert "kata_rahasia_validasi" not in vec.vocabulary_
    assert vec.transform(val).shape[1] == len(vec.vocabulary_)


def test_no_duplicate_leakage_after_preprocessing(pipeline_run):
    run, _ = pipeline_run
    sets = [set(d["clean_text"]) for d in (run.train, run.val, run.test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
