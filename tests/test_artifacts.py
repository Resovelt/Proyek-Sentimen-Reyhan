import json
import shutil

import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.artifact_manager import (
    ArtifactCompatibilityError,
    ArtifactIntegrityError,
    ArtifactManager,
    ArtifactNotFoundError,
    sha256_file,
)


def test_roundtrip_and_metadata_contents(artifact_dir):
    art = ArtifactManager(artifact_dir).load()
    m = art.metadata
    for key in ("model_name", "algorithm", "dataset_identifier", "dataset_sha256", "training_date_utc", "feature_extraction",
                "preprocessing_config", "class_labels", "hyperparameters", "metrics", "library_versions", "experiment_id"):
        assert key in m, key
    assert m["algorithm"] == "sklearn.naive_bayes.MultinomialNB"
    assert set(m["class_labels"]) == {"positive", "neutral", "negative"}
    assert len(art.vectorizer.vocabulary_) == art.model.n_features_in_
    assert art.warnings and "SYNTHETIC" in art.warnings[0]


def test_expected_layout(artifact_dir):
    kind = json.loads((artifact_dir / "configurations/model_metadata.json").read_text())["feature_extraction"]["kind"]
    for rel in ("models/naive_bayes/model.pkl", f"vectorizers/naive_bayes/{kind}_vectorizer.pkl",
                "configurations/preprocessing.json", "configurations/model_metadata.json", "dictionaries/slang_dictionary.csv"):
        assert (artifact_dir / rel).is_file(), rel


def test_missing_artifacts_directory(tmp_path):
    with pytest.raises(ArtifactNotFoundError):
        ArtifactManager(tmp_path / "empty").load()


@pytest.mark.parametrize("rel", ["models/naive_bayes/model.pkl", "configurations/preprocessing.json", "dictionaries/slang_dictionary.csv"])
def test_each_missing_file_is_reported(fresh_artifact_dir, rel):
    (fresh_artifact_dir / rel).unlink()
    with pytest.raises(ArtifactNotFoundError, match=rel.split("/")[-1]):
        ArtifactManager(fresh_artifact_dir).load()


def test_missing_vectorizer_reported(fresh_artifact_dir):
    next((fresh_artifact_dir / "vectorizers/naive_bayes").glob("*.pkl")).unlink()
    with pytest.raises(ArtifactNotFoundError, match="vectorizer"):
        ArtifactManager(fresh_artifact_dir).load()


def test_corrupted_model_detected(fresh_artifact_dir):
    p = fresh_artifact_dir / "models/naive_bayes/model.pkl"
    p.write_bytes(p.read_bytes()[:50])
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        ArtifactManager(fresh_artifact_dir).load()


def test_modified_preprocessing_config_detected(fresh_artifact_dir):
    p = fresh_artifact_dir / "configurations/preprocessing.json"
    cfg = json.loads(p.read_text())
    cfg["remove_stopwords"] = True
    p.write_text(json.dumps(cfg))
    with pytest.raises(ArtifactIntegrityError):
        ArtifactManager(fresh_artifact_dir).load()


def test_changed_dictionary_is_a_warning_not_an_error(fresh_artifact_dir):
    p = fresh_artifact_dir / "dictionaries/slang_dictionary.csv"
    p.write_text(p.read_text(encoding="utf-8") + "mantaaap,mantap\n", encoding="utf-8")
    art = ArtifactManager(fresh_artifact_dir).load()
    assert any("slang dictionary differs" in w for w in art.warnings)


def test_invalid_metadata_json(fresh_artifact_dir):
    (fresh_artifact_dir / "configurations/model_metadata.json").write_text("{not json")
    with pytest.raises(ArtifactIntegrityError):
        ArtifactManager(fresh_artifact_dir).load()


def test_metadata_missing_required_field(fresh_artifact_dir):
    p = fresh_artifact_dir / "configurations/model_metadata.json"
    meta = json.loads(p.read_text())
    del meta["experiment_id"]
    p.write_text(json.dumps(meta))
    with pytest.raises(ArtifactCompatibilityError):
        ArtifactManager(fresh_artifact_dir).load()


def test_vectorizer_from_another_experiment_is_rejected(fresh_artifact_dir, tmp_path, pipeline_run):
    """Model and vectorizer must come from the same training run."""
    from src.retraining import save_best
    from tests.conftest import DEMO_CSV, SLANG_CSV

    run, cfg = pipeline_run
    other = tmp_path / "other"
    save_best(run, cfg, SLANG_CSV, other, DEMO_CSV)
    kind = json.loads((fresh_artifact_dir / "configurations/model_metadata.json").read_text())["feature_extraction"]["kind"]
    rel = f"vectorizers/naive_bayes/{kind}_vectorizer.pkl"
    shutil.copy(other / rel, fresh_artifact_dir / rel)
    # content hash no longer matches metadata
    with pytest.raises(ArtifactIntegrityError):
        ArtifactManager(fresh_artifact_dir).load()
    # even if someone also fixes the hash, the experiment id inside the pickle still exposes the mix-up
    meta_path = fresh_artifact_dir / "configurations/model_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["artifact_files"]["vectorizer"]["sha256"] = sha256_file(fresh_artifact_dir / rel)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ArtifactIntegrityError, match="same training run"):
        ArtifactManager(fresh_artifact_dir).load()


def test_wrong_classifier_type_rejected_on_save(artifact_dir, tmp_path, pipeline_run):
    run, _ = pipeline_run
    res = run.experiments["results"][run.experiments["best_kind"]]
    rf = RandomForestClassifier(n_estimators=3).fit(res.vectorizer.transform(run.train["clean_text"]), run.train["label"])
    with pytest.raises(ArtifactCompatibilityError, match="MultinomialNB"):
        ArtifactManager(tmp_path / "x").save(rf, res.vectorizer, res.kind, {}, {}, "data/dictionaries/slang_dictionary.csv")


def test_unfitted_or_incompatible_vectorizer_rejected(tmp_path, pipeline_run):
    from src.training import make_vectorizer

    run, _ = pipeline_run
    res = run.experiments["results"][run.experiments["best_kind"]]
    with pytest.raises(ArtifactCompatibilityError, match="fitted"):
        ArtifactManager(tmp_path / "a").save(res.model, make_vectorizer("tfidf"), "tfidf", {}, {}, "data/dictionaries/slang_dictionary.csv")
    other = make_vectorizer("tfidf").fit(["satu dua", "tiga empat"])
    with pytest.raises(ArtifactCompatibilityError, match="features"):
        ArtifactManager(tmp_path / "b").save(res.model, other, "tfidf", {}, {}, "data/dictionaries/slang_dictionary.csv")


def test_non_dict_pickle_payload_rejected(fresh_artifact_dir):
    p = fresh_artifact_dir / "models/naive_bayes/model.pkl"
    joblib.dump("not a model", p)
    meta_path = fresh_artifact_dir / "configurations/model_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["artifact_files"]["model"]["sha256"] = sha256_file(p)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ArtifactIntegrityError, match="structure"):
        ArtifactManager(fresh_artifact_dir).load()


def test_metrics_in_metadata_come_from_real_evaluation(artifact_dir, pipeline_run):
    run, _ = pipeline_run
    meta = ArtifactManager(artifact_dir).load().metadata
    best = run.experiments["results"][run.experiments["best_kind"]]
    assert meta["metrics"]["test"]["f1_macro"] == best.test_metrics["f1_macro"]
    assert meta["metrics"]["selection_split"] == "validation"
