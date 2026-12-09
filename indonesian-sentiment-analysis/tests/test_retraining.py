import json

import pandas as pd
import pytest

from src.artifact_manager import ArtifactManager
from src.retraining import PromotionError, create_candidate, list_candidates, promote_candidate
from src.training import TrainingConfig
from tests.conftest import DEMO_CSV, SLANG_CSV


@pytest.fixture()
def active(tmp_path, pipeline_run):
    from src.retraining import save_best
    run, cfg = pipeline_run
    root = tmp_path / "artifacts"
    meta = save_best(run, cfg, SLANG_CSV, root, DEMO_CSV)
    return root, meta


@pytest.fixture()
def new_data(demo_df):
    return demo_df.sample(frac=0.8, random_state=3).reset_index(drop=True)


def test_candidate_does_not_touch_current_model(active, new_data):
    root, meta = active
    before = (root / "configurations/model_metadata.json").read_bytes()
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(dataset_id="new", is_synthetic_demo=True))
    assert (root / "configurations/model_metadata.json").read_bytes() == before        # untouched
    assert out["candidate_dir"].parent == root / "candidates"
    assert ArtifactManager(out["candidate_dir"]).load().metadata["experiment_id"] == out["experiment_id"] != meta["experiment_id"]
    assert (out["candidate_dir"] / "comparison.json").is_file()
    assert out["comparison"]["current"] is not None and out["comparison"]["candidate"] is not None
    assert isinstance(out["comparison"]["candidate_better"], bool)


def test_candidate_gets_its_own_new_vectorizer(active, new_data):
    root, _ = active
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(is_synthetic_demo=True))
    cand = ArtifactManager(out["candidate_dir"]).load()
    cur = ArtifactManager(root).load()
    assert cand.vectorizer is not cur.vectorizer and cand.metadata["experiment_id"] != cur.metadata["experiment_id"]


def test_benchmark_comparison_uses_same_set_for_both_models(active, new_data, demo_df):
    root, _ = active
    bench = demo_df.sample(60, random_state=9)
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(is_synthetic_demo=True), benchmark=bench)
    assert out["comparison"]["n_samples"] == 60 and "benchmark" in out["comparison"]["evaluation_set"]


def test_first_model_has_no_comparison_partner(tmp_path, new_data):
    out = create_candidate(new_data, tmp_path / "fresh", SLANG_CSV, TrainingConfig(is_synthetic_demo=True))
    assert out["comparison"]["current"] is None and "first promoted" in out["comparison"]["verdict"]


def test_promotion_requires_approval(active, new_data):
    root, meta = active
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(is_synthetic_demo=True))
    res = promote_candidate(root, out["experiment_id"], confirm=lambda msg: False)
    assert res["promoted"] is False
    assert ArtifactManager(root).load().metadata["experiment_id"] == meta["experiment_id"]


def test_promotion_archives_previous_model(active, new_data):
    root, meta = active
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(is_synthetic_demo=True))
    seen = {}
    res = promote_candidate(root, out["experiment_id"], confirm=lambda msg: seen.setdefault("msg", msg) and True)
    assert res["promoted"] is True and "Candidate macro-F1" in seen["msg"]
    assert ArtifactManager(root).load().metadata["experiment_id"] == out["experiment_id"]
    archived = root / "archive" / meta["experiment_id"]
    assert ArtifactManager(archived).load().metadata["experiment_id"] == meta["experiment_id"]


def test_promoting_unknown_candidate(active):
    with pytest.raises(PromotionError):
        promote_candidate(active[0], "exp-does-not-exist", confirm=lambda m: True)


def test_corrupt_candidate_cannot_be_promoted(active, new_data):
    root, meta = active
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(is_synthetic_demo=True))
    pkl = out["candidate_dir"] / "models/naive_bayes/model.pkl"
    pkl.write_bytes(pkl.read_bytes()[:40])
    with pytest.raises(Exception):
        promote_candidate(root, out["experiment_id"], confirm=lambda m: True)
    assert ArtifactManager(root).load().metadata["experiment_id"] == meta["experiment_id"]


def test_list_candidates(active, new_data):
    root, _ = active
    out = create_candidate(new_data, root, SLANG_CSV, TrainingConfig(is_synthetic_demo=True))
    assert [c["id"] for c in list_candidates(root)] == [out["experiment_id"]]


def test_retraining_rejects_bad_data(active):
    root, _ = active
    bad = pd.DataFrame({"text": ["a", "b"], "label": ["positive", "negative"]})
    with pytest.raises(ValueError):
        create_candidate(bad, root, SLANG_CSV, TrainingConfig())
