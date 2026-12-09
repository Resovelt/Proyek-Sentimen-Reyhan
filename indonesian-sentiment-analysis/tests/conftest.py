"""Shared fixtures. Tests use the SYNTHETIC demo dataset: they verify the PIPELINE, not model quality."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import PreprocessingConfig  # noqa: E402
from src.retraining import run_pipeline, save_best  # noqa: E402
from src.training import TrainingConfig  # noqa: E402
from src.validation import load_dataset  # noqa: E402

SLANG_CSV = ROOT / "data" / "dictionaries" / "slang_dictionary.csv"
DEMO_CSV = ROOT / "data" / "raw" / "demo_dataset_SYNTHETIC.csv"


@pytest.fixture(scope="session")
def slang_csv():
    return SLANG_CSV


@pytest.fixture(scope="session")
def demo_df():
    return load_dataset(DEMO_CSV)


@pytest.fixture(scope="session")
def pipeline_run(demo_df):
    cfg = TrainingConfig(dataset_id="demo-synthetic", is_synthetic_demo=True)
    return run_pipeline(demo_df, SLANG_CSV, PreprocessingConfig(), cfg), cfg


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory, pipeline_run):
    run, cfg = pipeline_run
    d = tmp_path_factory.mktemp("artifacts")
    save_best(run, cfg, SLANG_CSV, d, DEMO_CSV)
    return d


@pytest.fixture()
def fresh_artifact_dir(tmp_path, pipeline_run):
    """A private copy that tests may damage."""
    run, cfg = pipeline_run
    d = tmp_path / "artifacts"
    save_best(run, cfg, SLANG_CSV, d, DEMO_CSV)
    return d
