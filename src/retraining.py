"""Controlled retraining: candidate models are trained and compared, never auto-promoted.

Workflow (specification section 15)::

    load -> validate -> clean -> preprocess -> split -> fit NEW vectorizer
         -> train candidate -> evaluate -> compare with the current model
         -> save candidate separately (artifacts/candidates/<id>/)
         -> promote only after explicit typed approval (current model is archived first)

Retraining a model does NOT guarantee improvement: new data can be noisier, differently
distributed or simply smaller. That is why the comparison and the approval step exist.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd

from .artifact_manager import (
    ArtifactError,
    ArtifactManager,
    new_experiment_id,
    sha256_file,
)
from .inference import SentimentClassifier
from .preprocessing import PreprocessingConfig, build_preprocessor
from .training import (
    ExperimentResult,
    PreparedData,
    TrainingConfig,
    build_metadata,
    comparison_table,
    compute_metrics,
    prepare_for_training,
    run_experiments,
    split_data,
)
from .validation import CleaningResult, DatasetValidationError, ValidationReport, clean_dataset, validate_dataset


@dataclass
class PipelineRun:
    report: ValidationReport
    cleaning: CleaningResult
    prepared: PreparedData
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    experiments: Dict[str, Any]
    preprocessing: PreprocessingConfig


def run_pipeline(
    raw_df: pd.DataFrame,
    slang_dictionary_path: Union[str, Path],
    preprocessing: PreprocessingConfig,
    cfg: TrainingConfig,
    min_chars: int = 3,
) -> PipelineRun:
    """validate -> clean -> preprocess -> split -> tune/train both vectorizer variants."""
    report = validate_dataset(raw_df, min_chars=min_chars)
    cleaning = clean_dataset(raw_df, report, min_chars=min_chars)
    if cleaning.clean.empty:
        raise DatasetValidationError(
            "No usable rows are left after validation/cleaning. " + cleaning.summary()
        )
    preprocessor = build_preprocessor(preprocessing, slang_dictionary_path)
    prepared = prepare_for_training(cleaning.clean, preprocessor)
    if prepared.data.empty:
        raise DatasetValidationError("No usable rows are left after preprocessing.")
    train, val, test = split_data(prepared.data, cfg.seed, cfg.test_size, cfg.val_size)
    experiments = run_experiments(train, val, test, cfg)
    return PipelineRun(report, cleaning, prepared, train, val, test, experiments, preprocessing)


def save_best(
    run: PipelineRun,
    cfg: TrainingConfig,
    slang_dictionary_path: Union[str, Path],
    out_root: Union[str, Path],
    dataset_path: Optional[Union[str, Path]] = None,
    experiment_id: Optional[str] = None,
    kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Save the validation-selected experiment (or ``kind``) into ``out_root``. Returns the metadata."""
    kind = kind or run.experiments["best_kind"]
    result: ExperimentResult = run.experiments["results"][kind]
    dataset_hash = sha256_file(dataset_path) if dataset_path and Path(dataset_path).is_file() else None
    meta = build_metadata(
        result, cfg, run.preprocessing, dataset_hash,
        split_sizes={"train": len(run.train), "validation": len(run.val), "test": len(run.test)},
        class_distribution=run.prepared.data["label"].value_counts().to_dict(),
    )
    return ArtifactManager(out_root).save(
        result.model, result.vectorizer, kind, run.preprocessing.to_dict(), meta,
        slang_dictionary_path, experiment_id=experiment_id,
    )


# ----------------------------------------------------------------- candidate training
def candidates_dir(artifacts_root: Union[str, Path]) -> Path:
    return Path(artifacts_root) / "candidates"


def archive_dir(artifacts_root: Union[str, Path]) -> Path:
    return Path(artifacts_root) / "archive"


def _evaluate_classifier(artifact_dir: Union[str, Path], texts: List[str], labels: List[str]) -> Dict[str, Any]:
    clf = SentimentClassifier.from_artifact_dir(artifact_dir)
    m = compute_metrics(labels, clf.predict_labels(texts))
    return {k: v for k, v in m.items() if k != "classification_report"}


def compare_with_current(
    candidate_dir: Union[str, Path],
    current_root: Union[str, Path],
    eval_df: pd.DataFrame,
    eval_description: str,
) -> Dict[str, Any]:
    """Evaluate the candidate and the current model on the SAME labelled texts."""
    texts, labels = eval_df["text"].tolist(), eval_df["label"].tolist()
    comparison: Dict[str, Any] = {"evaluation_set": eval_description, "n_samples": len(texts)}
    comparison["candidate"] = _evaluate_classifier(candidate_dir, texts, labels)
    current = ArtifactManager(current_root)
    if not current.exists():
        comparison["current"] = None
        comparison["candidate_better"] = None
        comparison["verdict"] = "No current model exists; this would be the first promoted model."
        return comparison
    try:
        comparison["current"] = _evaluate_classifier(current_root, texts, labels)
    except ArtifactError as exc:
        comparison["current"] = None
        comparison["candidate_better"] = None
        comparison["verdict"] = f"The current model could not be evaluated ({exc})."
        return comparison
    c_f1, k_f1 = comparison["candidate"]["f1_macro"], comparison["current"]["f1_macro"]
    comparison["candidate_better"] = bool(c_f1 > k_f1)
    comparison["verdict"] = (
        f"Candidate macro-F1 {c_f1:.4f} vs current {k_f1:.4f} "
        f"({'candidate is better' if c_f1 > k_f1 else 'candidate is NOT better'}) on the same evaluation set."
    )
    return comparison


def create_candidate(
    new_data: pd.DataFrame,
    artifacts_root: Union[str, Path],
    slang_dictionary_path: Union[str, Path],
    cfg: TrainingConfig,
    benchmark: Optional[pd.DataFrame] = None,
    dataset_path: Optional[Union[str, Path]] = None,
    preprocessing: Optional[PreprocessingConfig] = None,
) -> Dict[str, Any]:
    """Train a candidate from NEW labelled data and store it under artifacts/candidates/<id>/."""
    artifacts_root = Path(artifacts_root)
    current = ArtifactManager(artifacts_root)
    if preprocessing is None:
        preprocessing = PreprocessingConfig()
        if current.exists():
            try:
                preprocessing = PreprocessingConfig.from_dict(current.load().preprocessing_config)
            except ArtifactError:
                pass  # fall back to defaults; the comparison step will report the current model's problem

    run = run_pipeline(new_data, slang_dictionary_path, preprocessing, cfg)
    exp_id = new_experiment_id()
    cdir = candidates_dir(artifacts_root) / exp_id
    meta = save_best(run, cfg, slang_dictionary_path, cdir, dataset_path, experiment_id=exp_id)

    if benchmark is not None:
        b_clean = clean_dataset(benchmark).clean
        eval_df, desc = b_clean, "separate benchmark file (not used for training the candidate)"
    else:
        eval_df = run.test[["text", "label"]]
        desc = ("the candidate's own held-out test split. CAVEAT: the current model may have been trained on some of "
                "these texts, so this comparison can favour the current model; use a separate benchmark for a fair test.")
    comparison = compare_with_current(cdir, artifacts_root, eval_df, desc)
    (cdir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    report = {
        "experiment_id": exp_id,
        "validation_issues": run.report.issue_counts,
        "cleaning_decisions": run.cleaning.decision_log + run.prepared.decision_log,
        "experiment_table_test": comparison_table(run.experiments["results"]).to_dict(orient="records"),
        "best_kind": run.experiments["best_kind"],
    }
    (cdir / "candidate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"experiment_id": exp_id, "candidate_dir": cdir, "metadata": meta, "comparison": comparison, "run": run}


def list_candidates(artifacts_root: Union[str, Path]) -> List[Dict[str, Any]]:
    out = []
    base = candidates_dir(artifacts_root)
    if base.is_dir():
        for d in sorted(base.iterdir()):
            comp = d / "comparison.json"
            out.append({"id": d.name, "comparison": json.loads(comp.read_text()) if comp.is_file() else None})
    return out


# -------------------------------------------------------------------------- promotion
class PromotionError(RuntimeError):
    pass


def promote_candidate(
    artifacts_root: Union[str, Path],
    candidate_id: str,
    confirm: Callable[[str], bool],
) -> Dict[str, Any]:
    """Promote a candidate to the active artifacts, only if ``confirm`` approves.

    The current model is copied to artifacts/archive/<its experiment id>/ first, the candidate
    must load and verify, and on any failure the previous model is restored.
    """
    artifacts_root = Path(artifacts_root)
    cand_dir = candidates_dir(artifacts_root) / candidate_id
    if not cand_dir.is_dir():
        raise PromotionError(f"Candidate not found: {cand_dir}")
    candidate = ArtifactManager(cand_dir)
    candidate.load()                                    # must be loadable and consistent
    comp_path = cand_dir / "comparison.json"
    comparison = json.loads(comp_path.read_text()) if comp_path.is_file() else {}

    prompt = f"Promote candidate {candidate_id}? {comparison.get('verdict', 'No comparison available.')}"
    if comparison.get("candidate_better") is False:
        prompt += " WARNING: the candidate did not beat the current model."
    if not confirm(prompt):
        return {"promoted": False, "reason": "not approved"}

    current = ArtifactManager(artifacts_root)
    archived_to: Optional[Path] = None
    if current.exists():
        old_meta = json.loads(current.path("configurations/model_metadata.json").read_text(encoding="utf-8"))
        archived_to = archive_dir(artifacts_root) / old_meta.get("experiment_id", "previous")
        if archived_to.exists():
            shutil.rmtree(archived_to)
        current.copy_to(archived_to)
        current.clear_current()
    try:
        candidate.copy_to(artifacts_root)
        ArtifactManager(artifacts_root).load()          # verify the promoted files
    except Exception as exc:
        ArtifactManager(artifacts_root).clear_current()
        if archived_to is not None:
            ArtifactManager(archived_to).copy_to(artifacts_root)
        raise PromotionError(f"Promotion failed and the previous model was restored: {exc}") from exc
    return {"promoted": True, "archived_previous_to": str(archived_to) if archived_to else None}
