"""Saving, loading and verifying model artifacts.

Layout inside an artifact root (``artifacts/`` or a candidate directory)::

    models/naive_bayes/model.pkl
    vectorizers/naive_bayes/<tfidf|count>_vectorizer.pkl
    configurations/preprocessing.json
    configurations/model_metadata.json
    dictionaries/slang_dictionary.csv

Safety measures
---------------
* Every artifact's SHA-256 is recorded in ``model_metadata.json`` and verified BEFORE a
  pickle is deserialised, so truncated/edited/mismatched files are rejected.
* The model and vectorizer pickles each carry the ``experiment_id`` of the training run;
  they must equal the id in the metadata, which proves they belong together.
* NEVER load pickle/joblib files from sources you do not trust: unpickling can execute
  arbitrary code. The hash check detects accidental damage and mix-ups, not a malicious
  author who also rewrites the metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from . import LABELS

MODEL_REL = "models/naive_bayes/model.pkl"
PREPROCESSING_REL = "configurations/preprocessing.json"
METADATA_REL = "configurations/model_metadata.json"
DICTIONARY_REL = "dictionaries/slang_dictionary.csv"


def vectorizer_rel(kind: str) -> str:
    return f"vectorizers/naive_bayes/{kind}_vectorizer.pkl"


class ArtifactError(RuntimeError):
    """Base class for artifact problems."""


class ArtifactNotFoundError(ArtifactError):
    """One or more required artifact files are missing."""


class ArtifactIntegrityError(ArtifactError):
    """A file is corrupted, modified, or does not belong to the same experiment."""


class ArtifactCompatibilityError(ArtifactError):
    """Artifacts load but are not usable together (wrong type, feature mismatch, ...)."""


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text_file_content(path: Union[str, Path]) -> str:
    """Alias with a clearer name for dataset hashing."""
    return sha256_file(path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False).encode("utf-8"))


def new_experiment_id() -> str:
    return f"exp-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


@dataclass
class LoadedArtifacts:
    model: MultinomialNB
    vectorizer: CountVectorizer
    preprocessing_config: Dict[str, Any]
    metadata: Dict[str, Any]
    dictionary_path: Path
    root: Path
    warnings: List[str] = field(default_factory=list)


class ArtifactManager:
    def __init__(self, root: Union[str, Path]) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------- paths
    def path(self, rel: str) -> Path:
        return self.root / rel

    def required_files(self, kind: Optional[str] = None) -> Dict[str, Path]:
        files = {
            "model": self.path(MODEL_REL),
            "preprocessing config": self.path(PREPROCESSING_REL),
            "model metadata": self.path(METADATA_REL),
            "slang dictionary": self.path(DICTIONARY_REL),
        }
        if kind is None:
            meta = self.path(METADATA_REL)
            if meta.is_file():
                try:
                    kind = json.loads(meta.read_text(encoding="utf-8"))["feature_extraction"]["kind"]
                except Exception:
                    kind = None
        if kind is not None:
            files["vectorizer"] = self.path(vectorizer_rel(kind))
        return files

    def exists(self) -> bool:
        return self.path(METADATA_REL).is_file()

    # -------------------------------------------------------------------- save
    def save(
        self,
        model: MultinomialNB,
        vectorizer: CountVectorizer,
        kind: str,
        preprocessing_config: Dict[str, Any],
        metadata: Dict[str, Any],
        slang_dictionary_source: Union[str, Path],
        experiment_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Write all artifacts and return the final metadata (with experiment id and hashes)."""
        if not isinstance(model, MultinomialNB):
            raise ArtifactCompatibilityError("Only sklearn.naive_bayes.MultinomialNB models can be saved here.")
        if not hasattr(vectorizer, "vocabulary_"):
            raise ArtifactCompatibilityError("The vectorizer must be fitted before it is saved.")
        if len(vectorizer.vocabulary_) != model.n_features_in_:
            raise ArtifactCompatibilityError(
                f"Vectorizer has {len(vectorizer.vocabulary_)} features but the model expects {model.n_features_in_}."
            )
        experiment_id = experiment_id or new_experiment_id()

        model_path = self.path(MODEL_REL)
        vec_path = self.path(vectorizer_rel(kind))
        pre_path = self.path(PREPROCESSING_REL)
        dict_path = self.path(DICTIONARY_REL)
        meta_path = self.path(METADATA_REL)

        import io
        for obj_kind, obj, p in (("model", model, model_path), ("vectorizer", vectorizer, vec_path)):
            buf = io.BytesIO()
            joblib.dump({"experiment_id": experiment_id, "kind": obj_kind, "object": obj}, buf)
            _atomic_write_bytes(p, buf.getvalue())
        _atomic_write_json(pre_path, preprocessing_config)
        dict_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(dict_path, Path(slang_dictionary_source).read_bytes())

        final_meta = dict(metadata)
        final_meta["experiment_id"] = experiment_id
        final_meta["feature_extraction"] = {**final_meta.get("feature_extraction", {}), "kind": kind}
        final_meta["artifact_files"] = {
            "model": {"path": MODEL_REL, "sha256": sha256_file(model_path)},
            "vectorizer": {"path": vectorizer_rel(kind), "sha256": sha256_file(vec_path)},
            "preprocessing": {"path": PREPROCESSING_REL, "sha256": sha256_file(pre_path)},
            "dictionary": {"path": DICTIONARY_REL, "sha256": sha256_file(dict_path)},
        }
        _atomic_write_json(meta_path, final_meta)
        return final_meta

    # -------------------------------------------------------------------- load
    def verify_files_present(self, kind: Optional[str] = None) -> None:
        missing = [f"{name}: {p}" for name, p in self.required_files(kind).items() if not p.is_file()]
        if missing:
            raise ArtifactNotFoundError(
                "Required artifact file(s) missing:\n  - " + "\n  - ".join(missing)
                + "\nRun the training notebook first and copy the artifacts folder here."
            )

    def load(self) -> LoadedArtifacts:
        """Validate and load everything. Raises an ArtifactError subclass on any problem."""
        meta_path = self.path(METADATA_REL)
        if not meta_path.is_file():
            raise ArtifactNotFoundError(
                f"Required artifact file(s) missing:\n  - model metadata: {meta_path}\n"
                "Run the training notebook first and copy the artifacts folder here."
            )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ArtifactIntegrityError(f"model_metadata.json is not valid JSON: {exc}") from exc
        try:
            kind = metadata["feature_extraction"]["kind"]
            experiment_id = metadata["experiment_id"]
            hashes = metadata["artifact_files"]
        except KeyError as exc:
            raise ArtifactCompatibilityError(f"model_metadata.json lacks required field {exc}") from exc

        self.verify_files_present(kind)
        files = self.required_files(kind)
        warnings: List[str] = []

        # integrity: hashes are checked BEFORE unpickling
        for key, path in (("model", files["model"]), ("vectorizer", files["vectorizer"]),
                          ("preprocessing", files["preprocessing config"])):
            expected = hashes.get(key, {}).get("sha256")
            if expected is None or sha256_file(path) != expected:
                raise ArtifactIntegrityError(
                    f"{key} file {path.name} does not match the checksum recorded in model_metadata.json "
                    f"(modified, truncated, or from a different training run)."
                )
        if sha256_file(files["slang dictionary"]) != hashes.get("dictionary", {}).get("sha256"):
            warnings.append(
                "The slang dictionary differs from the one used at training time. Normalisation may now differ "
                "from training; retrain to keep training and inference consistent."
            )

        try:
            model_payload = joblib.load(files["model"])
            vec_payload = joblib.load(files["vectorizer"])
        except Exception as exc:  # unpickling errors are varied (version mismatches, corruption, ...)
            raise ArtifactIntegrityError(
                f"Could not deserialise the model/vectorizer ({type(exc).__name__}: {exc}). "
                f"A different scikit-learn version than the one used for training is the usual cause; "
                f"trained with {metadata.get('library_versions', {}).get('scikit-learn')}, running {sklearn.__version__}."
            ) from exc

        for name, payload in (("model", model_payload), ("vectorizer", vec_payload)):
            if not isinstance(payload, dict) or {"experiment_id", "object"} - set(payload):
                raise ArtifactIntegrityError(f"{name} artifact has an unexpected structure.")
            if payload["experiment_id"] != experiment_id:
                raise ArtifactIntegrityError(
                    f"{name} belongs to experiment {payload['experiment_id']} but metadata says {experiment_id}; "
                    f"model and vectorizer must come from the same training run."
                )
        model, vectorizer = model_payload["object"], vec_payload["object"]

        if not isinstance(model, MultinomialNB):
            raise ArtifactCompatibilityError(
                f"The saved classifier is {type(model).__name__}; the application requires MultinomialNB."
            )
        if not isinstance(vectorizer, CountVectorizer) or not hasattr(vectorizer, "vocabulary_"):
            raise ArtifactCompatibilityError("The saved vectorizer is not a fitted CountVectorizer/TfidfVectorizer.")
        if len(vectorizer.vocabulary_) != model.n_features_in_:
            raise ArtifactCompatibilityError(
                f"Vectorizer ({len(vectorizer.vocabulary_)} features) and model ({model.n_features_in_} features) are incompatible."
            )
        if set(map(str, model.classes_)) != set(LABELS) or set(metadata.get("class_labels", [])) != set(LABELS):
            raise ArtifactCompatibilityError(
                f"Model classes {list(model.classes_)} do not match the expected labels {list(LABELS)}."
            )

        try:
            preprocessing_config = json.loads(files["preprocessing config"].read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ArtifactIntegrityError(f"preprocessing.json is not valid JSON: {exc}") from exc

        trained_with = metadata.get("library_versions", {}).get("scikit-learn", "")
        if trained_with and trained_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            warnings.append(f"Model trained with scikit-learn {trained_with}, running {sklearn.__version__}.")
        if metadata.get("is_synthetic_demo"):
            warnings.append("This model was trained on SYNTHETIC DEMONSTRATION data. Its predictions are NOT meaningful.")

        return LoadedArtifacts(model, vectorizer, preprocessing_config, metadata, files["slang dictionary"], self.root, warnings)

    # ------------------------------------------------------ copy / archive / promote
    def _all_relative_files(self) -> List[str]:
        meta = self.path(METADATA_REL)
        kind = json.loads(meta.read_text(encoding="utf-8"))["feature_extraction"]["kind"]
        return [MODEL_REL, vectorizer_rel(kind), PREPROCESSING_REL, METADATA_REL, DICTIONARY_REL]

    def copy_to(self, destination: Union[str, Path]) -> None:
        dest = Path(destination)
        for rel in self._all_relative_files():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.path(rel), target)

    def clear_current(self) -> None:
        """Remove the active artifact files (used by promotion after the archive copy exists)."""
        for rel in self._all_relative_files():
            p = self.path(rel)
            if p.exists():
                p.unlink()
        vec_dir = self.path("vectorizers/naive_bayes")
        if vec_dir.is_dir():
            for stale in vec_dir.glob("*_vectorizer.pkl"):
                stale.unlink()
