"""Indonesian Sentiment Analysis System - interactive terminal application.

Run with:   python main.py          (in Google Colab:  %run main.py)

The program only LOADS the artifacts produced by the training notebook; it never trains.
The sentence is typed interactively (no command-line argument is needed for it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifact_manager import ArtifactError, ArtifactManager  # noqa: E402
from src.inference import InvalidInputError, PredictionResult, SentimentClassifier  # noqa: E402
from src.normalization import DictionaryError  # noqa: E402

DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
EXIT_COMMAND = "exit"
LINE = "=" * 50


# ------------------------------------------------------------ presentation (no logic)
def format_banner(classifier: SentimentClassifier) -> str:
    meta = classifier.metadata
    fe = meta.get("feature_extraction", {})
    lines = [
        LINE,
        "       INDONESIAN SENTIMENT ANALYSIS SYSTEM",
        LINE,
        "",
        "Algorithm: Multinomial Naive Bayes",
        "Model Status: Loaded",
        "Vectorizer Status: Loaded",
        "Normalization Dictionary: Loaded",
        f"Features: {fe.get('class', '?')} ({fe.get('n_features', '?')} features)",
        f"Experiment: {meta.get('experiment_id', '?')}",
        f"Trained on (UTC): {meta.get('training_date_utc', '?')}",
    ]
    for warning in classifier.artifacts.warnings:
        lines.append(f"WARNING: {warning}")
    lines += ["", "System initialized successfully.", "", "Enter a sentence to classify.",
              f"Type '{EXIT_COMMAND}' to terminate.", ""]
    return "\n".join(lines)


def format_result(result: PredictionResult) -> str:
    verdict = result.label.upper() if result.label else "UNDETERMINED"
    prob_title = "Class Probability:" if result.status == "ok" else "Class Prior (NOT a prediction for this input):"
    lines = [
        LINE, "CLASSIFICATION RESULT", LINE, "",
        "Original Text:", result.original, "",
        "Normalized Text:", result.normalized, "",
        "Preprocessed Text:", result.preprocessed or "(empty)", "",
        "Algorithm:", "Multinomial Naive Bayes", "",
        "Predicted Sentiment:", verdict, "",
        prob_title,
    ]
    for label, p in result.probabilities.items():
        lines.append(f"{label.capitalize()}: {p:.4f}")
    if result.note:
        lines += ["", "Note:", result.note]
    lines += ["", "Probabilities are model outputs, not guaranteed-calibrated confidence.", LINE, ""]
    return "\n".join(lines)


# ----------------------------------------------------------------- interaction loop
def run_interactive(
    classifier: SentimentClassifier,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Prompt -> predict -> show -> prompt again, until the user types 'exit'. Returns an exit code."""
    prompt_title = "Input sentence:"
    while True:
        output_fn(prompt_title)
        try:
            raw = input_fn("> ")
        except EOFError:
            output_fn("\nInput stream closed. Goodbye.")
            return 0
        except KeyboardInterrupt:
            output_fn("\nInterrupted (CTRL+C). Goodbye.")
            return 0
        if raw.strip().lower() == EXIT_COMMAND:
            output_fn("Goodbye.")
            return 0
        try:
            result = classifier.predict(raw)
        except InvalidInputError as exc:
            output_fn(f"Invalid input: {exc}\n")
            prompt_title = "Input sentence:"
            continue
        except Exception as exc:  # keep the session alive on unexpected errors
            output_fn(f"Unexpected error while classifying ({type(exc).__name__}: {exc}). Please try another sentence.\n")
            prompt_title = "Input sentence:"
            continue
        output_fn(format_result(result))
        prompt_title = "Enter another sentence:"


def _make_stdout_safe() -> None:
    """Avoid UnicodeEncodeError on consoles that cannot print emoji (e.g. Windows cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except Exception:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive Indonesian sentiment classifier (Multinomial Naive Bayes).")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACT_DIR),
                        help="folder created by the training notebook (default: ./artifacts)")
    args, _ = parser.parse_known_args(argv)
    _make_stdout_safe()

    try:
        classifier = SentimentClassifier(ArtifactManager(args.artifacts_dir).load())
    except ArtifactError as exc:
        print(f"Cannot start: {exc}")
        return 1
    except DictionaryError as exc:
        print(f"Cannot start: invalid slang dictionary: {exc}")
        return 1
    except Exception as exc:
        print(f"Cannot start: unexpected error while initialising ({type(exc).__name__}: {exc})")
        return 1

    print(format_banner(classifier))
    return run_interactive(classifier)


if __name__ == "__main__":
    sys.exit(main())
