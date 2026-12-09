"""Controlled retraining workflow (separate from main.py; main.py never trains).

Commands
--------
  python retrain.py train   --data NEW.csv [--benchmark BENCH.csv]   train + compare a CANDIDATE
  python retrain.py list                                              show candidates and their comparison
  python retrain.py promote --candidate <id>                          promote after typed approval

A candidate is stored in artifacts/candidates/<id>/ and never replaces the current model
unless you promote it and type PROMOTE when asked. The previous model is archived first.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retraining import PromotionError, create_candidate, list_candidates, promote_candidate  # noqa: E402
from src.training import TrainingConfig  # noqa: E402
from src.validation import DatasetValidationError, load_dataset  # noqa: E402

ARTIFACTS = PROJECT_ROOT / "artifacts"
SLANG = PROJECT_ROOT / "data" / "dictionaries" / "slang_dictionary.csv"


def _load(path: str, sep: str, no_header: bool, no_quoting: bool):
    return load_dataset(path, sep="\t" if sep == "tab" else sep, has_header=not no_header,
                        quoting=csv.QUOTE_NONE if no_quoting else csv.QUOTE_MINIMAL)


def cmd_train(args) -> int:
    try:
        data = _load(args.data, args.sep, args.no_header, args.no_quoting)
        bench = _load(args.benchmark, args.sep, args.no_header, args.no_quoting) if args.benchmark else None
    except DatasetValidationError as exc:
        print(f"Cannot load data: {exc}")
        return 1
    cfg = TrainingConfig(dataset_id=args.dataset_id or Path(args.data).name,
                         dataset_source=args.source or "unspecified",
                         dataset_license=args.license or "UNVERIFIED - check the dataset source",
                         is_synthetic_demo=args.synthetic_demo, seed=args.seed)
    out = create_candidate(data, ARTIFACTS, SLANG, cfg, benchmark=bench, dataset_path=args.data)
    print(f"Candidate saved: {out['candidate_dir']}")
    print(out["run"].cleaning.summary())
    print("\nComparison:", out["comparison"]["verdict"])
    print("Evaluation set:", out["comparison"]["evaluation_set"])
    print(f"\nNothing was promoted. To promote:  python retrain.py promote --candidate {out['experiment_id']}")
    return 0


def cmd_list(_args) -> int:
    items = list_candidates(ARTIFACTS)
    if not items:
        print("No candidates.")
    for it in items:
        verdict = (it["comparison"] or {}).get("verdict", "no comparison")
        print(f"{it['id']}: {verdict}")
    return 0


def cmd_promote(args) -> int:
    def confirm(message: str) -> bool:
        print(message)
        return input("Type PROMOTE to approve (anything else cancels): ").strip() == "PROMOTE"

    try:
        result = promote_candidate(ARTIFACTS, args.candidate, confirm)
    except PromotionError as exc:
        print(f"Promotion error: {exc}")
        return 1
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train a candidate model from new labelled data")
    t.add_argument("--data", required=True, help="CSV with columns text,label")
    t.add_argument("--benchmark", help="optional separate labelled CSV used to compare candidate and current model")
    t.add_argument("--sep", default=",", help="delimiter, or 'tab'")
    t.add_argument("--no-header", action="store_true", help="file has no header row (columns are text,label)")
    t.add_argument("--no-quoting", action="store_true", help="treat quote characters literally (useful for TSV)")
    t.add_argument("--dataset-id")
    t.add_argument("--source")
    t.add_argument("--license")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--synthetic-demo", action="store_true", help="mark the data as synthetic demonstration data")
    t.set_defaults(func=cmd_train)
    l = sub.add_parser("list", help="list candidates")
    l.set_defaults(func=cmd_list)
    pr = sub.add_parser("promote", help="promote a candidate after explicit approval")
    pr.add_argument("--candidate", required=True)
    pr.set_defaults(func=cmd_promote)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
