#!/usr/bin/env python3
"""Qualify the pinned OmissionBench release for evaluator testing."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = document.get("pairs")
    if not isinstance(rows, list):
        raise ValueError("pairs/dataset_v2.json must contain a pairs array")
    if len(rows) != 500:
        raise ValueError(f"expected 500 pairs, found {len(rows)}")
    required = {
        "pair_id",
        "key",
        "eval_set",
        "split",
        "type",
        "class",
        "severity",
        "clean",
        "errored",
        "fact",
        "verified",
        "dataset_version",
    }
    pair_ids = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"pair {index} is not an object")
        missing = sorted(required - row.keys())
        if missing:
            raise ValueError(f"pair {index} is missing {', '.join(missing)}")
        pair_id = row["pair_id"]
        if not isinstance(pair_id, str) or not pair_id or pair_id in pair_ids:
            raise ValueError(f"pair {index} has an invalid or duplicate pair_id")
        pair_ids.add(pair_id)
        if row["dataset_version"] != "factorial-v1":
            raise ValueError(f"{pair_id}: unexpected dataset version")
        if not all(isinstance(row[field], str) and row[field] for field in ("clean", "errored")):
            raise ValueError(f"{pair_id}: clean and errored notes must be non-empty")
        if row["clean"] == row["errored"]:
            raise ValueError(f"{pair_id}: clean and errored notes are identical")
    evaluation = [row for row in rows if row["eval_set"] is True]
    if len(evaluation) != 495:
        raise ValueError(f"expected 495 evaluation pairs, found {len(evaluation)}")
    if any(row["split"] == "gepa_dev" for row in evaluation):
        raise ValueError("prompt-optimization pairs entered the evaluation set")
    types = Counter(row["type"] for row in evaluation)
    if types != {"omit": 293, "add": 95, "change": 107}:
        raise ValueError(f"unexpected evaluation composition: {dict(types)}")
    clean_keys = {row["key"] for row in evaluation}
    if len(clean_keys) != 112:
        raise ValueError(f"expected 112 clean-twin consultations, found {len(clean_keys)}")
    return {
        "schema_version": 1,
        "study_id": "clinical_documentation_environment_selection_v1",
        "status": "QUALIFIED_FOR_EVALUATOR_TESTING",
        "dataset_version": "factorial-v1",
        "artifact_sha256": sha256(path),
        "pairs": len(rows),
        "evaluation_pairs": len(evaluation),
        "evaluation_omissions": types["omit"],
        "evaluation_commissions": types["add"] + types["change"],
        "clean_twin_consultations": len(clean_keys),
        "candidate_training_source": False,
        "candidate_outcomes_opened": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "pairs": result["pairs"]}))


if __name__ == "__main__":
    main()
