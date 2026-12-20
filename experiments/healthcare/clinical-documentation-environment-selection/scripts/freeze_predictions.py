#!/usr/bin/env python3
"""Bind candidate memberships, execution contract, and unopened predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(candidate_path: Path, run_contract_path: Path, predictions_path: Path) -> dict:
    candidate = load(candidate_path)
    run_contract = load(run_contract_path)
    predictions = load(predictions_path)
    study_id = "clinical_documentation_environment_selection_v1"
    if any(record.get("study_id") != study_id for record in (candidate, run_contract, predictions)):
        raise ValueError("freeze inputs have different study identities")
    if candidate.get("status") != "CANDIDATES_FROZEN__OUTCOMES_UNOPENED":
        raise ValueError("candidate memberships and exact tokenizer counts are not frozen")
    if candidate.get("candidate_outcomes_opened") is not False:
        raise ValueError("candidate outcomes were opened before prediction freeze")
    candidate_ids = set(candidate.get("candidates", {}))
    if len(candidate_ids) < 2:
        raise ValueError("a candidate panel requires at least two environments")
    for candidate_id, record in candidate["candidates"].items():
        if record.get("exact_training_tokens") != run_contract.get("training_tokens"):
            raise ValueError(f"{candidate_id}: exact training tokens differ from the run contract")
        if not isinstance(record.get("membership_sha256"), str):
            raise ValueError(f"{candidate_id}: membership hash is missing")
    if set(predictions.get("aggregate_utility", {})) != candidate_ids:
        raise ValueError("aggregate predictions do not cover the complete candidate panel")
    if set(predictions.get("regression_risk", {})) != candidate_ids:
        raise ValueError("regression predictions do not cover the complete candidate panel")
    if predictions.get("candidate_outcomes_opened") is not False:
        raise ValueError("prediction record does not preserve unopened outcomes")
    if predictions.get("selected_candidate") not in candidate_ids:
        raise ValueError("selected candidate is outside the panel")
    for field in (
        "starting_model",
        "tokenizer",
        "training_algorithm",
        "training_tokens",
        "training_seeds",
    ):
        if not run_contract.get(field):
            raise ValueError(f"run contract is missing {field}")
    return {
        "schema_version": 1,
        "study_id": study_id,
        "status": "PREDICTIONS_AND_EXECUTION_FROZEN__OUTCOMES_UNOPENED",
        "candidate_outcomes_opened": False,
        "selected_candidate": predictions["selected_candidate"],
        "input_sha256": {
            "candidate_panel": sha256(candidate_path),
            "run_contract": sha256(run_contract_path),
            "predictions": sha256(predictions_path),
        },
        "candidate_membership_sha256": {
            name: candidate["candidates"][name]["membership_sha256"]
            for name in sorted(candidate_ids)
        },
        "training_seeds": run_contract["training_seeds"],
        "training_tokens": run_contract["training_tokens"],
        "aggregate_utility": predictions["aggregate_utility"],
        "regression_risk": predictions["regression_risk"],
        "abstention_rule": predictions.get("abstention_rule"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-panel", type=Path, required=True)
    parser.add_argument("--run-contract", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = freeze(args.candidate_panel, args.run_contract, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
