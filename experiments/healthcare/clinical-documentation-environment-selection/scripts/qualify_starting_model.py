#!/usr/bin/env python3
"""Apply the frozen non-degeneracy gate to starting-model measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no measurements found")
    return rows


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qualify(model_contract: dict, protocol: dict, measurements: list[dict]) -> dict:
    expected = model_contract["claim_bearing_model"]
    gates = protocol["gates"]
    task_ids = set()
    attempts = 0
    infrastructure_invalid = 0
    evaluator_invalid = 0
    truncated = 0
    weighted_passes = 0.0
    passing_tasks = 0
    failing_tasks = 0

    for row in measurements:
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in task_ids:
            raise ValueError("measurement task identities must be non-empty and unique")
        task_ids.add(task_id)
        if row.get("partition") != protocol["partition"]:
            raise ValueError(f"{task_id}: expected partition {protocol['partition']}")
        if row.get("candidate_outcomes_opened") is not False:
            raise ValueError(f"{task_id}: candidate outcome boundary is not closed")
        identity = row.get("model_identity")
        if not isinstance(identity, dict):
            raise ValueError(f"{task_id}: model identity is missing")
        if identity.get("repository") != expected["repository"]:
            raise ValueError(f"{task_id}: model repository does not match the contract")
        if identity.get("revision") != expected["revision"]:
            raise ValueError(f"{task_id}: model revision does not match the contract")
        valid_runs = row.get("valid_runs")
        if not isinstance(valid_runs, int) or valid_runs < protocol["minimum_valid_runs_per_task"]:
            raise ValueError(f"{task_id}: insufficient valid runs")
        invalid_infrastructure = row.get("invalid_infrastructure_attempts")
        invalid_evaluator = row.get("invalid_evaluator_attempts")
        truncated_attempts = row.get("truncated_attempts")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (invalid_infrastructure, invalid_evaluator, truncated_attempts)
        ):
            raise ValueError(f"{task_id}: invalid attempt counts")
        task_attempts = valid_runs + invalid_infrastructure + invalid_evaluator
        attempts += task_attempts
        infrastructure_invalid += invalid_infrastructure
        evaluator_invalid += invalid_evaluator
        truncated += truncated_attempts
        probability = row.get("all_pass_probability")
        if not isinstance(probability, int | float) or isinstance(probability, bool):
            raise ValueError(f"{task_id}: all_pass_probability must be numeric")
        probability = float(probability)
        if not 0 <= probability <= 1:
            raise ValueError(f"{task_id}: all_pass_probability is outside zero to one")
        weighted_passes += probability * valid_runs
        if probability >= 0.5:
            passing_tasks += 1
        else:
            failing_tasks += 1

    valid_infrastructure = attempts - infrastructure_invalid
    evaluator_denominator = valid_infrastructure
    valid_evaluator = evaluator_denominator - evaluator_invalid
    valid_runs_total = sum(int(row["valid_runs"]) for row in measurements)
    metrics = {
        "tasks": len(measurements),
        "attempts": attempts,
        "infrastructure_valid_rate": valid_infrastructure / attempts,
        "evaluator_valid_rate": valid_evaluator / evaluator_denominator,
        "truncation_rate": truncated / valid_runs_total,
        "overall_all_pass_rate": weighted_passes / valid_runs_total,
        "passing_task_fraction": passing_tasks / len(measurements),
        "failing_task_fraction": failing_tasks / len(measurements),
    }
    checks = {
        "infrastructure_valid": metrics["infrastructure_valid_rate"]
        >= gates["minimum_infrastructure_valid_rate"],
        "evaluator_valid": metrics["evaluator_valid_rate"] >= gates["minimum_evaluator_valid_rate"],
        "not_truncated": metrics["truncation_rate"] <= gates["maximum_truncation_rate"],
        "all_pass_above_floor": metrics["overall_all_pass_rate"]
        >= gates["minimum_overall_all_pass_rate"],
        "all_pass_below_ceiling": metrics["overall_all_pass_rate"]
        <= gates["maximum_overall_all_pass_rate"],
        "enough_passing_tasks": metrics["passing_task_fraction"]
        >= gates["minimum_passing_task_fraction"],
        "enough_failing_tasks": metrics["failing_task_fraction"]
        >= gates["minimum_failing_task_fraction"],
    }
    passed = all(checks.values())
    return {
        "schema_version": 1,
        "study_id": protocol["study_id"],
        "status": "QUALIFIED" if passed else "NOT_QUALIFIED",
        "model": expected,
        "metrics": metrics,
        "checks": checks,
        "candidate_training_may_start": passed,
        "candidate_training_outcomes_opened": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-contract", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = qualify(
        read_object(args.model_contract),
        read_object(args.protocol),
        read_jsonl(args.measurements),
    )
    result["inputs"] = {
        "model_contract_sha256": digest(args.model_contract),
        "protocol_sha256": digest(args.protocol),
        "measurements_sha256": digest(args.measurements),
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "tasks": result["metrics"]["tasks"]}))


if __name__ == "__main__":
    main()
