#!/usr/bin/env python3
"""Adjudicate terminal policy failures without modifying an original batch ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ACCEPTED_FAILURE_KIND = "policy_execution_limit"
COMPLETE_STATUS = "STARTING_AGENT_MEASUREMENT_BATCH_COMPLETE"
INCOMPLETE_STATUS = "STARTING_AGENT_MEASUREMENT_BATCH_INCOMPLETE"
ADJUDICATED_STATUS = "STARTING_AGENT_MEASUREMENT_BATCH_ADJUDICATED_COMPLETE"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"artifact must contain a JSON object: {path}")
    return value


def validate_request_accounting(value: Any) -> None:
    if not isinstance(value, dict) or not isinstance(value.get("requests"), int):
        raise ValueError("attempt request accounting is missing")
    if value["requests"] < 1:
        raise ValueError("terminal policy failure has no attributed requests")
    for name in ("input_tokens", "output_tokens", "total_tokens", "response_cost_usd"):
        field = value.get(name)
        if not isinstance(field, (int, float)) or isinstance(field, bool) or field < 0:
            raise ValueError(f"attempt request accounting has invalid {name}")


def validate_scored_record(record: dict[str, Any]) -> None:
    required = (
        not record.get("runtime_error"),
        record.get("task_identity_match") is True,
        record.get("scoring_complete") is True,
        record.get("token_accounting_complete") is True,
        record.get("judge_consistency", {}).get("status") == "passed",
    )
    if not all(required):
        raise ValueError("present trajectory does not satisfy the scored-attempt gates")
    validate_request_accounting(record.get("request_accounting"))


def validate_failure_record(record: dict[str, Any], trajectories: Path) -> dict[str, Any]:
    if record.get("failure_kind") != ACCEPTED_FAILURE_KIND:
        raise ValueError(
            f"failure kind {record.get('failure_kind')!r} is not an accepted policy failure"
        )
    relative = record.get("failure_record")
    if not isinstance(relative, str) or not relative:
        raise ValueError("failure record path is missing")
    path = trajectories / relative
    if not path.is_file() or sha256(path) != record.get("failure_record_sha256"):
        raise ValueError("failure record is missing or does not match the batch ledger")
    failure = read_json(path)
    if failure.get("status") != "FAILED_TRAJECTORY":
        raise ValueError("failure artifact does not describe a failed trajectory")
    if failure.get("failure_kind") != ACCEPTED_FAILURE_KIND:
        raise ValueError("failure artifact kind does not match the accepted policy failure")
    if failure.get("task_id") != record.get("task_id"):
        raise ValueError("failure artifact task identity does not match")
    if failure.get("run_index") != record.get("run"):
        raise ValueError("failure artifact run identity does not match")
    if not isinstance(failure.get("attempts"), int) or failure["attempts"] < 1:
        raise ValueError("failure artifact attempt count is invalid")
    validate_request_accounting(record.get("request_accounting"))
    return {
        "run": record["run"],
        "task_id": record["task_id"],
        "failure_kind": ACCEPTED_FAILURE_KIND,
        "failure_record_sha256": record["failure_record_sha256"],
        "completion_outcome": 0,
        "ux_outcome": None,
        "request_accounting": record["request_accounting"],
    }


def adjudicate(plan_path: Path, ledger_path: Path, trajectories: Path) -> dict[str, Any]:
    plan = read_json(plan_path)
    ledger = read_json(ledger_path)
    if plan.get("status") != "STARTING_AGENT_MEASUREMENT_FROZEN__TRAIN_SIDE_ONLY":
        raise ValueError("measurement plan is not the frozen train-side plan")
    if ledger.get("status") not in {INCOMPLETE_STATUS, COMPLETE_STATUS}:
        raise ValueError("batch ledger has an unsupported status")
    if ledger.get("measurement_plan_sha256") != plan.get("plan_sha256"):
        raise ValueError("batch ledger belongs to a different measurement plan")
    if ledger.get("held_out_tasks_accessed") != 0:
        raise ValueError("batch ledger reports held-out task access")
    if ledger.get("request_accounting", {}).get("status") != "complete":
        raise ValueError("batch request accounting is incomplete")
    if ledger.get("response_cost_within_cap") is not True:
        raise ValueError("batch response cost is not within the frozen cap")
    batch = ledger.get("batch")
    if not isinstance(batch, dict):
        raise ValueError("batch identity is missing")
    expected_records = batch.get("expected_trajectories")
    records = ledger.get("records")
    if not isinstance(records, list) or len(records) != expected_records:
        raise ValueError("batch ledger does not contain every planned attempt")
    task_ids = batch.get("task_ids")
    runs_per_task = plan.get("execution_contract", {}).get("runs_per_task")
    expected = {
        (run_index, task_id) for run_index in range(1, runs_per_task + 1) for task_id in task_ids
    }
    observed = {(record.get("run"), record.get("task_id")) for record in records}
    if observed != expected:
        raise ValueError("batch attempt identities do not match the frozen membership")

    accepted_failures = []
    scored_attempts = 0
    for record in records:
        if record.get("present") is True:
            validate_scored_record(record)
            scored_attempts += 1
        else:
            accepted_failures.append(validate_failure_record(record, trajectories))
    if ledger.get("status") == INCOMPLETE_STATUS and not accepted_failures:
        raise ValueError("incomplete batch has no admissible terminal policy failures")
    return {
        "schema_version": 1,
        "status": ADJUDICATED_STATUS,
        "study_id": "customer_support_environment_utility_v1",
        "measurement_plan_sha256": plan["plan_sha256"],
        "measurement_plan_artifact_sha256": sha256(plan_path),
        "batch_ledger_sha256": sha256(ledger_path),
        "batch_index": batch["batch_index"],
        "expected_attempts": expected_records,
        "scored_attempts": scored_attempts,
        "terminal_policy_failures": len(accepted_failures),
        "invalid_attempts": 0,
        "completion_accounting_complete": True,
        "experience_accounting_complete": len(accepted_failures) == 0,
        "classification_timing": "frozen after batch 1 and before batch 2",
        "accepted_failures": accepted_failures,
        "rules": {
            "completion_outcome": 0,
            "ux_outcome": None,
            "replacement_allowed": False,
            "original_ledger_modified": False,
        },
    }


def validate_existing_adjudication(
    adjudication_path: Path, ledger_path: Path, plan_sha256: str
) -> dict[str, Any]:
    value = read_json(adjudication_path)
    if value.get("status") != ADJUDICATED_STATUS:
        raise ValueError("batch adjudication does not unlock the next batch")
    if value.get("measurement_plan_sha256") != plan_sha256:
        raise ValueError("batch adjudication belongs to a different measurement plan")
    if value.get("batch_ledger_sha256") != sha256(ledger_path):
        raise ValueError("batch adjudication is not bound to the current ledger")
    if value.get("invalid_attempts") != 0:
        raise ValueError("batch adjudication contains invalid attempts")
    if value.get("completion_accounting_complete") is not True:
        raise ValueError("batch adjudication has incomplete completion accounting")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-plan", type=Path, required=True)
    parser.add_argument("--batch-ledger", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    result = adjudicate(
        arguments.measurement_plan.resolve(),
        arguments.batch_ledger.resolve(),
        arguments.trajectories.resolve(),
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "batch_index", "scored_attempts", "terminal_policy_failures")
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
