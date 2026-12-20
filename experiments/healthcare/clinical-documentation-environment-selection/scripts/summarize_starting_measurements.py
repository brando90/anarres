#!/usr/bin/env python3
"""Validate repeated starting-model attempts and export task measurements."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

SCORES = (
    "supported_fact_precision",
    "critical_fact_recall",
    "section_completeness",
    "unsupported_fact_rate",
    "critical_omission_rate",
    "holistic_note_quality",
    "normalized_edit_burden",
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: malformed JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: record must be an object")
            rows.append(row)
    return rows


def identity_key(row: dict) -> str:
    identity = {
        "model_identity": row.get("model_identity"),
        "inference_identity": row.get("inference_identity"),
        "evaluator_identity": row.get("evaluator_identity"),
        "generation_parameters": row.get("generation_parameters"),
    }
    if any(not isinstance(value, dict) or not value for value in identity.values()):
        raise ValueError(
            "every attempt requires complete model, inference, evaluator, and generation identities"
        )
    return json.dumps(identity, sort_keys=True)


def require_probability(row: dict, field: str) -> float:
    value = row.get(field)
    if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be numeric and between zero and one")
    return float(value)


def require_nonnegative(row: dict, field: str) -> float:
    value = row.get(field)
    if not isinstance(value, int | float) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be non-negative")
    return float(value)


def summarize(rendered: list[dict], attempts: list[dict], minimum_valid_runs: int) -> list[dict]:
    if minimum_valid_runs < 2:
        raise ValueError("at least two valid runs per task are required")
    expected = {row["task_id"]: row for row in rendered}
    if len(expected) != len(rendered):
        raise ValueError("rendered task identities must be unique")
    grouped: dict[str, list[dict]] = defaultdict(list)
    run_keys = set()
    identities = set()
    for attempt in attempts:
        task_id = attempt.get("task_id")
        if task_id not in expected:
            raise ValueError(f"unexpected attempt task_id: {task_id}")
        run_index = attempt.get("run_index")
        if not isinstance(run_index, int) or run_index < 0:
            raise ValueError("run_index must be a non-negative integer")
        run_key = (task_id, run_index)
        if run_key in run_keys:
            raise ValueError(f"duplicate attempt: {task_id} run {run_index}")
        run_keys.add(run_key)
        if attempt.get("render_sha256") != expected[task_id].get("render_sha256"):
            raise ValueError(f"render identity mismatch for {task_id}")
        identities.add(identity_key(attempt))
        grouped[task_id].append(attempt)
    if len(identities) != 1:
        raise ValueError("measurement requires exactly one frozen execution identity")
    identity = json.loads(next(iter(identities)))
    output = []
    for task_id, task in sorted(expected.items()):
        rows = grouped.get(task_id, [])
        infrastructure_invalid = sum(row.get("infrastructure_valid") is not True for row in rows)
        infrastructure_valid = [row for row in rows if row.get("infrastructure_valid") is True]
        evaluator_invalid = sum(
            row.get("evaluator_valid") is not True for row in infrastructure_valid
        )
        valid = [row for row in infrastructure_valid if row.get("evaluator_valid") is True]
        if len(valid) < minimum_valid_runs:
            raise ValueError(
                f"{task_id} has {len(valid)} valid runs; {minimum_valid_runs} are required"
            )
        for row in valid:
            if not isinstance(row.get("truncated"), bool):
                raise ValueError("truncated must be boolean")
            if row.get("all_pass") not in (0, 1, False, True):
                raise ValueError("all_pass must be binary")
            generation = row.get("generation_sha256")
            if not isinstance(generation, str) or len(generation) != 64:
                raise ValueError("generation_sha256 must be a SHA-256 digest")
            for field in SCORES:
                require_probability(row, field)
            for field in ("input_tokens", "output_tokens", "latency_seconds"):
                require_nonnegative(row, field)
        means = {field: sum(float(row[field]) for row in valid) / len(valid) for field in SCORES}
        all_pass_probability = sum(int(row["all_pass"]) for row in valid) / len(valid)
        output.append(
            {
                "schema_version": 1,
                "study_id": "clinical_documentation_environment_selection_v1",
                "task_id": task_id,
                "source": task["source"],
                "partition": task["partition"],
                "section": task["section"],
                "render_sha256": task["render_sha256"],
                "valid_runs": len(valid),
                "invalid_infrastructure_attempts": infrastructure_invalid,
                "invalid_evaluator_attempts": evaluator_invalid,
                "truncated_attempts": sum(bool(row["truncated"]) for row in valid),
                "all_pass_probability": all_pass_probability,
                "predictive_uncertainty": math.sqrt(
                    all_pass_probability * (1 - all_pass_probability)
                ),
                **means,
                "mean_input_tokens": sum(float(row["input_tokens"]) for row in valid) / len(valid),
                "mean_output_tokens": sum(float(row["output_tokens"]) for row in valid)
                / len(valid),
                "mean_latency_seconds": sum(float(row["latency_seconds"]) for row in valid)
                / len(valid),
                **identity,
                "candidate_outcomes_opened": False,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rendered", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--minimum-valid-runs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(read_jsonl(args.rendered), read_jsonl(args.attempts), args.minimum_valid_runs)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"status": "MEASURED", "tasks": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
