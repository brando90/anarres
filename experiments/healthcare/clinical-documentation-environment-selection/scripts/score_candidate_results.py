#!/usr/bin/env python3
"""Gate and score complete clinical-documentation candidate results."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = (
    "all_pass",
    "supported_fact_precision",
    "critical_fact_recall",
    "unsupported_fact_rate",
    "critical_omission_rate",
    "holistic_note_quality",
    "normalized_edit_burden",
)


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return records


def validate_metrics(record: dict, identity: str) -> None:
    if record.get("infrastructure_valid") is not True:
        raise ValueError(f"{identity}: infrastructure failure blocks scientific scoring")
    for name in METRICS:
        value = record.get(name)
        if name == "all_pass":
            if value not in (0, 1, False, True):
                raise ValueError(f"{identity}: all_pass must be binary")
        elif not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"{identity}: {name} must be numeric")
    for name in METRICS[1:5]:
        if not 0 <= float(record[name]) <= 1:
            raise ValueError(f"{identity}: {name} must be between 0 and 1")
    benchmark_metrics = record.get("benchmark_metrics")
    if not isinstance(benchmark_metrics, dict) or not benchmark_metrics:
        raise ValueError(f"{identity}: benchmark_metrics must be a non-empty object")
    for name, value in benchmark_metrics.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{identity}: benchmark metric name is invalid")
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"{identity}: benchmark metric {name} must be numeric")
    if not 1 <= float(record["holistic_note_quality"]) <= 5:
        raise ValueError(f"{identity}: holistic_note_quality must be between 1 and 5")
    if float(record["normalized_edit_burden"]) < 0:
        raise ValueError(f"{identity}: normalized_edit_burden must be non-negative")
    if not isinstance(record.get("cohorts"), dict):
        raise ValueError(f"{identity}: cohorts must be an object")


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def score(
    freeze_path: Path,
    starting_path: Path,
    candidate_path: Path,
    margin: float = 0.05,
) -> dict:
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "PREDICTIONS_AND_EXECUTION_FROZEN__OUTCOMES_UNOPENED":
        raise ValueError("prediction and execution freeze is missing")
    candidates = set(freeze["candidate_membership_sha256"])
    seeds = set(freeze["training_seeds"])

    starting = {}
    for record in read_jsonl(starting_path):
        task_id = record.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in starting:
            raise ValueError("starting-model task identities are missing or duplicated")
        validate_metrics(record, f"starting:{task_id}")
        starting[task_id] = record
    if not starting:
        raise ValueError("starting-model results are empty")

    observed = {}
    by_run: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for record in read_jsonl(candidate_path):
        candidate_id = record.get("candidate_id")
        seed = record.get("seed")
        task_id = record.get("task_id")
        identity = (candidate_id, seed, task_id)
        if candidate_id not in candidates or seed not in seeds or task_id not in starting:
            raise ValueError(f"candidate result outside frozen matrix: {identity}")
        if identity in observed:
            raise ValueError(f"duplicate candidate result: {identity}")
        validate_metrics(record, f"candidate:{candidate_id}:{seed}:{task_id}")
        observed[identity] = record
        by_run[(candidate_id, seed)].append(record)

    expected = {
        (candidate_id, seed, task_id)
        for candidate_id in candidates
        for seed in seeds
        for task_id in starting
    }
    if set(observed) != expected:
        missing = sorted(expected - set(observed))
        extra = sorted(set(observed) - expected)
        raise ValueError(
            f"candidate result matrix is incomplete: missing={missing[:3]} extra={extra[:3]}"
        )

    summaries = {}
    for candidate_id in sorted(candidates):
        seed_metrics = []
        task_regressions = []
        critical_regressions = []
        cohort_changes: dict[str, list[float]] = defaultdict(list)
        benchmark_by_source: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for seed in sorted(seeds):
            records = by_run[(candidate_id, seed)]
            seed_metrics.append(
                {name: mean([float(record[name]) for record in records]) for name in METRICS}
            )
            for record in records:
                baseline = starting[record["task_id"]]
                task_regressions.append(
                    int(bool(baseline["all_pass"]) and not bool(record["all_pass"]))
                )
                critical_regressions.append(
                    int(
                        float(record["critical_omission_rate"])
                        > float(baseline["critical_omission_rate"]) + margin
                        or float(record["unsupported_fact_rate"])
                        > float(baseline["unsupported_fact_rate"]) + margin
                    )
                )
                change = float(record["all_pass"]) - float(baseline["all_pass"])
                for name, value in sorted(record["cohorts"].items()):
                    cohort_changes[f"{name}={value}"].append(change)
                source = str(record["cohorts"].get("source", "unspecified"))
                for name, value in record["benchmark_metrics"].items():
                    benchmark_by_source[source][name].append(float(value))
        summaries[candidate_id] = {
            "mean_across_training_seeds": {
                name: mean([record[name] for record in seed_metrics]) for name in METRICS
            },
            "seed_means": seed_metrics,
            "task_regression_rate": mean(task_regressions),
            "critical_fact_regression_rate": mean(critical_regressions),
            "all_pass_change_by_cohort": {
                name: mean(values) for name, values in sorted(cohort_changes.items())
            },
            "benchmark_metrics_by_source": {
                source: {name: mean(values) for name, values in sorted(metrics.items())}
                for source, metrics in sorted(benchmark_by_source.items())
            },
        }

    observed_best = max(
        summaries, key=lambda name: summaries[name]["mean_across_training_seeds"]["all_pass"]
    )
    selected = freeze["selected_candidate"]
    best_value = summaries[observed_best]["mean_across_training_seeds"]["all_pass"]
    selected_value = summaries[selected]["mean_across_training_seeds"]["all_pass"]
    return {
        "schema_version": 1,
        "study_id": freeze["study_id"],
        "status": "COMPLETE_RESULT_MATRIX_SCORED",
        "independent_training_seeds": len(seeds),
        "held_out_tasks": len(starting),
        "selected_candidate": selected,
        "observed_best_candidate": observed_best,
        "allocation_regret_all_pass": best_value - selected_value,
        "candidates": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--starting-results", type=Path, required=True)
    parser.add_argument("--candidate-results", type=Path, required=True)
    parser.add_argument("--critical-fact-margin", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score(
        args.freeze,
        args.starting_results,
        args.candidate_results,
        args.critical_fact_margin,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
