#!/usr/bin/env python3
"""Compare one frozen automatic evaluator with released MTS human scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

ENDPOINTS = {
    "factual_precision": "FactualPrecision",
    "factual_recall": "FactualRecall",
    "factual_f1": "FactualF1",
    "hallucination_rate": "HallucinationRate",
    "omission_rate": "OmissionRate",
    "normalized_edit_burden": "Edit Distance (Correction)",
}


def pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("correlation requires paired values")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right, strict=True))
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    if left_scale == 0 or right_scale == 0:
        return 0.0
    return numerator / (left_scale * right_scale)


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda pair: pair[1])
    output = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        rank = (cursor + end - 1) / 2 + 1
        for index in range(cursor, end):
            output[ordered[index][0]] = rank
        cursor = end
    return output


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def load_human(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 400:
        raise ValueError("the released MTS correlation study must contain 400 rows")
    return [{name: float(row[column]) for name, column in ENDPOINTS.items()} for row in rows]


def load_automatic(path: Path, expected: int) -> tuple[list[dict], dict]:
    rows = []
    identities = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("row_index") != len(rows):
                raise ValueError(f"{path}:{line_number}: row_index must be contiguous from zero")
            identity = row.get("evaluator_identity")
            if not isinstance(identity, dict) or not identity:
                raise ValueError(f"{path}:{line_number}: evaluator_identity is required")
            identities.add(json.dumps(identity, sort_keys=True))
            for endpoint in ENDPOINTS:
                value = row.get(endpoint)
                if not isinstance(value, int | float) or isinstance(value, bool):
                    raise ValueError(f"{path}:{line_number}: {endpoint} must be numeric")
                if not 0 <= float(value) <= 1:
                    raise ValueError(f"{path}:{line_number}: {endpoint} must be between 0 and 1")
            rows.append(row)
    if len(rows) != expected:
        raise ValueError(f"automatic evaluator must provide exactly {expected} rows")
    if len(identities) != 1:
        raise ValueError("calibration requires exactly one evaluator identity")
    return rows, json.loads(next(iter(identities)))


def calibrate(
    human: list[dict[str, float]],
    automatic: list[dict],
    evaluator_identity: dict,
    minimum_correlation: float,
    bootstrap_samples: int,
) -> dict:
    if not 0 <= minimum_correlation <= 1:
        raise ValueError("minimum correlation must be between zero and one")
    if bootstrap_samples < 100:
        raise ValueError("at least 100 bootstrap samples are required")
    rng = random.Random(0)
    metrics = {}
    for endpoint in ENDPOINTS:
        observed = [row[endpoint] for row in human]
        predicted = [float(row[endpoint]) for row in automatic]
        bootstrapped = []
        for _ in range(bootstrap_samples):
            indices = [rng.randrange(len(human)) for _ in human]
            bootstrapped.append(
                pearson(
                    [observed[index] for index in indices],
                    [predicted[index] for index in indices],
                )
            )
        metrics[endpoint] = {
            "pearson": pearson(observed, predicted),
            "pearson_95_interval": [
                percentile(bootstrapped, 0.025),
                percentile(bootstrapped, 0.975),
            ],
            "spearman": pearson(ranks(observed), ranks(predicted)),
            "mean_absolute_error": sum(abs(x - y) for x, y in zip(observed, predicted, strict=True))
            / len(observed),
        }
    safety_endpoints = ("hallucination_rate", "omission_rate")
    passed = all(
        metrics[name]["pearson_95_interval"][0] >= minimum_correlation for name in safety_endpoints
    )
    return {
        "schema_version": 1,
        "study_id": "clinical_documentation_environment_selection_v1",
        "status": "CALIBRATION_PASSED" if passed else "CALIBRATION_FAILED",
        "rows": len(human),
        "evaluator_identity": evaluator_identity,
        "preregistered_minimum_correlation": minimum_correlation,
        "gate": "lower 95% Pearson bound for hallucination and omission rates",
        "eligible_for_candidate_selection": passed,
        "metrics": metrics,
        "boundary": (
            "association with released MTS annotations does not establish clinical validity"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-scores", type=Path, required=True)
    parser.add_argument("--automatic-scores", type=Path, required=True)
    parser.add_argument("--minimum-correlation", type=float, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    human = load_human(args.manual_scores)
    automatic, identity = load_automatic(args.automatic_scores, len(human))
    result = calibrate(human, automatic, identity, args.minimum_correlation, args.bootstrap_samples)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, sort_keys=True))


if __name__ == "__main__":
    main()
