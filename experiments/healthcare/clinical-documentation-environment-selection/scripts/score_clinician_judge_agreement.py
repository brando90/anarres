#!/usr/bin/env python3
"""Score one frozen automatic evaluator against adjudicated clinician records."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

DIMENSIONS = (
    "factual_support",
    "important_completeness",
    "clinical_consistency",
    "organization",
    "concision",
)
BINARY_FIELDS = ("all_pass", "critical_omission", "critical_commission")


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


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


def correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right, strict=True))
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    return numerator / (left_scale * right_scale) if left_scale and right_scale else 0.0


def confusion(truth: list[bool], prediction: list[bool]) -> dict[str, float | int]:
    tp = sum(expected and observed for expected, observed in zip(truth, prediction, strict=True))
    tn = sum(
        not expected and not observed for expected, observed in zip(truth, prediction, strict=True)
    )
    fp = sum(
        not expected and observed for expected, observed in zip(truth, prediction, strict=True)
    )
    fn = sum(
        expected and not observed for expected, observed in zip(truth, prediction, strict=True)
    )
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / len(truth)
    balanced = (sensitivity + specificity) / 2
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (len(truth) ** 2)
    kappa = (accuracy - expected) / (1 - expected) if expected != 1 else float(accuracy == 1)
    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": balanced,
        "cohen_kappa": kappa,
    }


def load_jsonl(path: Path, automatic: bool) -> tuple[dict[str, dict], dict | None]:
    records = {}
    identities = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            record_id = row.get("record_id")
            if not isinstance(record_id, str) or not record_id or record_id in records:
                raise ValueError(f"{path}:{line_number}: unique record_id is required")
            if not isinstance(row.get("encounter_id"), str) or not row["encounter_id"]:
                raise ValueError(f"{path}:{line_number}: encounter_id is required")
            for field in BINARY_FIELDS:
                if not isinstance(row.get(field), bool):
                    raise ValueError(f"{path}:{line_number}: {field} must be boolean")
            dimensions = row.get("dimensions")
            if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
                raise ValueError(f"{path}:{line_number}: exact dimension scores are required")
            if any(
                not isinstance(dimensions[name], int | float)
                or isinstance(dimensions[name], bool)
                or not 1 <= dimensions[name] <= 5
                for name in DIMENSIONS
            ):
                raise ValueError(f"{path}:{line_number}: dimension scores must be between 1 and 5")
            if automatic:
                identity = row.get("evaluator_identity")
                if not isinstance(identity, dict) or not identity:
                    raise ValueError(f"{path}:{line_number}: evaluator_identity is required")
                identities.add(json.dumps(identity, sort_keys=True))
            records[record_id] = row
    if not records:
        raise ValueError(f"{path}: no records")
    if automatic and len(identities) != 1:
        raise ValueError("agreement scoring requires exactly one evaluator identity")
    identity = json.loads(next(iter(identities))) if automatic else None
    return records, identity


def score(
    clinician: dict[str, dict],
    automatic: dict[str, dict],
    evaluator_identity: dict,
    protocol: dict,
) -> dict:
    if set(clinician) != set(automatic):
        raise ValueError("clinician and automatic record identities must match exactly")
    pairs = []
    for record_id in sorted(clinician):
        left, right = clinician[record_id], automatic[record_id]
        if left["encounter_id"] != right["encounter_id"]:
            raise ValueError(f"{record_id}: encounter identity mismatch")
        pairs.append((left, right))

    by_encounter: dict[str, list[int]] = defaultdict(list)
    for index, (left, _) in enumerate(pairs):
        by_encounter[left["encounter_id"]].append(index)
    clusters = sorted(by_encounter)
    samples = int(protocol["bootstrap"]["samples"])
    if samples < 100:
        raise ValueError("at least 100 bootstrap samples are required")
    rng = random.Random(int(protocol["bootstrap"]["seed"]))

    def binary_metric(indices: list[int], field: str, metric: str) -> float:
        result = confusion(
            [bool(pairs[index][0][field]) for index in indices],
            [bool(pairs[index][1][field]) for index in indices],
        )
        return float(result[metric])

    binary = {}
    for field in BINARY_FIELDS:
        observed = confusion(
            [bool(left[field]) for left, _ in pairs],
            [bool(right[field]) for _, right in pairs],
        )
        boot = defaultdict(list)
        for _ in range(samples):
            chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            sampled = [index for cluster in chosen for index in by_encounter[cluster]]
            for metric in ("sensitivity", "specificity", "balanced_accuracy"):
                boot[metric].append(binary_metric(sampled, field, metric))
        for metric in boot:
            observed[f"{metric}_95_interval"] = [
                percentile(boot[metric], 0.025),
                percentile(boot[metric], 0.975),
            ]
        binary[field] = observed

    clinician_clean = [
        not left["critical_omission"] and not left["critical_commission"] for left, _ in pairs
    ]
    automatic_clean = [
        not right["critical_omission"] and not right["critical_commission"] for _, right in pairs
    ]
    clean = confusion(clinician_clean, automatic_clean)
    clean_boot = []
    for _ in range(samples):
        chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        sampled = [index for cluster in chosen for index in by_encounter[cluster]]
        clean_boot.append(
            confusion([clinician_clean[i] for i in sampled], [automatic_clean[i] for i in sampled])[
                "sensitivity"
            ]
        )
    clean["clean_specificity_95_interval"] = [
        percentile(clean_boot, 0.025),
        percentile(clean_boot, 0.975),
    ]

    dimensions = {}
    for name in DIMENSIONS:
        left = [float(row["dimensions"][name]) for row, _ in pairs]
        right = [float(row["dimensions"][name]) for _, row in pairs]
        dimensions[name] = {
            "spearman": correlation(ranks(left), ranks(right)),
            "mean_absolute_error": sum(abs(x - y) for x, y in zip(left, right, strict=True))
            / len(left),
        }

    correction = None
    if all(isinstance(left.get("correction_seconds"), int | float) for left, _ in pairs) and all(
        isinstance(right.get("correction_burden"), int | float) for _, right in pairs
    ):
        correction = correlation(
            ranks([float(left["correction_seconds"]) for left, _ in pairs]),
            ranks([float(right["correction_burden"]) for _, right in pairs]),
        )

    gates = protocol["gates"]
    gate_results = {
        "critical_omission_sensitivity": binary["critical_omission"]["sensitivity_95_interval"][0]
        >= gates["critical_omission_sensitivity_lower_95"],
        "critical_commission_sensitivity": binary["critical_commission"]["sensitivity_95_interval"][
            0
        ]
        >= gates["critical_commission_sensitivity_lower_95"],
        "clean_note_specificity": clean["clean_specificity_95_interval"][0]
        >= gates["clean_note_specificity_lower_95"],
        "all_pass_balanced_accuracy": binary["all_pass"]["balanced_accuracy_95_interval"][0]
        >= gates["all_pass_balanced_accuracy_lower_95"],
    }
    passed = all(gate_results.values())
    return {
        "schema_version": 1,
        "study_id": protocol["study_id"],
        "status": "QUALIFIED" if passed else "NOT_QUALIFIED",
        "eligible_for_candidate_selection": passed,
        "records": len(pairs),
        "encounters": len(clusters),
        "evaluator_identity": evaluator_identity,
        "gate_results": gate_results,
        "binary_agreement": binary,
        "clean_note_agreement": clean,
        "dimensions": dimensions,
        "correction_burden_spearman": correction,
        "boundary": (
            "automatic agreement does not replace clinician review or establish clinical "
            "effectiveness"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinician-consensus", type=Path, required=True)
    parser.add_argument("--automatic-scores", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clinician, _ = load_jsonl(args.clinician_consensus, False)
    automatic, identity = load_jsonl(args.automatic_scores, True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = score(clinician, automatic, identity or {}, protocol)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "records": result["records"]}, sort_keys=True))


if __name__ == "__main__":
    main()
