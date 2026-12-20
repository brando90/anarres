#!/usr/bin/env python3
"""Score one frozen evaluator on verified omission and commission pairs."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def load_outputs(path: Path) -> tuple[dict[str, dict], dict]:
    rows = {}
    identities = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = row.get("pair_id")
            if not isinstance(pair_id, str) or not pair_id or pair_id in rows:
                raise ValueError(f"{path}:{line_number}: unique pair_id is required")
            identity = row.get("evaluator_identity")
            if not isinstance(identity, dict) or not identity:
                raise ValueError(f"{path}:{line_number}: evaluator_identity is required")
            identities.add(json.dumps(identity, sort_keys=True))
            for field in ("clean_quality", "errored_quality"):
                if not isinstance(row.get(field), int | float) or isinstance(row[field], bool):
                    raise ValueError(f"{path}:{line_number}: {field} must be numeric")
            for field in ("clean_has_error", "errored_has_error"):
                if not isinstance(row.get(field), bool):
                    raise ValueError(f"{path}:{line_number}: {field} must be boolean")
            rows[pair_id] = row
    if len(identities) != 1:
        raise ValueError("scoring requires exactly one evaluator identity")
    return rows, json.loads(next(iter(identities)))


def score(dataset: dict, outputs: dict[str, dict], identity: dict, protocol: dict) -> dict:
    pairs = [row for row in dataset.get("pairs", []) if row.get("eval_set") is True]
    if len(pairs) != protocol["evaluation_pairs"]:
        raise ValueError("evaluation-pair count does not match the frozen protocol")
    by_id = {row["pair_id"]: row for row in pairs}
    if set(by_id) != set(outputs):
        raise ValueError("evaluator outputs must match the evaluation pairs exactly")
    grouped = {
        "omission": [row for row in pairs if row["type"] == "omit"],
        "commission": [row for row in pairs if row["type"] in {"add", "change"}],
    }
    clusters: dict[str, list[str]] = defaultdict(list)
    for row in pairs:
        clusters[str(row["key"])].append(row["pair_id"])
    cluster_ids = sorted(clusters)

    def metrics(rows: list[dict]) -> dict[str, float | int]:
        selected = [outputs[row["pair_id"]] for row in rows]
        return {
            "pairs": len(rows),
            "paired_discrimination": sum(
                row["clean_quality"] > row["errored_quality"] for row in selected
            )
            / len(selected),
            "errored_detection_sensitivity": sum(row["errored_has_error"] for row in selected)
            / len(selected),
            "clean_note_specificity": sum(not row["clean_has_error"] for row in selected)
            / len(selected),
        }

    result_metrics = {name: metrics(rows) for name, rows in grouped.items()}
    samples = int(protocol["bootstrap"]["samples"])
    if samples < 100:
        raise ValueError("at least 100 bootstrap samples are required")
    rng = random.Random(int(protocol["bootstrap"]["seed"]))
    boot = {name: defaultdict(list) for name in grouped}
    for _ in range(samples):
        chosen = [cluster_ids[rng.randrange(len(cluster_ids))] for _ in cluster_ids]
        sampled_ids = [pair_id for cluster in chosen for pair_id in clusters[cluster]]
        sampled = [by_id[pair_id] for pair_id in sampled_ids]
        for name in grouped:
            rows = [row for row in sampled if (row["type"] == "omit") == (name == "omission")]
            values = metrics(rows)
            for metric in (
                "paired_discrimination",
                "errored_detection_sensitivity",
                "clean_note_specificity",
            ):
                boot[name][metric].append(float(values[metric]))
    for name in grouped:
        for metric, values in boot[name].items():
            result_metrics[name][f"{metric}_95_interval"] = [
                percentile(values, 0.025),
                percentile(values, 0.975),
            ]

    gates = protocol["gates"]
    gate_results = {
        "omission_paired_discrimination": result_metrics["omission"][
            "paired_discrimination_95_interval"
        ][0]
        >= gates["omission_paired_discrimination_lower_95"],
        "commission_paired_discrimination": result_metrics["commission"][
            "paired_discrimination_95_interval"
        ][0]
        >= gates["commission_paired_discrimination_lower_95"],
        "omission_detection_sensitivity": result_metrics["omission"][
            "errored_detection_sensitivity_95_interval"
        ][0]
        >= gates["omission_detection_sensitivity_lower_95"],
        "clean_note_specificity": min(
            result_metrics[name]["clean_note_specificity_95_interval"][0] for name in grouped
        )
        >= gates["clean_note_specificity_lower_95"],
    }
    passed = all(gate_results.values())
    return {
        "schema_version": 1,
        "study_id": protocol["study_id"],
        "status": "QUALIFIED_FOR_CLINICIAN_COMPARISON" if passed else "NOT_QUALIFIED",
        "eligible_for_clinician_comparison": passed,
        "evaluator_identity": identity,
        "gate_results": gate_results,
        "metrics": result_metrics,
        "boundary": protocol["boundary"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--evaluator-outputs", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    outputs, identity = load_outputs(args.evaluator_outputs)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = score(dataset, outputs, identity, protocol)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
