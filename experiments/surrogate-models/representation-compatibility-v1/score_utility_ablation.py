#!/usr/bin/env python3
"""Score the frozen representation features against protected Marin outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCALES = ("d768", "d1024", "d1536")
WIDTHS = {"d768": 768, "d1024": 1024, "d1536": 1536}
RIDGE_ALPHA = 1.0


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _feature_source(source: str) -> str:
    return "4chan_meta_sep" if source == "4chan" else source


def _ridge_predictions(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    feature_names: tuple[str, ...],
    alpha: float = RIDGE_ALPHA,
) -> np.ndarray:
    train = np.asarray([[float(row[name]) for name in feature_names] for row in train_rows])
    test = np.asarray([[float(row[name]) for name in feature_names] for row in test_rows])
    targets = np.asarray([float(row["improved"]) for row in train_rows])
    mean = train.mean(axis=0)
    deviation = train.std(axis=0)
    deviation[deviation < 1e-12] = 1.0
    train = (train - mean) / deviation
    test = (test - mean) / deviation
    train = np.column_stack([np.ones(len(train)), train])
    test = np.column_stack([np.ones(len(test)), test])
    penalty = np.eye(train.shape[1]) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ targets)
    return test @ weights >= 0.5


def _build_rows(
    features: dict[str, object],
    transfer: dict[str, object],
    point_results: Path,
) -> tuple[list[dict[str, object]], list[str]]:
    losses = {}
    with point_results.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["metric"] == "bpb":
                losses[(row["size"], row["subset"])] = (
                    float(row["baseline_loss"]),
                    float(row["variant_loss"]),
                )
    source_order = [row["subset"] for row in transfer["results"]["d768"]["directions"]]
    rows = []
    for scale in SCALES:
        directions = {row["subset"]: row for row in transfer["results"][scale]["directions"]}
        compatibility = features["recipients"][scale]
        for source_index, source in enumerate(source_order):
            baseline_loss, variant_loss = losses[(scale, source)]
            diagnostics = compatibility["score_sources"][_feature_source(source)]
            row: dict[str, object] = {
                "scale": scale,
                "source": source,
                "improved": variant_loss < baseline_loss,
                "d512_direction": (directions[source]["d512_observed"] == "improved"),
                "log2_width": math.log2(WIDTHS[scale]),
                "retrieval_accuracy": diagnostics["retrieval_accuracy"],
                "median_cosine_similarity": diagnostics["median_cosine_similarity"],
                "median_normalized_reconstruction_error": diagnostics[
                    "median_normalized_reconstruction_error"
                ],
                "donor_depth": compatibility["donor_depth"],
                "recipient_depth": compatibility["recipient_depth"],
                "log2_rank": math.log2(compatibility["rank"]),
                "baseline_loss": baseline_loss,
                "variant_loss": variant_loss,
            }
            row.update(
                {
                    f"source_{candidate_index}": float(source_index == candidate_index)
                    for candidate_index in range(len(source_order))
                }
            )
            rows.append(row)
    if len(rows) != len(SCALES) * len(source_order):
        raise ValueError("the protected outcome panel is incomplete")
    return rows, source_order


def _score_predictions(rows: list[dict[str, object]], predictions: np.ndarray) -> dict[str, object]:
    if len(rows) != len(predictions):
        raise ValueError("one prediction is required for every row")
    per_scale = {}
    regrets = []
    correct = []
    for scale in SCALES:
        indices = [index for index, row in enumerate(rows) if row["scale"] == scale]
        scale_correct = []
        scale_regrets = []
        for index in indices:
            row = rows[index]
            prediction = bool(predictions[index])
            improved = bool(row["improved"])
            baseline = float(row["baseline_loss"])
            variant = float(row["variant_loss"])
            chosen = variant if prediction else baseline
            scale_correct.append(prediction == improved)
            scale_regrets.append(chosen - min(baseline, variant))
        correct.extend(scale_correct)
        regrets.extend(scale_regrets)
        per_scale[scale] = {
            "direction_accuracy": float(np.mean(scale_correct)),
            "mean_bpb_allocation_regret": float(np.mean(scale_regrets)),
        }
    return {
        "source_macro_direction_accuracy": float(np.mean(correct)),
        "mean_bpb_allocation_regret": float(np.mean(regrets)),
        "per_scale": per_scale,
    }


def build(
    features_path: Path,
    transfer_path: Path,
    point_results_path: Path,
) -> dict[str, object]:
    features = json.loads(features_path.read_text())
    transfer = json.loads(transfer_path.read_text())
    rows, sources = _build_rows(features, transfer, point_results_path)
    common = ("d512_direction", "log2_width")
    compatibility = common + (
        "retrieval_accuracy",
        "median_cosine_similarity",
        "median_normalized_reconstruction_error",
        "donor_depth",
        "recipient_depth",
        "log2_rank",
    )
    source_control = common + tuple(f"source_{index}" for index in range(len(sources)))
    predictions = {name: [] for name in ("existing_baseline", "source_control", "candidate")}
    ordered_rows = []
    for held_out in SCALES:
        train = [row for row in rows if row["scale"] != held_out]
        test = [row for row in rows if row["scale"] == held_out]
        ordered_rows.extend(test)
        predictions["existing_baseline"].extend(_ridge_predictions(train, test, common))
        predictions["source_control"].extend(_ridge_predictions(train, test, source_control))
        predictions["candidate"].extend(_ridge_predictions(train, test, compatibility))

    scores = {
        "unchanged": _score_predictions(ordered_rows, np.zeros(len(ordered_rows), dtype=bool)),
        "always_variant": _score_predictions(ordered_rows, np.ones(len(ordered_rows), dtype=bool)),
        **{
            name: _score_predictions(ordered_rows, np.asarray(values, dtype=bool))
            for name, values in predictions.items()
        },
    }
    sensitivity = {}
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        baseline_values = []
        candidate_values = []
        sensitivity_rows = []
        for held_out in SCALES:
            train = [row for row in rows if row["scale"] != held_out]
            test = [row for row in rows if row["scale"] == held_out]
            sensitivity_rows.extend(test)
            baseline_values.extend(_ridge_predictions(train, test, common, alpha))
            candidate_values.extend(_ridge_predictions(train, test, compatibility, alpha))
        sensitivity[str(alpha)] = {
            "existing_baseline": _score_predictions(
                sensitivity_rows, np.asarray(baseline_values, dtype=bool)
            ),
            "candidate": _score_predictions(
                sensitivity_rows, np.asarray(candidate_values, dtype=bool)
            ),
        }
    existing = scores["existing_baseline"]
    source = scores["source_control"]
    candidate = scores["candidate"]
    gate = {
        "higher_direction_accuracy_than_existing_baseline": (
            candidate["source_macro_direction_accuracy"]
            > existing["source_macro_direction_accuracy"]
        ),
        "no_worse_regret_than_existing_baseline": (
            candidate["mean_bpb_allocation_regret"] <= existing["mean_bpb_allocation_regret"]
        ),
        "higher_direction_accuracy_than_source_identity_control": (
            candidate["source_macro_direction_accuracy"] > source["source_macro_direction_accuracy"]
        ),
        "d512_direction_included": True,
        "cost_reported": True,
    }
    return {
        "artifact": "anarres_representation_compatibility_utility_ablation_v1",
        "status": "retrospective development result; not a prospective Mochi prediction",
        "inputs": {
            "compatibility_features_sha256": digest(features_path),
            "scale_transfer_sha256": digest(transfer_path),
            "point_results_sha256": digest(point_results_path),
        },
        "evaluation": {
            "independent_unit": "complete target scale",
            "folds": list(SCALES),
            "sources_per_scale": len(sources),
            "model": "standardized ridge linear probability model",
            "ridge_alpha": RIDGE_ALPHA,
            "decision_threshold": 0.5,
            "candidate_features": list(compatibility),
        },
        "scores": scores,
        "regularization_sensitivity": sensitivity,
        "advancement_gate": gate,
        "advanced": all(gate.values()),
        "cost": {
            "activation_extraction": {
                "accelerator": "one NVIDIA B200",
                "wall_seconds_including_canaries": 690,
                "gpu_hours": 690 / 3600,
            },
            "compatibility_feature_build": {
                "wall_seconds": 53.91,
                "maximum_resident_memory_kb": 1140344,
            },
            "training_runs": 0,
        },
        "conclusion": (
            "Representation compatibility does not pass the frozen utility gate. "
            "Do not add activation capture to the Mochi probe on this evidence."
        ),
        "boundary": (
            "The three target scales reuse one released pretraining intervention and "
            "the d512 schedule differs from the larger ladder. This result cannot "
            "establish prospective Mochi transfer or a universal shared representation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--point-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = build(args.features, args.transfer, args.point_results)
    if args.check:
        if json.loads(args.output.read_text()) != expected:
            raise SystemExit(f"stale utility ablation: {args.output}")
        return
    args.output.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
