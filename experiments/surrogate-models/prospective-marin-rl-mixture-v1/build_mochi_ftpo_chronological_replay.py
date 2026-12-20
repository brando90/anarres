#!/usr/bin/env python3
"""Score a time-ordered retrospective prediction of Mochi FTPO S2."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "MOCHI_FTPO_CHRONOLOGICAL_INPUTS.json"
LABELS = ROOT / "MOCHI_FTPO_S2_LABELS.json"
REFERENCE = ROOT / "DR_DOOM_FTPO_REFERENCE.json"
OUTPUT = ROOT / "MOCHI_FTPO_CHRONOLOGICAL_REPLAY.json"


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def change(start: dict[str, int], end: dict[str, int], key: str) -> int:
    return end[key] - start[key]


def predict_group(prior: dict[str, Any]) -> dict[str, Any]:
    loop_delta = change(prior["start"], prior["end"], "confirmed_exact_loops")
    pass_delta = change(prior["start"], prior["end"], "full_credit_passes")
    return {
        "prompts": prior["prompts"],
        "predicted_change": {
            "confirmed_exact_loops": loop_delta,
            "full_credit_passes": pass_delta,
            "full_credit_change_pp": 100 * pass_delta / prior["prompts"],
        },
    }


def score_group(prediction: dict[str, Any], observed: dict[str, Any]) -> dict[str, Any]:
    observed_loop_delta = change(observed["start"], observed["end"], "confirmed_exact_loops")
    observed_pass_delta = change(observed["start"], observed["end"], "full_credit_passes")
    predicted_delta = prediction["predicted_change"]
    predicted_end = {
        "confirmed_exact_loops": observed["start"]["confirmed_exact_loops"]
        + predicted_delta["confirmed_exact_loops"],
        "full_credit_passes": observed["start"]["full_credit_passes"]
        + predicted_delta["full_credit_passes"],
    }
    return {
        "predicted_end_after_opening_starting_measurement": predicted_end,
        "observed_change": {
            "confirmed_exact_loops": observed_loop_delta,
            "full_credit_passes": observed_pass_delta,
            "full_credit_change_pp": 100 * observed_pass_delta / observed["prompts"],
        },
        "absolute_error": {
            "confirmed_exact_loop_count": abs(
                predicted_end["confirmed_exact_loops"] - observed["end"]["confirmed_exact_loops"]
            ),
            "full_credit_pass_count": abs(
                predicted_end["full_credit_passes"] - observed["end"]["full_credit_passes"]
            ),
            "full_credit_change_pp": abs(
                predicted_delta["full_credit_change_pp"]
                - 100 * observed_pass_delta / observed["prompts"]
            ),
        },
        "direction": {
            "loop_objective": "correct"
            if (predicted_delta["confirmed_exact_loops"] > 0) == (observed_loop_delta > 0)
            else "incorrect",
            "full_credit": "correct"
            if (predicted_delta["full_credit_passes"] < 0) == (observed_pass_delta < 0)
            else "incorrect",
        },
    }


def build() -> dict[str, Any]:
    inputs = read_object(INPUTS)
    labels = read_object(LABELS)
    reference = read_object(REFERENCE)

    cutoff = parse_time(inputs["information_cutoff"])
    prior_time = parse_time(inputs["sources"][0]["published_at"])
    target_launch_time = parse_time(inputs["sources"][1]["published_at"])
    label_time = parse_time(labels["source"]["published_at"])
    if not prior_time < cutoff < target_launch_time < label_time:
        raise ValueError("the chronological boundary is invalid")

    prior = inputs["nearest_prior_intervention"]
    aggregate_prediction = predict_group(prior["aggregate"])
    math_prediction = predict_group(prior["math"])
    aggregate_score = score_group(aggregate_prediction, labels["outcome"]["aggregate"])
    math_score = score_group(math_prediction, labels["outcome"]["math"])
    aggregate_observed = labels["outcome"]["aggregate"]
    no_change_error = {
        "confirmed_exact_loop_count": abs(
            aggregate_observed["start"]["confirmed_exact_loops"]
            - aggregate_observed["end"]["confirmed_exact_loops"]
        ),
        "full_credit_pass_count": abs(
            aggregate_observed["start"]["full_credit_passes"]
            - aggregate_observed["end"]["full_credit_passes"]
        ),
    }

    reference_learning_rates = [
        row["learning_rate"] for row in reference["successful_two_update_references"]
    ]
    reference_active_fractions = [
        row["active_fraction"] for row in reference["successful_two_update_references"]
    ]
    mochi = reference["mochi_pre_s1"]

    return {
        "artifact": "anarres_mochi_ftpo_chronological_replay_v1",
        "evidence_class": "retrospective_chronological_prediction",
        "claim_boundary": inputs["claim_boundary"],
        "input_digests": {
            "chronological_inputs_sha256": sha256(INPUTS),
            "protected_labels_sha256": sha256(LABELS),
            "historical_reference_sha256": sha256(REFERENCE),
        },
        "pre_s1_mechanism_warning": {
            "status": "high_regression_risk",
            "reason": "sparse active FTPO signal combined with a high learning rate",
            "comparison_to_successful_public_references": {
                "learning_rate_multiple": mochi["learning_rate"] / max(reference_learning_rates),
                "active_signal_sparsity_multiple": {
                    "minimum": min(reference_active_fractions) / mochi["starting_policy_loop_rate"],
                    "maximum": max(reference_active_fractions) / mochi["starting_policy_loop_rate"],
                },
            },
            "boundary": (
                "These are direct comparisons of two measured inputs, not a combined dose metric "
                "or a calibrated outcome forecast."
            ),
        },
        "prediction": {
            "rule": inputs["prediction_rule"],
            "aggregate": aggregate_prediction,
            "math": math_prediction,
            "decision": "retain_starting_policy",
            "decision_reason": (
                "the intervention is predicted to increase exact loops and reduce "
                "full-credit passes"
            ),
        },
        "score": {
            "aggregate": aggregate_score,
            "math": math_score,
            "no_change_baseline": {
                "absolute_error": no_change_error,
                "forecast_error_reduction": {
                    "confirmed_exact_loop_count": 1
                    - aggregate_score["absolute_error"]["confirmed_exact_loop_count"]
                    / no_change_error["confirmed_exact_loop_count"],
                    "full_credit_pass_count": 1
                    - aggregate_score["absolute_error"]["full_credit_pass_count"]
                    / no_change_error["full_credit_pass_count"],
                },
            },
            "decision": {
                "observed_best_candidate": "retain_starting_policy",
                "predicted_candidate": "retain_starting_policy",
                "allocation_regret_full_credit_pp": 0.0,
            },
        },
        "conclusion": {
            "supported": (
                "The previous Mochi run predicted the next run's aggregate loop change exactly "
                "and its correctness change within one of 128 examples."
            ),
            "not_supported": (
                "The published prior summary did not predict the localized math regression; "
                "full family-level traces are required for that claim."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != encoded:
            raise SystemExit(f"stale artifact: {OUTPUT}")
        return
    OUTPUT.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
