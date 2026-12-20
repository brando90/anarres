#!/usr/bin/env python3
"""Build a leakage-safe replay of Marin's public Snowball turn-budget sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SNOWBALL_TURN_BUDGET_SOURCE.json"
INPUTS = HERE / "SNOWBALL_TURN_BUDGET_INPUTS.jsonl"
LABELS = HERE / "SNOWBALL_TURN_BUDGET_PROTECTED_LABELS.jsonl"
MANIFEST = HERE / "SNOWBALL_TURN_BUDGET_REPLAY.json"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def record_key(candidate_id: str) -> str:
    value = f"marin:snowball:turn-budget:{candidate_id}".encode()
    return "intervention-" + digest_bytes(value)[:24]


def rates(row: dict[str, Any]) -> dict[str, float]:
    denominator = row["n"]
    if denominator <= 0:
        raise ValueError(f"invalid target denominator: {row}")
    return {
        "positive_outcome_rate": row["positive_outcomes"] / denominator,
        "exact_pass_rate": row["passed"] / denominator,
        "length_stop_fraction": row["length_stops"] / denominator,
        "verified_fraction": row["verified"] / denominator,
    }


def build() -> dict[Path, bytes]:
    source = json.loads(SOURCE.read_text())
    shared = source["shared_contract"]
    candidates = source["candidates"]
    if shared["independent_unit"] != "trained intervention":
        raise ValueError("the replay unit must remain the trained intervention")
    if len(candidates) != 3:
        raise ValueError("the released comparison must contain three candidates")

    input_rows = []
    label_rows = []
    target_metric_regressions = 0
    for candidate in candidates:
        key = record_key(candidate["candidate_id"])
        prediction_time = candidate["prediction_time"]
        starting_targets = {
            row["target"]: row for row in prediction_time["starting_target_families"]
        }
        final_targets = {
            row["target"]: row for row in candidate["protected_outcomes"]["final_target_families"]
        }
        if set(starting_targets) != set(final_targets):
            raise ValueError(f"target mismatch for {candidate['candidate_id']}")

        first_batch = prediction_time["first_pre_update_training_batch"]
        input_rows.append(
            {
                "record_key": key,
                "partition": {
                    "study": "marin_snowball_turn_budget",
                    "panel": "two_update_per_turn_cap",
                    "model_family": "Grug",
                },
                "prediction_time": {
                    "candidate_configuration": {
                        "per_turn_cap_tokens": prediction_time["per_turn_cap_tokens"],
                        "generated_budget_fraction": prediction_time["generated_budget_fraction"],
                    },
                    "shared_training_contract": shared,
                    "starting_policy_evaluation": prediction_time["starting_policy_evaluation"],
                    "starting_target_families": {
                        name: rates(row) for name, row in sorted(starting_targets.items())
                    },
                    "pre_update_probe": {
                        "groups": first_batch["groups"],
                        "trajectories": first_batch["trajectories"],
                        "informative_group_fraction": (
                            first_batch["informative_groups"] / first_batch["groups"]
                        ),
                        "zero_variance_group_fraction": (
                            first_batch["zero_variance_groups"] / first_batch["groups"]
                        ),
                        "mean_raw_reward": first_batch["mean_raw_reward"],
                        "mean_response_tokens": first_batch["mean_response_tokens"],
                        "length_stop_fraction": (
                            first_batch["length_stops"] / first_batch["trajectories"]
                        ),
                        "normal_stop_fraction": (
                            first_batch["normal_stops"] / first_batch["trajectories"]
                        ),
                        "tool_call_stop_fraction": (
                            first_batch["tool_call_stops"] / first_batch["trajectories"]
                        ),
                        "error_stop_fraction": (
                            first_batch["error_stops"] / first_batch["trajectories"]
                        ),
                    },
                },
                "modalities": {
                    "structured_measurements": True,
                    "text": True,
                    "code": False,
                    "curves": False,
                    "trajectories": False,
                    "perceptual_or_structural_assets": False,
                },
                "text": {
                    "candidate_intervention": (
                        f"{prediction_time['per_turn_cap_tokens']} generated tokens per turn"
                    ),
                    "decision_context": "choose a rollout budget before two RL updates",
                },
            }
        )

        outcomes = []
        for target in sorted(starting_targets):
            baseline = rates(starting_targets[target])
            trained = rates(final_targets[target])
            for metric in sorted(baseline):
                higher_is_better = metric != "length_stop_fraction"
                change = trained[metric] - baseline[metric]
                if (higher_is_better and change < 0) or (not higher_is_better and change > 0):
                    target_metric_regressions += 1
                outcomes.append(
                    {
                        "target": target,
                        "metric": metric,
                        "higher_is_better": higher_is_better,
                        "baseline_mean": baseline[metric],
                        "candidate_mean": trained[metric],
                        "change": change,
                        "baseline_n": starting_targets[target]["n"],
                        "candidate_n": final_targets[target]["n"],
                    }
                )
        label_rows.append(
            {
                "record_key": key,
                "provenance": {
                    "source_repository": source["source"]["repository"],
                    "source_revision": source["source"]["revision"],
                    "eval_by_domain_sha256": source["source"]["eval_by_domain_sha256"],
                },
                "common_99_prompt_final": candidate["protected_outcomes"]["common_99_prompt_final"],
                "outcomes": outcomes,
            }
        )

    inputs = ("\n".join(canonical(row) for row in input_rows) + "\n").encode()
    labels = ("\n".join(canonical(row) for row in label_rows) + "\n").encode()
    manifest = {
        "artifact": "anarres_snowball_turn_budget_replay_v1",
        "status": "retrospective development replay; not a prospective result",
        "source": {"path": SOURCE.name, "sha256": digest(SOURCE), **source["source"]},
        "summary": {
            "trained_interventions": len(input_rows),
            "target_families": 16,
            "metrics_per_target": 4,
            "target_specific_pairwise_labels": 3 * 16 * 4,
            "observed_target_metric_regressions": target_metric_regressions,
            "optimizer_updates": shared["optimizer_updates"],
        },
        "artifacts": {
            "inputs": {
                "path": INPUTS.name,
                "rows": len(input_rows),
                "sha256": digest_bytes(inputs),
            },
            "protected_labels": {
                "path": LABELS.name,
                "rows": len(label_rows),
                "sha256": digest_bytes(labels),
            },
        },
        "boundaries": {
            "independence": (
                "one row is one trained intervention; target families and metrics remain nested"
            ),
            "leakage": (
                "post-update outcomes are stored separately from candidate configuration and "
                "starting-policy measurements"
            ),
            "replication": source["boundaries"]["replication"],
            "scope": source["boundaries"]["scope"],
        },
    }
    return {
        INPUTS: inputs,
        LABELS: labels,
        MANIFEST: (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = build()
    if args.check:
        stale = [
            path
            for path, content in expected.items()
            if not path.exists() or path.read_bytes() != content
        ]
        if stale:
            raise SystemExit("stale turn-budget replay: " + ", ".join(map(str, stale)))
        return
    for path, content in expected.items():
        path.write_bytes(content)


if __name__ == "__main__":
    main()
