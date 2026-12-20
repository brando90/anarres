#!/usr/bin/env python3
"""Audit transparent pre-update selectors on the public turn-budget panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "SNOWBALL_TURN_BUDGET_INPUTS.jsonl"
LABELS = HERE / "SNOWBALL_TURN_BUDGET_PROTECTED_LABELS.jsonl"
OUTPUT = HERE / "SNOWBALL_TURN_BUDGET_SELECTOR_AUDIT.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def build() -> dict[str, Any]:
    inputs = {row["record_key"]: row for row in read_jsonl(INPUTS)}
    labels = {row["record_key"]: row for row in read_jsonl(LABELS)}
    if set(inputs) != set(labels):
        raise ValueError("input and label keys differ")

    candidates = []
    for key in sorted(inputs):
        row = inputs[key]
        probe = row["prediction_time"]["pre_update_probe"]
        final = labels[key]["common_99_prompt_final"]
        cap = row["prediction_time"]["candidate_configuration"]["per_turn_cap_tokens"]
        approximate_tokens = probe["mean_response_tokens"] * probe["trajectories"]
        candidates.append(
            {
                "record_key": key,
                "cap_tokens": cap,
                "prediction_time": {
                    "informative_group_fraction": probe["informative_group_fraction"],
                    "informative_groups_per_million_response_tokens": (
                        probe["informative_group_fraction"]
                        * probe["groups"]
                        / approximate_tokens
                        * 1_000_000
                    ),
                    "length_stop_fraction": probe["length_stop_fraction"],
                    "starting_positive_outcomes": row["prediction_time"][
                        "starting_policy_evaluation"
                    ]["positive_outcomes"],
                },
                "protected_final": final,
            }
        )

    def final_order(row: dict[str, Any]) -> tuple[int, int, int]:
        final = row["protected_final"]
        return (
            final["positive_outcomes"],
            final["exact_passes"],
            -final["length_stops"],
        )

    observed = max(candidates, key=final_order)
    selector_specs = {
        "informative_group_fraction": ("informative_group_fraction", True),
        "informative_groups_per_million_response_tokens": (
            "informative_groups_per_million_response_tokens",
            True,
        ),
        "lowest_length_stop_fraction": ("length_stop_fraction", False),
        "starting_positive_outcomes": ("starting_positive_outcomes", True),
    }
    selectors = []
    for name, (metric, maximize) in selector_specs.items():
        selected = sorted(
            candidates,
            key=lambda row: (
                row["prediction_time"][metric],
                row["cap_tokens"],
            ),
            reverse=maximize,
        )[0]
        selected_final = selected["protected_final"]
        observed_final = observed["protected_final"]
        selectors.append(
            {
                "selector": name,
                "selected_cap_tokens": selected["cap_tokens"],
                "observed_best_cap_tokens": observed["cap_tokens"],
                "regret": {
                    "positive_outcomes": (
                        observed_final["positive_outcomes"] - selected_final["positive_outcomes"]
                    ),
                    "exact_passes": (
                        observed_final["exact_passes"] - selected_final["exact_passes"]
                    ),
                    "excess_length_stops": (
                        selected_final["length_stops"] - observed_final["length_stops"]
                    ),
                },
            }
        )

    return {
        "artifact": "anarres_snowball_turn_budget_selector_audit_v1",
        "status": "retrospective one-panel diagnostic",
        "decision_rule": (
            "maximize common-prompt positive outcomes, then exact passes, then minimize "
            "length stops"
        ),
        "candidates": candidates,
        "selectors": selectors,
        "conclusion": (
            "Informative-group density per generated token selects the shortest cap and "
            "incurs regret. Coverage and termination-aware selectors choose the observed "
            "winner on this panel."
        ),
        "boundary": (
            "The rule and readout were defined after the public outcomes were available. "
            "One panel cannot validate a selector or support a general rollout-budget claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != content:
            raise SystemExit(f"stale selector audit: {OUTPUT}")
        return
    OUTPUT.write_text(content)


if __name__ == "__main__":
    main()
