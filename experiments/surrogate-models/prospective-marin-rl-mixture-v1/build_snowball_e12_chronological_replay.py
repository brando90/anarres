#!/usr/bin/env python3
"""Build the time-ordered Snowball E12 transfer replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SNOWBALL_E12_CHRONOLOGICAL_SOURCE.json"
OUTPUT = HERE / "SNOWBALL_E12_CHRONOLOGICAL_REPLAY.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    prior = source["prior_evidence"]
    intervention = source["new_intervention"]
    outcomes = source["protected_outcomes"]
    if source["source"]["design_comment"]["created_at"] > source["information_cutoff"]:
        raise ValueError("design must be public by the information cutoff")
    for name in ("edit_call_outcome_comment", "micro210_outcome_comment"):
        if source["source"][name]["created_at"] <= source["information_cutoff"]:
            raise ValueError("protected outcomes must occur after the information cutoff")
    shared_component = "E12-B" in prior["intervention"] and intervention["edit_call_packs"] > 0
    exact_match = prior["intervention"] == "E12-B edit-call packs replace general packs"
    prediction = {
        "edit_call_direction": "treatment_higher" if shared_component else "abstain",
        "micro210_aggregate_direction": "abstain" if not exact_match else "treatment_lower",
        "localized_regression_warning": "possible_not_localized",
        "candidate_selection": "abstain_without_target_weights",
        "reason": (
            "The earlier intervention supports transfer of the targeted E12 direction. It does "
            "not isolate E12 from TMax or match the starting checkpoint and schedule, so the broad "
            "direction and numeric effect remain unsupported."
        ),
    }
    observed_edit_direction = (
        "treatment_higher" if outcomes["edit_call"]["difference_pp"] > 0 else "control_higher"
    )
    regressions_present = outcomes["micro210"]["sources_down"] > 0
    return {
        "artifact": "anarres_snowball_e12_chronological_replay_v1",
        "status": "retrospective chronological replay; not a prospective result",
        "information_cutoff": source["information_cutoff"],
        "source": {"path": SOURCE.name, "sha256": digest(SOURCE), **source["source"]},
        "prediction_inputs": {
            "prior_evidence": prior,
            "new_intervention": intervention,
        },
        "prediction": prediction,
        "protected_outcomes": outcomes,
        "score": {
            "edit_call_direction_correct": prediction["edit_call_direction"]
            == observed_edit_direction,
            "micro210_aggregate_scored": False,
            "localized_regressions_observed": regressions_present,
            "selection_scored": False,
        },
        "interpretation": (
            "The support rule transfers the targeted direction and abstains on the unmatched broad "
            "effect. The later panel improves aggregate Micro210 while five native sources "
            "regress, so aggregate direction and localized risk remain separate outputs."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(build(), indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_bytes() != encoded:
            raise SystemExit(f"stale chronological replay: {OUTPUT}")
        return
    OUTPUT.write_bytes(encoded)


if __name__ == "__main__":
    main()
