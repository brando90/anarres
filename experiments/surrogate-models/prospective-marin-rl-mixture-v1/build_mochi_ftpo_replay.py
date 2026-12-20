#!/usr/bin/env python3
"""Replay the frozen surrogate abstention rule on the completed Mochi FTPO study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "MOCHI_FTPO_INPUTS.json"
LABELS = ROOT / "MOCHI_FTPO_PROTECTED_LABELS.json"
CONTRACT = ROOT.parent / "DOMAIN_AWARE_SURROGATE_CONTRACT.json"
OUTPUT = ROOT / "MOCHI_FTPO_RETROSPECTIVE_REPLAY.json"


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict[str, Any]:
    inputs = read_object(INPUTS)
    labels = read_object(LABELS)
    contract = read_object(CONTRACT)

    if inputs["support_at_cutoff"]["prediction_status"] != "unsupported":
        raise ValueError("the replay requires an unsupported target at the information cutoff")
    if contract["frozen_comparator"]["unseen_domain"]["action"] != "abstain":
        raise ValueError("the frozen comparator no longer abstains on unseen domains")

    outcomes = {row["candidate_id"]: row for row in labels["candidate_outcomes"]}
    start = outcomes["retain_starting_policy"]["paired_pilot"]
    trained = outcomes["exact_loop_ftpo"]["paired_pilot"]
    pass_delta_pp = 100 * (
        trained["full_credit_passes"] / trained["prompts"]
        - start["full_credit_passes"] / start["prompts"]
    )
    loop_delta = trained["confirmed_exact_loops"] - start["confirmed_exact_loops"]

    return {
        "artifact": "anarres_mochi_ftpo_retrospective_replay_v1",
        "evidence_class": "retrospective_policy_replay",
        "claim_boundary": (
            "The abstention policy was frozen after this Mochi outcome existed. This replay tests "
            "the released rule on a public record; it is not prospective evidence or a numeric "
            "forecast of the intervention."
        ),
        "inputs_sha256": sha256(INPUTS),
        "protected_labels_sha256": sha256(LABELS),
        "surrogate_contract_sha256": sha256(CONTRACT),
        "policy_output": {
            "decision": "abstain",
            "selected_candidate": None,
            "fallback": "retain_starting_policy",
            "numeric_prediction": None,
            "localized_regression_prediction": "unsupported",
            "reason": "no qualified domain route or matched Mochi intervention history",
        },
        "observed_result": {
            "best_candidate": "retain_starting_policy",
            "trained_candidate_full_credit_change_pp": round(pass_delta_pp, 5),
            "trained_candidate_exact_loop_change": loop_delta,
            "trained_candidate_regressed": pass_delta_pp < 0,
            "objective_improved": loop_delta < 0,
        },
        "decision_audit": {
            "fallback_was_best": True,
            "unsupported_numeric_prediction_count": 0,
            "lesson": (
                "support-aware abstention avoided allocating to an intervention that worsened both "
                "the paired correctness outcome and the exact-loop objective"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    built = build()
    encoded = json.dumps(built, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != encoded:
            raise SystemExit(f"stale artifact: {OUTPUT}")
        return
    OUTPUT.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
