#!/usr/bin/env python3
"""Build the public Snowball one-hour SFT intervention replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SNOWBALL_ONE_HOUR_SFT_SOURCE.json"
INPUTS = HERE / "SNOWBALL_ONE_HOUR_SFT_INPUTS.jsonl"
LABELS = HERE / "SNOWBALL_ONE_HOUR_SFT_PROTECTED_LABELS.jsonl"
MANIFEST = HERE / "SNOWBALL_ONE_HOUR_SFT_REPLAY.json"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def record_key(candidate_id: str) -> str:
    value = f"marin:snowball:one-hour-sft:{candidate_id}".encode()
    return "intervention-" + digest_bytes(value)[:24]


def build() -> dict[Path, bytes]:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    shared = source["shared_contract"]
    starting = source["starting_policy_measurements_pp"]
    candidates = source["candidates"]
    if shared["independent_unit"] != "trained intervention":
        raise ValueError("the replay unit must remain the trained intervention")
    if len(candidates) != 2:
        raise ValueError("the released comparison must contain two candidates")

    input_rows = []
    label_rows = []
    for candidate in candidates:
        key = record_key(candidate["candidate_id"])
        environment = candidate["prediction_time"]
        if environment["total_packs"] != 1920:
            raise ValueError("candidate pack budgets must remain matched")
        if (
            environment["general_packs"]
            + environment["edit_call_packs"]
            + environment["tmax_trace_packs"]
            != environment["total_packs"]
        ):
            raise ValueError("candidate pack counts do not sum to the fixed budget")
        if (
            environment["general_supervised_tokens"]
            + environment["edit_call_supervised_tokens"]
            + environment["tmax_trace_supervised_tokens"]
            != environment["supervised_target_tokens"]
        ):
            raise ValueError("candidate supervised-token counts do not sum to the total")
        pack_total = environment["total_packs"]
        token_total = environment["supervised_target_tokens"]
        candidate_measurements = {
            "active_source_types": sum(
                environment[key] > 0
                for key in ("general_packs", "edit_call_packs", "tmax_trace_packs")
            ),
            "pack_fractions": {
                "general": environment["general_packs"] / pack_total,
                "edit_call": environment["edit_call_packs"] / pack_total,
                "tmax_trace": environment["tmax_trace_packs"] / pack_total,
            },
            "supervised_token_fractions": {
                "general": environment["general_supervised_tokens"] / token_total,
                "edit_call": environment["edit_call_supervised_tokens"] / token_total,
                "tmax_trace": environment["tmax_trace_supervised_tokens"] / token_total,
            },
            "target_token_ratio_to_control": (
                token_total / candidates[0]["prediction_time"]["supervised_target_tokens"]
            ),
        }
        input_rows.append(
            {
                "record_key": key,
                "partition": {
                    "study": "marin_snowball_one_hour_sft",
                    "panel": "matched_data_intervention",
                    "model_family": "Grug",
                },
                "prediction_time": {
                    "candidate_environment": environment,
                    "candidate_measurements": candidate_measurements,
                    "shared_training_contract": shared,
                    "starting_policy_measurements_pp": starting,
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
                    "candidate_intervention": candidate["candidate_id"].replace("_", " "),
                    "decision_context": (
                        "choose whether targeted edit-call and agent traces should replace "
                        "general SFT packs"
                    ),
                },
            }
        )
        protected = candidate["protected_outcomes"]
        edit_call = 100 * protected["edit_call_exact_count"] / protected["edit_call_total"]
        suite = sum(protected["micro210_suite_repeats_pp"]) / 2
        agent = sum(protected["micro210_agent_repeats_pp"]) / 2
        label_rows.append(
            {
                "record_key": key,
                "provenance": {
                    "edit_call_comment": source["source"]["edit_call_comment"],
                    "summary_comment": source["source"]["summary_comment"],
                },
                "training_outcomes": {
                    "realized_accelerator_hours": None,
                    "planned_training_flops": environment["planned_training_flops"],
                },
                "outcomes": [
                    {
                        "metric": "edit_call_exact",
                        "higher_is_better": True,
                        "baseline_mean": starting["edit_call_exact"],
                        "candidate_mean": round(edit_call, 10),
                        "change": round(edit_call - starting["edit_call_exact"], 10),
                    },
                    {
                        "metric": "micro210_agent",
                        "higher_is_better": True,
                        "baseline_mean": starting["micro210_agent"],
                        "candidate_mean": round(agent, 10),
                        "change": round(agent - starting["micro210_agent"], 10),
                        "evaluation_repeats": protected["micro210_agent_repeats_pp"],
                    },
                    {
                        "metric": "micro210_suite",
                        "higher_is_better": True,
                        "baseline_mean": starting["micro210_suite"],
                        "candidate_mean": round(suite, 10),
                        "change": round(suite - starting["micro210_suite"], 10),
                        "evaluation_repeats": protected["micro210_suite_repeats_pp"],
                    },
                    {
                        "metric": "heldout_loss_final",
                        "higher_is_better": False,
                        "baseline_mean": None,
                        "candidate_mean": protected["heldout_loss_final"],
                        "change": None,
                    },
                ],
            }
        )

    inputs = ("\n".join(canonical(row) for row in input_rows) + "\n").encode()
    labels = ("\n".join(canonical(row) for row in label_rows) + "\n").encode()
    treatment = next(
        row for row in label_rows if row["record_key"] == record_key("edit_call_and_tmax_treatment")
    )
    treatment_changes = {
        outcome["metric"]: outcome["change"]
        for outcome in treatment["outcomes"]
        if outcome["change"] is not None
    }
    manifest = {
        "artifact": "anarres_snowball_one_hour_sft_replay_v1",
        "status": "retrospective development replay; not a prospective result",
        "source": {"path": SOURCE.name, "sha256": digest(SOURCE), **source["source"]},
        "summary": {
            "trained_interventions": len(input_rows),
            "nested_targets": 4,
            "training_replicates_per_candidate": 1,
            "target_specific_pairwise_labels": 4,
            "treatment_change_pp": treatment_changes,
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
                "one row is one trained intervention; targets and evaluation repeats remain nested"
            ),
            "leakage": "candidate outcomes and realized costs are stored only in protected labels",
            **source["boundaries"],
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
            raise SystemExit("stale one-hour SFT replay: " + ", ".join(map(str, stale)))
        return
    for path, content in expected.items():
        path.write_bytes(content)


if __name__ == "__main__":
    main()
