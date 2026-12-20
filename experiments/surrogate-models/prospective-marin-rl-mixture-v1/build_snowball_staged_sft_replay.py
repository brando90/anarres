#!/usr/bin/env python3
"""Build a leakage-safe replay of Marin's public staged Snowball SFT trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SNOWBALL_STAGED_SFT_SOURCE.json"
INPUTS = HERE / "SNOWBALL_STAGED_SFT_INPUTS.jsonl"
LABELS = HERE / "SNOWBALL_STAGED_SFT_PROTECTED_LABELS.jsonl"
MANIFEST = HERE / "SNOWBALL_STAGED_SFT_REPLAY.json"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def record_key(transition_id: str) -> str:
    raw = f"marin:snowball:staged-sft:{transition_id}".encode()
    return "transition-" + digest_bytes(raw)[:24]


def build() -> dict[Path, bytes]:
    source = json.loads(SOURCE.read_text())
    shared = source["shared_contract"]
    checkpoints = source["checkpoints"]
    transitions = source["transitions"]
    targets = set(shared["targets"])
    if shared["independent_unit"] != "trained stage transition":
        raise ValueError("the replay unit must remain the trained stage transition")
    if len(transitions) != 3:
        raise ValueError("the released trajectory must contain three transitions")
    for checkpoint_id, checkpoint in checkpoints.items():
        if set(checkpoint["metrics"]) != targets:
            raise ValueError(f"target mismatch for {checkpoint_id}")

    input_rows = []
    label_rows = []
    for position, transition in enumerate(transitions, start=1):
        parent = checkpoints[transition["parent"]]
        result = checkpoints[transition["result"]]
        key = record_key(transition["transition_id"])
        input_rows.append(
            {
                "record_key": key,
                "partition": {
                    "study": "marin_snowball_staged_sft",
                    "trajectory": "snowball_5p7t_cold_start",
                    "transition_position": position,
                    "model_family": shared["model_family"],
                },
                "prediction_time": {
                    "starting_checkpoint": parent["checkpoint"],
                    "starting_policy_measurements": parent["metrics"],
                    "candidate_environment": transition["prediction_time"],
                    "shared_training_contract": {
                        "model": shared["model"],
                        "global_batch_sequences": shared["global_batch_sequences"],
                        "sequence_length_tokens": shared["sequence_length_tokens"],
                        "accelerator": shared["accelerator"],
                        "accelerators": shared["accelerators"],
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
                    "environment": transition["prediction_time"]["environment"],
                    "decision_context": (
                        "predict the next capability vector in a staged SFT trajectory"
                    ),
                },
            }
        )
        outcomes = []
        for target in sorted(targets):
            baseline = parent["metrics"][target]
            candidate = result["metrics"][target]
            outcomes.append(
                {
                    "metric": target,
                    "higher_is_better": True,
                    "baseline_mean": baseline,
                    "candidate_mean": candidate,
                    "change": round(candidate - baseline, 10),
                }
            )
        label_rows.append(
            {
                "record_key": key,
                "provenance": {
                    "result_checkpoint": result["checkpoint"],
                    "issue_url": source["source"]["issue_url"],
                    "issue_body_sha256": source["source"]["issue_body_sha256"],
                    "score_gist_revision": source["source"]["score_gist_revision"],
                    "score_file_sha256": source["source"]["score_file_sha256"],
                },
                "training_outcomes": transition["protected_training_outcomes"],
                "outcomes": outcomes,
            }
        )

    inputs = ("\n".join(canonical(row) for row in input_rows) + "\n").encode()
    labels = ("\n".join(canonical(row) for row in label_rows) + "\n").encode()
    changes = [outcome["change"] for row in label_rows for outcome in row["outcomes"]]
    manifest = {
        "artifact": "anarres_snowball_staged_sft_replay_v1",
        "status": "retrospective development replay; not a prospective result",
        "source": {"path": SOURCE.name, "sha256": digest(SOURCE), **source["source"]},
        "summary": {
            "trained_transitions": len(input_rows),
            "nested_capability_targets": len(targets),
            "target_specific_change_labels": len(changes),
            "observed_target_gains": sum(change > 0 for change in changes),
            "observed_target_regressions": sum(change < 0 for change in changes),
            "exact_ties": sum(change == 0 for change in changes),
            "total_planned_training_flops": sum(
                row["prediction_time"]["planned_training_flops"] for row in transitions
            ),
            "total_training_loop_h100_hours": sum(
                row["protected_training_outcomes"]["training_loop_h100_hours"]
                for row in transitions
            ),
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
                "one row is one trained transition; targets and benchmark items remain nested"
            ),
            "leakage": (
                "result checkpoints, realized runtime, and post-stage outcomes are stored "
                "only in protected labels"
            ),
            "comparison": source["boundaries"]["comparison"],
            "evaluation": source["boundaries"]["evaluation"],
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
            raise SystemExit("stale staged SFT replay: " + ", ".join(map(str, stale)))
        return
    for path, content in expected.items():
        path.write_bytes(content)


if __name__ == "__main__":
    main()
