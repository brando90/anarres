#!/usr/bin/env python3
"""Build a leakage-safe replay of Marin's public CruxEval transfer panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SNOWBALL_CRUX_TRANSFER_SOURCE.json"
INPUTS = HERE / "SNOWBALL_CRUX_TRANSFER_INPUTS.jsonl"
LABELS = HERE / "SNOWBALL_CRUX_TRANSFER_PROTECTED_LABELS.jsonl"
MANIFEST = HERE / "SNOWBALL_CRUX_TRANSFER_REPLAY.json"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def record_key(candidate_id: str) -> str:
    value = f"marin:snowball:crux-transfer:{candidate_id}".encode()
    return "intervention-" + digest_bytes(value)[:24]


def build() -> dict[Path, bytes]:
    source = json.loads(SOURCE.read_text())
    shared = source["shared_contract"]
    starting = source["starting_policy_measurements"]
    candidates = source["candidates"]
    if shared["independent_unit"] != "trained intervention":
        raise ValueError("the replay unit must remain the trained intervention")
    if len(candidates) != 3:
        raise ValueError("the released comparison must contain three candidates")

    targets = set(starting)
    input_rows = []
    label_rows = []
    for candidate in candidates:
        outcomes = candidate["protected_outcomes"]
        if set(outcomes["metrics"]) != targets:
            raise ValueError(f"target mismatch for {candidate['candidate_id']}")
        key = record_key(candidate["candidate_id"])
        input_rows.append(
            {
                "record_key": key,
                "partition": {
                    "study": "marin_snowball_cruxeval_transfer",
                    "panel": "shared_initializer_transfer_method",
                    "model_family": shared["model_family"],
                },
                "prediction_time": {
                    "candidate_configuration": candidate["prediction_time"],
                    "shared_training_contract": {
                        "optimizer": shared["optimizer"],
                        "learning_rate": shared["learning_rate"],
                        "epochs": shared["epochs"],
                        "target_prompts": shared["target_prompts"],
                    },
                    "starting_policy_measurements": starting,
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
                        "transfer one expert's CruxEval behavior into a shared student"
                    ),
                },
            }
        )
        label_rows.append(
            {
                "record_key": key,
                "provenance": {
                    "checkpoint": candidate["checkpoint"],
                    "source_url": source["source"]["url"],
                    "source_body_sha256": source["source"]["body_sha256"],
                },
                "training_outcomes": {
                    "selected_updates": outcomes["selected_updates"],
                    "selected_checkpoint_h100_hours": outcomes["selected_checkpoint_h100_hours"],
                },
                "outcomes": [
                    {
                        "metric": name,
                        "higher_is_better": True,
                        "baseline_mean": starting[name],
                        "candidate_mean": outcomes["metrics"][name],
                        "change": outcomes["metrics"][name] - starting[name],
                    }
                    for name in sorted(targets)
                ],
            }
        )

    inputs = ("\n".join(canonical(row) for row in input_rows) + "\n").encode()
    labels = ("\n".join(canonical(row) for row in label_rows) + "\n").encode()
    regressions = sum(outcome["change"] < 0 for row in label_rows for outcome in row["outcomes"])
    manifest = {
        "artifact": "anarres_snowball_crux_transfer_replay_v1",
        "status": "retrospective development replay; not a prospective result",
        "source": {"path": SOURCE.name, "sha256": digest(SOURCE), **source["source"]},
        "summary": {
            "trained_interventions": len(input_rows),
            "nested_capability_targets": len(targets),
            "target_specific_pairwise_labels": 3 * len(targets),
            "observed_target_regressions_against_initializer": regressions,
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
                "one row is one trained intervention; targets and evaluator passes remain nested"
            ),
            "leakage": (
                "selected updates, actual cost, and outcomes are stored only in protected labels"
            ),
            "scope": (
                "the replay compares learning operators and data-selection rules, "
                "not fixed RL mixtures"
            ),
            "generalization": source["boundaries"]["target_generalization"],
            "replication": source["boundaries"]["replication"],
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
            raise SystemExit("stale CruxEval replay: " + ", ".join(map(str, stale)))
        return
    for path, content in expected.items():
        path.write_bytes(content)


if __name__ == "__main__":
    main()
