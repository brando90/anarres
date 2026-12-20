#!/usr/bin/env python3
"""Build blinded, matched customer-support preference comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

STUDY_ID = "customer_support_environment_utility_v1"
SEED = "customer-support-preference-development-v1"
CHOICES = ("left", "tie", "right", "unresolved")


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_path(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def render_conversation(conversation: list[dict]) -> list[dict[str, str]]:
    rendered = []
    for turn in conversation:
        if not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"}:
            continue
        content = turn.get("content")
        if isinstance(content, str) and content.strip():
            rendered.append({"role": turn["role"], "content": content.strip()})
    if not rendered:
        raise ValueError("trajectory has no renderable user-agent conversation")
    return rendered


def read_trajectory(path: Path) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    required = ("task_id", "task_completion_pass", "conversation")
    if any(name not in record for name in required):
        return None
    outcome = record["task_completion_pass"]
    if outcome not in (0, 1, False, True):
        raise ValueError(f"{path}: task_completion_pass must be binary")
    task_id = str(record["task_id"]).strip()
    if not task_id:
        raise ValueError(f"{path}: task_id must be non-empty")
    return {
        "task_id": task_id,
        "task_summary": str(record.get("task_summary", "")).strip(),
        "task_completion_pass": int(outcome),
        "conversation": render_conversation(record["conversation"]),
        "state_diff": record.get("state_diff", {}),
        "agent_model": record.get("agent_model"),
        "source_path": path,
        "source_sha256": digest_path(path),
    }


def discover_trajectories(roots: list[Path]) -> list[dict]:
    records = []
    identities = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"trajectory root does not exist: {root}")
        for path in sorted(root.rglob("*.json")):
            if path.name.endswith(".failure.json"):
                continue
            record = read_trajectory(path)
            if record is None:
                continue
            identity = (record["task_id"], record["source_sha256"])
            if identity in identities:
                continue
            identities.add(identity)
            records.append(record)
    return records


def validate_measurement_plan(path: Path, records: list[dict]) -> dict:
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid measurement plan: {path}") from error
    if plan.get("status") != "STARTING_AGENT_MEASUREMENT_FROZEN__TRAIN_SIDE_ONLY":
        raise ValueError("measurement plan is not a frozen train-side plan")
    if plan.get("held_out_tasks_accessed") != 0:
        raise ValueError("measurement plan reports held-out task access")
    source_revision = str(plan.get("source_revision", "")).strip()
    if len(source_revision) != 40:
        raise ValueError("measurement plan source revision is missing")
    planned_tasks = {
        str(task_id) for batch in plan.get("batches", []) for task_id in batch.get("task_ids", [])
    }
    if not planned_tasks:
        raise ValueError("measurement plan has no training-task membership")
    planned_agent = plan.get("agent_model")
    if not isinstance(planned_agent, dict) or not planned_agent.get("model_name"):
        raise ValueError("measurement plan has no agent identity")
    for record in records:
        if record["task_id"] not in planned_tasks:
            raise ValueError(f"trajectory task {record['task_id']} is outside the frozen plan")
        if record["agent_model"] != planned_agent:
            raise ValueError("trajectory agent identity does not match the frozen plan")
    return {
        "sha256": digest_path(path),
        "source_revision": source_revision,
        "agent_model": planned_agent,
        "simulator": plan.get("simulator"),
        "judge": plan.get("judge"),
    }


def pair_key(left: dict, right: dict, stratum: str) -> str:
    hashes = sorted((left["source_sha256"], right["source_sha256"]))
    payload = "|".join((SEED, left["task_id"], stratum, *hashes))
    return hashlib.sha256(payload.encode()).hexdigest()


def select_pairs(records: list[dict], max_pairs_per_task_and_stratum: int = 1) -> list[dict]:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_task[record["task_id"]].append(record)
    selected = []
    for task_id, task_records in sorted(by_task.items()):
        candidates: dict[str, list[tuple[str, dict, dict]]] = defaultdict(list)
        for index, first in enumerate(task_records):
            for second in task_records[index + 1 :]:
                candidate_first, candidate_second = sorted(
                    (first, second), key=lambda row: row["source_sha256"]
                )
                stratum = (
                    "matched_completion"
                    if candidate_first["task_completion_pass"]
                    == candidate_second["task_completion_pass"]
                    else "completion_contrast"
                )
                candidates[stratum].append(
                    (
                        pair_key(candidate_first, candidate_second, stratum),
                        candidate_first,
                        candidate_second,
                    )
                )
        for stratum in ("matched_completion", "completion_contrast"):
            for key, first, second in sorted(candidates[stratum])[:max_pairs_per_task_and_stratum]:
                left, right = (first, second) if int(key[:2], 16) % 2 == 0 else (second, first)
                selected.append(
                    {
                        "pair_id": key,
                        "task_id": task_id,
                        "stratum": stratum,
                        "left": left,
                        "right": right,
                    }
                )
    return sorted(selected, key=lambda row: row["pair_id"])


def render_pair(record: dict) -> dict:
    def side(value: dict) -> dict:
        return {
            "conversation": value["conversation"],
            "observed_state_changes": value["state_diff"],
        }

    task_summary = record["left"]["task_summary"] or record["right"]["task_summary"]
    return {
        "pair_id": record["pair_id"],
        "support_scenario": task_summary,
        "left": side(record["left"]),
        "right": side(record["right"]),
        "annotation": {
            "overall_customer_preference": None,
            "preference_strength": None,
            "diagnostic_reasons": [],
            "primary_reason": None,
            "evidence": None,
            "confidence": None,
        },
        "allowed_overall_choices": list(CHOICES),
    }


def add_order_reversals(pairs: list[dict], fraction: float) -> list[dict]:
    if not 0 <= fraction <= 1:
        raise ValueError("order-reversal fraction must lie in [0, 1]")
    if not pairs or fraction == 0:
        return [dict(pair, repeat_of_pair_id=None) for pair in pairs]
    repeat_count = min(len(pairs), max(1, math.ceil(len(pairs) * fraction)))
    ranked = sorted(
        pairs,
        key=lambda pair: hashlib.sha256(
            f"{SEED}|order-reversal|{pair['pair_id']}".encode()
        ).hexdigest(),
    )
    presentations = [dict(pair, repeat_of_pair_id=None) for pair in pairs]
    for pair in ranked[:repeat_count]:
        presentation_id = hashlib.sha256(
            f"{SEED}|reversed-presentation|{pair['pair_id']}".encode()
        ).hexdigest()
        presentations.append(
            {
                **pair,
                "pair_id": presentation_id,
                "left": pair["right"],
                "right": pair["left"],
                "repeat_of_pair_id": pair["pair_id"],
            }
        )
    return sorted(
        presentations,
        key=lambda pair: hashlib.sha256(
            f"{SEED}|presentation-order|{pair['pair_id']}".encode()
        ).hexdigest(),
    )


def build(
    roots: list[Path],
    max_pairs_per_task_and_stratum: int = 1,
    measurement_plan: Path | None = None,
    order_reversal_fraction: float = 0.1,
) -> tuple[dict, dict]:
    records = discover_trajectories(roots)
    plan_identity = (
        validate_measurement_plan(measurement_plan, records)
        if measurement_plan is not None
        else None
    )
    source_pairs = select_pairs(records, max_pairs_per_task_and_stratum)
    pairs = add_order_reversals(source_pairs, order_reversal_fraction)
    panel = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "panel_id": SEED,
        "status": "BLINDED_DEVELOPMENT_PREFERENCE_PANEL__UNANNOTATED",
        "pairs": [render_pair(pair) for pair in pairs],
    }
    manifest = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "panel_id": SEED,
        "status": "DEVELOPMENT_PANEL_MANIFEST__OUTCOME_LABELS_HIDDEN_FROM_REVIEWERS",
        "selection": {
            "rule": "sha256 within task and completion stratum",
            "max_pairs_per_task_and_stratum": max_pairs_per_task_and_stratum,
            "benchmark_ux_scores_used": False,
            "order_reversal_fraction": order_reversal_fraction,
            "order_reversal_rule": (
                "sha256 subset with sides swapped and presentations re-interleaved"
            ),
        },
        "measurement_plan": plan_identity,
        "summary": {
            "trajectories": len(records),
            "tasks": len({record["task_id"] for record in records}),
            "pairs": len(pairs),
            "source_pairs": len(source_pairs),
            "order_reversal_pairs": sum(pair["repeat_of_pair_id"] is not None for pair in pairs),
            "matched_completion_pairs": sum(
                pair["stratum"] == "matched_completion" for pair in source_pairs
            ),
            "completion_contrast_pairs": sum(
                pair["stratum"] == "completion_contrast" for pair in source_pairs
            ),
        },
        "pairs": [
            {
                "pair_id": pair["pair_id"],
                "task_id": pair["task_id"],
                "stratum": pair["stratum"],
                "repeat_of_pair_id": pair["repeat_of_pair_id"],
                "left": {
                    "trajectory_sha256": pair["left"]["source_sha256"],
                    "task_completion_pass": pair["left"]["task_completion_pass"],
                },
                "right": {
                    "trajectory_sha256": pair["right"]["source_sha256"],
                    "task_completion_pass": pair["right"]["task_completion_pass"],
                },
            }
            for pair in pairs
        ],
        "blinded_panel_sha256": digest_bytes(canonical_json(panel).encode()),
    }
    return panel, manifest


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory_roots", type=Path, nargs="+")
    parser.add_argument("--panel-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--measurement-plan", type=Path, required=True)
    parser.add_argument("--max-pairs-per-task-and-stratum", type=int, default=1)
    parser.add_argument("--order-reversal-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if args.max_pairs_per_task_and_stratum < 1:
        raise SystemExit("--max-pairs-per-task-and-stratum must be positive")
    if not 0 <= args.order_reversal_fraction <= 1:
        raise SystemExit("--order-reversal-fraction must lie in [0, 1]")
    panel, manifest = build(
        args.trajectory_roots,
        args.max_pairs_per_task_and_stratum,
        measurement_plan=args.measurement_plan,
        order_reversal_fraction=args.order_reversal_fraction,
    )
    if not panel["pairs"]:
        raise SystemExit("no matched within-task trajectory pairs were available")
    write_json(args.panel_output, panel)
    write_json(args.manifest_output, manifest)
    print(json.dumps(manifest["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
