#!/usr/bin/env python3
"""Build the frozen expert-review subset from eligible panel tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SEED = "lab-rubric-externalities-human-v1"
QUOTAS = {"General": 14, "Contracts": 6}


def ordering_key(row: dict[str, str]) -> str:
    payload = "|".join((SEED, row["suite"], row["area"], row["task_id"]))
    return hashlib.sha256(payload.encode()).hexdigest()


def build(panel_path: Path, eligibility_path: Path) -> dict:
    panel = json.loads(panel_path.read_text())
    eligibility = json.loads(eligibility_path.read_text())
    eligible = {row["task_id"] for row in eligibility["tasks"] if row["primary_axis_eligible"]}
    rows = [row for row in panel["tasks"] if row["task_id"] in eligible]
    selected = []
    for suite, quota in QUOTAS.items():
        suite_rows = [row for row in rows if row["suite"] == suite]
        by_area = defaultdict(list)
        for row in suite_rows:
            by_area[row["area"]].append(row)
        area_first = [min(values, key=ordering_key) for values in by_area.values()]
        area_first.sort(key=ordering_key)
        suite_selected = area_first[:quota]
        chosen = {row["task_id"] for row in suite_selected}
        if len(suite_selected) < quota:
            remaining = sorted(
                (row for row in suite_rows if row["task_id"] not in chosen),
                key=ordering_key,
            )
            suite_selected.extend(remaining[: quota - len(suite_selected)])
        if len(suite_selected) != quota:
            raise ValueError(f"suite {suite!r} cannot satisfy quota {quota}")
        selected.extend(suite_selected)

    selected.sort(key=lambda row: (row["suite"], ordering_key(row)))
    return {
        "schema_version": 1,
        "study_id": SEED,
        "status": "FROZEN_BEFORE_HUMAN_REVIEW",
        "comparison": "start_vs_step_70",
        "quotas": QUOTAS,
        "tasks": [
            {
                "task_id": row["task_id"],
                "suite": row["suite"],
                "area": row["area"],
                "selection_hash": ordering_key(row),
            }
            for row in selected
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.panel, args.eligibility)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
