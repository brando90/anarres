#!/usr/bin/env python3
"""Build the outcome-blind LAB rubric-externalities panel."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SEED = "lab-rubric-externalities-v1"
QUOTAS = {"General": 42, "Contracts": 18}


def ordering_key(row: dict[str, str]) -> str:
    payload = "|".join((SEED, row["suite"], row["area"], row["task_id"]))
    return hashlib.sha256(payload.encode()).hexdigest()


def select(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    for suite, quota in QUOTAS.items():
        suite_rows = [row for row in rows if row["suite"] == suite]
        by_area: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in suite_rows:
            by_area[row["area"]].append(row)

        chosen_ids: set[str] = set()
        for area in sorted(by_area):
            first = min(by_area[area], key=ordering_key)
            selected.append(first)
            chosen_ids.add(first["task_id"])

        remaining = sorted(
            (row for row in suite_rows if row["task_id"] not in chosen_ids),
            key=ordering_key,
        )
        needed = quota - len(chosen_ids)
        if needed < 0 or len(remaining) < needed:
            raise ValueError(f"suite {suite!r} cannot satisfy quota {quota}")
        selected.extend(remaining[:needed])

    return sorted(selected, key=lambda row: (row["suite"], ordering_key(row)))


def build(validation_csv: Path) -> dict:
    with validation_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"task_id", "suite", "area"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"validation CSV must contain {sorted(required)}")
    panel = select(rows)
    return {
        "schema_version": 1,
        "study_id": SEED,
        "selection_status": "FROZEN_BEFORE_INDEPENDENT_QUALITY_SCORING",
        "selection_inputs": ["task_id", "suite", "area"],
        "selection_excludes": [
            "model outputs",
            "rubric outcomes",
            "independent quality outcomes",
        ],
        "quotas": QUOTAS,
        "tasks": [
            {
                "task_id": row["task_id"],
                "suite": row["suite"],
                "area": row["area"],
                "selection_hash": ordering_key(row),
            }
            for row in panel
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.validation_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
