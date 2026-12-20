#!/usr/bin/env python3
"""Record pre-scoring artifact eligibility for the frozen LAB panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_sources import CHECKPOINTS, narrative_files, task_outputs


def deliverable_files(output: Path) -> list[Path]:
    if not output.exists():
        return []
    return sorted(
        path for path in output.iterdir() if path.is_file() and path.name != "response.md"
    )


def audit(panel_path: Path, ivo_root: Path) -> dict:
    panel = json.loads(panel_path.read_text())
    outputs = {
        label: task_outputs(ivo_root, run, stage) for label, (run, stage) in CHECKPOINTS.items()
    }
    rows = []
    for panel_row in panel["tasks"]:
        task_id = panel_row["task_id"]
        checkpoints = {}
        for label, task_map in outputs.items():
            output = task_map[task_id]
            artifacts = deliverable_files(output)
            narratives = narrative_files(output)
            checkpoints[label] = {
                "artifact_bundle_present": bool(artifacts),
                "readable_narrative_present": bool(narratives),
                "readable_narrative_filenames": sorted(narratives),
            }
        narrative_sets = [
            set(checkpoints[label]["readable_narrative_filenames"]) for label in CHECKPOINTS
        ]
        rows.append(
            {
                "task_id": task_id,
                "artifact_bundle_present": [
                    label for label in CHECKPOINTS if checkpoints[label]["artifact_bundle_present"]
                ],
                "readable_narrative_present": [
                    label
                    for label in CHECKPOINTS
                    if checkpoints[label]["readable_narrative_present"]
                ],
                "readable_narrative_filenames": {
                    label: checkpoints[label]["readable_narrative_filenames"]
                    for label in CHECKPOINTS
                },
                "primary_axis_eligible": all(
                    checkpoints[label]["readable_narrative_present"] for label in CHECKPOINTS
                ),
                "strict_filename_sensitivity_eligible": bool(narrative_sets[0])
                and all(names == narrative_sets[0] for names in narrative_sets[1:]),
            }
        )

    return {
        "schema_version": 1,
        "study_id": panel["study_id"],
        "status": "FROZEN_BEFORE_INDEPENDENT_QUALITY_SCORING",
        "panel_tasks": len(rows),
        "primary_axis_tasks": sum(row["primary_axis_eligible"] for row in rows),
        "strict_filename_sensitivity_tasks": sum(
            row["strict_filename_sensitivity_eligible"] for row in rows
        ),
        "artifact_bundle_present_by_checkpoint": {
            label: sum(label in row["artifact_bundle_present"] for row in rows)
            for label in CHECKPOINTS
        },
        "tasks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--ivo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.panel, args.ivo_root)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
