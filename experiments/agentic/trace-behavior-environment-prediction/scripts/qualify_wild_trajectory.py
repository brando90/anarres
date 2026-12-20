#!/usr/bin/env python3
"""Qualify the pinned Wild-Trajectory release for cross-source prediction tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ALLOWED_LICENSES = {"Apache-2.0", "CC-BY-4.0", "CC0-1.0", "MIT"}
EXPECTED_SCHEMA = "ATIF-v1.8"


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_json(value: Any, field: str) -> Any:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a JSON string")
    return json.loads(value)


def inspect_row(row: dict[str, Any], seen_ids: set[str]) -> dict[str, Any]:
    trajectory_id = row.get("trajectory_id")
    duplicate = not isinstance(trajectory_id, str) or trajectory_id in seen_ids
    if isinstance(trajectory_id, str):
        seen_ids.add(trajectory_id)

    try:
        steps = parse_json(row.get("steps"), "steps")
        extra = parse_json(row.get("extra"), "extra")
        parse_json(row.get("final_metrics"), "final_metrics")
        wild = extra["wild"]
        source = wild["source"]
        task = wild["task"]
        outcome = wild.get("outcome") or {}
        agent = row["agent"]
        if not isinstance(steps, list):
            raise ValueError("steps must decode to a list")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {"exclusion_reason": "invalid_record", "error": str(error)}

    agent_steps = sum(
        step.get("source") == "agent"
        or ((step.get("extra") or {}).get("wild") or {}).get("kind") == "agent"
        for step in steps
        if isinstance(step, dict)
    )
    score = outcome.get("score_norm")
    valid_score = (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and 0.0 <= float(score) <= 1.0
    )
    license_name = source.get("license")
    fidelity = (source.get("fidelity") or {}).get("level")

    if row.get("schema_version") != EXPECTED_SCHEMA:
        reason = "unsupported_schema"
    elif duplicate:
        reason = "duplicate_or_missing_trajectory_id"
    elif agent_steps < 5:
        reason = "fewer_than_five_agent_steps"
    elif not valid_score:
        reason = "missing_or_invalid_outcome"
    elif license_name not in ALLOWED_LICENSES:
        reason = "license_not_admitted"
    elif fidelity != "full":
        reason = "lossy_trace"
    else:
        reason = None

    return {
        "exclusion_reason": reason,
        "source": source.get("slug"),
        "license": license_name,
        "fidelity": fidelity,
        "task_type": task.get("task_type"),
        "model": agent.get("model_name") if isinstance(agent, dict) else None,
        "harness": agent.get("name") if isinstance(agent, dict) else None,
        "score_kind": "binary" if score in (0, 1) else "continuous" if valid_score else "missing",
        "exit_status": outcome.get("exit_status"),
        "agent_step_count": agent_steps,
    }


def iter_parquet_rows(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    import pyarrow.parquet as parquet

    for path in paths:
        source = parquet.ParquetFile(path)
        for batch in source.iter_batches(batch_size=1024):
            yield from batch.to_pylist()


def qualify(paths: list[Path], source_revision: str) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    source_rows: dict[str, Counter[str]] = defaultdict(Counter)
    licenses: Counter[str] = Counter()
    fidelities: Counter[str] = Counter()
    task_types: set[str] = set()
    models: set[str] = set()
    harnesses: set[str] = set()
    sources: set[str] = set()
    admitted_task_types: set[str] = set()
    admitted_models: set[str] = set()
    admitted_harnesses: set[str] = set()
    admitted_sources: set[str] = set()
    admitted_score_kinds: Counter[str] = Counter()
    seen_ids: set[str] = set()

    for row in iter_parquet_rows(paths):
        totals["row_count"] += 1
        result = inspect_row(row, seen_ids)
        reason = result["exclusion_reason"]
        if reason:
            exclusions[reason] += 1
        else:
            totals["admitted_count"] += 1
            admitted_score_kinds[result["score_kind"]] += 1
            admitted_task_types.add(result["task_type"])
            admitted_models.add(result["model"])
            admitted_harnesses.add(result["harness"])
            admitted_sources.add(result["source"])

        if result.get("source") is not None:
            source_name = result["source"]
            sources.add(source_name)
            task_types.add(result["task_type"])
            models.add(result["model"])
            harnesses.add(result["harness"])
            licenses[str(result["license"])] += 1
            fidelities[str(result["fidelity"])] += 1
            source_rows[source_name]["rows"] += 1
            if reason is None:
                source_rows[source_name]["admitted"] += 1
                source_rows[source_name][f"admitted_score_{result['score_kind']}"] += 1
            else:
                source_rows[source_name][f"excluded_{reason}"] += 1
            if result["score_kind"] != "missing":
                source_rows[source_name]["valid_outcomes"] += 1
            source_rows[source_name][f"score_{result['score_kind']}"] += 1

    file_records = [
        {"name": path.name, "sha256": file_digest(path), "size_bytes": path.stat().st_size}
        for path in paths
    ]
    return {
        "schema_version": 1,
        "study_id": "agent_trace_behavior_environment_prediction_v1",
        "evidence_tier": "source_qualification",
        "source_id": "wild_trajectory",
        "source_revision": source_revision,
        "expected_trace_schema": EXPECTED_SCHEMA,
        "admission_rule": {
            "minimum_agent_steps": 5,
            "outcome": "numeric score_norm in [0, 1]",
            "licenses": sorted(ALLOWED_LICENSES),
            "fidelity": "full",
            "duplicate_policy": (
                "exclude every repeated trajectory identifier after its first occurrence; "
                "exclude every missing identifier"
            ),
        },
        "input_files": file_records,
        "row_count": totals["row_count"],
        "admitted_count": totals["admitted_count"],
        "excluded_count": sum(exclusions.values()),
        "exclusions": dict(sorted(exclusions.items())),
        "all_source_summary": {
            "source_count": len(sources),
            "model_count": len(models),
            "harness_count": len(harnesses),
            "task_type_count": len(task_types),
            "licenses": dict(sorted(licenses.items())),
            "fidelities": dict(sorted(fidelities.items())),
        },
        "admitted_summary": {
            "source_count": len(admitted_sources),
            "model_count": len(admitted_models),
            "harness_count": len(admitted_harnesses),
            "task_type_count": len(admitted_task_types),
            "score_kinds": dict(sorted(admitted_score_kinds.items())),
            "sources": sorted(admitted_sources),
            "task_types": sorted(admitted_task_types),
        },
        "sources": {
            name: dict(sorted(counts.items())) for name, counts in sorted(source_rows.items())
        },
        "infrastructure_boundary": (
            "Rows without a valid normalized outcome remain excluded. Exit-status strings are "
            "preserved upstream but are not uniform enough to relabel missing outcomes as task "
            "failures."
        ),
        "claim_boundary": (
            "Qualification establishes a portable, outcome-bearing cross-source panel. It does "
            "not establish trace-feature transfer or post-training effect prediction."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = qualify(sorted(args.paths), args.source_revision)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
