#!/usr/bin/env python3
"""Qualify released A-B-D annotations and add prefix-safe functional features."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

GROUPS = (
    "Grounding",
    "Retrieval",
    "Reasoning",
    "Planning",
    "Evaluate",
    "Deciding",
    "Executing",
    "Reflection",
    "Learning",
    "Memory",
)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prefix_records(path: Path) -> dict[str, dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {record["trajectory_id"]: record for record in records}


def annotation_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid annotation JSON at line {line_number}") from error


def qualify(
    prefixes_path: Path,
    annotations_path: Path,
    turns_path: Path,
    revision: str,
) -> dict[str, Any]:
    import pyarrow.parquet as parquet

    prefixes = prefix_records(prefixes_path)
    landmark = {record["landmark_step"] for record in prefixes.values()}
    if len(landmark) != 1:
        raise ValueError("prefix records must use one landmark")
    landmark_step = landmark.pop()
    expected_keys = {
        (trajectory_id, step_index)
        for trajectory_id in prefixes
        for step_index in range(landmark_step)
    }

    turn_keys = set()
    for batch in parquet.ParquetFile(turns_path).iter_batches(
        batch_size=4096, columns=["trajectory_id", "step_index"]
    ):
        for row in batch.to_pylist():
            key = (row["trajectory_id"], int(row["step_index"]))
            if key in expected_keys:
                turn_keys.add(key)

    annotation_keys = set()
    invalid_groups: Counter[str] = Counter()
    invalid_span_records = 0
    duplicate_keys = 0
    annotated_span_count = 0
    for row in annotation_rows(annotations_path):
        key = (row.get("trajectory_id"), row.get("step_index"))
        if key not in expected_keys:
            continue
        if key in annotation_keys:
            duplicate_keys += 1
            continue
        annotation_keys.add(key)
        spans = row.get("spans")
        if not isinstance(spans, list) or len(spans) > 3:
            invalid_span_records += 1
            continue
        for span in spans:
            group = span.get("grp") if isinstance(span, dict) else None
            if group not in GROUPS:
                invalid_groups[str(group)] += 1
            else:
                annotated_span_count += 1

    missing_turns = expected_keys - turn_keys
    missing_annotations = expected_keys - annotation_keys
    extra_annotations = annotation_keys - turn_keys
    passed = not (
        missing_turns
        or missing_annotations
        or extra_annotations
        or invalid_groups
        or invalid_span_records
        or duplicate_keys
    )
    return {
        "schema_version": 1,
        "study_id": "agent_trace_behavior_environment_prediction_v1",
        "evidence_tier": "annotation_source_qualification",
        "source_id": "wild_trajectory_annotations",
        "source_revision": revision,
        "landmark_step": landmark_step,
        "trajectory_count": len(prefixes),
        "expected_step_count": len(expected_keys),
        "turn_step_count": len(turn_keys),
        "annotation_step_count": len(annotation_keys),
        "annotated_span_count": annotated_span_count,
        "missing_turn_step_count": len(missing_turns),
        "missing_annotation_step_count": len(missing_annotations),
        "annotation_without_turn_count": len(extra_annotations),
        "duplicate_annotation_key_count": duplicate_keys,
        "invalid_span_record_count": invalid_span_records,
        "invalid_groups": dict(sorted(invalid_groups.items())),
        "files": [
            {
                "name": annotations_path.name,
                "sha256": file_digest(annotations_path),
                "size_bytes": annotations_path.stat().st_size,
            },
            {
                "name": turns_path.name,
                "sha256": file_digest(turns_path),
                "size_bytes": turns_path.stat().st_size,
            },
        ],
        "qualification_passed": passed,
        "claim_boundary": (
            "Qualification establishes complete prefix-safe joins to the released functional "
            "annotations. It does not establish predictive value or annotation correctness."
        ),
    }


def normalized_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    return entropy / math.log2(len(GROUPS))


def functional_features(step_groups: list[list[str]]) -> dict[str, float]:
    counts = Counter(group for groups in step_groups for group in groups)
    span_count = sum(counts.values())
    features = {
        f"abd_group_rate:{group}": counts[group] / span_count if span_count else 0.0
        for group in GROUPS
    }
    features["abd_span_density"] = span_count / len(step_groups) if step_groups else 0.0
    features["abd_group_entropy"] = normalized_entropy(counts)

    coded = [set(groups) for groups in step_groups if groups]
    transitions = list(zip(coded, coded[1:], strict=False))
    current_counts = Counter(group for current, _ in transitions for group in current)
    transition_counts = Counter(
        (before, after)
        for current, following in transitions
        for before in current
        for after in following
    )
    for before in GROUPS:
        for after in GROUPS:
            features[f"abd_transition:{before}>{after}"] = (
                transition_counts[(before, after)] / current_counts[before]
                if current_counts[before]
                else 0.0
            )
    denominator = sum(current_counts.values())
    features["abd_self_loop_rate"] = (
        sum(len(current & following) for current, following in transitions) / denominator
        if denominator
        else 0.0
    )
    features["abd_step_jaccard"] = (
        sum(
            len(current & following) / len(current | following)
            for current, following in transitions
        )
        / len(transitions)
        if transitions
        else 0.0
    )
    return features


def enrich(prefixes_path: Path, annotations_path: Path) -> list[dict[str, Any]]:
    records = prefix_records(prefixes_path)
    landmark = {record["landmark_step"] for record in records.values()}
    if len(landmark) != 1:
        raise ValueError("prefix records must use one landmark")
    landmark_step = landmark.pop()
    groups_by_trajectory = {
        trajectory_id: [[] for _ in range(landmark_step)] for trajectory_id in records
    }
    expected_keys = {
        (trajectory_id, step_index)
        for trajectory_id in records
        for step_index in range(landmark_step)
    }
    seen_keys = set()
    for row in annotation_rows(annotations_path):
        trajectory_id = row.get("trajectory_id")
        step_index = row.get("step_index")
        if trajectory_id not in records or not isinstance(step_index, int):
            continue
        if not 0 <= step_index < landmark_step:
            continue
        key = (trajectory_id, step_index)
        if key in seen_keys:
            raise ValueError(f"duplicate annotation key: {trajectory_id} step {step_index}")
        seen_keys.add(key)
        spans = row.get("spans")
        if not isinstance(spans, list) or len(spans) > 3:
            raise ValueError(f"invalid spans: {trajectory_id} step {step_index}")
        invalid_groups = [
            span.get("grp")
            for span in spans
            if not isinstance(span, dict) or span.get("grp") not in GROUPS
        ]
        if invalid_groups:
            raise ValueError(
                f"invalid behavior groups: {trajectory_id} step {step_index}: {invalid_groups}"
            )
        groups_by_trajectory[trajectory_id][step_index] = [span["grp"] for span in spans]

    missing = expected_keys - seen_keys
    if missing:
        raise ValueError(f"missing {len(missing)} prefix annotation steps")

    enriched = []
    for trajectory_id, record in records.items():
        record["features"].update(functional_features(groups_by_trajectory[trajectory_id]))
        enriched.append(record)
    return enriched


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    qualification = subparsers.add_parser("qualify")
    qualification.add_argument("--prefixes", required=True, type=Path)
    qualification.add_argument("--annotations", required=True, type=Path)
    qualification.add_argument("--turns", required=True, type=Path)
    qualification.add_argument("--source-revision", required=True)
    qualification.add_argument("--output", required=True, type=Path)

    enrichment = subparsers.add_parser("enrich")
    enrichment.add_argument("--prefixes", required=True, type=Path)
    enrichment.add_argument("--annotations", required=True, type=Path)
    enrichment.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "qualify":
        write_json(
            args.output,
            qualify(
                args.prefixes,
                args.annotations,
                args.turns,
                args.source_revision,
            ),
        )
    else:
        records = enrich(args.prefixes, args.annotations)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
