#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate and score two blinded reviews of the public Mochi loop audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

LABELS = frozenset({"genuine_stall", "legitimate_poll", "conversion_artifact", "unclear"})


def _read(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value, hashlib.sha256(data).hexdigest()


def _labels(path: Path, expected_ids: set[str], review_sha256: str) -> tuple[str, dict[str, str]]:
    document, _ = _read(path)
    if document.get("review_sha256") != review_sha256:
        raise ValueError(f"{path}: review_sha256 does not match the review artifact")
    reviewer = document.get("reviewer_id")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError(f"{path}: reviewer_id must be a non-empty opaque identifier")
    records = document.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{path}: records must be an array")
    labels: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{path}: each record must be an object")
        record_id = record.get("record_id")
        label = record.get("label")
        if not isinstance(record_id, str) or record_id in labels:
            raise ValueError(f"{path}: record identifiers must be unique strings")
        if label not in LABELS:
            raise ValueError(f"{path}: invalid label for {record_id}")
        labels[record_id] = label
    missing = expected_ids - labels.keys()
    extra = labels.keys() - expected_ids
    if missing or extra:
        raise ValueError(
            f"{path}: review coverage differs (missing={len(missing)}, extra={len(extra)})"
        )
    return reviewer, labels


def _kappa(left: dict[str, str], right: dict[str, str]) -> float:
    count = len(left)
    observed = sum(left[key] == right[key] for key in left) / count
    left_counts = Counter(left.values())
    right_counts = Counter(right.values())
    expected = sum(left_counts[label] * right_counts[label] for label in LABELS) / (count * count)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def score(review_path: Path, left_path: Path, right_path: Path) -> dict[str, Any]:
    review, review_sha256 = _read(review_path)
    records = review.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("review artifact must contain a non-empty records array")
    record_ids = [record.get("record_id") for record in records if isinstance(record, dict)]
    if len(record_ids) != len(records) or any(not isinstance(value, str) for value in record_ids):
        raise ValueError("review artifact has invalid record identifiers")
    expected_ids = set(record_ids)
    if len(expected_ids) != len(record_ids):
        raise ValueError("review artifact has duplicate record identifiers")
    left_reviewer, left = _labels(left_path, expected_ids, review_sha256)
    right_reviewer, right = _labels(right_path, expected_ids, review_sha256)
    if left_reviewer == right_reviewer:
        raise ValueError("independent reviews require distinct reviewer identifiers")
    disagreements = sorted(key for key in expected_ids if left[key] != right[key])
    agreement = 1 - len(disagreements) / len(expected_ids)
    return {
        "artifact": "anarres_public_agenttrove_loop_review_score_v1",
        "claim_boundary": (
            "Agreement is measured only on the pinned ambiguous audit set; it is not detector "
            "accuracy on the complete Mochi mixture."
        ),
        "review_sha256": review_sha256,
        "records": len(expected_ids),
        "reviewers": [left_reviewer, right_reviewer],
        "label_counts": {
            left_reviewer: dict(sorted(Counter(left.values()).items())),
            right_reviewer: dict(sorted(Counter(right.values()).items())),
        },
        "exact_agreement": round(agreement, 10),
        "cohens_kappa": round(_kappa(left, right), 10),
        "disagreements": disagreements,
        "candidate_gate_passed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(args.labels) != 2:
        raise SystemExit("exactly two --labels files are required")
    result = score(args.review, args.labels[0], args.labels[1])
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
