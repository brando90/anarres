#!/usr/bin/env python3
"""Audit a public intervention panel for an incremental trace-feature test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXPECTED_EVAL_SHA256 = "dee3ff29188c3d908009d045ae22d7769f0698fe413c11873fdbbd5c43f6a92e"
REQUIRED_FIELDS = {
    "cap_tokens",
    "optimizer_step",
    "prompt_sha256",
    "agent",
    "record_id",
    "stop_reason",
    "output_tokens",
    "verifier_status",
    "verifier_passed",
    "outcome_reward",
    "loop_span_count",
}


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_FIELDS - fields
        if missing:
            raise ValueError(f"evaluation CSV is missing fields: {sorted(missing)}")
        return list(reader)


def fraction(numerator: int, denominator: int) -> float:
    if denominator == 0:
        raise ValueError("cannot compute a fraction for an empty candidate")
    return numerator / denominator


def aggregate_step_zero(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["optimizer_step"] == "0":
            grouped[int(row["cap_tokens"])].append(row)

    records = []
    for cap_tokens, candidate_rows in sorted(grouped.items()):
        record_ids = [row["record_id"] for row in candidate_rows]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError(f"duplicate record identifier for cap {cap_tokens}")

        prompts = [row["prompt_sha256"] for row in candidate_rows]
        output_tokens = [int(float(row["output_tokens"])) for row in candidate_rows]
        loop_counts = [int(float(row["loop_span_count"] or 0)) for row in candidate_rows]
        stops = Counter(row["stop_reason"] for row in candidate_rows)
        verifier_states = Counter(row["verifier_status"] for row in candidate_rows)
        verified = sum(row["verifier_passed"] == "True" for row in candidate_rows)
        positive = sum(float(row["outcome_reward"] or 0) > 0 for row in candidate_rows)
        records.append(
            {
                "cap_tokens": cap_tokens,
                "records": len(candidate_rows),
                "unique_prompts": len(set(prompts)),
                "existing_measurements": {
                    "mean_output_tokens": sum(output_tokens) / len(output_tokens),
                    "length_stop_fraction": fraction(stops["length"], len(candidate_rows)),
                    "verifier_pass_fraction": fraction(verified, len(candidate_rows)),
                    "positive_outcome_fraction": fraction(positive, len(candidate_rows)),
                    "stop_reasons": dict(sorted(stops.items())),
                    "verifier_states": dict(sorted(verifier_states.items())),
                },
                "additional_public_trace_measurements": {
                    "loop_span_count_mean": sum(loop_counts) / len(loop_counts),
                    "loop_span_positive_fraction": fraction(
                        sum(count > 0 for count in loop_counts), len(loop_counts)
                    ),
                    "loop_span_count_max": max(loop_counts),
                },
            }
        )
    if len(records) != 3:
        raise ValueError(f"expected three candidates, found {len(records)}")
    return records


def audit(eval_path: Path, selector_path: Path) -> dict[str, Any]:
    eval_sha256 = file_digest(eval_path)
    if eval_sha256 != EXPECTED_EVAL_SHA256:
        raise ValueError(f"evaluation CSV digest mismatch: {eval_sha256} != {EXPECTED_EVAL_SHA256}")

    selector = json.loads(selector_path.read_text(encoding="utf-8"))
    candidates = aggregate_step_zero(read_rows(eval_path))
    loop_prevalence = [
        candidate["additional_public_trace_measurements"]["loop_span_positive_fraction"]
        for candidate in candidates
    ]
    public_trace_feature_varies = len(set(loop_prevalence)) > 1
    public_trace_feature_is_dense = sum(loop_prevalence) / len(loop_prevalence) >= 0.05

    return {
        "schema_version": 1,
        "study_id": "agent_trace_behavior_environment_prediction_v1",
        "evidence_tier": "retrospective_environment_bridge_audit",
        "panel": "marin_snowball_turn_budget_sweep",
        "source": {
            "repository": "open-athena/snowball-broad-domain-rlvr-campaign-2026",
            "revision": "c22eef310b64971e84a759c68cff75ff6136839d",
            "evaluation_path": "turn-budget-sweep/publication/eval_records.csv",
            "evaluation_sha256": eval_sha256,
            "selector_audit_sha256": file_digest(selector_path),
        },
        "independent_training_decisions": 1,
        "trained_candidates": len(candidates),
        "candidates": candidates,
        "outcome_summary": {
            "observed_best_cap_tokens": selector["selectors"][0]["observed_best_cap_tokens"],
            "decision_rule": selector["decision_rule"],
        },
        "incremental_trace_test": {
            "existing_public_measurements": [
                "response length",
                "termination state",
                "verifier state",
                "starting-policy outcome",
            ],
            "additional_public_trace_fields": ["loop span count"],
            "loop_feature_varies_across_candidates": public_trace_feature_varies,
            "loop_feature_is_dense": public_trace_feature_is_dense,
            "raw_response_text_public": False,
            "tool_event_sequence_public": False,
            "qualified": False,
            "reason": (
                "The only additional public trace field is nonzero for one of 299 "
                "step-zero records. The full response archives require Marin credentials, "
                "and one training decision cannot support a complete-intervention holdout."
            ),
        },
        "next_evidence_required": [
            "candidate-specific prediction-time traces with response or tool-event content",
            "at least one development training decision and one untouched training decision",
            "a frozen baseline-versus-trace ablation before the untouched outcomes open",
            "candidate ordering, allocation regret, localized regression, abstention, and cost",
        ],
        "claim_boundary": (
            "This audit identifies a concrete public-data gap. It does not test whether trace "
            "measurements improve environment selection and does not validate a trace-aware "
            "surrogate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-records", required=True, type=Path)
    parser.add_argument("--selector-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.eval_records, args.selector_audit)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
