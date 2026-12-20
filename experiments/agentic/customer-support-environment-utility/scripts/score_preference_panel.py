#!/usr/bin/env python3
"""Score completed blinded customer-support preference reviews."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

CHOICES = ("left", "tie", "right", "unresolved")
STRENGTHS = ("slight", "clear", "strong", "not_applicable")
CONFIDENCE = ("low", "medium", "high")


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def validate_inputs(panel: dict, manifest: dict, reviews: list[dict]) -> None:
    panel_hash = digest(panel)
    if manifest.get("blinded_panel_sha256") != panel_hash:
        raise ValueError("manifest does not bind the blinded panel")
    panel_ids = [str(pair["pair_id"]) for pair in panel.get("pairs", [])]
    manifest_ids = [str(pair["pair_id"]) for pair in manifest.get("pairs", [])]
    if not panel_ids or panel_ids != manifest_ids:
        raise ValueError("panel and manifest pair order differ")
    if len(reviews) < 3:
        raise ValueError("at least three completed reviews are required")
    reviewer_codes = set()
    for review in reviews:
        code = str(review.get("reviewer_code", "")).strip()
        if not code or code in reviewer_codes:
            raise ValueError("reviewer codes must be non-empty and unique")
        reviewer_codes.add(code)
        if not str(review.get("reviewer_experience", "")).strip():
            raise ValueError(f"review {code} has no reviewer experience category")
        if review.get("status") != "completed":
            raise ValueError(f"review {code} is not complete")
        if review.get("packet_id") != panel.get("panel_id"):
            raise ValueError(f"review {code} has the wrong packet id")
        if review.get("panel_sha256") != panel_hash:
            raise ValueError(f"review {code} has the wrong panel hash")
        judgments = review.get("judgments")
        if not isinstance(judgments, list) or len(judgments) != len(panel_ids):
            raise ValueError(f"review {code} has incomplete pair coverage")
        by_id = {str(row.get("pair_id")): row for row in judgments}
        if len(by_id) != len(judgments) or set(by_id) != set(panel_ids):
            raise ValueError(f"review {code} has duplicate or unknown pair ids")
        for pair_id, row in by_id.items():
            if row.get("overall_customer_preference") not in CHOICES:
                raise ValueError(f"review {code} has an invalid choice for {pair_id}")
            if not row.get("overall_locked"):
                raise ValueError(f"review {code} did not lock preference for {pair_id}")
            if row.get("preference_strength") not in STRENGTHS:
                raise ValueError(f"review {code} has invalid preference strength for {pair_id}")
            if not str(row.get("primary_reason", "")).strip():
                raise ValueError(f"review {code} has no primary reason for {pair_id}")
            if row.get("confidence") not in CONFIDENCE:
                raise ValueError(f"review {code} has invalid confidence for {pair_id}")
            if not str(row.get("evidence", "")).strip():
                raise ValueError(f"review {code} has no evidence for {pair_id}")


def fleiss_kappa(counts: list[Counter[str]], reviewers: int) -> float | None:
    if reviewers < 2 or not counts:
        return None
    observed = sum(
        (sum(value * value for value in row.values()) - reviewers) / (reviewers * (reviewers - 1))
        for row in counts
    ) / len(counts)
    total = len(counts) * reviewers
    marginals = {choice: sum(row[choice] for row in counts) / total for choice in CHOICES}
    expected = sum(value * value for value in marginals.values())
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def reverse_choice(choice: str) -> str:
    return {"left": "right", "right": "left"}.get(choice, choice)


def assistant_words(side: dict) -> int:
    return sum(
        len(str(turn.get("content", "")).split())
        for turn in side.get("conversation", [])
        if turn.get("role") == "assistant"
    )


def score(panel: dict, manifest: dict, reviews: list[dict]) -> dict:
    validate_inputs(panel, manifest, reviews)
    panel_by_id = {str(pair["pair_id"]): pair for pair in panel["pairs"]}
    manifest_by_id = {str(pair["pair_id"]): pair for pair in manifest["pairs"]}
    judgments = {
        str(review["reviewer_code"]): {str(row["pair_id"]): row for row in review["judgments"]}
        for review in reviews
    }
    pair_counts = []
    pair_results = []
    for pair in panel["pairs"]:
        pair_id = str(pair["pair_id"])
        counts = Counter(
            rows[pair_id]["overall_customer_preference"] for rows in judgments.values()
        )
        pair_counts.append(counts)
        pair_results.append({"pair_id": pair_id, "choices": dict(sorted(counts.items()))})

    agreement_pairs = len(pair_counts) * len(reviews) * (len(reviews) - 1) // 2
    agreeing_pairs = sum(
        sum(value * (value - 1) // 2 for value in counts.values()) for counts in pair_counts
    )

    reversal = Counter()
    for repeated in manifest["pairs"]:
        source_id = repeated.get("repeat_of_pair_id")
        if not source_id:
            continue
        repeat_id = str(repeated["pair_id"])
        for rows in judgments.values():
            source_choice = rows[str(source_id)]["overall_customer_preference"]
            repeat_choice = rows[repeat_id]["overall_customer_preference"]
            reversal["comparisons"] += 1
            if source_choice == "unresolved" or repeat_choice == "unresolved":
                reversal["unresolved"] += 1
            elif reverse_choice(source_choice) == repeat_choice:
                reversal["consistent"] += 1
            else:
                reversal["inconsistent"] += 1

    completion = Counter()
    length = Counter()
    reason_counts = Counter()
    primary_counts = Counter()
    strength_counts = Counter()
    confidence_counts = Counter()
    experience_counts = Counter(str(review["reviewer_experience"]) for review in reviews)
    reviewer_level = []
    for code, rows in judgments.items():
        reviewer_row = {"reviewer_sha256": hashlib.sha256(code.encode()).hexdigest(), "pairs": []}
        for pair_id, row in rows.items():
            reviewer_row["pairs"].append(
                {
                    "pair_id": pair_id,
                    "overall_customer_preference": row["overall_customer_preference"],
                }
            )
            for reason in row.get("diagnostic_reasons") or []:
                reason_counts[str(reason)] += 1
            if row.get("primary_reason"):
                primary_counts[str(row["primary_reason"])] += 1
            strength_counts[str(row["preference_strength"])] += 1
            confidence_counts[str(row["confidence"])] += 1
            record = manifest_by_id[pair_id]
            if record.get("repeat_of_pair_id"):
                continue
            choice = row["overall_customer_preference"]
            left_outcome = record["left"]["task_completion_pass"]
            right_outcome = record["right"]["task_completion_pass"]
            if left_outcome != right_outcome:
                completion["judgments"] += 1
                if choice in {"tie", "unresolved"}:
                    completion[choice] += 1
                elif (choice == "left" and left_outcome > right_outcome) or (
                    choice == "right" and right_outcome > left_outcome
                ):
                    completion["preferred_success"] += 1
                else:
                    completion["preferred_failure"] += 1
            if choice in {"left", "right"}:
                pair = panel_by_id[pair_id]
                left_words = assistant_words(pair["left"])
                right_words = assistant_words(pair["right"])
                preferred_words = left_words if choice == "left" else right_words
                other_words = right_words if choice == "left" else left_words
                length["directional_judgments"] += 1
                if preferred_words < other_words:
                    length["preferred_shorter"] += 1
                elif preferred_words > other_words:
                    length["preferred_longer"] += 1
                else:
                    length["equal_length"] += 1
        reviewer_row["pairs"].sort(key=lambda value: value["pair_id"])
        reviewer_row["reviewer_experience"] = next(
            str(review["reviewer_experience"])
            for review in reviews
            if str(review["reviewer_code"]) == code
        )
        reviewer_level.append(reviewer_row)

    assessable_reversals = reversal["consistent"] + reversal["inconsistent"]
    directional_completion = completion["preferred_success"] + completion["preferred_failure"]
    return {
        "schema_version": 1,
        "study_id": panel.get("study_id"),
        "panel_id": panel.get("panel_id"),
        "panel_sha256": digest(panel),
        "status": "HUMAN_PREFERENCE_CALIBRATION_SCORED",
        "reviewers": len(reviews),
        "presentations": len(panel["pairs"]),
        "source_pairs": manifest["summary"].get("source_pairs"),
        "choice_totals": dict(
            sorted(
                sum(pair_counts, Counter()).items(),
            )
        ),
        "agreement": {
            "agreeing_reviewer_pairs": agreeing_pairs,
            "reviewer_pairs": agreement_pairs,
            "pairwise_agreement": agreeing_pairs / agreement_pairs,
            "fleiss_kappa_nominal": fleiss_kappa(pair_counts, len(reviews)),
        },
        "order_reversal": {
            **{
                key: reversal[key]
                for key in ("comparisons", "consistent", "inconsistent", "unresolved")
            },
            "consistency_among_assessable": (
                reversal["consistent"] / assessable_reversals if assessable_reversals else None
            ),
        },
        "completion_contrast": {
            **{
                key: completion[key]
                for key in (
                    "judgments",
                    "preferred_success",
                    "preferred_failure",
                    "tie",
                    "unresolved",
                )
            },
            "preferred_success_among_directional": (
                completion["preferred_success"] / directional_completion
                if directional_completion
                else None
            ),
        },
        "length_diagnostic": {
            key: length[key]
            for key in (
                "directional_judgments",
                "preferred_shorter",
                "preferred_longer",
                "equal_length",
            )
        },
        "diagnostic_reason_counts": dict(sorted(reason_counts.items())),
        "primary_reason_counts": dict(sorted(primary_counts.items())),
        "preference_strength_counts": dict(sorted(strength_counts.items())),
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "reviewer_experience_counts": dict(sorted(experience_counts.items())),
        "pair_distributions": pair_results,
        "reviewer_level": sorted(reviewer_level, key=lambda value: value["reviewer_sha256"]),
        "claim_boundary": (
            "This calibration describes the supplied reviewers and frozen panel. "
            "It does not establish deployment satisfaction or authorize an automated judge."
        ),
        "automated_judge_gate": {
            "status": "LOCKED",
            "reason": (
                "Human calibration results require interpretation; this scorer does not "
                "authorize an automated judge."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--review", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(
        read_json(args.panel),
        read_json(args.manifest),
        [read_json(path) for path in args.review],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("reviewers", "presentations", "status")}))


if __name__ == "__main__":
    main()
