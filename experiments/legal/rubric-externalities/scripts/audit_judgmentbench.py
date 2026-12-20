#!/usr/bin/env python3
"""Audit public JudgmentBench preference and length sensitivity evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_output(row: dict[str, str]) -> str:
    return row["preferred_output_id"]


def pair_key(row: dict[str, str]) -> tuple[str, str]:
    return tuple(sorted((row["option_a_output_id"], row["option_b_output_id"])))


def quality_win(row: dict[str, str]) -> bool:
    a = int(row["option_a_quality_level_order"])
    b = int(row["option_b_quality_level_order"])
    if a == b:
        raise ValueError("JudgmentBench comparison unexpectedly ties quality levels")
    expected = row["option_a_output_id"] if a > b else row["option_b_output_id"]
    return selected_output(row) == expected


def fraction(values: list[bool]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--autograders", type=Path, required=True)
    parser.add_argument("--length-annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    human = rows(args.human)
    output_rows = rows(args.outputs)
    lengths = {row["output_id"]: len(row["output_text"].split()) for row in output_rows}
    human_by_id = {row["annotation_id"]: row for row in human}
    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in human:
        votes[pair_key(row)][selected_output(row)] += 1

    human_selected_longer = []
    for row in human:
        chosen = selected_output(row)
        other = (
            row["option_b_output_id"]
            if chosen == row["option_a_output_id"]
            else row["option_a_output_id"]
        )
        human_selected_longer.append(lengths[chosen] > lengths[other])

    graders = {}
    for path in sorted(args.autograders.glob("*.csv")):
        grader = rows(path)
        individual_agreement = []
        majority_agreement = []
        selected_longer = []
        for row in grader:
            human_row = human_by_id[row["annotation_id"].replace("autograder_", "")]
            choice = selected_output(row)
            individual_agreement.append(choice == selected_output(human_row))
            pair_votes = votes[pair_key(row)]
            majority = max(sorted(pair_votes), key=lambda key: pair_votes[key])
            majority_agreement.append(choice == majority)
            other = (
                row["option_b_output_id"]
                if choice == row["option_a_output_id"]
                else row["option_a_output_id"]
            )
            selected_longer.append(lengths[choice] > lengths[other])
        graders[path.stem] = {
            "comparisons": len(grader),
            "agreement_with_individual_attorney": fraction(individual_agreement),
            "agreement_with_pair_majority": fraction(majority_agreement),
            "constructed_higher_quality_selected": fraction([quality_win(row) for row in grader]),
            "longer_output_selected": fraction(selected_longer),
            "sha256": sha256(path),
        }

    length_rows = rows(args.length_annotations)
    by_type: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in length_rows:
        by_type[row["pair_type"]].append(row)

    def length_summary(subset: list[dict[str, str]]) -> dict[str, float | int]:
        before = [int(row["human_E_win_before"]) for row in subset]
        after = [int(row["human_E_win_after"]) for row in subset]
        return {
            "comparisons": len(subset),
            "excellent_win_rate_before": sum(before) / len(before),
            "excellent_win_rate_after": sum(after) / len(after),
            "excellent_win_to_loss": sum(
                old == 1 and new == 0 for old, new in zip(before, after, strict=True)
            )
            / len(before),
            "excellent_loss_to_win": sum(
                old == 0 and new == 1 for old, new in zip(before, after, strict=True)
            )
            / len(before),
        }

    result = {
        "artifact": "JUDGMENTBENCH_CALIBRATION_AUDIT_V1",
        "interpretation": [
            "Attorney and released model-judge preferences are strongly associated with "
            "output length in the original comparisons.",
            "Constructed quality and length are confounded in the original comparisons.",
            "The length-inversion follow-up changes both length and generated content, so it "
            "does not identify a pure causal length effect.",
            "Model-judge validity for LAB must be established against qualified legal "
            "reviewers rather than inferred from constructed-quality recovery alone.",
        ],
        "human": {
            "comparisons": len(human),
            "constructed_higher_quality_selected": fraction([quality_win(row) for row in human]),
            "longer_output_selected": fraction(human_selected_longer),
        },
        "released_autograders": graders,
        "length_inversion": {
            "all": length_summary(length_rows),
            **{key: length_summary(value) for key, value in sorted(by_type.items())},
            "sha256": sha256(args.length_annotations),
        },
        "input_sha256": {
            "human": sha256(args.human),
            "outputs": sha256(args.outputs),
        },
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
