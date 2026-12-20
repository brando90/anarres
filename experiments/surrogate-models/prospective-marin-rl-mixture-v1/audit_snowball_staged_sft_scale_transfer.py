#!/usr/bin/env python3
"""Audit whether 2T staged-SFT change directions transfer to the 5.7T trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "SNOWBALL_STAGED_SFT_SOURCE.json"
OUTPUT = HERE / "SNOWBALL_STAGED_SFT_SCALE_TRANSFER.json"


def direction(value: float) -> int:
    return (value > 0) - (value < 0)


def build() -> dict:
    source = json.loads(SOURCE.read_text())
    smaller = source["cross_scale_checkpoints"]
    larger = source["checkpoints"]
    transitions = source["transitions"]
    targets = sorted(source["shared_contract"]["targets"])
    rows = []
    for transition in transitions:
        matches = 0
        disagreements = []
        target_rows = []
        for target in targets:
            delta_2t = round(
                smaller[transition["result"]]["metrics"][target]
                - smaller[transition["parent"]]["metrics"][target],
                10,
            )
            delta_5p7t = round(
                larger[transition["result"]]["metrics"][target]
                - larger[transition["parent"]]["metrics"][target],
                10,
            )
            agrees = direction(delta_2t) == direction(delta_5p7t)
            matches += agrees
            if not agrees:
                disagreements.append(target)
            target_rows.append(
                {
                    "target": target,
                    "delta_2t": delta_2t,
                    "delta_5p7t": delta_5p7t,
                    "direction_agrees": agrees,
                }
            )
        rows.append(
            {
                "transition_id": transition["transition_id"],
                "direction_matches": matches,
                "targets": len(targets),
                "direction_accuracy": matches / len(targets),
                "direction_disagreements": disagreements,
                "target_changes": target_rows,
            }
        )
    total_matches = sum(row["direction_matches"] for row in rows)
    total = len(rows) * len(targets)
    return {
        "artifact": "anarres_snowball_staged_sft_scale_transfer_v1",
        "status": "retrospective scale-transfer audit; not a prospective result",
        "source": {
            "path": SOURCE.name,
            "issue_url": source["source"]["issue_url"],
            "score_gist_revision": source["source"]["score_gist_revision"],
            "score_file_sha256": source["source"]["score_file_sha256"],
        },
        "comparison": {
            "development_scale": "Snowball 2T cooldown",
            "transfer_scale": "Snowball 5.7T cooldown",
            "transitions": rows,
            "overall_direction_matches": total_matches,
            "overall_target_changes": total,
            "overall_direction_accuracy": total_matches / total,
        },
        "boundaries": {
            "evidence": source["boundaries"]["cross_scale"],
            "unit": "one transition is one intervention; target metrics remain nested",
            "interpretation": (
                "direction agreement measures whether a smaller-scale sign is informative at "
                "the larger scale; it does not predict effect magnitude"
            ),
            "evaluation": source["boundaries"]["evaluation"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = (json.dumps(build(), indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_bytes() != content:
            raise SystemExit(f"stale staged-SFT scale-transfer audit: {OUTPUT}")
        return
    OUTPUT.write_bytes(content)


if __name__ == "__main__":
    main()
