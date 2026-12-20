#!/usr/bin/env python3
"""Checks for the public Snowball turn-budget replay."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class SnowballTurnBudgetReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((HERE / "SNOWBALL_TURN_BUDGET_REPLAY.json").read_text())
        cls.inputs = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_TURN_BUDGET_INPUTS.jsonl").read_text().splitlines()
        ]
        cls.labels = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_TURN_BUDGET_PROTECTED_LABELS.jsonl")
            .read_text()
            .splitlines()
        ]

    def test_generated_artifacts_are_current(self) -> None:
        subprocess.run(
            [sys.executable, str(HERE / "build_snowball_turn_budget_replay.py"), "--check"],
            check=True,
        )

    def test_inputs_and_labels_are_separate_and_aligned(self) -> None:
        self.assertEqual(len(self.inputs), 3)
        self.assertEqual(len(self.labels), 3)
        self.assertEqual(
            {row["record_key"] for row in self.inputs},
            {row["record_key"] for row in self.labels},
        )
        for row in self.inputs:
            serialized = json.dumps(row)
            self.assertNotIn("common_99_prompt_final", serialized)
            self.assertNotIn("candidate_mean", serialized)

    def test_pre_update_probe_changes_with_candidate_budget(self) -> None:
        ordered = sorted(
            self.inputs,
            key=lambda row: row["prediction_time"]["candidate_configuration"][
                "per_turn_cap_tokens"
            ],
        )
        informative = [
            row["prediction_time"]["pre_update_probe"]["informative_group_fraction"]
            for row in ordered
        ]
        length_stops = [
            row["prediction_time"]["pre_update_probe"]["length_stop_fraction"] for row in ordered
        ]
        self.assertEqual(informative, sorted(informative))
        self.assertEqual(length_stops, sorted(length_stops, reverse=True))

    def test_final_utility_is_vector_valued(self) -> None:
        final = sorted(
            (row["common_99_prompt_final"] for row in self.labels),
            key=lambda row: row["length_stops"],
        )
        self.assertEqual(final[0]["positive_outcomes"], final[1]["positive_outcomes"])
        self.assertNotEqual(final[0]["length_stops"], final[1]["length_stops"])
        self.assertGreater(self.manifest["summary"]["observed_target_metric_regressions"], 0)

    def test_target_specific_label_count(self) -> None:
        self.assertEqual(self.manifest["summary"]["target_specific_pairwise_labels"], 192)
        for row in self.labels:
            self.assertEqual(len(row["outcomes"]), 64)


if __name__ == "__main__":
    unittest.main()
