#!/usr/bin/env python3
"""Checks for the public Snowball staged-SFT trajectory replay."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class SnowballStagedSftReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((HERE / "SNOWBALL_STAGED_SFT_REPLAY.json").read_text())
        cls.inputs = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_STAGED_SFT_INPUTS.jsonl").read_text().splitlines()
        ]
        cls.labels = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_STAGED_SFT_PROTECTED_LABELS.jsonl")
            .read_text()
            .splitlines()
        ]

    def test_generated_artifacts_are_current(self) -> None:
        subprocess.run(
            [sys.executable, str(HERE / "build_snowball_staged_sft_replay.py"), "--check"],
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
            self.assertNotIn("result_checkpoint", serialized)
            self.assertNotIn("training_loop_h100_hours", serialized)
            self.assertNotIn("candidate_mean", serialized)

    def test_outcomes_remain_target_specific(self) -> None:
        for row in self.labels:
            self.assertEqual(len(row["outcomes"]), 17)
        summary = self.manifest["summary"]
        self.assertEqual(summary["target_specific_change_labels"], 51)
        self.assertEqual(summary["observed_target_gains"], 30)
        self.assertEqual(summary["observed_target_regressions"], 21)
        self.assertEqual(summary["exact_ties"], 0)

    def test_trajectory_chains_without_treating_stages_as_siblings(self) -> None:
        starts = [row["prediction_time"]["starting_checkpoint"] for row in self.inputs]
        results = [row["provenance"]["result_checkpoint"] for row in self.labels]
        self.assertEqual(starts[1:], results[:-1])
        self.assertIn("not alternative candidates", self.manifest["boundaries"]["comparison"])


if __name__ == "__main__":
    unittest.main()
