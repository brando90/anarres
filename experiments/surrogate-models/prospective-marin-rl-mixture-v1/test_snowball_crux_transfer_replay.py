#!/usr/bin/env python3
"""Checks for the public Snowball CruxEval transfer replay."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class SnowballCruxTransferReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((HERE / "SNOWBALL_CRUX_TRANSFER_REPLAY.json").read_text())
        cls.inputs = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_CRUX_TRANSFER_INPUTS.jsonl").read_text().splitlines()
        ]
        cls.labels = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_CRUX_TRANSFER_PROTECTED_LABELS.jsonl")
            .read_text()
            .splitlines()
        ]

    def test_generated_artifacts_are_current(self) -> None:
        subprocess.run(
            [sys.executable, str(HERE / "build_snowball_crux_transfer_replay.py"), "--check"],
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
            self.assertNotIn("selected_updates", serialized)
            self.assertNotIn("h100_hours", serialized)
            self.assertNotIn("candidate_mean", serialized)

    def test_outcomes_remain_target_specific(self) -> None:
        for row in self.labels:
            self.assertEqual(len(row["outcomes"]), 4)
            self.assertEqual(
                {outcome["metric"] for outcome in row["outcomes"]},
                {"cruxeval_input", "cruxeval_output", "gsm8k", "math500"},
            )
        self.assertEqual(self.manifest["summary"]["target_specific_pairwise_labels"], 12)

    def test_cost_exposes_the_efficiency_tradeoff(self) -> None:
        labels = {row["provenance"]["checkpoint"].split("@")[0]: row for row in self.labels}
        rs_sft = labels["open-athena/Snowball-67B-A2B-CruxEval-RS-SFT-Step282"]
        opd = labels["open-athena/Snowball-67B-A2B-CruxEval-OPD-Step75"]
        self.assertGreater(
            opd["training_outcomes"]["selected_checkpoint_h100_hours"],
            rs_sft["training_outcomes"]["selected_checkpoint_h100_hours"] * 4,
        )


if __name__ == "__main__":
    unittest.main()
