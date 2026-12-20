#!/usr/bin/env python3
"""Checks for the Snowball staged-SFT scale-transfer audit."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class SnowballStagedSftScaleTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = json.loads((HERE / "SNOWBALL_STAGED_SFT_SCALE_TRANSFER.json").read_text())

    def test_generated_artifact_is_current(self) -> None:
        subprocess.run(
            [
                sys.executable,
                str(HERE / "audit_snowball_staged_sft_scale_transfer.py"),
                "--check",
            ],
            check=True,
        )

    def test_every_stage_and_target_is_scored(self) -> None:
        comparison = self.result["comparison"]
        self.assertEqual(len(comparison["transitions"]), 3)
        self.assertEqual(comparison["overall_target_changes"], 51)
        for transition in comparison["transitions"]:
            self.assertEqual(transition["targets"], 17)
            self.assertEqual(len(transition["target_changes"]), 17)

    def test_result_remains_a_retrospective_direction_audit(self) -> None:
        self.assertIn("retrospective", self.result["status"])
        self.assertIn("not a prospective", self.result["status"])
        self.assertIn(
            "does not predict effect magnitude", self.result["boundaries"]["interpretation"]
        )


if __name__ == "__main__":
    unittest.main()
