from __future__ import annotations

import argparse
import unittest
from pathlib import Path

from anarres.surrogate.cli import (
    adapter_descriptor,
    command_mochi_replay,
    command_status,
    command_verify,
)

ROOT = Path(__file__).resolve().parents[3]


class SurrogateCliTest(unittest.TestCase):
    def args(self) -> argparse.Namespace:
        return argparse.Namespace(repository=ROOT, json=True)

    def test_descriptor(self) -> None:
        descriptor = adapter_descriptor()
        self.assertEqual(descriptor["name"], "surrogate")
        self.assertIn("mochi-replay", descriptor["capabilities"])

    def test_status_preserves_mochi_gate(self) -> None:
        status = command_status(self.args())
        self.assertEqual(status["mochi_prediction_status"], "not_ready_to_freeze_prediction")
        self.assertIsNone(status["mochi_numeric_prediction"])
        self.assertEqual(status["mochi_next_panel_candidates"], 4)

    def test_mochi_replay(self) -> None:
        replay = command_mochi_replay(self.args())
        self.assertEqual(replay["policy_output"]["decision"], "abstain")
        self.assertTrue(replay["decision_audit"]["fallback_was_best"])

    def test_verify(self) -> None:
        report = command_verify(self.args())
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["artifacts"]), 5)


if __name__ == "__main__":
    unittest.main()
