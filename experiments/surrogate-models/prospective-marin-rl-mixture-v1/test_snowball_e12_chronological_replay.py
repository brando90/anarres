#!/usr/bin/env python3
"""Checks the Snowball E12 chronological replay."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_snowball_e12_chronological_replay",
        HERE / "build_snowball_e12_chronological_replay.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load chronological replay builder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SnowballE12ChronologicalReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = load_builder()
        cls.replay = json.loads(
            (HERE / "SNOWBALL_E12_CHRONOLOGICAL_REPLAY.json").read_text(encoding="utf-8")
        )

    def test_artifact_is_current(self) -> None:
        self.assertEqual(self.replay, self.builder.build())

    def test_outcomes_follow_the_information_cutoff(self) -> None:
        cutoff = self.replay["information_cutoff"]
        source = self.replay["source"]
        self.assertLessEqual(source["design_comment"]["created_at"], cutoff)
        self.assertGreater(source["edit_call_outcome_comment"]["created_at"], cutoff)
        self.assertGreater(source["micro210_outcome_comment"]["created_at"], cutoff)

    def test_supported_target_direction_is_correct(self) -> None:
        self.assertEqual(self.replay["prediction"]["edit_call_direction"], "treatment_higher")
        self.assertTrue(self.replay["score"]["edit_call_direction_correct"])

    def test_unmatched_broad_direction_abstains(self) -> None:
        self.assertEqual(self.replay["prediction"]["micro210_aggregate_direction"], "abstain")
        self.assertFalse(self.replay["score"]["micro210_aggregate_scored"])
        self.assertFalse(self.replay["score"]["selection_scored"])

    def test_aggregate_gain_does_not_hide_localized_regressions(self) -> None:
        micro = self.replay["protected_outcomes"]["micro210"]
        self.assertGreater(micro["treatment_minus_control_pp"], 0)
        self.assertEqual(micro["sources_down"], 5)
        self.assertTrue(self.replay["score"]["localized_regressions_observed"])


if __name__ == "__main__":
    unittest.main()
