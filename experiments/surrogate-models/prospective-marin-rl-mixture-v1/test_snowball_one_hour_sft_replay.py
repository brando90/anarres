#!/usr/bin/env python3
"""Checks the normalized Snowball one-hour SFT replay."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_snowball_one_hour_sft_replay", HERE / "build_snowball_one_hour_sft_replay.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load one-hour SFT replay builder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SnowballOneHourSftReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = load_builder()
        cls.source = json.loads(
            (HERE / "SNOWBALL_ONE_HOUR_SFT_SOURCE.json").read_text(encoding="utf-8")
        )
        cls.manifest = json.loads(
            (HERE / "SNOWBALL_ONE_HOUR_SFT_REPLAY.json").read_text(encoding="utf-8")
        )
        cls.inputs = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_ONE_HOUR_SFT_INPUTS.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        cls.labels = [
            json.loads(line)
            for line in (HERE / "SNOWBALL_ONE_HOUR_SFT_PROTECTED_LABELS.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_artifacts_are_current(self) -> None:
        for path, expected in self.builder.build().items():
            self.assertEqual(path.read_bytes(), expected)

    def test_inputs_do_not_contain_candidate_outcomes(self) -> None:
        self.assertEqual(len(self.inputs), 2)
        self.assertEqual(len({row["record_key"] for row in self.inputs}), 2)
        for row in self.inputs:
            self.assertEqual(
                set(row["prediction_time"]),
                {
                    "candidate_environment",
                    "candidate_measurements",
                    "shared_training_contract",
                    "starting_policy_measurements_pp",
                },
            )
            self.assertNotIn("outcomes", row)
            self.assertNotIn("protected_outcomes", row)

    def test_pack_and_compute_budgets_are_matched(self) -> None:
        environments = [row["prediction_time"]["candidate_environment"] for row in self.inputs]
        self.assertEqual({row["total_packs"] for row in environments}, {1920})
        self.assertEqual({row["planned_training_flops"] for row in environments}, {3.61e19})
        self.assertNotEqual(
            environments[0]["supervised_target_tokens"],
            environments[1]["supervised_target_tokens"],
        )

    def test_candidate_measurements_preserve_source_coverage_and_token_cost(self) -> None:
        rows = {
            row["text"]["candidate_intervention"]: row["prediction_time"]["candidate_measurements"]
            for row in self.inputs
        }
        control = rows["general only control"]
        treatment = rows["edit call and tmax treatment"]
        self.assertEqual(control["active_source_types"], 1)
        self.assertEqual(treatment["active_source_types"], 3)
        self.assertAlmostEqual(sum(treatment["pack_fractions"].values()), 1.0)
        self.assertAlmostEqual(sum(treatment["supervised_token_fractions"].values()), 1.0)
        self.assertAlmostEqual(treatment["target_token_ratio_to_control"], 0.9861030013)

    def test_targeted_gain_and_broad_regressions_remain_separate(self) -> None:
        treatment_key = self.builder.record_key("edit_call_and_tmax_treatment")
        treatment = next(row for row in self.labels if row["record_key"] == treatment_key)
        outcomes = {row["metric"]: row for row in treatment["outcomes"]}
        self.assertGreater(outcomes["edit_call_exact"]["change"], 13)
        self.assertLess(outcomes["micro210_suite"]["change"], 0)
        self.assertLess(outcomes["micro210_agent"]["change"], -4)
        self.assertFalse(outcomes["heldout_loss_final"]["higher_is_better"])

    def test_evaluation_repeats_are_not_training_replicates(self) -> None:
        self.assertEqual(self.manifest["summary"]["training_replicates_per_candidate"], 1)
        self.assertIn(
            "evaluation repeats remain nested", self.manifest["boundaries"]["independence"]
        )

    def test_source_comments_are_content_addressed(self) -> None:
        for name in ("edit_call_comment", "summary_comment"):
            self.assertEqual(len(self.source["source"][name]["body_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
