#!/usr/bin/env python3
"""Checks for the normalized public Marin sampler evidence."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class MarinPublicSamplerEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.record = json.loads((HERE / "MARIN_PUBLIC_SAMPLER_EVIDENCE.json").read_text())

    def test_source_records_are_content_addressed(self) -> None:
        records = self.record["source_records"]
        self.assertEqual(len(records), 10)
        self.assertEqual(len({row["comment_id"] for row in records}), len(records))
        for row in records:
            self.assertEqual(len(row["body_sha256"]), 64)
            self.assertIn(str(row["comment_id"]), row["url"])

    def test_completed_candidate_counts_match_rows(self) -> None:
        studies = {row["study_id"]: row for row in self.record["completed_studies"]}
        self.assertEqual(
            studies["qwen_curriculum_round1"]["candidate_count"],
            len(studies["qwen_curriculum_round1"]["candidate_outcomes"]),
        )
        self.assertEqual(
            studies["qwen_curriculum_round2"]["candidate_count"],
            len(studies["qwen_curriculum_round2"]["candidate_outcomes"]),
        )
        self.assertEqual(studies["qwen_realistic_adaptive_selection"]["candidate_count"], 3)

    def test_mixed_signal_does_not_become_the_outcome(self) -> None:
        studies = {row["study_id"]: row for row in self.record["completed_studies"]}
        qwen = studies["qwen_realistic_adaptive_selection"]["comparisons"][0]
        self.assertGreater(qwen["useful_group_change"], 0)
        self.assertLess(qwen["broad_held_out_interval_pp"][0], 0)
        self.assertGreater(qwen["broad_held_out_interval_pp"][1], 0)

        snowball = studies["snowball_adaptive_selection"]["comparisons"]
        coverage = next(row for row in snowball if row["comparison_id"] == "coverage_only")
        self.assertGreater(
            coverage["candidate_useful_groups_per_million_tokens"],
            coverage["reference_useful_groups_per_million_tokens"],
        )
        self.assertEqual(coverage["promotion_gate"], "failed")

    def test_public_reuse_precedes_new_compute(self) -> None:
        decision = self.record["compute_decision"]
        self.assertFalse(decision["new_training_required_for_archive_reconstruction"])
        self.assertFalse(decision["new_rollouts_required_for_archive_reconstruction"])
        self.assertIn(
            "do not score", self.record["boundary"].replace("does not score", "do not score")
        )


if __name__ == "__main__":
    unittest.main()
