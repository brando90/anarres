#!/usr/bin/env python3
"""Checks for normalized public Marin intervention evidence."""

from __future__ import annotations

import itertools
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class MarinPublicInterventionEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.record = json.loads((HERE / "MARIN_PUBLIC_INTERVENTION_EVIDENCE.json").read_text())

    def test_sources_are_content_addressed(self) -> None:
        sources = self.record["source_records"]
        self.assertEqual(len(sources), 6)
        self.assertEqual(len({row["issue"] for row in sources}), len(sources))
        for row in sources:
            self.assertEqual(len(row["body_sha256"]), 64)
            self.assertTrue(row["url"].endswith(str(row["issue"])))

    def test_matched_panels_preserve_native_targets(self) -> None:
        panels = self.record["matched_candidate_panels"]
        self.assertEqual(len(panels), 2)
        for panel in panels:
            targets = set(panel["target_contract"])
            self.assertEqual(targets, set(panel["reference_outcomes_pp"]))
            self.assertEqual(len(panel["candidates"]), 3)
            for candidate in panel["candidates"]:
                self.assertEqual(targets, set(candidate["outcomes_pp"]))

    def test_derived_pairwise_label_count(self) -> None:
        label_count = 0
        for panel in self.record["matched_candidate_panels"]:
            pairs = list(itertools.combinations(panel["candidates"], 2))
            label_count += len(pairs) * len(panel["target_contract"])
        self.assertEqual(
            label_count,
            self.record["derived_counts"]["within_panel_target_specific_pairwise_labels"],
        )

    def test_aggregate_gain_does_not_erase_regression(self) -> None:
        evidence = {
            row["evidence_id"]: row for row in self.record["regression_and_method_evidence"]
        }
        smartie = evidence["smartie_structural_regression"]
        self.assertGreater(
            smartie["trained_policy_pp"]["combined_native"],
            smartie["starting_policy_pp"]["combined_native"],
        )
        self.assertLess(
            smartie["trained_policy_pp"]["structural_task_mean_reward"],
            smartie["starting_policy_pp"]["structural_task_mean_reward"],
        )

    def test_cross_model_record_requires_abstention(self) -> None:
        transfer = self.record["transfer_abstention_evidence"][0]
        self.assertGreater(transfer["snowball_sft_to_rl_change_pp"]["pooled"], 0)
        self.assertLess(transfer["mochi_sft_to_rl_change_pp"]["pooled"], 0)
        self.assertEqual(transfer["decision"], "abstain_from_cross_model_attribution")

    def test_public_reconstruction_requires_no_new_compute(self) -> None:
        decision = self.record["compute_decision"]
        self.assertFalse(decision["new_training_required_for_this_reconstruction"])
        self.assertFalse(decision["new_evaluation_required_for_this_reconstruction"])


if __name__ == "__main__":
    unittest.main()
