#!/usr/bin/env python3
"""Checks the Mochi decision gate and Marin trace-modality boundary."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class MochiReadinessAndTraceModalityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.readiness = json.loads((HERE / "MOCHI_DECISION_READINESS.json").read_text())
        cls.traces = json.loads((HERE / "MARIN_TRACE_MODALITY_AUDIT.json").read_text())
        cls.recovery = json.loads((HERE / "MOCHI_MEASUREMENT_RECOVERY_AUDIT.json").read_text())

    def test_observed_mochi_result_cannot_select_next_predictor(self) -> None:
        self.assertEqual(self.readiness["status"], "not_ready_to_freeze_prediction")
        self.assertEqual(
            self.readiness["current_phase"],
            "target_and_candidate_archive_identified_repeated_starting_policy_measurement_blocked",
        )
        self.assertIn("retrospective", self.readiness["claim_boundary"])
        self.assertFalse(self.readiness["advancement_gate"]["execution_authorized"])

    def test_snowball_and_mochi_directions_disagree(self) -> None:
        stress = self.readiness["retrospective_stress_test"]
        self.assertGreater(stress["snowball_sft_to_rl_change_pp"]["pooled"], 0)
        self.assertLess(stress["mochi_sft_to_rl_change_pp"]["pooled"], 0)
        self.assertIn("abstain", stress["required_surrogate_behavior"])

    def test_larger_model_is_not_the_next_gate(self) -> None:
        ladder = self.readiness["model_ladder"]
        self.assertEqual([row["stage"] for row in ladder], [1, 2, 3, 4])
        self.assertIn("trace-derived", ladder[2]["model"])
        self.assertIn("stronger", ladder[3]["model"])
        self.assertTrue(self.readiness["advancement_gate"]["larger_model_alone_is_not_advancement"])

    def test_primary_forecast_is_mochi_conditioned(self) -> None:
        validation = self.readiness["recommended_validation"]
        self.assertIn("Mochi starting-policy", validation["primary_forecast"])
        self.assertIn("gated auxiliary", validation["snowball_role"])
        self.assertIn("separately", validation["required_ablation"])

    def test_released_domain_lessons_are_preserved(self) -> None:
        lessons = " ".join(self.readiness["lessons_from_released_domains"])
        for term in ("robotics", "materials", "legal", "finance", "agentic coding"):
            self.assertIn(term, lessons)
        self.assertIn("failure-times-distance shortcut", lessons)

    def test_successful_domain_formula_is_required_for_mochi(self) -> None:
        contract = self.readiness["predictor_input_contract"]
        inputs = " ".join(contract["current_marin_evidence_blocks"])
        for term in ("starting-policy", "coverage", "affinity", "reliability", "cost"):
            self.assertIn(term, inputs)
        self.assertIn("cannot replace", contract["metadata_role"])
        self.assertIn("abstain", contract["abstention_rule"].lower())
        self.assertIn("not a universal feature vector", contract["adaptation_rule"])
        self.assertIn("may be added or substituted", contract["adaptation_rule"])
        self.assertIn(
            "static source overlap as a substitute for model-environment interaction",
            contract["forbidden_shortcuts"],
        )

    def test_trace_sources_are_content_addressed(self) -> None:
        source = self.traces["source"]
        self.assertEqual(len(source["revision"]), 40)
        for key in ("example_starting_policy_trace", "example_independent_starting_policy_trace"):
            record = source[key]
            self.assertGreater(record["bytes"], 0)
            self.assertEqual(len(record["sha256"]), 64)
            self.assertIn("step0", record["path"])

    def test_prediction_cutoff_blocks_same_run_leakage(self) -> None:
        rows = {row["evidence"]: row for row in self.traces["eligibility"]}
        self.assertTrue(
            rows["step-zero or initializer traces generated before an optimizer update"][
                "same_intervention_input"
            ]
        )
        self.assertFalse(rows["post-update evaluation traces"]["same_intervention_input"])
        self.assertFalse(
            rows["online training trajectories from the candidate run"]["same_intervention_input"]
        )
        self.assertFalse(
            rows["evaluation prompts or traces reused as training data"][
                "later_intervention_history"
            ]
        )

    def test_trace_modality_must_earn_its_cost(self) -> None:
        ablation = self.traces["matched_ablation"]
        self.assertEqual(ablation["split"], "complete intervention or study holdout")
        self.assertTrue(ablation["advance_only_if_incremental_value_is_positive"])
        self.assertFalse(self.traces["first_representation"]["visual_model_required"])

    def test_measurement_recovery_boundary_is_explicit(self) -> None:
        self.assertEqual(
            self.recovery["status"],
            "partial_recovery_path_requires_artifact_verification",
        )
        self.assertEqual(self.recovery["launch_contract"]["eval_n_samples_per_prompt"], 1)
        self.assertTrue(self.recovery["launch_contract"]["dump_eval_results"])
        unavailable = " ".join(self.recovery["not_recoverable_from_step_zero_dumps"])
        self.assertIn("within-prompt outcome variation", unavailable)
        self.assertIn("admitted advantage mass", unavailable)
        self.assertFalse(
            self.recovery["training_telemetry_boundary"]["complete_rejected_groups_available"]
        )


if __name__ == "__main__":
    unittest.main()
