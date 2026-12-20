import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class MochiLoopGuardResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = json.loads(
            (HERE / "MOCHI_LOOP_GUARD_RESULTS.json").read_text(encoding="utf-8")
        )

    def test_starting_policy_accounting(self) -> None:
        policy = self.result["starting_policy"]
        self.assertEqual(
            policy["sealed_trials"],
            policy["assessed_trials"] + policy["infrastructure_trials"],
        )
        self.assertEqual(policy["unavailable_outputs"], 0)

    def test_stall_stop_misses_one_registered_cohort(self) -> None:
        cohorts = self.result["inference_interventions"]["stall_stop"]["cohorts"]
        self.assertEqual(
            {name for name, row in cohorts.items() if row["loop_gate"] == "fail"},
            {"terminal_bench_lite"},
        )

    def test_repetition_penalty_misses_every_registered_cohort(self) -> None:
        cohorts = self.result["inference_interventions"]["repetition_penalty_1_1"]["cohorts"]
        self.assertTrue(
            all(
                row["action_loop_upper_bound"] > row["registered_upper_bound_cap"]
                for row in cohorts.values()
            )
        )

    def test_rl_treatment_has_no_measured_exposure(self) -> None:
        treatment = self.result["matched_rl_intervention"]["treatment"]
        self.assertEqual(treatment["antithrash_fire_fraction_by_update"], [0, 0, 0, 0])
        self.assertEqual(treatment["mean_penalty_by_update"], [0, 0, 0, 0])
        self.assertEqual(
            self.result["matched_rl_intervention"]["surrogate_use"],
            "negative_control_for_intervention_exposure",
        )

    def test_claim_boundary_does_not_upgrade_retrospective_evidence(self) -> None:
        boundary = self.result["claim_boundary"]
        self.assertIn("does not show that Anarres predicted", boundary)
        self.assertIn("retrospective", boundary)


if __name__ == "__main__":
    unittest.main()
