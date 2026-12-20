from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "build_mochi_ftpo_chronological_replay", ROOT / "build_mochi_ftpo_chronological_replay.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class MochiFtpoChronologicalReplayTest(unittest.TestCase):
    def test_aggregate_prediction_is_time_ordered_and_accurate(self) -> None:
        replay = MODULE.build()
        prediction = replay["prediction"]["aggregate"]
        score = replay["score"]["aggregate"]
        self.assertEqual(prediction["predicted_change"]["confirmed_exact_loops"], 5)
        self.assertEqual(prediction["predicted_change"]["full_credit_passes"], -8)
        scored_end = score["predicted_end_after_opening_starting_measurement"]
        self.assertEqual(scored_end["confirmed_exact_loops"], 11)
        self.assertEqual(scored_end["full_credit_passes"], 67)
        self.assertEqual(score["absolute_error"]["confirmed_exact_loop_count"], 0)
        self.assertEqual(score["absolute_error"]["full_credit_pass_count"], 1)
        self.assertEqual(score["absolute_error"]["full_credit_change_pp"], 0.78125)
        baseline = replay["score"]["no_change_baseline"]
        self.assertEqual(baseline["absolute_error"]["confirmed_exact_loop_count"], 5)
        self.assertEqual(baseline["absolute_error"]["full_credit_pass_count"], 9)
        self.assertEqual(baseline["forecast_error_reduction"]["confirmed_exact_loop_count"], 1.0)
        self.assertAlmostEqual(
            baseline["forecast_error_reduction"]["full_credit_pass_count"], 8 / 9
        )

    def test_decision_has_zero_observed_regret(self) -> None:
        replay = MODULE.build()
        decision = replay["score"]["decision"]
        self.assertEqual(decision["predicted_candidate"], "retain_starting_policy")
        self.assertEqual(decision["observed_best_candidate"], "retain_starting_policy")
        self.assertEqual(decision["allocation_regret_full_credit_pp"], 0.0)

    def test_localized_regression_miss_is_preserved(self) -> None:
        replay = MODULE.build()
        score = replay["score"]["math"]
        self.assertEqual(score["direction"]["full_credit"], "incorrect")
        self.assertEqual(score["absolute_error"]["full_credit_pass_count"], 4)
        self.assertEqual(score["absolute_error"]["confirmed_exact_loop_count"], 1)

    def test_pre_s1_warning_is_out_of_support_not_a_calibrated_forecast(self) -> None:
        warning = MODULE.build()["pre_s1_mechanism_warning"]
        self.assertEqual(warning["status"], "high_regression_risk")
        comparison = warning["comparison_to_successful_public_references"]
        self.assertAlmostEqual(comparison["learning_rate_multiple"], 15.0)
        self.assertAlmostEqual(comparison["active_signal_sparsity_multiple"]["minimum"], 11 / 3)
        self.assertAlmostEqual(comparison["active_signal_sparsity_multiple"]["maximum"], 37 / 3)


if __name__ == "__main__":
    unittest.main()
