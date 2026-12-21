#!/usr/bin/env python3
"""Unit tests for the composition-transfer diagnostic."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

DIAGNOSTIC_ROOT = Path(__file__).resolve().parents[1]
if str(DIAGNOSTIC_ROOT) not in sys.path:
    sys.path.insert(0, str(DIAGNOSTIC_ROOT))

from data import (  # noqa: E402
    FIT_SCALES,
    LeakageError,
    assert_fit_coordinates,
    fit_scale_coordinates,
    load_coordinate_table,
    load_uniform_audit,
    observed_uniform_curve,
    released_uniform_forecast_curve,
    trajectory_inventory,
)
from predictor import predict_curve, rmse_pp, score_curve  # noqa: E402
from run_diagnostic import RESULTS, freeze_predictions, run  # noqa: E402


class DiagnosticTests(unittest.TestCase):
    def test_released_plugin_rmse_is_reproduced(self) -> None:
        summary = run()
        audit_rmse = next(
            item["rmse_pp"]
            for item in load_uniform_audit()["prespecified_model_transfer_to_uniform"]
            if item["model"] == "joint_signal_density_coverage"
        )
        self.assertAlmostEqual(summary["released_plugin_rmse_pp"], audit_rmse, places=12)
        self.assertAlmostEqual(summary["released_plugin_rmse_pp"], 5.582162949226525, places=12)
        self.assertEqual(round(summary["released_plugin_rmse_pp"], 2), 5.58)

    def test_plugin_curve_matches_released_forecast(self) -> None:
        frozen = freeze_predictions()
        predicted = frozen["released_four_scale_law"]["predictions"]["plug_in_mixture"]
        released = released_uniform_forecast_curve()
        for left, right in zip(predicted, released):
            self.assertAlmostEqual(left, right, places=12)

    def test_fit_coordinates_use_only_17b_4b_8b(self) -> None:
        records = fit_scale_coordinates()
        self.assertEqual({row["scale"] for row in records}, set(FIT_SCALES))
        self.assertEqual(len(records), 12)
        leaked = [row for row in load_coordinate_table() if row["scale"] == "14b"]
        self.assertEqual(len(leaked), 4)
        with self.assertRaises(LeakageError):
            assert_fit_coordinates(records + [{"scale": "14b", "cell": "HH", "rho": 1.0, "H": 0.5}])
        with self.assertRaises(LeakageError):
            assert_fit_coordinates(
                records + [{"scale": "8b", "cell": "UNIFORM", "rho": 1.0, "H": 0.5}]
            )

    def test_frozen_predictions_do_not_use_mixture_outcomes(self) -> None:
        frozen = freeze_predictions()
        self.assertFalse(frozen["uses_uniform_mixture_outcomes"])
        self.assertEqual(frozen["fit_coordinate_scales"], ["1p7", "4b", "8b"])
        self.assertNotIn("observed_uniform_utility_pp", frozen)

    def test_inventory_counts_32_trajectories(self) -> None:
        inventory = trajectory_inventory()
        self.assertEqual(inventory["n_single_cell_trajectories"], 32)
        self.assertEqual(len(inventory["scales"]), 4)

    def test_saved_json_matches_code(self) -> None:
        summary = run()
        saved_summary = json.loads((RESULTS / "diagnostic_summary.json").read_text())
        saved_comparison = json.loads((RESULTS / "aggregation_comparison.json").read_text())
        saved_decomposition = json.loads((RESULTS / "error_decomposition.json").read_text())
        self.assertEqual(saved_summary["released_plugin_rmse_pp"], summary["released_plugin_rmse_pp"])
        observed = observed_uniform_curve()
        plugin = saved_comparison["released_four_scale_law"]["scores"]["plug_in_mixture"]
        recomputed = score_curve(observed, plugin["predicted_utility_pp"])
        self.assertAlmostEqual(plugin["rmse_pp"], recomputed["rmse_pp"], places=12)
        self.assertAlmostEqual(
            saved_decomposition["plugin_score"]["rmse_pp"],
            plugin["rmse_pp"],
            places=12,
        )
        csv_path = RESULTS / "aggregation_comparison.csv"
        self.assertTrue(csv_path.is_file())
        header = csv_path.read_text().splitlines()[0]
        self.assertIn("rmse_pp", header)
        self.assertIn("signed_bias_pp", header)

    def test_determinism(self) -> None:
        first = run()
        first_bytes = (RESULTS / "aggregation_comparison.json").read_bytes()
        second = run()
        second_bytes = (RESULTS / "aggregation_comparison.json").read_bytes()
        self.assertEqual(first, second)
        self.assertEqual(first_bytes, second_bytes)

    def test_mean_component_predictions_are_linear_average(self) -> None:
        frozen = freeze_predictions()
        components = frozen["released_four_scale_law"]["predictions"]["component_predictions"]
        mean_curve = frozen["released_four_scale_law"]["predictions"]["mean_component_predictions"]
        for index in range(3):
            expected = sum(components[cell][index] for cell in ("HH", "HL", "LH", "LL")) / 4.0
            self.assertAlmostEqual(mean_curve[index], expected, places=12)

    def test_rmse_helper(self) -> None:
        self.assertAlmostEqual(rmse_pp([0.0, 0.0], [3.0, 4.0]), 3.5355339059327378, places=12)

    def test_shape_rmse_removes_signed_bias(self) -> None:
        score = score_curve([1.0, 3.0, 5.0], [0.0, 0.0, 0.0])
        self.assertLessEqual(score["shape_rmse_pp"], score["rmse_pp"])
        self.assertAlmostEqual(score["signed_bias_pp"], -3.0, places=12)

    def test_predict_curve_requires_positive_rho(self) -> None:
        law = {
            "coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
            "x_scale_14b": 1.0,
            "budget_reference_tokens": 1.0,
            "standardizers": {
                "log_joint_signal_density": {"mean": 0.0, "sd": 1.0},
                "signal_coverage": {"mean": 0.0, "sd": 1.0},
            },
        }
        with self.assertRaises(ValueError):
            predict_curve(law, 0.0, 0.5)


if __name__ == "__main__":
    unittest.main()
