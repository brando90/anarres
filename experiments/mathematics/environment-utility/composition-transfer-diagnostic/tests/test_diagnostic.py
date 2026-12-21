#!/usr/bin/env python3
"""Unit tests for the composition-transfer diagnostic."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

DIAGNOSTIC_ROOT = Path(__file__).resolve().parents[1]
if str(DIAGNOSTIC_ROOT) not in sys.path:
    sys.path.insert(0, str(DIAGNOSTIC_ROOT))

from data import (  # noqa: E402
    FIT_SCALES,
    LeakageError,
    assert_fit_coordinates,
    coordinates_for_scale,
    fit_scale_coordinates,
    load_coordinate_table,
    load_protocol,
    load_released_uniform_forecast,
    load_uniform_audit,
    observed_uniform_curve,
    released_uniform_forecast_curve,
    trajectory_inventory,
)
from predictor import (  # noqa: E402
    arithmetic_mean,
    coefficient_of_variation,
    geometric_mean,
    harmonic_mean,
    predict_curve,
    rmse_pp,
    score_curve,
)
from run_diagnostic import RESULTS, freeze_predictions, run  # noqa: E402

README_RULE_LABELS = {
    "Mean of component predictions": "mean_component_predictions",
    "Min-dominated coordinates, identical to LL": "min_dominated_coordinates",
    "14B starting policy": "fourteen_b_starting_policy",
    "8B unweighted cell mean": "eight_b_unweighted_mean",
    "Harmonic-mean coordinates": "harmonic_mean_coordinates",
    "Arithmetic-mean coordinates": "arithmetic_mean_coordinates",
    "Geometric-mean coordinates": "geometric_mean_coordinates",
    "Plug-in mixture `(rho_mix, H_mix)`": "plug_in_mixture",
    "CV-penalized mixture": "cv_penalized_mixture",
}


def parse_readme_tables(text: str) -> dict[str, dict[str, dict[str, float]]]:
    tables: dict[str, dict[str, dict[str, float]]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("Released four-scale law"):
            current = "released_four_scale_law"
            tables[current] = {}
            continue
        if line.startswith("Through-8B law"):
            current = "through_8b_law"
            tables[current] = {}
            continue
        if current is None or not line.startswith("|"):
            if current is not None and line.startswith("##"):
                current = None
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] in {"Rule", "---"} or set(cells[0]) <= {"-"}:
            continue
        rule_id = README_RULE_LABELS[cells[0]]
        tables[current][rule_id] = {
            "rmse_pp": float(cells[1]),
            "signed_bias_pp": float(cells[2]),
            "err_8m_pp": float(cells[3]),
            "err_16m_pp": float(cells[4]),
            "err_24m_pp": float(cells[5]),
        }
    return tables


class DiagnosticTests(unittest.TestCase):
    def test_released_plugin_rmse_is_reproduced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run(Path(tmp))
        audit_rmse = next(
            item["rmse_pp"]
            for item in load_uniform_audit()["prespecified_model_transfer_to_uniform"]
            if item["model"] == "joint_signal_density_coverage"
        )
        self.assertAlmostEqual(summary["released_plugin_rmse_pp"], audit_rmse, places=12)
        self.assertAlmostEqual(summary["released_plugin_rmse_pp"], 5.582162949226525, places=12)
        self.assertEqual(summary["released_plugin_rmse_pp_rounded"], round(audit_rmse, 2))
        self.assertEqual(summary["released_plugin_rmse_pp_rounded"], 5.58)

    def test_plugin_curve_matches_released_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frozen = freeze_predictions(Path(tmp))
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

    def test_frozen_predictions_scope_leakage_by_panel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frozen = freeze_predictions(Path(tmp))
        self.assertFalse(frozen["uses_uniform_mixture_outcomes"])
        self.assertEqual(frozen["through_8b_law_fit_scales"], ["1p7", "4b", "8b"])
        self.assertNotIn("fit_coordinate_scales", frozen)
        self.assertNotIn("uses_14b_single_cell_outcomes_for_aggregation", frozen)
        self.assertTrue(frozen["released_four_scale_law"]["uses_14b_single_cell_outcomes"])
        self.assertFalse(frozen["released_four_scale_law"]["uses_14b_mixture_outcomes"])
        self.assertFalse(frozen["through_8b_law"]["uses_14b_single_cell_outcomes"])
        self.assertFalse(frozen["through_8b_law"]["uses_14b_mixture_outcomes"])
        self.assertNotIn("observed_uniform_utility_pp", frozen)

    def test_inventory_counts_32_trajectories(self) -> None:
        inventory = trajectory_inventory()
        self.assertEqual(inventory["n_single_cell_trajectories"], 32)
        self.assertEqual(len(inventory["scales"]), 4)

    def test_saved_json_matches_code(self) -> None:
        tracked_before = {
            path.name: path.read_bytes()
            for path in RESULTS.glob("*")
            if path.is_file()
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            summary = run(output)
            saved_summary = json.loads((output / "diagnostic_summary.json").read_text())
            saved_comparison = json.loads((output / "aggregation_comparison.json").read_text())
            saved_decomposition = json.loads((output / "error_decomposition.json").read_text())
            self.assertEqual(
                saved_summary["released_plugin_rmse_pp"], summary["released_plugin_rmse_pp"]
            )
            observed = observed_uniform_curve()
            plugin = saved_comparison["released_four_scale_law"]["scores"]["plug_in_mixture"]
            recomputed = score_curve(observed, plugin["predicted_utility_pp"])
            self.assertAlmostEqual(plugin["rmse_pp"], recomputed["rmse_pp"], places=12)
            self.assertAlmostEqual(
                saved_decomposition["plugin_score"]["rmse_pp"],
                plugin["rmse_pp"],
                places=12,
            )
            csv_path = output / "aggregation_comparison.csv"
            self.assertTrue(csv_path.is_file())
            header = csv_path.read_text().splitlines()[0]
            self.assertIn("rmse_pp", header)
            self.assertIn("signed_bias_pp", header)
        tracked_after = {
            path.name: path.read_bytes()
            for path in RESULTS.glob("*")
            if path.is_file()
        }
        self.assertEqual(tracked_before, tracked_after)

    def test_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as first_tmp, tempfile.TemporaryDirectory() as second_tmp:
            first = run(Path(first_tmp))
            second = run(Path(second_tmp))
            first_bytes = (Path(first_tmp) / "aggregation_comparison.json").read_bytes()
            second_bytes = (Path(second_tmp) / "aggregation_comparison.json").read_bytes()
        self.assertEqual(first, second)
        self.assertEqual(first_bytes, second_bytes)

    def test_mean_component_predictions_are_linear_average(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frozen = freeze_predictions(Path(tmp))
        components = frozen["released_four_scale_law"]["predictions"]["component_predictions"]
        mean_curve = frozen["released_four_scale_law"]["predictions"]["mean_component_predictions"]
        for index in range(3):
            expected = sum(components[cell][index] for cell in ("HH", "HL", "LH", "LL")) / 4.0
            self.assertAlmostEqual(mean_curve[index], expected, places=12)

    def test_mean_inequalities_and_cv_formula(self) -> None:
        component = coordinates_for_scale("14b")
        rhos = [component[cell]["rho"] for cell in ("HH", "HL", "LH", "LL")]
        coverages = [component[cell]["H"] for cell in ("HH", "HL", "LH", "LL")]
        self.assertGreaterEqual(arithmetic_mean(rhos), geometric_mean(rhos))
        self.assertGreaterEqual(geometric_mean(rhos), harmonic_mean(rhos))
        self.assertGreaterEqual(arithmetic_mean(coverages), geometric_mean(coverages))
        self.assertGreaterEqual(geometric_mean(coverages), harmonic_mean(coverages))
        cv_rho = coefficient_of_variation(rhos)
        cv_h = coefficient_of_variation(coverages)
        self.assertAlmostEqual(cv_rho, 0.7578189726742831, places=12)
        self.assertAlmostEqual(cv_h, 0.6423017704031805, places=12)
        with tempfile.TemporaryDirectory() as tmp:
            frozen = freeze_predictions(Path(tmp))
        mixture = frozen["coordinates"]["mixture"]
        penalized = frozen["coordinates"]["cv_penalized_mixture"]
        self.assertAlmostEqual(penalized["rho"], mixture["rho"] / (1.0 + cv_rho), places=12)
        self.assertAlmostEqual(penalized["H"], mixture["H"] / (1.0 + cv_h), places=12)

    def test_min_dominated_equals_ll_component_prediction(self) -> None:
        component = coordinates_for_scale("14b")
        self.assertEqual(min(component[cell]["rho"] for cell in component), component["LL"]["rho"])
        self.assertEqual(min(component[cell]["H"] for cell in component), component["LL"]["H"])
        with tempfile.TemporaryDirectory() as tmp:
            frozen = freeze_predictions(Path(tmp))
        for panel in ("released_four_scale_law", "through_8b_law"):
            min_curve = frozen[panel]["predictions"]["min_dominated_coordinates"]
            ll_curve = frozen[panel]["predictions"]["component_predictions"]["LL"]
            for left, right in zip(min_curve, ll_curve):
                self.assertAlmostEqual(left, right, places=12)

    def test_component_mean_equals_geometric_rho_arithmetic_h(self) -> None:
        law = load_released_uniform_forecast()
        component = coordinates_for_scale("14b")
        gm_rho = geometric_mean([component[cell]["rho"] for cell in component])
        am_h = arithmetic_mean([component[cell]["H"] for cell in component])
        identity = predict_curve(law, gm_rho, am_h)
        with tempfile.TemporaryDirectory() as tmp:
            frozen = freeze_predictions(Path(tmp))
            run(Path(tmp))
            comparison = json.loads((Path(tmp) / "aggregation_comparison.json").read_text())
        mean_curve = frozen["released_four_scale_law"]["predictions"]["mean_component_predictions"]
        for left, right in zip(mean_curve, identity):
            self.assertAlmostEqual(left, right, places=12)
        gap = comparison["component_mean_gap_released_law"]
        for index in range(3):
            reconstructed = (
                gap["coverage_gap_mixture_H_minus_arithmetic_mean_H_pp"][index]
                + gap["log_rho_gap_mixture_rho_minus_geometric_mean_rho_pp"][index]
            )
            self.assertAlmostEqual(gap["plugin_minus_component_mean_pp"][index], reconstructed, places=12)

    def test_protocol_rule_ids_match_scored_rule_ids(self) -> None:
        protocol_ids = [rule["id"] for rule in load_protocol()["aggregation_rules"]]
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
            comparison = json.loads((Path(tmp) / "aggregation_comparison.json").read_text())
        for panel in ("released_four_scale_law", "through_8b_law"):
            scored = set(comparison[panel]["scores"])
            self.assertEqual(scored, set(protocol_ids))

    def test_readme_tables_match_csv(self) -> None:
        readme = (DIAGNOSTIC_ROOT / "README.md").read_text()
        tables = parse_readme_tables(readme)
        with (RESULTS / "aggregation_comparison.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(set(tables), {"released_four_scale_law", "through_8b_law"})
        for row in rows:
            expected = tables[row["panel"]][row["rule"]]
            self.assertAlmostEqual(expected["rmse_pp"], round(float(row["rmse_pp"]), 2), places=2)
            self.assertAlmostEqual(
                expected["signed_bias_pp"], round(float(row["signed_bias_pp"]), 2), places=2
            )
            self.assertAlmostEqual(expected["err_8m_pp"], round(float(row["err_8m_pp"]), 2), places=2)
            self.assertAlmostEqual(expected["err_16m_pp"], round(float(row["err_16m_pp"]), 2), places=2)
            self.assertAlmostEqual(expected["err_24m_pp"], round(float(row["err_24m_pp"]), 2), places=2)

    def test_summary_claim_states_through_8b_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run(Path(tmp))
            comparison = json.loads((Path(tmp) / "aggregation_comparison.json").read_text())
        self.assertEqual(summary["through_8b_best_law_rule"], "mean_component_predictions")
        self.assertAlmostEqual(
            summary["through_8b_best_law_rule_rmse_pp"],
            comparison["through_8b_law"]["scores"]["mean_component_predictions"]["rmse_pp"],
            places=12,
        )
        self.assertGreater(
            summary["through_8b_best_law_rule_rmse_pp"],
            comparison["through_8b_law"]["scores"]["eight_b_unweighted_mean"]["rmse_pp"],
        )
        self.assertNotIn("through_8b_best_non_baseline_rmse_pp", summary)
        self.assertTrue(comparison["min_dominated_equals_ll_component"])
        if summary["through_8b_best_law_rule_rmse_pp"] > summary["starting_policy_rmse_pp"]:
            self.assertIn(
                "through-8B law does not beat the 14B starting-policy baseline",
                summary["claim"],
            )
        elif summary["through_8b_best_law_rule_rmse_pp"] < summary["starting_policy_rmse_pp"]:
            self.assertIn(
                "through-8B law has lower RMSE than the 14B starting-policy baseline",
                summary["claim"],
            )
        else:
            self.assertIn("through-8B law ties the 14B starting-policy baseline", summary["claim"])
        self.assertIn("3.48 pp RMSE", summary["claim"])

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
