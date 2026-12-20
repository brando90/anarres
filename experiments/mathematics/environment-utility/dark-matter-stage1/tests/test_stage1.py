#!/usr/bin/env python3
"""Unit tests for the Issue #122 Stage 1 CPU evaluation pipeline."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from data import (  # noqa: E402
    FIT_SCALES,
    STUDY_ROOT,
    HeldOutAccessError,
    assert_fit_partition,
    interpolate_utility,
    load_trajectories,
)
import csv  # noqa: E402
from lrt import bootstrap_two_term_lrt, simulate_one_term_ladder, simulate_two_term_ladder  # noqa: E402
from metrics import ranking_and_regret, rmse_pp  # noqa: E402
from models import (  # noqa: E402
    D_REF,
    N_REF,
    fit_joint,
    fit_one_term,
    fit_two_term,
    predict_joint,
    predict_one_term,
    predict_two_term,
    rmse,
)
from run_stage1 import error_to_utility_pp, load_fit_records, stage2_verdict  # noqa: E402


class DataPartitionTests(unittest.TestCase):
    def test_fit_loader_excludes_14b(self) -> None:
        records = load_fit_records()
        self.assertEqual({row["scale"] for row in records}, set(FIT_SCALES))
        self.assertEqual(len(records), 3 * 4 * 2 * 6)
        assert_fit_partition(records)

    def test_held_out_loader_refuses_14b_without_flag(self) -> None:
        with self.assertRaises(HeldOutAccessError):
            load_trajectories(("14b",), allow_held_out=False)

    def test_released_17b_tokens_match_checkpoint_budgets(self) -> None:
        records = load_fit_records()
        released = {}
        path = STUDY_ROOT / "results/mechanism/1p7b_4b_training_checkpoint_budgets.csv"
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["scale"] != "1p7":
                    continue
                released[(row["cell"], int(row["seed"]), int(row["step"]))] = float(
                    row["cumulative_generated_action_tokens"]
                )
        hh = [
            row
            for row in records
            if row["scale"] == "1p7" and row["cell"] == "HH" and row["seed"] == 9001
        ]
        tokens = [row["generated_action_tokens"] for row in sorted(hh, key=lambda item: item["step"])]
        self.assertTrue(all(value > 0 for value in tokens))
        self.assertEqual(tokens, sorted(tokens))
        for row in hh:
            key = ("high_mixed_high_adm", row["seed"], row["step"])
            self.assertEqual(row["generated_action_tokens"], released[key])

    def test_interpolation_hits_endpoints(self) -> None:
        curve = [
            {"generated_action_tokens": 10.0, "utility_pp": 1.0},
            {"generated_action_tokens": 20.0, "utility_pp": 3.0},
        ]
        self.assertEqual(interpolate_utility(curve, 10.0), 1.0)
        self.assertEqual(interpolate_utility(curve, 20.0), 3.0)
        self.assertAlmostEqual(interpolate_utility(curve, 15.0), 2.0)


class ModelFitTests(unittest.TestCase):
    def test_one_term_recovers_noiseless_curve(self) -> None:
        x = np.geomspace(2e9, 1.4e10, 8)
        y = predict_one_term(x, 0.42, 0.15, 0.4, N_REF)
        fit = fit_one_term(x, y, xref=N_REF, family="one_term_N")
        yhat = predict_one_term(x, fit.E, fit.params["A"], fit.params["alpha"], N_REF)
        self.assertLess(rmse(y, yhat), 1e-3)

    def test_two_term_recovers_noiseless_curve(self) -> None:
        x = np.geomspace(1e6, 3e7, 12)
        y = predict_two_term(x, 0.50, 0.20, 0.9, 0.08, 0.2, D_REF)
        fit = fit_two_term(x, y, xref=D_REF, family="two_term_D")
        yhat = predict_two_term(
            x,
            fit.E,
            fit.params["A"],
            fit.params["alpha"],
            fit.params["B"],
            fit.params["beta"],
            D_REF,
        )
        self.assertLess(rmse(y, yhat), 5e-3)
        self.assertLess(fit.params["beta"], fit.params["alpha"])

    def test_two_term_rejects_short_n_ladder(self) -> None:
        x = np.array([1.7e9, 4.0e9, 8.0e9])
        y = np.array([0.80, 0.62, 0.53])
        with self.assertRaises(ValueError):
            fit_two_term(x, y, xref=N_REF, family="two_term_N")

    def test_joint_fit_runs_on_released_design_shape(self) -> None:
        n = np.array([1.7e9, 1.7e9, 4e9, 4e9, 8e9, 8e9, 1.7e9, 8e9])
        d = np.array([4e6, 2e7, 5e6, 2.2e7, 6e6, 2.4e7, 1.2e7, 1.5e7])
        y = predict_joint(n, d, 0.45, 0.12, 0.3, 0.07, 0.25)
        fit = fit_joint(n, d, y)
        yhat = predict_joint(
            n, d, fit.E, fit.params["A"], fit.params["alpha"], fit.params["B"], fit.params["beta"]
        )
        self.assertLess(rmse(y, yhat), 5e-3)


class LRTTests(unittest.TestCase):
    def test_short_ladder_is_not_testable(self) -> None:
        x = np.array([1.7e9, 4e9, 8e9, 1.7e9, 4e9, 8e9])
        y = np.array([0.8, 0.62, 0.53, 0.79, 0.61, 0.52])
        result = bootstrap_two_term_lrt(
            x, y, xref=N_REF, family="N", B=9, rng=np.random.default_rng(0)
        )
        self.assertFalse(result.testable)
        self.assertFalse(result.detect)

    def test_bootstrap_is_deterministic(self) -> None:
        x = np.geomspace(2e6, 3e7, 12)
        rng = np.random.default_rng(1)
        y = simulate_one_term_ladder(
            x, xref=D_REF, E=0.55, A=0.08, alpha=0.35, sigma=0.01, rng=rng
        )
        first = bootstrap_two_term_lrt(
            x, y, xref=D_REF, family="D", B=9, rng=np.random.default_rng(7)
        )
        second = bootstrap_two_term_lrt(
            x, y, xref=D_REF, family="D", B=9, rng=np.random.default_rng(7)
        )
        self.assertEqual(first.p_value, second.p_value)
        self.assertEqual(first.T, second.T)

    def test_strong_two_term_signal_has_larger_statistic_than_one_term_null(self) -> None:
        x = np.geomspace(2e6, 3e7, 12)
        rng = np.random.default_rng(3)
        y_null = simulate_one_term_ladder(
            x, xref=D_REF, E=0.55, A=0.08, alpha=0.35, sigma=0.004, rng=rng
        )
        y_alt = simulate_two_term_ladder(
            x,
            xref=D_REF,
            E=0.50,
            A=0.12,
            alpha=1.1,
            B=0.08,
            beta=0.2,
            sigma=0.004,
            rng=rng,
        )
        null = bootstrap_two_term_lrt(
            x, y_null, xref=D_REF, family="D", B=9, rng=np.random.default_rng(11)
        )
        alt = bootstrap_two_term_lrt(
            x, y_alt, xref=D_REF, family="D", B=9, rng=np.random.default_rng(11)
        )
        self.assertGreater(alt.T, null.T)


class MetricTests(unittest.TestCase):
    def test_rmse_and_regret(self) -> None:
        self.assertAlmostEqual(rmse_pp([0.0, 2.0], [0.0, 0.0]), np.sqrt(2.0))
        points = []
        observed = {
            8_000_000: {"HH": 1.0, "HL": 3.0, "LH": 0.0, "LL": 2.0},
            16_000_000: {"HH": 0.5, "HL": 2.5, "LH": -1.0, "LL": 1.5},
            24_000_000: {"HH": 0.0, "HL": 4.0, "LH": -2.0, "LL": 1.0},
        }
        predicted = {
            8_000_000: {"HH": 1.2, "HL": 2.8, "LH": 0.1, "LL": 1.9},
            16_000_000: {"HH": 3.0, "HL": 2.4, "LH": -0.5, "LL": 1.0},
            24_000_000: {"HH": 0.1, "HL": 3.5, "LH": -1.5, "LL": 0.8},
        }
        for budget, cells in observed.items():
            for cell, value in cells.items():
                points.append(
                    {
                        "cell": cell,
                        "generated_action_tokens": budget,
                        "observed_utility_pp": value,
                        "predicted_utility_pp": predicted[budget][cell],
                    }
                )
        scored = ranking_and_regret(points)
        self.assertEqual(scored["predicted_best_wins"], 2)
        self.assertGreater(scored["mean_allocation_regret_pp"], 0.0)

    def test_error_to_utility_uses_starting_policy(self) -> None:
        self.assertAlmostEqual(error_to_utility_pp(0.40, 0.57), 3.0)

    def test_stage2_gate_closes_when_controls_fail(self) -> None:
        verdict = stage2_verdict(
            {"gates": {"controls_first_pass": False}},
            {
                "held_out_14b": {
                    "selected_power_law": {"curve_rmse_pp": 1.0},
                    "rho_H_predictor": {"curve_rmse_pp": 2.29},
                },
                "uniform_mixture_transfer": {
                    "power_law_mean_of_cells_rmse_pp": 1.0,
                    "rho_H_rmse_pp": 5.58,
                },
            },
        )
        self.assertEqual(verdict["decision"], "DO_NOT_OPEN_STAGE_2_RFC")
        self.assertFalse(verdict["promote_to_stage2_rfc"])


class ProtocolTests(unittest.TestCase):
    def test_protocol_freezes_holdout(self) -> None:
        protocol = json.loads((STAGE_ROOT / "protocol.json").read_text())
        self.assertEqual(protocol["status"], "FROZEN_BEFORE_HELD_OUT_14B_SCORING")
        self.assertFalse(protocol["model_selection"]["held_out_14b_used"])
        self.assertEqual(protocol["partition"]["held_out_scales"], ["14b"])


if __name__ == "__main__":
    unittest.main()
