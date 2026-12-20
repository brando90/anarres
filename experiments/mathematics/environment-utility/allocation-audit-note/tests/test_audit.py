#!/usr/bin/env python3
"""Unit tests for the isolated allocation-audit note."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

NOTE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NOTE_ROOT))

import run_audit  # noqa: E402


class AllocationAuditTests(unittest.TestCase):
    def test_leave_one_out_mass_uses_untruncated_responses(self) -> None:
        rows = []
        for index, correct in enumerate((True, True, False, False, False, False, False, False)):
            rows.append(
                {
                    "sample_index": index,
                    "math_correct": correct,
                    "truncated": index == 0,
                    "num_tokens": 10,
                }
            )
        mass7, tokens = run_audit.group_mass_and_tokens(rows)
        # Two successes, one truncated. Remaining admitted rewards: 1 success and 6 failures.
        # |8*1-2| + 6*|8*0-2| = 6 + 12 = 18.
        self.assertEqual(mass7, 18)
        self.assertEqual(tokens, 80)

    def test_coverage_is_scale_invariant(self) -> None:
        groups = [(7, 100), (14, 100), (0, 100), (21, 100)]
        coords = run_audit.coordinates(groups, 4)
        self.assertIsNotNone(coords)
        rho, coverage = coords
        scaled = [(mass * 3, tokens) for mass, tokens in groups]
        scaled_coords = run_audit.coordinates(scaled, 4)
        self.assertIsNotNone(scaled_coords)
        self.assertAlmostEqual(coverage, scaled_coords[1])
        self.assertAlmostEqual(rho * 3, scaled_coords[0])

    def test_release_reconstruction_matches_frozen_forecast(self) -> None:
        report = run_audit.verify_release()
        self.assertEqual(report["full_panel_choice"], "HL")
        self.assertAlmostEqual(report["full_panel_mean_regret_pp"], 0.28763655007226585, places=12)
        self.assertLess(report["max_forecast_delta_pp"], 1e-6)
        self.assertEqual(report["heldout_prompts"], 1000)
        self.assertEqual(report["training_eval_overlap"], 0)

    def test_full_census_and_seeded_draws_are_deterministic(self) -> None:
        panels = run_audit.load_panels()
        forecast = run_audit.load_forecast()
        observed = run_audit.load_observed()
        first = run_audit.run_draws(panels, forecast, observed, draws=25, seed=7, grid=(48, 256))
        second = run_audit.run_draws(panels, forecast, observed, draws=25, seed=7, grid=(48, 256))
        self.assertEqual(first, second)
        census = first[1]
        self.assertEqual(census["groups_per_cell"], 256)
        self.assertEqual(census["successes_within_1pp"], 25)
        self.assertEqual(census["matches_full_choice"], 25)
        self.assertAlmostEqual(census["mean_allocation_regret_pp"], 0.28763655007226585, places=12)


if __name__ == "__main__":
    unittest.main()
