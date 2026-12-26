#!/usr/bin/env python3
"""Unit tests for 10-model 915-lineage Marin Grug composition feature ablation."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_composition_feature_ablation as cfa  # noqa: E402


class CompositionFeatureAblationTests(unittest.TestCase):
    def test_exact_signflip_p_value_and_holm_bonferroni(self) -> None:
        base = {f"f{i}": 0.30 for i in range(10)}
        cand = {f"f{i}": 0.20 for i in range(10)}
        res = cfa.exact_paired_family_test(base, cand)
        self.assertAlmostEqual(res["exact_two_sided_signflip_p"], 2.0 / 1024.0, places=9)
        self.assertEqual(res["families_improved"], 10)
        comps = {
            "A": {"exact_two_sided_signflip_p": 0.01},
            "B": {"exact_two_sided_signflip_p": 0.04},
        }
        cfa.apply_holm_bonferroni(comps)
        self.assertAlmostEqual(comps["A"]["holm_bonferroni_p"], 0.02, places=9)
        self.assertAlmostEqual(comps["B"]["holm_bonferroni_p"], 0.04, places=9)

    def test_shannon_entropy_monotonicity(self) -> None:
        w = np.array([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]])
        h = cfa.shannon_entropy(w)
        self.assertAlmostEqual(h[0], 0.0, places=9)
        self.assertLess(h[0], h[1])
        self.assertLess(h[1], h[2])

    def test_checked_in_results_cover_10_models_on_915_lineages(self) -> None:
        p = STUDY_DIR / "results" / "composition_feature_ablation_results.json"
        if not p.is_file():
            self.skipTest("composition_feature_ablation_results.json not generated yet")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["dataset"]["n_lineages"], 915)
        self.assertEqual(d["dataset"]["n_families"], 10)
        self.assertEqual(d["dataset"]["n_metrics"], 162)
        self.assertEqual(len(d["models"]), 10)
        self.assertIn("M4_content_linear", d["models"])
        self.assertIn("M5_content_hellinger_rbf", d["models"])
        self.assertIn("M6_content_hellinger_rbf_plus_entropy", d["models"])
        self.assertAlmostEqual(
            d["models"]["M5_content_hellinger_rbf"]["family_macro_regret"], 0.1539, places=4
        )
        for comp in d["paired_vs_M1"].values():
            self.assertIn("holm_bonferroni_p", comp)


if __name__ == "__main__":
    unittest.main()
