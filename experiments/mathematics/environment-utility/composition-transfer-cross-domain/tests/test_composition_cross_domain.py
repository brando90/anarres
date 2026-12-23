"""Unit and leakage tests for composition-transfer-cross-domain."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "composition_cross_domain", EXP_DIR / "run_composition_cross_domain.py"
)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


class CompositionCrossDomainTests(unittest.TestCase):
    def test_shannon_entropy_identities(self) -> None:
        w = np.array([[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=float)
        h = MOD.shannon_entropy(w)
        self.assertAlmostEqual(float(h[0]), 0.0, places=9)
        self.assertAlmostEqual(float(h[1]), math.log(4.0), places=9)

    def test_family_holdout_scramble_leakage_guard(self) -> None:
        """Scrambling held-out family labels must not change held-out predictions."""
        rng = np.random.default_rng(42)
        x = rng.dirichlet(np.ones(10), size=40)
        y = rng.normal(size=(40, 3))
        folds = np.array(["f0"] * 10 + ["f1"] * 10 + ["f2"] * 10 + ["f3"] * 10)
        lineages = np.array([f"lin_{i}" for i in range(40)])

        preds1, _ = MOD.GRUG.evaluate(x, y, folds, lineages, MOD.poly2_kernel_predictor)
        y_scrambled = y.copy()
        y_scrambled[folds == "f0"] += 999.0
        preds2, _ = MOD.GRUG.evaluate(x, y_scrambled, folds, lineages, MOD.poly2_kernel_predictor)
        np.testing.assert_allclose(preds1[folds == "f0"], preds2[folds == "f0"], atol=1e-12)

    def test_math_panel_entropy_rows(self) -> None:
        rows = MOD.analyze_math_panel_entropy()
        self.assertEqual(len(rows), 13)  # 1 opened uniform + 12 frozen prospective mixtures
        self.assertEqual(rows[0]["mixture_id"], "OPENED_uniform_14b")
        self.assertAlmostEqual(rows[0]["shannon_entropy_H_w"], math.log(4.0), places=6)


if __name__ == "__main__":
    unittest.main()
