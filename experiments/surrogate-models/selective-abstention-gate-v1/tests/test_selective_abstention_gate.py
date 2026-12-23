"""Unit and leakage tests for selective-abstention-gate-v1."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "selective_abstention_gate", EXP_DIR / "run_selective_abstention_gate.py"
)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


class SelectiveAbstentionGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.panels = MOD.GATE_MOD.load_panels()
        cls.labels = {
            (row["heldout_study"], row["target_panel"]): row
            for row in MOD.read_jsonl(MOD.SURROGATE_DIR / "DOMAIN_RECORD_CONDITIONED_LABELS.jsonl")
        }

    def test_baseline_reproduction_exact(self) -> None:
        repro = MOD.verify_baseline_reproduction(self.panels, self.labels)
        self.assertTrue(repro["passed"])
        self.assertLessEqual(repro["max_abs_diff"], 1e-9)

    def test_outer_fold_label_scramble_leakage_guard(self) -> None:
        """Scrambling held-out study labels must leave outer-fold fit & predictions identical."""
        heldout = sorted({p.study for p in self.panels})[0]
        train = [
            replace(p, label=self.labels[(p.study, p.panel)])
            for p in self.panels
            if p.study != heldout
        ]
        test_orig = [p for p in self.panels if p.study == heldout]

        cfg1, _ = MOD.select_inner_config(train, allow_domain_onehot=True)
        router1 = MOD.InnerRouter(train, cfg1["C"], cfg1["feature_group"])
        probs1 = router1.predict_proba(test_orig).tolist()

        scrambled_labels = dict(self.labels)
        for p in test_orig:
            key = (p.study, p.panel)
            lbl = dict(scrambled_labels[key])
            lbl["candidates"] = [
                {**c, "observed_normalized_utility": 1.0 - float(c["observed_normalized_utility"])}
                for c in lbl["candidates"]
            ]
            scrambled_labels[key] = lbl

        train2 = [
            replace(p, label=scrambled_labels[(p.study, p.panel)])
            for p in self.panels
            if p.study != heldout
        ]
        cfg2, _ = MOD.select_inner_config(train2, allow_domain_onehot=True)
        router2 = MOD.InnerRouter(train2, cfg2["C"], cfg2["feature_group"])
        probs2 = router2.predict_proba(test_orig).tolist()

        self.assertEqual(cfg1, cfg2)
        self.assertEqual(probs1, probs2)

    def test_nested_harm_calibration_zero_leakage_under_heldout_scramble(self) -> None:
        """Scrambling held-out family labels must change its calibrated harm probs by 0.0."""
        rng = np.random.default_rng(7)
        x = rng.dirichlet(np.ones(8), size=36)
        y = rng.normal(size=(36, 3))
        folds = np.array(["f0"] * 9 + ["f1"] * 9 + ["f2"] * 9 + ["f3"] * 9)
        base_y = np.zeros(3)
        mask = np.ones(36, dtype=bool)

        p1 = MOD.fit_nested_harm_probabilities(x, y, folds, base_y, mask)
        y_scram = y.copy()
        y_scram[folds == "f0"] += 50.0
        p2 = MOD.fit_nested_harm_probabilities(x, y_scram, folds, base_y, mask)
        np.testing.assert_allclose(p1[folds == "f0"], p2[folds == "f0"], atol=1e-12)

    def test_risk_coverage_unequal_study_sizes_panel_e_aurc_nonnegative(self) -> None:
        """Panel-weighted E-AURC must be >= 0 even with unequal study sizes."""
        rows = [
            {
                "heldout_study": "s1",
                "target_panel": "p1",
                "confidence_score": 0.9,
                "normalized_regret": 0.2,
            },
            {
                "heldout_study": "s1",
                "target_panel": "p2",
                "confidence_score": 0.8,
                "normalized_regret": 0.0,
            },
            {
                "heldout_study": "s2",
                "target_panel": "p3",
                "confidence_score": 0.7,
                "normalized_regret": 0.5,
            },
            {
                "heldout_study": "s2",
                "target_panel": "p4",
                "confidence_score": 0.6,
                "normalized_regret": 0.1,
            },
            {
                "heldout_study": "s3",
                "target_panel": "p5",
                "confidence_score": 0.5,
                "normalized_regret": 0.3,
            },
        ]
        rc = MOD.risk_coverage_curve(rows, (0.6, 1.0))
        self.assertGreaterEqual(rc["e_aurc_panel_mean"], -1e-12)

    def test_holm_adjust_monotonic_and_bounded(self) -> None:
        adj = MOD.holm_adjust([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adj[0], 0.04, places=9)
        self.assertAlmostEqual(adj[2], 0.09, places=9)
        self.assertAlmostEqual(adj[1], 0.09, places=9)
        self.assertAlmostEqual(adj[3], 0.20, places=9)


if __name__ == "__main__":
    unittest.main()
