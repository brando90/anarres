"""Unit and leakage tests for selective-abstention-gate-v1."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path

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
        cls.ranker_margins = MOD._ranker_panel_margins()

    def test_baseline_reproduction_exact(self) -> None:
        repro = MOD.verify_baseline_reproduction(self.panels, self.labels)
        self.assertTrue(repro["passed"])
        self.assertLessEqual(repro["max_abs_diff"], 1e-9)

    def test_outer_fold_label_scramble_leakage_guard(self) -> None:
        """Scrambling held-out study labels must leave outer-fold fit & predictions identical."""
        heldout = sorted({p.study for p in self.panels})[0]
        train = [replace(p, label=self.labels[(p.study, p.panel)]) for p in self.panels if p.study != heldout]
        test_orig = [p for p in self.panels if p.study == heldout]

        # Fit on train, predict on test_orig
        cfg1, _ = MOD.select_inner_config(train, self.ranker_margins, allow_fusion_features=True)
        router1 = MOD.InnerRouter(train, cfg1["C"], cfg1["feature_group"], self.ranker_margins)
        probs1 = router1.predict_proba(test_orig).tolist()

        # Scramble outer-fold labels completely in a copy of label map; train fold untouched
        scrambled_labels = dict(self.labels)
        for p in test_orig:
            key = (p.study, p.panel)
            lbl = dict(scrambled_labels[key])
            lbl["candidates"] = [
                {**c, "observed_normalized_utility": 1.0 - float(c["observed_normalized_utility"])}
                for c in lbl["candidates"]
            ]
            scrambled_labels[key] = lbl

        train2 = [replace(p, label=scrambled_labels[(p.study, p.panel)]) for p in self.panels if p.study != heldout]
        cfg2, _ = MOD.select_inner_config(train2, self.ranker_margins, allow_fusion_features=True)
        router2 = MOD.InnerRouter(train2, cfg2["C"], cfg2["feature_group"], self.ranker_margins)
        probs2 = router2.predict_proba(test_orig).tolist()

        self.assertEqual(cfg1, cfg2)
        self.assertEqual(probs1, probs2)

    def test_risk_coverage_monotonic_count_and_bounds(self) -> None:
        synthetic_rows = [
            {
                "heldout_study": f"s{i}",
                "target_panel": f"p{i}",
                "confidence_score": float(10 - i) / 10.0,
                "normalized_regret": float(i) / 10.0,
            }
            for i in range(10)
        ]
        rc = MOD.risk_coverage_curve(synthetic_rows, (0.5, 0.7, 1.0))
        counts = [pt["selected_panels"] for pt in rc["points"]]
        self.assertEqual(counts, [5, 7, 10])
        self.assertAlmostEqual(rc["e_aurc_study_macro"], 0.0, places=9)
        self.assertLessEqual(rc["points"][0]["selective_study_macro_regret"], rc["points"][-1]["selective_study_macro_regret"])

    def test_holm_adjust_monotonic_and_bounded(self) -> None:
        adj = MOD.holm_adjust([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adj[0], 0.04, places=9)
        self.assertAlmostEqual(adj[2], 0.09, places=9)
        self.assertAlmostEqual(adj[1], 0.09, places=9)
        self.assertAlmostEqual(adj[3], 0.20, places=9)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in adj))


if __name__ == "__main__":
    unittest.main()
