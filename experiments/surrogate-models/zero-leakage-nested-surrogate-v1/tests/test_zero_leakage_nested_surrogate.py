#!/usr/bin/env python3
"""Unit tests and leakage guards for zero-leakage-nested-surrogate-v1."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_zero_leakage_nested_surrogate as zls  # noqa: E402


class ZeroLeakageNestedSurrogateTests(unittest.TestCase):
    def test_fold_feature_encoder_tracks_only_train_studies(self) -> None:
        cands = zls.load_candidates(include_outcomes=True)
        studies = sorted({c.study_id for c in cands})
        heldout = studies[0]
        train = [c for c in cands if c.study_id != heldout]
        test = [c for c in cands if c.study_id == heldout]
        enc = zls.FoldFeatureEncoder(train, mode="structured_text")
        self.assertNotIn(heldout, enc.train_study_ids)
        x_tr = enc.transform(train)
        x_te = enc.transform(test)
        self.assertEqual(x_tr.shape[1], x_te.shape[1])
        self.assertEqual(x_te.shape[0], len(test))

    def test_knn_history_prior_is_bounded_and_finite(self) -> None:
        cands = zls.load_candidates(include_outcomes=True)
        studies = sorted({c.study_id for c in cands})
        heldout = studies[0]
        train = [c for c in cands if c.study_id != heldout]
        test = [c for c in cands if c.study_id == heldout]
        prior, max_sim = zls.knn_history_prior_scores(train, test, k=10)
        self.assertEqual(len(prior), len(test))
        self.assertTrue(np.all(np.isfinite(prior)))
        self.assertTrue(np.all(np.isfinite(max_sim)))
        self.assertTrue(np.all((max_sim >= -1e-9) & (max_sim <= 1.0 + 1e-6)))

    def test_pi0_identifiability_audit_counts_all_985_panels(self) -> None:
        cands = zls.load_candidates(include_outcomes=True)
        audit = zls.audit_pi0_and_identifiability(cands)
        self.assertEqual(audit["total_candidates"], 3665)
        self.assertEqual(audit["total_panels"], 985)
        self.assertEqual(audit["total_studies"], 51)
        self.assertIn("legal", audit["single_study_domains"])
        self.assertEqual(
            audit["panels_with_stored_pi0_outcome"] + audit["panels_missing_stored_pi0_outcome"],
            985,
        )

    def test_checked_in_results_pass_leakage_and_scramble_guards(self) -> None:
        res_path = STUDY_DIR / "results" / "zero_leakage_nested_surrogate_results.json"
        if not res_path.is_file():
            self.skipTest("results JSON not generated yet")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(res["unified_loso_51"]["leakage_assertions_passed"], 51)
        self.assertEqual(res["label_scramble_negative_control"]["leakage_assertions_passed"], 51)
        # Scrambled labels must collapse pairwise ordering near 0.50
        scram_ord = res["label_scramble_negative_control"]["eb_shrinkage_pairwise_ordering"]
        self.assertGreater(scram_ord, 0.42)
        self.assertLess(scram_ord, 0.58)
        # Scrambled abstention gate ROC AUC reflects panel-cardinality confound (n_candidates),
        # so real gate ROC AUC must still beat scrambled-label AUC by a wide margin (> 0.10).
        scram_auc = res["label_scramble_negative_control"]["gate_failure_roc_auc"]
        real_auc = res["unified_loso_51"]["selective_abstention"]["failure_risk_roc_auc"]
        self.assertGreater(real_auc, scram_auc + 0.10)
        # Every method must evaluate all 51 studies and 985 panels
        for m_name, m_data in res["unified_loso_51"]["methods"].items():
            with self.subTest(method=m_name):
                self.assertEqual(m_data["studies"], 51)
                self.assertEqual(m_data["panels"], 985)


if __name__ == "__main__":
    unittest.main()
