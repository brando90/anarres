#!/usr/bin/env python3
"""Unit tests for process-separated audit (57 outer + 734 inner folds), tie-preserving abstention
ablation, and empirical pi0 motivation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_process_separated_audit as psa  # noqa: E402
import run_zero_leakage_nested_surrogate as zls  # noqa: E402


class ProcessSeparatedAndAblationTests(unittest.TestCase):
    def test_include_outcomes_false_strips_all_outcomes(self) -> None:
        cands = zls.load_candidates(include_outcomes=False)
        self.assertEqual(len(cands), 3665)
        self.assertTrue(all(c.outcome is None and c.utility is None for c in cands))

    def test_score_rejects_tampered_predictions_sha256(self) -> None:
        pred_src = STUDY_DIR / "results" / "outer_predictions.jsonl.gz"
        rec_src = STUDY_DIR / "results" / "fit_receipt.json"
        if not pred_src.is_file() or not rec_src.is_file():
            self.skipTest("process-separated artifacts not generated yet")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "fit_receipt.json").write_text(
                rec_src.read_text(encoding="utf-8"), encoding="utf-8"
            )
            (tdir / "outer_predictions.jsonl.gz").write_bytes(pred_src.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                psa.run_score(tdir)

    def test_checked_in_frozen_suites_cover_57_outer_and_734_inner_folds(self) -> None:
        p = STUDY_DIR / "results" / "process_separated_frozen_suites.json"
        if not p.is_file():
            self.skipTest("process_separated_frozen_suites.json not generated yet")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["validated_frozen_folds"], 57)
        self.assertEqual(d["validated_frozen_inner_folds"], 734)
        self.assertEqual(len(d["suites"]), 5)
        self.assertIn("leave_one_domain_out", d["suites"])
        self.assertIn("structured_plus_tfidf_ranker", d["suites"]["leave_one_domain_out"])

    def test_checked_in_tie_preserving_abstention_ablation_and_pi0_motivation(self) -> None:
        p = STUDY_DIR / "results" / "abstention_ablation_and_pi0_recovery.json"
        if not p.is_file():
            self.skipTest("abstention_ablation_and_pi0_recovery.json not generated yet")
        d = json.loads(p.read_text(encoding="utf-8"))
        ab = d["abstention_feature_ablation"]
        self.assertEqual(ab["n_panels"], 985)
        self.assertEqual(ab["n_studies"], 51)
        self.assertEqual(ab["n_tied_panels"] + ab["n_untied_panels"], 985)
        self.assertIn("tie_indicator_only", ab["feature_ablation"])
        tp = ab["tie_preserving_permutation_null_100x"]
        self.assertEqual(tp["uncertainty_only"]["n_permutations"], 100)
        self.assertIn("untied_panels_only", ab)
        self.assertGreater(ab["untied_panels_only"]["n_panels"], 100)
        mg = d["empirical_pi0_motivation"]["marin_grug_reference_retention"]
        self.assertLess(
            mg["regret_with_reference_retention"],
            mg["regret_without_reference_retention"],
        )

    def test_checked_in_untied_abstention_all_rankers(self) -> None:
        p = STUDY_DIR / "results" / "untied_abstention_all_rankers.json"
        if not p.is_file():
            self.skipTest("untied_abstention_all_rankers.json not generated yet")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(d["suites"]), 4)
        for sid in (
            "coding_leave_one_decision_out",
            "finance_leave_one_study_out",
            "materials_leave_one_study_out",
            "leave_one_domain_out",
        ):
            u = d["suites"][sid]["structured_plus_tfidf_ranker"]["untied_panels_only"]
            self.assertIn("cardinality_only", u["metrics"])
            self.assertIn("raw_margin_only", u["metrics"])
            self.assertIn("n_untied_size2_panels", u)
            self.assertIn("margin_only", u["study_clustered_ci95"])
            # Cardinality alone matches or beats z-scored margin on every suite
            self.assertGreaterEqual(
                u["metrics"]["cardinality_only"]["roc_auc"],
                u["metrics"]["margin_only"]["roc_auc"] - 1e-6,
            )


if __name__ == "__main__":
    unittest.main()
