#!/usr/bin/env python3
"""Unit tests for cross-domain-synthesis-v1 (v2 zero-hardcoding per-intervention ledger)."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_DIR.parents[2]
SUMMARY_PATH = STUDY_DIR / "results" / "cross_domain_synthesis_summary.json"
MACROS_PATH = STUDY_DIR / "results" / "paper_macros.tex"


class CrossDomainSynthesisTests(unittest.TestCase):
    def test_summary_hashes_match_live_inputs(self) -> None:
        if not SUMMARY_PATH.is_file():
            self.skipTest("cross_domain_synthesis_summary.json not generated yet")
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(summary["input_provenance"]), 20)
        for item in summary["input_provenance"]:
            p = REPO_ROOT / item["path"]
            self.assertTrue(p.is_file(), f"Missing input: {item['path']}")
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, item["sha256"], f"Digest drift on {item['path']}")

    def test_per_intervention_chronology_tags_are_strict(self) -> None:
        if not SUMMARY_PATH.is_file():
            self.skipTest("cross_domain_synthesis_summary.json not generated yet")
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        allowed = {
            "prospective",
            "prospective_with_caveat",
            "prospective_negative",
            "shadow",
            "retrospective",
            "source_qualification_only",
        }
        ledger = summary["per_intervention_chronology_ledger"]
        self.assertGreaterEqual(len(ledger), 19)
        for row in ledger:
            self.assertIn(row["chronology"], allowed)

    def test_generated_figures_and_macros_exist_and_stay_compact(self) -> None:
        if not SUMMARY_PATH.is_file():
            self.skipTest("cross_domain_synthesis_summary.json not generated yet")
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(summary["generated_figures"]), 12)
        for rel in summary["generated_figures"]:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing figure: {rel}")
            self.assertLess(p.stat().st_size, 1024 * 1024)
        self.assertTrue(MACROS_PATH.is_file())
        tex = MACROS_PATH.read_text(encoding="utf-8")
        for macro in (
            "\\LeanTheoremsVerified",
            "\\MathFourteenBRMSE",
            "\\AblTieIndAUC",
            "\\AblUntiedMarginAUC",
            "\\CfaMFiveRegret",
            "\\VeroSolPassed",
            "\\MbppRhoSampledRegret",
            "\\MbppRhoGreedyRegret",
            "\\GoedelStrictPasses",
        ):
            self.assertIn(macro, tex)


if __name__ == "__main__":
    unittest.main()
