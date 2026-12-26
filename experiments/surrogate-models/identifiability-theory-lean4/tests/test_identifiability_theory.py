#!/usr/bin/env python3
"""Unit tests for identifiability-theory-lean4."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import verify_lean_theorems as vlt  # noqa: E402


class IdentifiabilityTheoryTests(unittest.TestCase):
    def test_exact_fraction_checks_pass(self) -> None:
        res = vlt.run_exact_fraction_checks()
        self.assertGreaterEqual(res["exact_fraction_checks_passed"], 1300)

    def test_checked_in_receipt_matches_lean_source(self) -> None:
        if not vlt.RECEIPT_PATH.is_file():
            self.skipTest("lean_verification_receipt.json not generated yet")
        receipt = json.loads(vlt.RECEIPT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(receipt["theorems_verified"], 8)
        self.assertEqual(receipt["sorry_count"], 0)
        self.assertTrue(receipt["all_axioms_standard_or_empty"])
        self.assertEqual(
            receipt["lean_file_sha256"],
            hashlib.sha256(vlt.LEAN_FILE.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
