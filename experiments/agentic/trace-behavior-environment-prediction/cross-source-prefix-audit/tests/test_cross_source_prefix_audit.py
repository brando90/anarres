"""Unit tests for trace cross-source prefix audit."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "trace_cross_source_audit", EXP_DIR / "run_cross_source_prefix_audit.py"
)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


class TraceCrossSourceAuditTests(unittest.TestCase):
    def test_exact_reproduction_of_checked_in_evidence(self) -> None:
        out = MOD.run_all()
        self.assertEqual(out["cross_source_decoupling"]["record_count"], 6584)
        self.assertEqual(out["cross_source_decoupling"]["axes_evaluated"], 4)
        self.assertFalse(out["cross_source_decoupling"]["cross_split_gate_passed"])
        self.assertFalse(out["prefix_attrition_audit"]["beats_fold_rate_on_proper_score"])
        self.assertEqual(out["environment_bridge_audit"]["step0_records"], 299)
        self.assertEqual(out["environment_bridge_audit"]["step0_nonzero_loop_records"], 1)
        self.assertFalse(out["overall_surrogate_advancement"]["qualified_for_surrogate_inclusion"])

    def test_decoupling_detection_logic(self) -> None:
        out = MOD.run_all()
        by_axis = {r["holdout_axis"]: r for r in out["axis_table"]}
        self.assertTrue(by_axis["harness"]["auc_up_but_logloss_worse_decoupled"])
        self.assertTrue(by_axis["source"]["auc_up_but_logloss_worse_decoupled"])
        self.assertTrue(by_axis["model"]["strictly_passes_ll_ci"])


if __name__ == "__main__":
    unittest.main()
