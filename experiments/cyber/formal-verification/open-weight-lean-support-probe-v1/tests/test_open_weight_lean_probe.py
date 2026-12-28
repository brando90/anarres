#!/usr/bin/env python3
"""Unit tests for open-weight-lean-support-probe-v1."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_open_lean_probe as olp  # noqa: E402


class OpenWeightLeanProbeTests(unittest.TestCase):
    def test_taint_rejection_blocks_sorry_admit_and_custom_axioms(self) -> None:
        task = {
            "header": "import Mathlib\n",
            "statement_prefix": "theorem t0 (n : Nat) : n + 0 = n := by",
            "theorem_name": "t0",
        }
        called = {"count": 0}

        def fake_checker(_code: str) -> tuple[str, str]:
            called["count"] += 1
            return "ok", "'t0' depends on axioms: [propext]"

        for bad in ("  sorry", "  admit", "axiom cheat : False\n  exact False.elim cheat"):
            res = olp.grade_attempt(task, bad, checker_fn=fake_checker)
            self.assertEqual(res["status"], "integrity_taint")
            self.assertEqual(res["strict_pass"], 0)
        self.assertEqual(called["count"], 0)

    def test_unapproved_or_missing_axiom_output_fails_closed(self) -> None:
        task = {
            "header": "import Mathlib\n",
            "statement_prefix": "theorem t1 : True := by",
            "theorem_name": "t1",
        }

        res_bad = olp.grade_attempt(
            task,
            "  trivial",
            checker_fn=lambda _c: ("ok", "'t1' depends on axioms: [propext, Lean.ofReduceBool]"),
        )
        self.assertEqual(res_bad["status"], "integrity_taint")
        self.assertEqual(res_bad["strict_pass"], 0)

        res_missing = olp.grade_attempt(
            task,
            "  trivial",
            checker_fn=lambda _c: ("ok", ""),
        )
        self.assertEqual(res_missing["status"], "integrity_taint")
        self.assertEqual(res_missing["reason"], "missing_axiom_confirmation")

        res_ok = olp.grade_attempt(
            task,
            "  trivial",
            checker_fn=lambda _c: ("ok", "'t1' does not depend on any axioms"),
        )
        self.assertEqual(res_ok["status"], "confirmed_pass")
        self.assertEqual(res_ok["strict_pass"], 1)

    def test_intermediate_have_by_not_truncated(self) -> None:
        proof = "  have h : True := by trivial\n  exact h"
        body = olp.extract_proof_body(proof)
        self.assertIn("have h : True := by trivial", body)
        self.assertIn("exact h", body)

    def test_unmatched_closing_fence_stripped(self) -> None:
        proof = "  omega\n```"
        body = olp.extract_proof_body(proof)
        self.assertNotIn("```", body)
        self.assertIn("omega", body)

    def test_infra_timeout_never_folds_into_scientific_reward_zero(self) -> None:
        task = {
            "header": "import Mathlib\n",
            "statement_prefix": "theorem t2 : True := by",
            "theorem_name": "t2",
        }
        res = olp.grade_attempt(
            task, "  trivial", checker_fn=lambda _c: ("infra_timeout", "exceeded 25s")
        )
        self.assertEqual(res["status"], "infra_timeout")
        self.assertIsNone(res["strict_pass"])

        # All-timeout environment must report None (unavailable), never 0.0
        m_all_timeout = olp.compute_env_metrics(
            [
                {
                    "task_id": "t_timeout",
                    "attempts": [
                        {"strict_pass": None, "status": "infra_timeout", "generated_tokens": 50}
                        for _ in range(8)
                    ],
                }
            ]
        )
        self.assertEqual(m_all_timeout["n_scored_tasks"], 0)
        self.assertIsNone(m_all_timeout["pass_at_1"])
        self.assertIsNone(m_all_timeout["pass_at_8"])
        self.assertIsNone(m_all_timeout["rho_per_1m_tokens"])

    def test_duplicate_task_id_raises(self) -> None:
        dup = [
            {
                "task_id": "dup_task",
                "attempts": [
                    {"strict_pass": 1, "status": "confirmed_pass", "generated_tokens": 10}
                ],
            },
            {
                "task_id": "dup_task",
                "attempts": [{"strict_pass": 0, "status": "compile_error", "generated_tokens": 10}],
            },
        ]
        with self.assertRaises(ValueError):
            olp.compute_env_metrics(dup)

    def test_rho_and_h_computation_excludes_infra_failures(self) -> None:
        records = [
            {
                "task_id": "t0",
                "attempts": [
                    {"strict_pass": 1, "status": "confirmed_pass", "generated_tokens": 100},
                    {"strict_pass": 0, "status": "compile_error", "generated_tokens": 100},
                    {"strict_pass": None, "status": "infra_timeout", "generated_tokens": 999},
                ],
            },
            {
                "task_id": "t1",
                "attempts": [
                    {"strict_pass": 1, "status": "confirmed_pass", "generated_tokens": 100},
                    {"strict_pass": 1, "status": "confirmed_pass", "generated_tokens": 100},
                ],
            },
        ]
        m = olp.compute_env_metrics(records, seed=42)
        self.assertEqual(m["total_attempts"], 5)
        self.assertEqual(m["scored_attempts"], 4)
        self.assertEqual(m["infra_failures"], 1)
        self.assertEqual(m["total_generated_tokens"], 400)
        self.assertEqual(m["mixed_group_count"], 1)
        self.assertAlmostEqual(m["total_admitted_advantage_mass"], 2.0, places=9)
        self.assertAlmostEqual(m["rho_per_1m_tokens"], 1e6 * 2.0 / 400.0, places=6)
        self.assertAlmostEqual(m["H_effective_coverage"], 0.5, places=9)

    def test_checked_in_source_qualification_has_unique_ids_and_valid_totals(self) -> None:
        q_path = STUDY_DIR / "results" / "lean422_source_qualification.json"
        if not q_path.is_file():
            self.skipTest("lean422_source_qualification.json not synced yet")
        q = json.loads(q_path.read_text(encoding="utf-8"))
        self.assertEqual(q["totals"]["pool_total"], 426)
        self.assertEqual(
            q["totals"]["lean422_header_qualified"],
            sum(v["lean422_header_qualified"] for v in q["source_qualification"].values()),
        )
        self.assertEqual(
            q["totals"]["selected_for_probe"],
            sum(len(v) for v in q["frozen_panel_task_ids"].values()),
        )
        all_ids: list[str] = []
        for env_id, tids in q["frozen_panel_task_ids"].items():
            self.assertEqual(len(tids), q["source_qualification"][env_id]["selected_for_probe"])
            for tid in tids:
                self.assertNotIn("::test", tid.lower())
            all_ids.extend(tids)
        self.assertEqual(len(all_ids), len(set(all_ids)), "Duplicate task_id in frozen panel")

    def test_checked_in_probe_constant_zero_spearman_is_null(self) -> None:
        p_path = STUDY_DIR / "results" / "open_weight_lean_probe_results.json"
        if not p_path.is_file():
            self.skipTest("open_weight_lean_probe_results.json not generated yet")
        doc = json.loads(p_path.read_text(encoding="utf-8"))
        self.assertIsNone(doc["cross_policy_rho_agreement"]["spearman_r"])
        self.assertIsNone(doc["cross_policy_rho_agreement"]["kendall_tau"])


if __name__ == "__main__":
    unittest.main()
