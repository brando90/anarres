#!/usr/bin/env python3
"""Unit tests for prospective-natural-math-rl-v2."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_natural_math_prospective_rl as nm  # noqa: E402


class NaturalMathProspectiveTests(unittest.TestCase):
    def test_rational_and_boxed_parser(self) -> None:
        self.assertEqual(nm.parse_exact_rational("42"), Fraction(42))
        self.assertEqual(nm.parse_exact_rational("-\\frac{3}{4}"), Fraction(-3, 4))
        self.assertEqual(nm.parse_exact_rational("\\dfrac{12}{8}"), Fraction(3, 2))
        self.assertEqual(nm.parse_exact_rational("$1,250.5"), Fraction(2501, 2))
        self.assertIsNone(nm.parse_exact_rational("2x + 1"))
        self.assertIsNone(nm.parse_exact_rational("\\sqrt{2}"))
        self.assertEqual(
            nm.extract_model_answer("Steps... therefore \\boxed{\\frac{5}{2}}."),
            Fraction(5, 2),
        )
        self.assertEqual(nm.grade_math_completion("Final: \\boxed{1.5}", "3/2")["strict_pass"], 1)
        self.assertEqual(nm.grade_math_completion("Final: \\boxed{2}", "3/2")["strict_pass"], 0)

    def test_natural_disjoint_cohorts_zero_overlap_and_dedup(self) -> None:
        gsm_tr = [
            {"question": f"GSM train q {i}", "answer": f"steps {'x' * (i % 20)} #### {i}"}
            for i in range(400)
        ]
        # Inject an exact duplicate of a test question into train to confirm test-first dedup
        gsm_te = [
            {"question": f"GSM test q {i}", "answer": f"steps {'y' * (i % 20)} #### {i}"}
            for i in range(200)
        ]
        gsm_tr.append({"question": "  gsm test q 0  ", "answer": "dup #### 0"})
        math_tr = [
            {
                "problem": f"Math train L12 {i}",
                "solution": f"so \\boxed{{{i}}}",
                "level": "Level 1" if i % 2 == 0 else "Level 2",
                "type": "Algebra",
            }
            for i in range(300)
        ] + [
            {
                "problem": f"Math train L45 {i}",
                "solution": f"so \\boxed{{{i}/2}}",
                "level": "Level 4" if i % 2 == 0 else "Level 5",
                "type": "Number Theory",
            }
            for i in range(300)
        ]
        math_te = [
            {
                "problem": f"Math test L12 {i}",
                "solution": f"so \\boxed{{{i}}}",
                "level": "Level 2",
                "type": "Algebra",
            }
            for i in range(100)
        ] + [
            {
                "problem": f"Math test L45 {i}",
                "solution": f"so \\boxed{{{i}}}",
                "level": "Level 5",
                "type": "Geometry",
            }
            for i in range(100)
        ]
        doc = nm.build_natural_disjoint_cohorts(
            gsm_tr, gsm_te, math_tr, math_te, n_cohorts=3, env_size=12, eval_size=16, seed=42
        )
        self.assertEqual(doc["n_cohorts"], 3)
        self.assertEqual(doc["total_unique_tasks_allocated"], 3 * (4 * 12 + 16))
        for cid, cdata in doc["cohorts"].items():
            self.assertEqual(len(cdata["eval_tasks"]), 16, cid)
            for t in cdata["eval_tasks"]:
                self.assertEqual(t["split"], "test")
            for ename in nm.ENV_NAMES:
                self.assertEqual(len(cdata["environments"][ename]), 12, f"{cid}:{ename}")
                for t in cdata["environments"][ename]:
                    self.assertEqual(t["split"], "train")

    def test_exact_sign_flip_and_holm(self) -> None:
        # 6/6 strictly negative differences -> exact one-sided p = 1/64 = 0.015625
        p = nm.exact_sign_flip_p([-0.2, -0.3, -0.1, -0.4, -0.25, -0.15], alternative="less")
        self.assertAlmostEqual(p, 1.0 / 64.0, places=9)
        adj = nm.holm_bonferroni({"a": 0.015625, "b": 0.03125, "c": 0.5, "d": 0.25})
        self.assertAlmostEqual(adj["a"], 0.0625, places=9)
        self.assertAlmostEqual(adj["b"], 0.09375, places=9)
        self.assertAlmostEqual(adj["d"], 0.5, places=9)
        self.assertAlmostEqual(adj["c"], 0.5, places=9)

    def test_tampered_forecast_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cp = d / "natural_math_cohorts.json"
            cp.write_text('{"cohorts": {}}\n', encoding="utf-8")
            fc = {
                "cohorts_file_sha256": nm.sha256_file(cp),
                "forecast_content_sha256": nm.sha256_obj({"p": {"anarres_rho": {}}}),
                "panels": {"p": {"predictors": {"anarres_rho": {}}}},
            }
            (d / "FROZEN_NATURAL_MATH_FORECAST.json").write_text(json.dumps(fc), encoding="utf-8")
            cp.write_text('{"cohorts": {"tampered": 1}}\n', encoding="utf-8")

            class Args:
                output_dir = d
                arms_dir = d

            with self.assertRaises(ValueError):
                nm.run_score(Args())

    def test_checked_in_frozen_forecast_integrity(self) -> None:
        fc_path = STUDY_DIR / "results" / "FROZEN_NATURAL_MATH_FORECAST.json"
        if not fc_path.is_file():
            self.skipTest("Frozen natural math forecast not generated yet")
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        self.assertEqual(fc["n_panels"], 18)
        self.assertEqual(fc["n_cohorts"], 6)
        self.assertEqual(fc["n_families"], 3)
        expected = nm.sha256_obj({pid: p["predictors"] for pid, p in fc["panels"].items()})
        self.assertEqual(fc["forecast_content_sha256"], expected)


if __name__ == "__main__":
    unittest.main()
