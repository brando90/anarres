#!/usr/bin/env python3
"""Unit tests for prospective-pi0-surrogate-validation-v1."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_mbpp_prospective_rl as rl  # noqa: E402
import run_prospective_surrogate_protocol as proto  # noqa: E402


class ProspectivePi0ValidationTests(unittest.TestCase):
    def test_exact_grpo_advantage_mass(self) -> None:
        self.assertEqual(rl.compute_group_advantage_mass([0, 0, 0, 0]), 0.0)
        self.assertEqual(rl.compute_group_advantage_mass([1, 1, 1, 1]), 0.0)
        # G=8, k=4 -> 2*4*4/7 = 32/7
        self.assertAlmostEqual(
            rl.compute_group_advantage_mass([1, 1, 1, 1, 0, 0, 0, 0]), 32.0 / 7.0, places=9
        )

    def test_python_executor_pass_fail_and_extract(self) -> None:
        raw = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\n"
        code = rl.extract_python_code(raw)
        ok = rl.execute_python_tests(code, "", ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
        self.assertEqual(ok["status"], "confirmed_pass")
        self.assertEqual(ok["strict_pass"], 1)

        bad = rl.execute_python_tests(
            "def add(a, b):\n    return a - b\n", "", ["assert add(2, 3) == 5"]
        )
        self.assertEqual(bad["status"], "test_fail")
        self.assertEqual(bad["strict_pass"], 0)

    def test_disjoint_four_envs_equal_size(self) -> None:
        recs = [
            {
                "task_id": f"t_{i:03d}",
                "pass_at_1": (i % 9) / 8.0,
                "mean_tokens": 60.0 + (i % 5) * 20.0,
                "advantage_mass": 4.0 if 0 < (i % 9) < 8 else 0.0,
                "rho_per_1m_tokens": (5000.0 / (60.0 + (i % 5) * 20.0)) if 0 < (i % 9) < 8 else 0.0,
                "attempts": [],
            }
            for i in range(40)
        ]
        envs = rl.construct_four_disjoint_envs(recs, env_size=8, seed=42)
        self.assertEqual(set(envs.keys()), set(rl.ENV_NAMES))
        seen: list[str] = []
        for ename, items in envs.items():
            self.assertEqual(len(items), 8, ename)
            seen.extend(x["task_id"] for x in items)
        self.assertEqual(len(seen), len(set(seen)))

    def test_sha256_tamper_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            inp = d / "PROSPECTIVE_INPUTS.jsonl"
            inp.write_text('{"candidate_key":"a"}\n', encoding="utf-8")
            fc = {
                "prospective_inputs_sha256": proto.sha256_file(inp),
                "forecast_content_sha256": proto.sha256_obj({"p": 1}),
                "panels": {"p": 1},
            }
            (d / "FROZEN_PROSPECTIVE_FORECAST.json").write_text(json.dumps(fc), encoding="utf-8")
            # Tamper with inputs
            inp.write_text('{"candidate_key":"tampered"}\n', encoding="utf-8")

            class Args:
                results_dir = d
                arms_dir = d

            with self.assertRaises(ValueError):
                proto.run_score(Args())

    def test_exact_010_regret_and_random_expectations(self) -> None:
        # Exact (220 - 219) / (220 - 210) == 0.10 must NOT trigger fail_gt_010
        rec = {
            "panel_key": "p0",
            "study_key": "s0",
            "cohort_id": "cohort_A",
            "pi0": {"sampled_pass_at_1": 215.0 / 640.0},
            "outcomes": {
                "sampled_pass_at_1": {
                    "E_high_rho": 219.0 / 640.0,
                    "E_easy_saturated": 220.0 / 640.0,
                    "E_uniform_mix": 218.0 / 640.0,
                    "E_hard_frontier": 210.0 / 640.0,
                }
            },
            "forecast": {
                "predictors": {
                    "anarres_rho": {
                        "scores_by_env": {
                            "E_high_rho": 100.0,
                            "E_easy_saturated": 50.0,
                            "E_uniform_mix": 70.0,
                            "E_hard_frontier": 10.0,
                        },
                        "raw_margin": 30.0,
                        "margin_z": 1.0,
                        "is_tied": False,
                    }
                }
            },
        }
        res = proto._score_panel_set(
            [rec], ["anarres_rho", "random_uniform"], metric_key="sampled_pass_at_1"
        )
        self.assertEqual(res["predictors"]["anarres_rho"]["abstention"]["n_fail_gt_010"], 0)
        # Random uniform win rate must be 0.25 (not truncated to 0) and expected harm > 0
        self.assertAlmostEqual(
            res["predictors"]["random_uniform"]["best_arm_win_count"], 0.25, places=6
        )
        self.assertAlmostEqual(
            res["predictors"]["random_uniform"]["mean_harm_below_pi0"],
            (5.0 / 640.0) / 4.0,
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
