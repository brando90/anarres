#!/usr/bin/env python3
"""Unit tests for prospective-lean4-grpo-v1."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_lean4_prospective_grpo as l4  # noqa: E402


class Lean4ProspectiveGrpoTests(unittest.TestCase):
    def test_natural_split_strictly_disjoint_and_balanced(self) -> None:
        tasks = []
        recs = {}
        for src in ("minif2f_val_olympiad", "minif2f_val_foundations", "proofnet_val_undergrad"):
            for i in range(48):
                tid = f"{src}::t{i:02d}"
                tasks.append(
                    {
                        "task_id": tid,
                        "environment_id": src,
                        "header": "import Mathlib\n",
                        "statement_prefix": f"theorem t{i} : True := by",
                        "theorem_name": f"t{i}",
                    }
                )
                recs[tid] = {
                    "task_id": tid,
                    "pass_at_1": 0.5,
                    "pass_at_8": 1.0,
                    "total_tokens": 800,
                    "mean_tokens": 100.0,
                    "advantage_mass": 4.0,
                    "rho_per_1m_tokens": 5000.0,
                }
        split = l4.construct_lean_disjoint_split(tasks, recs, eval_size=36, env_size=27, seed=42)
        self.assertEqual(len(split["eval_tasks"]), 36)
        self.assertEqual(set(split["environments"].keys()), set(l4.ENV_NAMES))
        seen = [t["task_id"] for t in split["eval_tasks"]]
        for ename, items in split["environments"].items():
            self.assertEqual(len(items), 27, ename)
            seen.extend(t["task_id"] for t in items)
        self.assertEqual(len(seen), 144)
        self.assertEqual(len(set(seen)), 144)

    def test_checked_in_frozen_forecast_sha256_valid(self) -> None:
        res_dir = STUDY_DIR / "results"
        fc_path = res_dir / "FROZEN_LEAN4_PROSPECTIVE_FORECAST.json"
        sp_path = res_dir / "lean4_prospective_split.json"
        if not fc_path.is_file():
            self.skipTest("Frozen Lean 4 forecast not generated yet")
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        self.assertEqual(fc["split_file_sha256"], l4.sha256_file(sp_path))
        self.assertEqual(fc["forecast_content_sha256"], l4.sha256_obj(fc["predictors"]))

    def test_harvested_score_matches_frozen_forecast_and_8_arms(self) -> None:
        res_dir = STUDY_DIR / "results"
        fc_path = res_dir / "FROZEN_LEAN4_PROSPECTIVE_FORECAST.json"
        sc_path = res_dir / "LEAN4_PROSPECTIVE_GRPO_SCORE.json"
        if not sc_path.is_file():
            self.skipTest("Harvested Lean 4 GRPO score not present yet")
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        self.assertTrue(sc["forecast_sha256_verified"])
        self.assertEqual(sc["forecast_file_sha256"], l4.sha256_file(fc_path))
        self.assertEqual(sc["completed_rl_arms"], 8)
        arm_files = sorted((res_dir / "rl_arms").glob("lean4_arm_*.json"))
        self.assertEqual(len(arm_files), 8)

    def test_tampered_split_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sp = d / "lean4_prospective_split.json"
            sp.write_text('{"eval_tasks": []}\n', encoding="utf-8")
            fc = {
                "split_file_sha256": l4.sha256_file(sp),
                "forecast_content_sha256": l4.sha256_obj({"a": 1}),
                "predictors": {"a": 1},
            }
            (d / "FROZEN_LEAN4_PROSPECTIVE_FORECAST.json").write_text(
                json.dumps(fc), encoding="utf-8"
            )
            sp.write_text('{"eval_tasks": ["tampered"]}\n', encoding="utf-8")

            class Args:
                output_dir = d
                arms_dir = d

            with self.assertRaises(ValueError):
                l4.run_score(Args())


if __name__ == "__main__":
    unittest.main()
