"""The prospective run plan must stay consistent with the frozen protocol."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from anarres_chemistry_adapter.run_plan import (
    PROTOCOL_NAME,
    RUN_PLAN_NAME,
    run_plan_problems,
)
from anarres_chemistry_adapter.source import STUDY_ROOT, read_json


class RunPlanTests(unittest.TestCase):
    def _copy(self, tmp: str) -> Path:
        root = Path(tmp)
        for name in (PROTOCOL_NAME, RUN_PLAN_NAME):
            shutil.copy(STUDY_ROOT / name, root / name)
        return root

    def _edit(self, root: Path, mutate: Callable[[dict[str, Any]], object]) -> list[str]:
        path = root / RUN_PLAN_NAME
        plan = json.loads(path.read_text(encoding="utf-8"))
        mutate(plan)
        path.write_text(json.dumps(plan), encoding="utf-8")
        return run_plan_problems(root)

    def test_committed_plan_is_consistent_with_protocol(self) -> None:
        self.assertEqual(run_plan_problems(STUDY_ROOT), [])

    def test_matrix_and_budget_arithmetic(self) -> None:
        plan = read_json(STUDY_ROOT / RUN_PLAN_NAME)
        self.assertEqual(plan["run_matrix"]["run_count"], 24)
        self.assertEqual(len(set(plan["run_matrix"]["run_ids"])), 24)
        self.assertEqual(plan["compute_budget"]["episodes_per_run"], 300 * 16 * 8)
        self.assertEqual(plan["compute_budget"]["total_episodes"], 24 * 300 * 16 * 8)

    def test_plan_keeps_heldout_sealed_and_training_not_started(self) -> None:
        plan = read_json(STUDY_ROOT / RUN_PLAN_NAME)
        self.assertIs(plan["heldout_accessed"], False)
        self.assertEqual(plan["status"], "frozen_pending_review_no_training_started")
        self.assertEqual(plan["selection_rule"]["split"], "validation (150 tasks)")

    def test_protocol_change_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._copy(tmp)
            path = root / PROTOCOL_NAME
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            self.assertIn(
                "protocol_sha256 does not match the protocol file", run_plan_problems(root)
            )

    def test_inconsistent_budget_and_matrix_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            problems = self._edit(
                self._copy(tmp), lambda p: p["compute_budget"].__setitem__("total_episodes", 1)
            )
            self.assertIn("total_episodes does not match episodes_per_run x run count", problems)
        with tempfile.TemporaryDirectory() as tmp:
            problems = self._edit(self._copy(tmp), lambda p: p["run_matrix"]["run_ids"].pop())
            self.assertIn("run ids do not match candidates x KL x seeds", problems)

    def test_selection_split_and_ranking_are_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            problems = self._edit(
                self._copy(tmp), lambda p: p["selection_rule"].__setitem__("split", "heldout")
            )
            self.assertIn("selection must use the validation split only", problems)
        with tempfile.TemporaryDirectory() as tmp:
            problems = self._edit(
                self._copy(tmp), lambda p: p["predicted_ranking"]["ranking"].pop()
            )
            self.assertIn("predicted ranking must name every candidate once", problems)


if __name__ == "__main__":
    unittest.main()
