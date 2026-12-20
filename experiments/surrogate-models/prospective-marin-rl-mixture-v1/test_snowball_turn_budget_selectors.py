#!/usr/bin/env python3
"""Checks for the Snowball turn-budget selector audit."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class SnowballTurnBudgetSelectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads((HERE / "SNOWBALL_TURN_BUDGET_SELECTOR_AUDIT.json").read_text())

    def test_generated_audit_is_current(self) -> None:
        subprocess.run(
            [sys.executable, str(HERE / "audit_snowball_turn_budget_selectors.py"), "--check"],
            check=True,
        )

    def test_density_and_coverage_make_different_decisions(self) -> None:
        selectors = {row["selector"]: row for row in self.audit["selectors"]}
        self.assertEqual(
            selectors["informative_groups_per_million_response_tokens"]["selected_cap_tokens"],
            16384,
        )
        self.assertEqual(selectors["informative_group_fraction"]["selected_cap_tokens"], 49152)
        self.assertEqual(selectors["lowest_length_stop_fraction"]["selected_cap_tokens"], 49152)

    def test_density_selector_incurred_vector_regret(self) -> None:
        selectors = {row["selector"]: row for row in self.audit["selectors"]}
        regret = selectors["informative_groups_per_million_response_tokens"]["regret"]
        self.assertEqual(
            regret,
            {"positive_outcomes": 7, "exact_passes": 6, "excess_length_stops": 4},
        )
        self.assertIn("One panel cannot validate", self.audit["boundary"])


if __name__ == "__main__":
    unittest.main()
