from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class NextMochiSftPanelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.panel = json.loads(
            (ROOT / "NEXT_MOCHI_SFT_PANEL_PROPOSAL.json").read_text(encoding="utf-8")
        )

    def test_panel_is_complete_factorial(self) -> None:
        candidates = self.panel["candidates"]
        coordinates = {
            (candidate["loop_filter"], candidate["wait_demonstrations"]) for candidate in candidates
        }
        self.assertEqual(coordinates, {(False, False), (False, True), (True, False), (True, True)})
        self.assertEqual(len({candidate["candidate_id"] for candidate in candidates}), 4)

    def test_panel_separates_non_environment_interventions(self) -> None:
        excluded = self.panel["excluded_from_this_panel"]
        self.assertIn("rollout-engine stall stopping", excluded)
        self.assertIn("RL antithrash penalties", excluded)
        self.assertIn("decoding repetition penalties", excluded)

    def test_panel_cannot_authorize_execution(self) -> None:
        self.assertEqual(self.panel["status"], "public_design_proposal_not_frozen")
        self.assertFalse(self.panel["execution_authorized"])
        self.assertIsNone(self.panel["starting_policy"]["checkpoint"])
        self.assertEqual(
            self.panel["candidate_construction_gates"]["current_status"],
            "blocked_until_candidates_are_materialized_and_qualified",
        )

    def test_panel_has_two_prediction_freezes(self) -> None:
        freezes = self.panel["prediction_freezes"]
        self.assertEqual(
            [freeze["stage"] for freeze in freezes],
            ["before Snowball training", "after Snowball scoring and before Mochi training"],
        )
        self.assertEqual(self.panel["validation_path"]["development"]["model"], "Snowball")
        self.assertEqual(self.panel["validation_path"]["prospective"]["model"], "Mochi")
        self.assertIn(
            "allocation regret against the best observed candidate and retaining the "
            "starting policy",
            self.panel["scoring"],
        )

    def test_snowball_cannot_select_mochi_without_incremental_value(self) -> None:
        conditions = {row["condition"]: row for row in self.panel["forecast_conditions"]}
        self.assertEqual(conditions["mochi_target_conditioned"]["role"], "primary")
        self.assertEqual(conditions["mochi_plus_snowball"]["role"], "gated ablation")
        gate = self.panel["snowball_use_gate"]
        self.assertIn("exclude Snowball", gate["default"])
        self.assertIn(
            "selecting a Mochi candidate from Snowball rank alone",
            gate["disallowed"],
        )

    def test_domain_lessons_define_baselines_and_regression_inputs(self) -> None:
        blocks = {row["block"] for row in self.panel["domain_derived_measurement_blocks"]}
        self.assertIn("behavioral-contract alignment", blocks)
        self.assertIn("trace and feedback integrity", blocks)
        baselines = self.panel["model_comparison"]["required_baselines"]
        self.assertIn("Snowball-rank-only transfer", baselines)
        self.assertIn("fixed-direction measurement score", baselines)
        regression = self.panel["regression_design"]
        self.assertIn("static task and workflow structure", regression["inputs"])
        self.assertIn("not sufficient", regression["disallowed_shortcut"])

    def test_loop_and_wait_candidates_have_distinct_gates(self) -> None:
        gates = self.panel["candidate_construction_gates"]
        self.assertTrue(any("no-op" in requirement for requirement in gates["loop_filter"]))
        self.assertTrue(
            any("real elapsed wait" in requirement for requirement in gates["wait_demonstrations"])
        )
        self.assertTrue(
            any("equal training-token" in requirement for requirement in gates["all_candidates"])
        )


if __name__ == "__main__":
    unittest.main()
