import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "build_mochi_rl_campaign_freeze", ROOT / "build_mochi_rl_campaign_freeze.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class MochiRLCampaignFreezeTest(unittest.TestCase):
    def test_checked_in_artifact_is_current(self) -> None:
        expected = json.dumps(MODULE.build(), indent=2, sort_keys=True) + "\n"
        self.assertEqual(MODULE.OUTPUT.read_text(encoding="utf-8"), expected)

    def test_freeze_keeps_opened_and_target_candidates_disjoint(self) -> None:
        result = MODULE.build()
        cutoff = MODULE.read_object(MODULE.CUTOFF)
        opened = {row["candidate_id"] for row in cutoff["observed_outcomes"]}
        targets = set(result["prediction_targets"]["candidate_ids"])
        self.assertFalse(opened & targets)
        self.assertEqual(len(opened), 7)
        self.assertEqual(len(targets), 93)

    def test_failed_static_baseline_forces_abstention(self) -> None:
        result = MODULE.build()
        audit = result["candidate_conditioned_baseline_audit"]
        self.assertFalse(audit["advancement_gate"]["passed"])
        self.assertEqual(result["prediction"]["candidate_specific_ordering"], "abstain")
        self.assertEqual(result["prediction"]["selected_candidate"], "v2-mix-026")

    def test_pass_at_one_is_not_used_as_the_campaign_outcome_statistic(self) -> None:
        cutoff = MODULE.read_object(MODULE.CUTOFF)
        self.assertEqual(cutoff["campaign_initializer"]["id"], "mochi_v5_sft_step_2100")
        self.assertEqual(cutoff["campaign_initializer"]["binary_pass_at_1"], 0.5819)
        self.assertEqual(
            len(
                cutoff["campaign_initializer"][
                    "matched_pooled_scored_attempt_verifier_reward_interval"
                ]
            ),
            2,
        )
        self.assertEqual(cutoff["noncomparable_reference"]["id"], "mochi_sft_step_400407")
        self.assertNotIn("delta_vs_published_reference", cutoff["observed_outcomes"][0])

    def test_all_development_candidates_are_above_the_repaired_initializer_interval(self) -> None:
        result = MODULE.build()
        self.assertEqual(
            result["development_evidence"]["candidates_strictly_above_initializer_interval"],
            7,
        )


if __name__ == "__main__":
    unittest.main()
