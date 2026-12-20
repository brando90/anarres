import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "build_mochi_starting_policy_probe_plan", ROOT / "build_mochi_starting_policy_probe_plan.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class MochiStartingPolicyProbePlanTest(unittest.TestCase):
    def test_checked_in_artifact_is_current(self) -> None:
        expected = json.dumps(MODULE.build(), indent=2, sort_keys=True) + "\n"
        self.assertEqual(MODULE.OUTPUT.read_text(encoding="utf-8"), expected)

    def test_plan_uses_the_actual_campaign_initializer(self) -> None:
        plan = MODULE.build()
        self.assertEqual(plan["starting_policy"]["id"], "mochi_v5_sft_step_2100")
        self.assertEqual(
            len(plan["starting_policy"]["matched_pooled_scored_attempt_verifier_reward_interval"]),
            2,
        )
        self.assertEqual(
            plan["starting_policy"]["export_manifest_sha256"],
            "b4b8316a9b74556543e2eb4ed433436e31dd0d9b93c1f888d3ee0cd3b2ee01b1",
        )

    def test_probe_bank_covers_development_sources_once(self) -> None:
        plan = MODULE.build()
        bank = plan["source_probe_bank"]
        source_count = plan["development_panel"]["source_count"]
        self.assertEqual(source_count, 26)
        self.assertEqual(
            bank["planned_attempts"],
            source_count * bank["prompt_groups_per_source"] * bank["attempts_per_prompt_group"],
        )
        self.assertTrue(bank["no_optimizer_updates"])

    def test_direct_mixture_probes_use_the_generation_only_route(self) -> None:
        plan = MODULE.build()
        direct = plan["direct_mixture_probes"]
        self.assertEqual(direct["planned_development_attempts"], 7 * 64 * 8)
        self.assertEqual(direct["planned_prospective_attempts"], 4 * 64 * 8)
        self.assertTrue(direct["no_optimizer_updates"])
        self.assertEqual(
            plan["execution_route"]["entrypoint"], "skyrl_train.entrypoints.main_generate"
        )
        self.assertEqual(
            plan["execution_route"]["pipeline_binding"],
            "experiments.post_training.long_loop.evaluation.configured_evaluation_step",
        )
        self.assertEqual(plan["execution_route"]["training_inputs"], [])
        self.assertEqual(plan["execution_route"]["eval_n_samples_per_prompt"], 8)
        retention = plan["execution_route"]["trajectory_retention"]
        self.assertEqual(retention["phases"], ["eval"])
        self.assertEqual(retention["eval_sample_fraction"], 1.0)
        self.assertTrue(retention["required"])
        runtime = plan["execution_route"]["runtime_requirements"]
        self.assertEqual(runtime["minimum_trajectory_record_schema_version"], 8)
        self.assertEqual(
            runtime["required_disposition_fields"], ["loss_eligible", "baseline_eligible"]
        )

    def test_admission_is_replayed_exactly_or_withheld(self) -> None:
        plan = MODULE.build()
        replay = plan["admission_replay"]
        self.assertIn("exact pinned campaign revision", replay["implementation_contract"][0])
        self.assertIn("Never infer", replay["abstention_rule"])
        self.assertEqual(plan["execution_stages"][0]["planned_attempts"], 8 * 8)
        self.assertEqual(plan["execution_stages"][1]["planned_attempts"], 26 * 16 * 8 + 7 * 64 * 8)
        self.assertEqual(plan["execution_stages"][2]["planned_attempts"], 4 * 64 * 8)

    def test_target_selection_waits_for_source_qualification(self) -> None:
        selection = MODULE.build()["target_selection"]
        self.assertIsNone(selection["selected_candidate"])
        self.assertEqual(selection["candidate_count"], 93)
        self.assertEqual(selection["metadata_only_ranking_top_10"][0]["candidate_id"], "v3-mix-005")
        self.assertEqual(selection["metadata_only_ranking_top_10"][0]["new_sources"], [])


if __name__ == "__main__":
    unittest.main()
