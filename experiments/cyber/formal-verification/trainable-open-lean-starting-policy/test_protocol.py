"""Unit tests for the trainable open Lean starting-policy protocol."""

from __future__ import annotations

import copy
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "trainable_open_lean_validate_protocol", ROOT / "scripts" / "validate_protocol.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TrainableOpenLeanProtocolTest(unittest.TestCase):
    """Check schema, Sol-matched invariants, and freeze-boundary failures."""

    def setUp(self) -> None:
        self.contract = MODULE.load_contract(ROOT / "protocol.template.json")

    def test_json_and_yaml_templates_validate_and_agree(self) -> None:
        json_contract = MODULE.load_contract(ROOT / "protocol.template.json")
        yaml_contract = MODULE.load_contract(ROOT / "protocol.template.yaml")
        MODULE.validate(json_contract)
        MODULE.validate(yaml_contract)
        self.assertEqual(json_contract, yaml_contract)

    def test_budget_tool_boundary_and_verifier_gates_match_sol(self) -> None:
        design = self.contract["probe_design"]
        self.assertEqual(design["maximum_wall_seconds_per_attempt"], 5400)
        self.assertEqual(design["maximum_agent_turns_per_attempt"], 100)
        self.assertEqual(design["maximum_output_tokens_per_call"], 16384)
        self.assertEqual(design["output_token_stop_threshold_per_attempt"], 200000)
        self.assertEqual(design["total_attempts"], 32)
        interface = self.contract["execution_interface"]
        self.assertEqual(interface["model_facing_tools"], ["sandbox_execute", "sandbox_read_file"])
        self.assertFalse(interface["mcp_servers_enabled"])
        self.assertFalse(interface["lean_lsp_tools_enabled"])
        self.assertFalse(interface["lean_mcp_tools_enabled"])
        self.assertEqual(self.contract["verifier_gates"]["strict_reward_one"], ["passed"])
        self.assertIn("check_incomplete", self.contract["verifier_gates"]["strict_reward_zero"])
        self.assertIn("sat_unverified", self.contract["verifier_gates"]["strict_reward_zero"])
        self.assertEqual(
            self.contract["verifier_gates"]["infrastructure_failure"],
            "never scored and never counted as zero",
        )

    def test_draft_cannot_authorize_execution_or_open_held_out_repositories(self) -> None:
        self.assertFalse(self.contract["execution_authorized"])
        self.assertFalse(
            self.contract["task_selection"]["qualification_and_prospective_repositories_opened"]
        )
        self.assertFalse(self.contract["next_after_qualification"]["training_authorized"])
        self.assertIsNone(self.contract["starting_policy"]["model_id"])

    def test_rejects_execution_authorization(self) -> None:
        contract = copy.deepcopy(self.contract)
        contract["execution_authorized"] = True
        with self.assertRaises(MODULE.ProtocolError):
            MODULE.validate(contract)

    def test_rejects_budget_drift(self) -> None:
        contract = copy.deepcopy(self.contract)
        contract["probe_design"]["maximum_agent_turns_per_attempt"] = 50
        with self.assertRaises(MODULE.ProtocolError):
            MODULE.validate(contract)

    def test_rejects_enabled_lean_mcp_tools(self) -> None:
        contract = copy.deepcopy(self.contract)
        contract["execution_interface"]["lean_mcp_tools_enabled"] = True
        with self.assertRaises(MODULE.ProtocolError):
            MODULE.validate(contract)

    def test_rejects_infrastructure_failure_as_reward_zero(self) -> None:
        contract = copy.deepcopy(self.contract)
        contract["verifier_gates"]["infrastructure_failure"] = "counted as zero"
        with self.assertRaises(MODULE.ProtocolError):
            MODULE.validate(contract)

    def test_rejects_hosted_sol_as_trainable_policy(self) -> None:
        contract = copy.deepcopy(self.contract)
        contract["status"] = MODULE.FROZEN_STATUS
        policy = contract["starting_policy"]
        policy["selection_status"] = "frozen"
        policy["model_id"] = "gpt-5.6-sol"
        policy["model_revision"] = "hosted"
        policy["license"] = "proprietary"
        policy["local_artifact_digest"] = "sha256:" + ("0" * 64)
        policy["harness"] = "run_codex_sol_probe.py"
        policy["harness_sha256"] = "0" * 64
        policy["harness_version"] = "1.2.1"
        policy["prompt_sha256"] = "0" * 64
        policy["decoding"] = {"temperature": "model default"}
        policy["inference_runtime"] = "openai-responses"
        policy["inference_receipt"] = "none"
        contract["execution_interface"]["route_qualification_receipt"] = "receipt.json"
        contract["execution_interface"]["runtime_image_id"] = "sha256:" + ("1" * 64)
        contract["probe_design"]["task_digests"] = {"primepy:proof": {}}
        with self.assertRaises(MODULE.ProtocolError):
            MODULE.validate(contract)

    def test_rejects_hash_tampering(self) -> None:
        contract = copy.deepcopy(self.contract)
        contract["source"]["source_pin_sha256"] = "0" * 64
        with self.assertRaises(MODULE.ProtocolError):
            MODULE.validate(contract)

    def test_rejects_disabled_verifier_gate_flags(self) -> None:
        flags = [
            field
            for field in self.contract["verifier_gates"]
            if field in MODULE.REQUIRED_TRUE_VERIFIER_GATES or field.startswith("reject_")
        ]
        self.assertGreaterEqual(len(flags), 8)
        for field in flags:
            with self.subTest(field=field):
                contract = copy.deepcopy(self.contract)
                contract["verifier_gates"][field] = False
                with self.assertRaises(MODULE.ProtocolError):
                    MODULE.validate(contract)

    def test_rejects_empty_or_wrong_development_repositories(self) -> None:
        for repositories in (
            [],
            ["primepy"],
            ["piggybank-v2", "verified-bitmasks", "primepy", "unicode-v2"],
            ["arithmetic-v2", "primepy", "verified-bitmasks", "piggybank-v2"],
        ):
            with self.subTest(repositories=repositories):
                contract = copy.deepcopy(self.contract)
                contract["task_selection"]["repositories"] = repositories
                with self.assertRaises(MODULE.ProtocolError):
                    MODULE.validate(contract)

    def test_rejects_weakened_computed_after(self) -> None:
        for value in (
            "every queue entry has a receipt",
            "every queue entry has a scored receipt",
            "measurement may proceed with incomplete receipts",
        ):
            with self.subTest(computed_after=value):
                contract = copy.deepcopy(self.contract)
                contract["measurement"]["computed_after"] = value
                with self.assertRaises(MODULE.ProtocolError):
                    MODULE.validate(contract)

    def test_computed_after_requires_scored_or_integrity_failure_receipt(self) -> None:
        self.assertEqual(self.contract["measurement"]["computed_after"], MODULE.COMPUTED_AFTER)
        self.assertIn("scored or integrity-failure receipt", MODULE.COMPUTED_AFTER)
        self.assertIn("abstention", MODULE.COMPUTED_AFTER)
        self.assertEqual(
            self.contract["task_selection"]["repositories"],
            list(MODULE.DEVELOPMENT_REPOSITORIES),
        )

    def test_checklist_lists_remaining_freeze_work(self) -> None:
        remaining = MODULE.remaining_checklist(self.contract)
        self.assertGreaterEqual(len(remaining), 6)
        self.assertTrue(any("trainable open-weight" in item for item in remaining))
        self.assertTrue(any("3-to-6" in item for item in remaining))

    def test_released_sol_measurement_hash_is_cited(self) -> None:
        measurement = json.loads(
            (MODULE.REPOSITORY_ROOT / self.contract["matched_reference"]["measurement"]).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(measurement["decision"], "ready")
        self.assertEqual(
            MODULE.digest(
                MODULE.REPOSITORY_ROOT / self.contract["matched_reference"]["measurement"]
            ),
            self.contract["matched_reference"]["measurement_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
