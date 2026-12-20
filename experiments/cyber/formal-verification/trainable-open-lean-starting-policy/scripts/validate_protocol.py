#!/usr/bin/env python3
"""CPU-only validation and freeze checklist for the trainable Lean protocol.

The script checks the draft contract against the frozen GPT-5.6 Sol budget,
Lean tool boundary, and verifier gates. It never contacts a model, opens a
held-out repository, or authorizes execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = STUDY_ROOT.parents[3]
SCHEMA_VERSION = "anarres.formal-verification-trainable-open-lean-starting-policy.v1"
DRAFT_STATUS = "draft_before_policy_nomination"
FROZEN_STATUS = "frozen_before_model_attempts"
SOL_BUDGET = {
    "maximum_wall_seconds_per_attempt": 5400,
    "maximum_agent_turns_per_attempt": 100,
    "maximum_output_tokens_per_call": 16384,
    "output_token_stop_threshold_per_attempt": 200000,
}
SOL_TOOLS = ("sandbox_execute", "sandbox_read_file")
SOL_SANDBOX_METHODS = ("sandbox/execute", "sandbox/readFile")
DEVELOPMENT_REPOSITORIES = (
    "piggybank-v2",
    "verified-bitmasks",
    "primepy",
    "arithmetic-v2",
)
REQUIRED_TRUE_VERIFIER_GATES = (
    "fresh_slot_only_grading",
    "trusted_axiom_recheck",
    "reject_sorry",
    "reject_unapproved_axioms",
    "reject_changed_theorem_statements",
    "reject_weakened_specifications",
    "reject_hidden_reference_proofs",
    "reject_vacuous_claims",
)
COMPUTED_AFTER = (
    "every queue entry has a scored or integrity-failure receipt; "
    "if any queue entry lacks that receipt, the release records an abstention "
    "and computes no measurement"
)
STRICT_REWARD_ZERO = (
    "unfilled",
    "overfilled",
    "sorry_leaked",
    "axiom_leaked",
    "slot_body_tainted",
    "build_error",
    "unpaired_sat",
    "unsafe_keyword",
    "impl_oracle",
    "axiom_recheck_failed",
    "check_incomplete",
    "sat_unverified",
)
SUPPORT_GATES = {
    "minimum_repositories_with_nonzero_verified_coverage": 2,
    "minimum_mixed_specification_groups": 8,
    "minimum_pooled_strict_success": 0.01,
    "maximum_pooled_strict_success": 0.8,
}
READINESS_GATES = {
    "requires_support_gate": True,
    "minimum_repositories_with_mixed_groups_in_each_mode": 2,
    "minimum_mixed_specification_groups_after_leaving_out_any_repository": 8,
}
HASHED_INPUTS = (
    ("matched_reference", "protocol", "protocol_sha256"),
    ("matched_reference", "analysis_contract", "analysis_contract_sha256"),
    ("matched_reference", "containment_contract", "containment_contract_sha256"),
    ("matched_reference", "task_boundary_receipt", "task_boundary_receipt_sha256"),
    ("matched_reference", "measurement", "measurement_sha256"),
    ("source", "repository_split", "repository_split_sha256"),
    ("source", "development_panel", "development_panel_sha256"),
    ("source", "source_pin", "source_pin_sha256"),
    ("probe_design", "repetition_design", "repetition_design_sha256"),
    ("measurement", "analysis_contract", "analysis_contract_sha256"),
)
POLICY_FREEZE_FIELDS = (
    "model_id",
    "model_revision",
    "license",
    "local_artifact_digest",
    "harness",
    "harness_sha256",
    "harness_version",
    "prompt_sha256",
    "decoding",
    "inference_runtime",
    "inference_receipt",
)
CHECKLIST = (
    "nominate one trainable open-weight Lean policy and freeze its revision, license, and artifact digest",
    "pin the harness, prompt, decoding, and local inference receipt",
    "requalify the 17 task-only containment controls on the new route and image",
    "materialize each development task twice and freeze task-tree and instruction digests",
    "commit a separate execution authorization record",
    "keep qualification and prospective repositories unopened",
    "after support and readiness pass, freeze a 3-to-6 environment candidate panel and predictions before training outcomes",
)


class ProtocolError(ValueError):
    """Raised when the draft contract disagrees with its frozen inputs."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_contract(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ProtocolError("PyYAML is required to read a YAML contract") from exc
        value = yaml.safe_load(text)
    else:
        value = json.loads(text)
    if not isinstance(value, dict):
        raise ProtocolError(f"expected an object in {path.name}")
    return value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolError(message)


def validate_hashes(contract: dict[str, Any], repository_root: Path) -> None:
    for section, name_field, hash_field in HASHED_INPUTS:
        record = contract[section]
        relative = record[name_field]
        path = repository_root / relative
        require(path.is_file(), f"missing frozen input {relative}")
        require(
            digest(path) == record[hash_field],
            f"{relative} disagrees with its recorded hash",
        )


def validate_sol_match(contract: dict[str, Any], repository_root: Path) -> None:
    protocol = json.loads(
        (repository_root / contract["matched_reference"]["protocol"]).read_text(encoding="utf-8")
    )
    analysis = json.loads(
        (repository_root / contract["matched_reference"]["analysis_contract"]).read_text(
            encoding="utf-8"
        )
    )
    containment = json.loads(
        (repository_root / contract["matched_reference"]["containment_contract"]).read_text(
            encoding="utf-8"
        )
    )
    design = contract["probe_design"]
    sol_design = protocol["probe_design"]
    for field, expected in SOL_BUDGET.items():
        source_value = (
            protocol["starting_policy"]["maximum_output_tokens_per_call"]
            if field == "maximum_output_tokens_per_call"
            else sol_design[field]
        )
        require(design[field] == expected, f"probe_design.{field} must match GPT-5.6 Sol")
        require(source_value == expected, f"the Sol protocol no longer records {field}")
    require(design["repositories"] == sol_design["repositories"] == 4, "repository count")
    require(design["modes"] == sol_design["modes"] == ["proof", "codeproof"], "modes")
    require(
        design["independent_attempts_per_repository_mode"]
        == sol_design["independent_attempts_per_repository_mode"]
        == 4,
        "attempts per repository and mode",
    )
    require(design["total_attempts"] == sol_design["total_attempts"] == 32, "total attempts")
    require(design["scientific_retry_count"] == 0, "scientific retries must stay disabled")
    require(
        design["maximum_infrastructure_retries"] == 1,
        "one infrastructure retry is the frozen Sol rule",
    )

    interface = contract["execution_interface"]
    require(
        tuple(interface["model_facing_tools"]) == SOL_TOOLS,
        "model-facing tools must match the GPT-5.6 Sol harness",
    )
    require(
        tuple(interface["sandbox_methods"]) == SOL_SANDBOX_METHODS,
        "sandbox methods must match the GPT-5.6 Sol route",
    )
    require(interface["mcp_servers_enabled"] is False, "MCP servers must stay disabled")
    require(
        interface["lean_lsp_tools_enabled"] is False,
        "Lean language-server tools must stay disabled on this matched contract",
    )
    require(
        interface["lean_mcp_tools_enabled"] is False,
        "Lean MCP tools must stay disabled on this matched contract",
    )
    require(
        containment["execution_boundaries"]["controller"]["mcp_servers_enabled"] is False,
        "the Sol containment contract must keep MCP servers disabled",
    )
    require(
        tuple(containment["interface"]["sandbox_methods"]) == SOL_SANDBOX_METHODS,
        "the Sol containment contract sandbox methods changed",
    )
    require(
        containment["execution_boundaries"]["controller_limits"]["wall_seconds"] == 5400,
        "Sol wall budget changed",
    )
    require(
        containment["execution_boundaries"]["controller_limits"]["turns"] == 100,
        "Sol turn budget changed",
    )
    require(
        containment["execution_boundaries"]["controller_limits"]["response_tokens"] == 16384,
        "Sol per-call token budget changed",
    )
    require(
        containment["execution_boundaries"]["controller_limits"]["cumulative_output_tokens"]
        == 200000,
        "Sol output-token stop changed",
    )

    gates = contract["verifier_gates"]
    scoring = analysis["specification_scoring"]
    for field in REQUIRED_TRUE_VERIFIER_GATES:
        require(gates.get(field) is True, f"verifier_gates.{field} must be true")
    for field, value in gates.items():
        if field.startswith("reject_"):
            require(value is True, f"verifier_gates.{field} must be true")
    require(gates["strict_reward_one"] == ["passed"] == scoring["strict_reward_one"], "strict pass")
    require(
        tuple(gates["strict_reward_zero"])
        == STRICT_REWARD_ZERO
        == tuple(scoring["strict_reward_zero"]),
        "strict failure statuses must match the Sol analysis contract",
    )
    require(
        gates["infrastructure_failure"] == analysis["attempt_outcomes"]["infrastructure_failure"],
        "infrastructure scoring",
    )
    require(
        gates["sensitivity_scoring_enters_gate"] is False, "sensitivity scoring cannot enter a gate"
    )
    require(
        analysis["sensitivity_scoring"]["role"].startswith("an upper bound"), "Sol sensitivity role"
    )
    support = contract["admission_gates"]["support"]
    readiness = contract["admission_gates"]["readiness"]
    require(support == SUPPORT_GATES, "support gates must match the Sol analysis contract")
    require(
        analysis["admission_summary"]["minimum_repositories_with_nonzero_verified_coverage"]
        == support["minimum_repositories_with_nonzero_verified_coverage"],
        "support coverage gate",
    )
    require(
        analysis["admission_summary"]["minimum_mixed_specification_groups"]
        == support["minimum_mixed_specification_groups"],
        "mixed-group gate",
    )
    require(
        analysis["admission_summary"]["minimum_pooled_strict_success"]
        == support["minimum_pooled_strict_success"],
        "pooled floor",
    )
    require(
        analysis["admission_summary"]["maximum_pooled_strict_success"]
        == support["maximum_pooled_strict_success"],
        "pooled ceiling",
    )
    require(readiness == READINESS_GATES, "readiness gates must match the Sol analysis contract")
    require(
        analysis["readiness_gate"]["minimum_repositories_with_mixed_groups_in_each_mode"]
        == readiness["minimum_repositories_with_mixed_groups_in_each_mode"],
        "readiness mixed-repository gate",
    )
    require(
        analysis["readiness_gate"][
            "minimum_mixed_specification_groups_after_leaving_out_any_repository"
        ]
        == readiness["minimum_mixed_specification_groups_after_leaving_out_any_repository"],
        "leave-one-repository-out mixed-group gate",
    )
    require(
        "scored or integrity-failure receipt" in analysis["incomplete_queue"],
        "the Sol analysis contract must require a scored or integrity-failure receipt",
    )
    require(
        "abstention" in analysis["incomplete_queue"],
        "the Sol analysis contract must abstain on an incomplete queue",
    )
    require(
        contract["measurement"]["computed_after"] == COMPUTED_AFTER,
        "measurement.computed_after must require a scored or integrity-failure receipt",
    )


def validate_task_selection(contract: dict[str, Any], repository_root: Path) -> None:
    panel = json.loads(
        (repository_root / contract["source"]["development_panel"]).read_text(encoding="utf-8")
    )
    panel_repositories = tuple(record["benchmark_id"] for record in panel["repositories"])
    require(
        panel_repositories == DEVELOPMENT_REPOSITORIES,
        "the frozen development panel repository names changed",
    )
    selected = contract["task_selection"]["repositories"]
    require(
        isinstance(selected, list) and tuple(selected) == DEVELOPMENT_REPOSITORIES,
        "task_selection.repositories must name the four frozen development-panel repositories",
    )
    require(
        contract["probe_design"]["repositories"] == len(DEVELOPMENT_REPOSITORIES),
        "probe_design.repositories must match the frozen development panel",
    )


def validate_policy(contract: dict[str, Any]) -> None:
    policy = contract["starting_policy"]
    require(policy["trainable"] is True, "the starting policy must be trainable")
    require(policy["open_weight"] is True, "the starting policy must be open-weight")
    require(
        policy["hosted_closed_weight_forbidden"] is True,
        "hosted closed-weight models cannot be the trainable starting policy",
    )
    require(
        "gpt-5.6-sol" in policy["forbidden_model_ids"],
        "GPT-5.6 Sol must remain forbidden as the trainable starting policy",
    )
    status = contract["status"]
    if status == DRAFT_STATUS:
        require(
            policy["selection_status"] == "unfilled_until_nomination",
            "a draft must leave the policy unfilled",
        )
        for field in POLICY_FREEZE_FIELDS:
            require(policy[field] is None, f"draft field starting_policy.{field} must stay empty")
        require(
            contract["execution_interface"]["route_qualification_receipt"] is None,
            "a draft cannot claim a route-qualification receipt",
        )
        require(
            contract["probe_design"]["task_digests"] is None,
            "a draft cannot claim frozen task digests",
        )
        return
    require(status == FROZEN_STATUS, "status must be draft or frozen")
    require(
        policy["selection_status"] == "frozen",
        "a frozen protocol must record a frozen policy selection",
    )
    for field in POLICY_FREEZE_FIELDS:
        require(
            policy[field] not in (None, ""), f"frozen field starting_policy.{field} is required"
        )
    model_id = str(policy["model_id"]).lower()
    require(
        model_id not in {item.lower() for item in policy["forbidden_model_ids"]},
        "the frozen policy is a hosted model that this project cannot train",
    )
    require(
        contract["execution_interface"]["route_qualification_receipt"],
        "a frozen protocol must name a route-qualification receipt",
    )
    require(
        contract["execution_interface"]["runtime_image_id"],
        "a frozen protocol must name a runtime image",
    )
    require(contract["probe_design"]["task_digests"], "a frozen protocol must freeze task digests")


def validate(contract: dict[str, Any], repository_root: Path = REPOSITORY_ROOT) -> None:
    require(contract.get("schema_version") == SCHEMA_VERSION, "unexpected schema")
    require(
        contract.get("execution_authorized") is False, "the protocol cannot authorize execution"
    )
    require(
        contract["task_selection"]["qualification_and_prospective_repositories_opened"] is False,
        "qualification and prospective repositories must stay unopened",
    )
    require(
        contract["measurement"]["qualification_and_prospective_repositories_opened"] is False,
        "measurement must keep held-out repositories unopened",
    )
    require(
        contract["next_after_qualification"]["training_authorized"] is False,
        "qualification cannot authorize training",
    )
    require(
        contract["next_after_qualification"]["candidate_panel_size_minimum"] == 3,
        "candidate panel minimum",
    )
    require(
        contract["next_after_qualification"]["candidate_panel_size_maximum"] == 6,
        "candidate panel maximum",
    )
    require(
        contract["source"]["vero_id"]
        == "sunblaze-ucb/vero@0a7325df9e9e6dbc275c0ad483b3d1cbe38d9b09",
        "Vero source pin",
    )
    require(contract["source"]["lean_version"] == "4.29.1", "Lean version")
    validate_hashes(contract, repository_root)
    validate_task_selection(contract, repository_root)
    validate_sol_match(contract, repository_root)
    validate_policy(contract)


def remaining_checklist(contract: dict[str, Any]) -> list[str]:
    remaining = list(CHECKLIST)
    if contract["status"] == FROZEN_STATUS:
        remaining = remaining[5:]
    return remaining


def default_contracts() -> list[Path]:
    return [
        STUDY_ROOT / "protocol.template.json",
        STUDY_ROOT / "protocol.template.yaml",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, action="append")
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--checklist", action="store_true")
    args = parser.parse_args(argv)
    paths = args.contract or default_contracts()
    loaded: list[tuple[Path, dict[str, Any]]] = []
    try:
        for path in paths:
            contract = load_contract(path)
            validate(contract, args.repository_root)
            loaded.append((path, contract))
        if len(loaded) == 2 and {path.suffix for path, _ in loaded} == {".json", ".yaml"}:
            require(loaded[0][1] == loaded[1][1], "JSON and YAML templates disagree")
    except (OSError, json.JSONDecodeError, ProtocolError) as exc:
        print(f"protocol validation failed: {exc}", file=sys.stderr)
        return 1
    print("validated trainable open Lean starting-policy protocol")
    if args.checklist:
        print("remaining freeze checklist:")
        for item in remaining_checklist(loaded[0][1]):
            print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
