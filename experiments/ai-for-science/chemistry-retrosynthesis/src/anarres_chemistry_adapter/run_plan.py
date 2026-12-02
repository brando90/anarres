"""Consistency checks for the frozen prospective run plan."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from .source import ChemistrySourceError, read_json, sha256_file

RUN_PLAN_NAME = "PROSPECTIVE_RUN_PLAN.json"
PROTOCOL_NAME = "PROSPECTIVE_STUDY_PROTOCOL.json"
RUN_PLAN_SCHEMA = "anarres.chemistry.prospective-run-plan.v1"
REQUIRED_SECTIONS = (
    "run_matrix",
    "compute_budget",
    "checkpointing",
    "selection_rule",
    "evaluation",
    "primary_metrics",
    "predicted_ranking",
    "completeness_gate",
)


def _kl_label(beta: float) -> str:
    return "0" if beta == 0 else str(beta).replace(".", "p")


def expected_run_ids(matrix: dict[str, Any]) -> list[str]:
    factors = matrix["factors"]
    return [
        f"{candidate}__kl{_kl_label(beta)}__s{seed}"
        for candidate, beta, seed in itertools.product(
            factors["candidates"], factors["kl_beta"], factors["training_seeds"]
        )
    ]


def run_plan_problems(study_dir: Path) -> list[str]:
    """Return every way the run plan disagrees with the frozen protocol."""
    plan = read_json(study_dir / RUN_PLAN_NAME)
    protocol_path = study_dir / PROTOCOL_NAME
    protocol = read_json(protocol_path)
    problems: list[str] = []
    if plan.get("schema_version") != RUN_PLAN_SCHEMA:
        problems.append("schema_version")
    if plan.get("heldout_accessed") is not False:
        problems.append("heldout_accessed")
    missing = [name for name in REQUIRED_SECTIONS if not isinstance(plan.get(name), dict)]
    if missing:
        return problems + [f"missing section {name}" for name in missing]
    if plan.get("protocol_sha256") != sha256_file(protocol_path):
        problems.append("protocol_sha256 does not match the protocol file")
    members = {name: item["membership_sha256"] for name, item in protocol["candidates"].items()}
    if plan.get("candidate_membership_sha256") != members:
        problems.append("candidate membership hashes do not match the protocol")
    matrix = plan["run_matrix"]
    factors = matrix["factors"]
    if factors["candidates"] != list(protocol["candidates"]):
        problems.append("run matrix candidates differ from the protocol")
    if factors["kl_beta"] != protocol["trainer_contract"]["kl_ablation"]:
        problems.append("run matrix KL values differ from the protocol")
    run_ids = expected_run_ids(matrix)
    if matrix["run_ids"] != run_ids or matrix["run_count"] != len(run_ids):
        problems.append("run ids do not match candidates x KL x seeds")
    budget = plan["compute_budget"]
    steps = budget["optimizer_steps_per_run"]
    episodes = steps * budget["tasks_per_step"] * budget["rollouts_per_task"]
    if budget["episodes_per_run"] != episodes:
        problems.append("episodes_per_run does not match steps x tasks x rollouts")
    if budget["total_episodes"] != episodes * len(run_ids):
        problems.append("total_episodes does not match episodes_per_run x run count")
    cadence = plan["checkpointing"]["cadence_steps"]
    if plan["checkpointing"]["checkpoint_steps"] != list(range(cadence, steps + 1, cadence)):
        problems.append("checkpoint steps do not follow the cadence")
    if plan["selection_rule"]["split"] != "validation (150 tasks)":
        problems.append("selection must use the validation split only")
    ranked = [name for rank in plan["predicted_ranking"]["ranking"] for name in rank["candidates"]]
    if sorted(ranked) != sorted(protocol["candidates"]):
        problems.append("predicted ranking must name every candidate once")
    if plan["predicted_ranking"]["decision"] not in {"train", "abstain_no_train"}:
        problems.append("predicted ranking decision")
    gate = plan["completeness_gate"]["opens_only_when"]
    if not any(f"all {len(run_ids)} runs" in rule for rule in gate):
        problems.append("completeness gate must name the full run count")
    return problems


def verify_run_plan(study_dir: Path) -> None:
    problems = run_plan_problems(study_dir)
    if problems:
        raise ChemistrySourceError("prospective run plan invalid: " + "; ".join(problems))
