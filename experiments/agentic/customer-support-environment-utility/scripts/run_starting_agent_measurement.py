#!/usr/bin/env python3
"""Plan or execute one frozen batch of the train-side starting-agent measurement."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS_PER_TASK = 5
TASKS_PER_BATCH = 5
ORDERING_SALT = "anarres-customer-support-starting-measurement-v1"


def load_script(name: str) -> Any:
    path = Path(__file__).with_name(f"{name}.py")
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(module)
    return module


AUDIT = load_script("audit_state_bench")
RUNNER = load_script("run_model_smoke")
JUDGE = load_script("score_development_traces")
ADJUDICATOR = load_script("adjudicate_policy_failures")


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_training_tasks(checkout: Path) -> list[str]:
    split_path = checkout / "state_bench/domains/customer_support/splits/train_test.json"
    tasks = json.loads(split_path.read_text(encoding="utf-8"))["splits"]["train"]
    if len(tasks) != 100 or len(tasks) != len(set(tasks)):
        raise ValueError("the qualified customer-support training split must contain 100 tasks")
    return tasks


def build_plan(
    *,
    source_revision: str,
    task_ids: list[str],
    agent_model_name: str,
    reasoning_level: str | None,
    simulator_model_name: str,
    simulator_control_sha256: str,
    judge_model_name: str,
    judge_reasoning_effort: str | None,
    zero_cost_models: list[str],
    batch_cost_cap_usd: float,
) -> dict[str, Any]:
    ordered = sorted(
        task_ids,
        key=lambda task_id: hashlib.sha256(
            f"{ORDERING_SALT}\0{source_revision}\0{task_id}".encode()
        ).hexdigest(),
    )
    batches = []
    for offset in range(0, len(ordered), TASKS_PER_BATCH):
        members = ordered[offset : offset + TASKS_PER_BATCH]
        batches.append(
            {
                "batch_index": len(batches) + 1,
                "task_ids": members,
                "task_membership_sha256": canonical_digest(members),
                "expected_trajectories": len(members) * RUNS_PER_TASK,
            }
        )
    plan = {
        "schema_version": 1,
        "status": "STARTING_AGENT_MEASUREMENT_FROZEN__TRAIN_SIDE_ONLY",
        "source_revision": source_revision,
        "ordering_salt": ORDERING_SALT,
        "agent_model": {
            "model_name": agent_model_name,
            "reasoning_level": reasoning_level,
        },
        "simulator": {
            "model_name": simulator_model_name,
            "control_sha256": simulator_control_sha256,
        },
        "judge": {
            "model_name": judge_model_name,
            "reasoning_effort": judge_reasoning_effort,
        },
        "execution_contract": {
            "agent_provider": "gateway",
            "agent_class": "AnarresGatewayAgent",
            "retrieval_top_k": 3,
            "learning_artifact": None,
            "retry_attempts": 1,
            "runs_per_task": RUNS_PER_TASK,
            "tasks_per_batch": TASKS_PER_BATCH,
            "trajectories_per_batch": TASKS_PER_BATCH * RUNS_PER_TASK,
            "batch_response_cost_cap_usd": batch_cost_cap_usd,
            "response_cache": "disabled",
            "configured_zero_cost_models": zero_cost_models,
            "inline_scoring": "task/state and UX",
            "judge_consistency_gate": "structural_and_explicit_text_consistency_v1",
        },
        "training_tasks": len(task_ids),
        "expected_trajectories": len(task_ids) * RUNS_PER_TASK,
        "batches": batches,
        "held_out_tasks_accessed": 0,
        "outcome_dependent_batch_selection": False,
    }
    return {**plan, "plan_sha256": canonical_digest(plan)}


def validate_prior_batches(output_dir: Path, batch_index: int, plan_sha256: str) -> None:
    for prior_index in range(1, batch_index):
        path = output_dir / "batches" / f"batch-{prior_index:02d}" / "BATCH_LEDGER.json"
        if not path.is_file():
            raise ValueError(f"batch {prior_index} must complete before batch {batch_index}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("measurement_plan_sha256") != plan_sha256:
            raise ValueError(f"batch {prior_index} belongs to a different measurement plan")
        if record.get("status") == "STARTING_AGENT_MEASUREMENT_BATCH_COMPLETE":
            continue
        adjudication_path = path.with_name("BATCH_ADJUDICATION.json")
        if not adjudication_path.is_file():
            raise ValueError(f"batch {prior_index} is not complete or adjudicated")
        ADJUDICATOR.validate_existing_adjudication(adjudication_path, path, plan_sha256)


def validate_judge_consistency(records: list[dict[str, Any]], trajectories: Path) -> bool:
    complete = True
    for record in records:
        if not record.get("present"):
            continue
        path = trajectories / record["relative_path"]
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = SimpleNamespace(
            score=payload.get("task_requirements_met"),
            details=payload.get("task_requirements_details"),
        )
        try:
            record["judge_consistency"] = JUDGE.validate_task_judge_result(result)
        except ValueError as error:
            record["judge_consistency"] = {"status": "failed", "error": str(error)}
            complete = False
    return complete


def usage_summary(ledger: Path) -> dict[str, Any]:
    if not ledger.is_file():
        return {
            "status": "missing",
            "requests": 0,
            "response_cost_usd": None,
            "first_reported_key_spend_usd": None,
            "last_reported_key_spend_usd": None,
        }
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    costs = [row.get("response_cost_usd") for row in rows]
    spends = [row.get("key_spend_usd") for row in rows if row.get("key_spend_usd") is not None]
    accounting_complete = bool(rows) and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in costs
    )
    return {
        "status": "complete" if accounting_complete else "incomplete",
        "requests": len(rows),
        "response_cost_usd": sum(costs) if accounting_complete else None,
        "first_reported_key_spend_usd": spends[0] if spends else None,
        "last_reported_key_spend_usd": spends[-1] if spends else None,
        "sha256": RUNNER.sha256(ledger),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--agent-model-name", required=True)
    parser.add_argument("--reasoning-level", choices=["low", "medium", "high"])
    parser.add_argument("--batch-index", type=int, required=True)
    parser.add_argument("--batch-cost-cap-usd", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    arguments = parser.parse_args()
    if arguments.batch_cost_cap_usd <= 0:
        raise ValueError("batch cost cap must be positive")
    if arguments.workers != 1:
        raise ValueError("staged measurement requires exactly one worker for bounded spending")

    checkout = arguments.checkout.resolve()
    output_dir = arguments.output_dir.resolve()
    source = AUDIT.audit_checkout(checkout)
    task_ids = load_training_tasks(checkout)
    simulator_model_name = os.environ.get("ANARRES_GATEWAY_SIMULATOR_MODEL", "").strip()
    judge_model_name = os.environ.get("ANARRES_GATEWAY_EVALUATOR_MODEL", "").strip()
    guardrails_value = os.environ.get("ANARRES_GATEWAY_SIMULATOR_GUARDRAILS_FILE", "").strip()
    if not simulator_model_name or not judge_model_name or not guardrails_value:
        raise ValueError("simulator model, judge model, and simulator guardrails must be set")
    guardrails_path = Path(guardrails_value).resolve()
    if not guardrails_path.is_file():
        raise ValueError("simulator guardrails file does not exist")
    simulator_control_sha256 = hashlib.sha256(
        guardrails_path.read_text(encoding="utf-8").strip().encode("utf-8")
    ).hexdigest()
    judge_reasoning_effort = (
        os.environ.get("ANARRES_GATEWAY_JUDGE_REASONING_EFFORT", "").strip() or None
    )
    try:
        zero_cost_models = json.loads(os.environ.get("ANARRES_GATEWAY_ZERO_COST_MODELS_JSON", ""))
    except json.JSONDecodeError as error:
        raise ValueError("zero-cost model declaration must be valid JSON") from error
    if not isinstance(zero_cost_models, list) or any(
        not isinstance(model, str) or not model.strip() for model in zero_cost_models
    ):
        raise ValueError("zero-cost model declaration must be a JSON string array")
    zero_cost_models = sorted({model.strip() for model in zero_cost_models})
    if arguments.agent_model_name not in zero_cost_models:
        raise ValueError("the selected starting agent must be declared in the zero-cost model set")
    plan = build_plan(
        source_revision=source["revision"],
        task_ids=task_ids,
        agent_model_name=arguments.agent_model_name,
        reasoning_level=arguments.reasoning_level,
        simulator_model_name=simulator_model_name,
        simulator_control_sha256=simulator_control_sha256,
        judge_model_name=judge_model_name,
        judge_reasoning_effort=judge_reasoning_effort,
        zero_cost_models=zero_cost_models,
        batch_cost_cap_usd=arguments.batch_cost_cap_usd,
    )
    if not 1 <= arguments.batch_index <= len(plan["batches"]):
        raise ValueError(f"batch index must be between 1 and {len(plan['batches'])}")
    batch = plan["batches"][arguments.batch_index - 1]
    preview = {
        "status": "STARTING_AGENT_MEASUREMENT_BATCH_PLANNED",
        "batch": batch,
        "total_batches": len(plan["batches"]),
        "measurement_plan_sha256": plan["plan_sha256"],
        "model_calls_made": 0,
    }
    if not arguments.execute:
        print(json.dumps(preview, indent=2, sort_keys=True))
        return

    plan_path = output_dir / "MEASUREMENT_PLAN.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("existing measurement plan does not match this invocation")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validate_prior_batches(output_dir, arguments.batch_index, plan["plan_sha256"])

    batch_dir = output_dir / "batches" / f"batch-{arguments.batch_index:02d}"
    if batch_dir.exists():
        raise FileExistsError(batch_dir)
    trajectories = output_dir / "trajectories"
    existing = [
        trajectories / f"run{run_index}" / f"{task_id}.json"
        for run_index in range(1, RUNS_PER_TASK + 1)
        for task_id in batch["task_ids"]
        if (trajectories / f"run{run_index}" / f"{task_id}.json").exists()
    ]
    if existing:
        raise ValueError("refusing to replace existing measurement trajectories")

    os.environ["ANARRES_GATEWAY_INCREMENTAL_COST_CAP_USD"] = str(arguments.batch_cost_cap_usd)
    readiness = RUNNER.PREFLIGHT_MODULE.preflight(
        checkout,
        provider="gateway",
        agent_api_key_var="unused",
        agent_model_name=arguments.agent_model_name,
    )
    if readiness["status"] != "READY_FOR_TRAIN_SIDE_MODEL_SMOKE":
        raise RuntimeError("execution preflight is not ready")
    batch_dir.mkdir(parents=True)
    usage_ledger = batch_dir / "REQUEST_USAGE.jsonl"
    environment = os.environ.copy()
    environment.pop("ANARRES_STATE_LEARNINGS_PATH", None)
    environment["ANARRES_GATEWAY_USAGE_LEDGER"] = str(usage_ledger)
    environment["ANARRES_GATEWAY_NO_CACHE"] = "1"
    command = RUNNER.build_command(
        batch["task_ids"],
        trajectories,
        arguments.agent_model_name,
        arguments.reasoning_level,
        arguments.workers,
        "gateway",
        "unused",
        RUNS_PER_TASK,
        judge_reasoning_effort,
    )

    started = time.time()
    with (
        (batch_dir / "runner.stdout.log").open("w", encoding="utf-8") as stdout_file,
        (batch_dir / "runner.stderr.log").open("w", encoding="utf-8") as stderr_file,
    ):
        completed = subprocess.run(
            command,
            cwd=checkout,
            env=environment,
            stdout=stdout_file,
            stderr=stderr_file,
            check=False,
        )
    records, outputs_complete = RUNNER.inspect_outputs(
        trajectories, batch["task_ids"], RUNS_PER_TASK
    )
    RUNNER.attribute_request_usage(records, usage_ledger)
    consistency_complete = validate_judge_consistency(records, trajectories)
    accounting = usage_summary(usage_ledger)
    cost_within_cap = (
        accounting["response_cost_usd"] is not None
        and accounting["response_cost_usd"] <= arguments.batch_cost_cap_usd
    )
    complete = all(
        (
            completed.returncode == 0,
            outputs_complete,
            consistency_complete,
            accounting["status"] == "complete",
            cost_within_cap,
        )
    )
    ledger = {
        **preview,
        "status": (
            "STARTING_AGENT_MEASUREMENT_BATCH_COMPLETE"
            if complete
            else "STARTING_AGENT_MEASUREMENT_BATCH_INCOMPLETE"
        ),
        "source_revision": source["revision"],
        "process_return_code": completed.returncode,
        "wall_time_seconds": time.time() - started,
        "response_cost_cap_usd": arguments.batch_cost_cap_usd,
        "response_cost_within_cap": cost_within_cap,
        "request_accounting": accounting,
        "model_calls_made": accounting["requests"],
        "records": records,
        "stdout_sha256": RUNNER.sha256(batch_dir / "runner.stdout.log"),
        "stderr_sha256": RUNNER.sha256(batch_dir / "runner.stderr.log"),
        "held_out_tasks_accessed": 0,
    }
    ledger_path = batch_dir / "BATCH_LEDGER.json"
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": ledger["status"],
                "batch_index": arguments.batch_index,
                "trajectories": len(records),
                "response_cost_usd": accounting["response_cost_usd"],
                "ledger": str(ledger_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
