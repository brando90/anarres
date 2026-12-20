"""Plan a starting-policy probe without running it.

Planning writes the runner request and the ordered attempt plan. It never
launches a runner. Execution is a later stage of RFC 0007.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from anarres.core import EnvironmentSource, sha256_digest
from jsonschema import Draft202012Validator

from .contract import RoboticsContractError, SourceDescription, require_text
from .drivers.base import SourceDriver

PROTOCOL_VERSION = 1


@cache
def _validator(schema_name: str) -> Draft202012Validator:
    text = files("anarres.robotics").joinpath("schemas", schema_name).read_text(encoding="utf-8")
    return Draft202012Validator(json.loads(text))


def validate_record(schema_name: str, record: dict[str, Any]) -> None:
    """Check one record against its packaged JSON schema."""

    error = next(iter(_validator(schema_name).iter_errors(record)), None)
    if error is not None:
        location = "/".join(str(part) for part in error.absolute_path) or "record"
        raise RoboticsContractError(f"{schema_name}: {location}: {error.message}")


def _check_tasks(tasks: list[dict[str, Any]]) -> None:
    identities = [(task.get("task_id"), task.get("initial_state_id")) for task in tasks]
    if len(set(identities)) != len(identities):
        raise RoboticsContractError("driver listed the same task and initial state more than once")


def build_request(
    source: EnvironmentSource,
    description: SourceDescription,
    driver: SourceDriver,
    *,
    policy: str,
    policy_revision: str,
    wall_clock_seconds: int,
) -> dict[str, Any]:
    tasks = driver.tasks(source)
    _check_tasks(tasks)
    request = {
        "schema_version": "anarres.robotics-policy-runner-request.v1",
        "protocol_version": PROTOCOL_VERSION,
        "policy": {
            "id": require_text(policy, "policy"),
            "revision": require_text(policy_revision, "policy_revision"),
        },
        "source": {
            "environment_id": source.environment_id,
            "revision": source.revision,
            "content_digest": description.content_digest,
        },
        "driver": {"native_format": driver.native_format, "version": driver.version},
        "evaluation_contract_digest": description.evaluation_contract_digest,
        "tasks": tasks,
        "limits": {"max_steps": description.max_steps, "wall_clock_seconds": wall_clock_seconds},
    }
    validate_record("policy-runner-request.v1.schema.json", request)
    return request


def build_plan(request: dict[str, Any]) -> dict[str, Any]:
    """List every attempt with its full identity, in execution order."""

    attempts = [
        {
            "task_id": task["task_id"],
            "initial_state_id": task["initial_state_id"],
            "sample_index": index,
            "seed": seed,
        }
        for task in request["tasks"]
        for index, seed in enumerate(task["seeds"])
    ]
    record = {
        "schema_version": "anarres.robotics-probe-plan.v1",
        "request_sha256": sha256_digest(request),
        "attempts": attempts,
    }
    record["plan_sha256"] = sha256_digest(record)
    validate_record("probe-plan.v1.schema.json", record)
    return record


def _check_output(output: Path, records: dict[str, dict[str, Any]]) -> None:
    """Accept an existing directory only if it holds exactly this plan."""

    if not output.exists():
        return
    if not output.is_dir():
        raise RoboticsContractError("probe output must be a directory")
    foreign = sorted(entry.name for entry in output.iterdir() if entry.name not in records)
    if foreign:
        raise RoboticsContractError(
            f"probe output contains files from another run: {', '.join(foreign)}"
        )
    for name, record in records.items():
        path = output / name
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != record:
            raise RoboticsContractError(f"{name} already contains a different plan")


def write_plan(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Write request.json and plan.json. Launches nothing."""

    plan = build_plan(request)
    records = {"request.json": request, "plan.json": plan}
    _check_output(output, records)
    output.mkdir(parents=True, exist_ok=True)
    for name, record in records.items():
        temporary = output / f".{name}.tmp"
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(output / name)
    return {
        "status": "planned",
        "plan": str(output / "plan.json"),
        "plan_sha256": plan["plan_sha256"],
        "attempts": len(plan["attempts"]),
        "runner_launched": False,
    }
