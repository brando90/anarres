"""Run STATE-Bench with one OpenAI-compatible Chat Completions gateway."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

CHECKOUT_ROOT = Path(__file__).resolve().parents[1]
if str(CHECKOUT_ROOT) not in sys.path:
    sys.path.insert(0, str(CHECKOUT_ROOT))

from clients.anarres_gateway_client import AnarresChatCompletionsClient  # noqa: E402
from clients.anarres_gateway_context import reset_job_context, set_job_context  # noqa: E402
from state_bench.scripts import run_batch  # noqa: E402


def _evaluator_client() -> AnarresChatCompletionsClient:
    return AnarresChatCompletionsClient.evaluator_from_env()


def _simulator_client() -> AnarresChatCompletionsClient:
    return AnarresChatCompletionsClient.simulator_from_env()


_ORIGINAL_RUN_SINGLE = run_batch._run_single


def _development_provenance() -> dict[str, object]:
    guardrails_path = Path(os.environ["ANARRES_GATEWAY_SIMULATOR_GUARDRAILS_FILE"])
    guardrails = guardrails_path.read_text(encoding="utf-8").strip().encode("utf-8")
    return {
        "evaluation_protocol_id": "anarres_development_simulator_v1",
        "simulator_model": os.environ["ANARRES_GATEWAY_SIMULATOR_MODEL"],
        "simulator_control_sha256": hashlib.sha256(guardrails).hexdigest(),
        "scoring_protocol_id": "anarres_development_judge_v1",
        "judge_model": os.environ["ANARRES_GATEWAY_EVALUATOR_MODEL"],
        "judge_reasoning_effort": os.environ.get("ANARRES_GATEWAY_JUDGE_REASONING_EFFORT"),
        "official_state_bench_compatible": False,
    }


def _run_single_with_attribution(*args, **kwargs):
    task_file = Path(args[0] if args else kwargs["task_file"])
    output_dir = Path(args[3] if len(args) > 3 else kwargs["output_dir"])
    run_name = output_dir.name
    if not run_name.startswith("run") or not run_name[3:].isdigit():
        raise ValueError(f"cannot derive run index from output directory: {output_dir}")
    run_index = int(run_name[3:])
    token = set_job_context(task_id=task_file.stem, run_index=run_index)
    try:
        result = _ORIGINAL_RUN_SINGLE(*args, **kwargs)
        if result.get("status") == "OK":
            trajectory_path = output_dir / f"{task_file.stem}.json"
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            trajectory.update(_development_provenance())
            trajectory_path.write_text(
                json.dumps(trajectory, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        if result.get("status") == "ERR":
            failure_kind = (
                "policy_execution_limit"
                if "exceeded max tool rounds" in str(result.get("error", ""))
                else "runtime_error"
            )
            failure = {
                "schema_version": 1,
                "status": "FAILED_TRAJECTORY",
                "failure_kind": failure_kind,
                "task_id": task_file.stem,
                "run_index": run_index,
                "attempts": result.get("attempts"),
                "error": result.get("error"),
            }
            path = output_dir / f"{task_file.stem}.failure.json"
            path.write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result
    finally:
        reset_job_context(token)


def main() -> None:
    run_batch.build_user_sim_client = _simulator_client
    run_batch.build_locked_judge_client = _evaluator_client
    run_batch._run_single = _run_single_with_attribution
    run_batch.main()


if __name__ == "__main__":
    main()
