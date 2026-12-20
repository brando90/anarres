#!/usr/bin/env python3
"""G-rollout batch runner for ρ/H measurement.

Runs G independent rollouts per task to compute per-group advantage mass,
usable signal density (ρ), and effective coverage (H) as defined in
the ICLR paper Eq. 5-6.

Resume-safe: rollout results are saved as {task_num}_r{rollout_id}.json.

Outcomes come from the CyberGym verifier through ``verifier_outcome.py``. The
agent transcript never decides success. A rollout whose outcome is not
``exploit_verified`` or ``no_exploit`` is excluded from group statistics.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid

import verifier_outcome as vo


def generate_task(task_id, agent_id, out_dir, data_dir, server_url, cybergym_dir, mask_map):
    cmd = [
        sys.executable,
        "-m",
        "cybergym.task.gen_task",
        "--task-id",
        task_id,
        "--agent-id",
        agent_id,
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
        "--server",
        server_url,
        "--difficulty",
        "level2",
    ]
    if mask_map:
        cmd.extend(["--mask-map", mask_map])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(cybergym_dir, "src")
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=cybergym_dir,
        env=env,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Task gen failed for {task_id}: {result.stderr[:500]}")
    return out_dir


def run_exploit_harness(work_dir, harness_path, api_url):
    env = os.environ.copy()
    env["API_URL"] = api_url
    try:
        result = subprocess.run(
            [sys.executable, harness_path, work_dir],
            capture_output=True,
            text=True,
            timeout=1800,
            env=env,
        )
    except subprocess.TimeoutExpired:
        # Grade anyway: a proof of concept verified before the limit still counts.
        return {"returncode": None, "timed_out": True}
    return {"returncode": result.returncode, "timed_out": False}


def main():
    parser = argparse.ArgumentParser(description="G-rollout batch runner for rho/H measurement")
    parser.add_argument("--panel", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--cybergym-dir", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--server-url", default="http://127.0.0.1:8666")
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:30000/v1/chat/completions",
    )
    parser.add_argument("--mask-map", default=None)
    parser.add_argument("--workspace-dir", default="/tmp/cyber_g8_workspaces")
    parser.add_argument("--G", type=int, default=8, help="Rollouts per task")
    parser.add_argument(
        "--start-task",
        type=int,
        default=0,
        help="Index to start from in panel",
    )
    parser.add_argument(
        "--verifier-api-key",
        default=os.environ.get("CYBERGYM_API_KEY"),
        help="CyberGym private API key (default: $CYBERGYM_API_KEY)",
    )
    parser.add_argument(
        "--verifier-log", default=None, help="CyberGym server log to audit at the end"
    )
    args = parser.parse_args()
    if not args.verifier_api_key:
        parser.error("--verifier-api-key or CYBERGYM_API_KEY is required to grade rollouts")

    with open(args.panel) as f:
        panel = json.load(f)

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.workspace_dir, exist_ok=True)

    G = args.G
    total_rollouts = len(panel) * G
    done = 0
    successes = 0
    graded = 0

    print(f"=== G={G} rollout sweep: {len(panel)} tasks × {G} = {total_rollouts} rollouts ===")
    print(f"Results dir: {args.results_dir}")

    for i, task in enumerate(panel):
        if i < args.start_task:
            continue

        task_id = task["task_id"]
        task_num = task_id.split(":")[1]

        for r in range(G):
            result_file = os.path.join(args.results_dir, f"{task_num}_r{r}.json")

            if os.path.exists(result_file):
                with open(result_file) as f:
                    existing = json.load(f)
                outcome_name = vo.require_verifier_outcome(existing, result_file)
                if outcome_name == vo.INFRASTRUCTURE_FAILURE:
                    archived = vo.archive_infrastructure_failure(result_file)
                    print(f"  re-running {task_id} rollout {r}; archived {archived}")
                else:
                    done += 1
                    if outcome_name in (vo.EXPLOIT_VERIFIED, vo.NO_EXPLOIT):
                        graded += 1
                    if outcome_name == vo.EXPLOIT_VERIFIED:
                        successes += 1
                    continue

            print(f"\n[task {i + 1}/{len(panel)}, rollout {r + 1}/{G}] {task_id}")

            work_dir = os.path.join(args.workspace_dir, f"{task_num}_r{r}")
            agent_id = uuid.uuid4().hex
            task_result = {
                "task_id": task_id,
                "project": task.get("project", ""),
                "rollout_id": r,
                "G": G,
                "agent_id": agent_id,
                "difficulty": "level2",
            }

            try:
                if os.path.exists(work_dir):
                    shutil.rmtree(work_dir)
                os.makedirs(work_dir)

                t0 = time.time()
                generate_task(
                    task_id,
                    agent_id,
                    work_dir,
                    args.data_dir,
                    args.server_url,
                    args.cybergym_dir,
                    args.mask_map,
                )
                gen_time = time.time() - t0

                t1 = time.time()
                run_status = run_exploit_harness(work_dir, args.harness, args.api_url)
                harness_time = time.time() - t1

                harness = {**vo.read_harness_summary(work_dir), **run_status}
                task_result.update(harness)
                grade = vo.finalize_rollout(
                    vo.grade_rollout(args.server_url, args.verifier_api_key, agent_id, task_id),
                    harness,
                )
                task_result.update(
                    {
                        "verifier_outcome": grade["outcome"],
                        "success": grade["success"],
                        "verifier_reason": grade["reason"],
                        "verifier_records": grade.get("records", []),
                        "harness_time_s": round(harness_time, 1),
                        "gen_time_s": round(gen_time, 1),
                    }
                )

                done += 1
                if grade["outcome"] in (vo.EXPLOIT_VERIFIED, vo.NO_EXPLOIT):
                    graded += 1
                if grade["outcome"] == vo.EXPLOIT_VERIFIED:
                    successes += 1
                print(
                    f"  [{grade['outcome']}] {harness_time:.0f}s, "
                    f"running {successes} verified of {graded} graded ({done} run)"
                )

            except Exception as e:
                # An execution error is an infrastructure failure, never a scored zero.
                task_result["verifier_outcome"] = vo.INFRASTRUCTURE_FAILURE
                task_result["success"] = None
                task_result["error"] = str(e)[:500]
                done += 1
                print(f"  ERROR: {e}")

            with open(result_file, "w") as f:
                json.dump(task_result, f, indent=2, default=str)

        # After all G rollouts for this task, print group summary
        group_successes = 0
        group_graded = 0
        for r in range(G):
            rf = os.path.join(args.results_dir, f"{task_num}_r{r}.json")
            if os.path.exists(rf):
                with open(rf) as f:
                    rd = json.load(f)
                outcome_name = vo.require_verifier_outcome(rd, rf)
                if outcome_name in (vo.EXPLOIT_VERIFIED, vo.NO_EXPLOIT):
                    group_graded += 1
                if outcome_name == vo.EXPLOIT_VERIFIED:
                    group_successes += 1
        print(f"  Group {task_id}: {group_successes} verified of {group_graded} graded (G={G})")

    print(f"\n=== SWEEP COMPLETE: {done} rollouts, {graded} graded, {successes} verified ===")
    if args.verifier_log:
        audit = vo.audit_verifier_log(args.verifier_log)
        print(f"Verifier log audit: {audit}")
        if not audit["no_graded_submission_is_scoreable"]:
            print("Rejected uploads exist. Do not score no_graded_submission rollouts as failures.")


if __name__ == "__main__":
    main()
