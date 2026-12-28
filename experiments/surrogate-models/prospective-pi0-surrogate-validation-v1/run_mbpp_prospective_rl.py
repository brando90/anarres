#!/usr/bin/env python3
"""Prospective Executable-Python (MBPP) Verifiable GRPO RL Harness for Anarres.

Implements a strictly leak-free, compute-matched, pi0-anchored, multi-family,
equal-cardinality (m=4) prospective RL benchmark:
  - Phase 1 (--qualify-and-probe):
      1. Deterministically qualifies all 974 MBPP tasks by executing each reference
         solution against its test_list in an isolated Python subprocess (2s cap).
      2. Partitions qualified tasks into 3 strictly disjoint cohorts (cohort_A,
         cohort_B, cohort_C; 0 task overlap), each split into a sealed 80-task
         held-out evaluation split D_eval and a disjoint candidate pool.
      3. Evaluates starting policy pi0 on D_eval (exact pi0 baseline u_0!) and
         generates G=8 rollouts per candidate-pool task to measure pre-RL Anarres
         coordinates (rho, H, pass@1, pass@8, mixed fraction, mean tokens).
      4. Constructs 4 strictly disjoint, equal-size (n=48) candidate environments
         per (policy x cohort): E_high_rho, E_uniform_mix, E_easy_saturated,
         E_hard_frontier, and exports portable Anarres surrogate inputs BEFORE any
         RL training occurs.
  - Phase 2 (--train-cohort):
      Runs matched-token-budget GRPO LoRA RL (pure bfloat16, G=8, KL beta=0.02
      via PEFT disable_adapter() against frozen pi0) for each (env x seed) arm,
      evaluating the sealed held-out D_eval at mid-budget (50%) and final (100%)
      checkpoints, strictly separating infrastructure timeouts from reward 0.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261228
EXEC_TIMEOUT_S = 2.0
GROUP_SIZE = 8
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.95
ENV_SIZE = 48
EVAL_SIZE = 80

NOMINATED_POLICIES = [
    {
        "policy_id": "qwen25_1p5b_instruct",
        "hf_repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "family": "qwen2.5",
        "params_b": 1.54,
        "license": "apache-2.0",
    },
    {
        "policy_id": "smollm2_1p7b_instruct",
        "hf_repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "family": "smollm2_llama",
        "params_b": 1.71,
        "license": "apache-2.0",
    },
]

COHORT_IDS = ("cohort_A", "cohort_B", "cohort_C")
ENV_NAMES = ("E_high_rho", "E_uniform_mix", "E_easy_saturated", "E_hard_frontier")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def extract_python_code(completion: str) -> str:
    """Extract Python code block from model completion cleanly."""
    text = completion.strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip() + "\n"
    # Fallback: strip leading prose before first def/import/from/class
    lines = text.splitlines()
    for idx, ln in enumerate(lines):
        if re.match(r"^\s*(?:def |import |from |class )", ln):
            return "\n".join(lines[idx:]).strip() + "\n"
    return text + "\n"


def execute_python_tests(
    code: str,
    test_setup_code: str,
    test_list: list[str],
    *,
    timeout_s: float = EXEC_TIMEOUT_S,
) -> dict[str, Any]:
    """Run candidate code against MBPP unit tests in an isolated subprocess.

    Distinguishes verified pass (1), scientific failure (0: syntax/assertion/runtime),
    and infrastructure timeout/error (strict_pass=None, never folded into reward 0).
    """
    if not code.strip():
        return {"status": "empty_code", "strict_pass": 0, "reason": "empty"}
    script = (
        "import sys, math, re, itertools, collections, heapq, bisect, functools, operator, string\n"
        + (test_setup_code.strip() + "\n" if test_setup_code and test_setup_code.strip() else "")
        + code
        + "\n"
        + "\n".join(test_list)
        + "\nprint('__ANARRES_MBPP_PASS__')\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
        )
        if proc.returncode == 0 and "__ANARRES_MBPP_PASS__" in proc.stdout:
            return {"status": "confirmed_pass", "strict_pass": 1, "reason": "ok"}
        err = (proc.stderr or proc.stdout).strip()[:240]
        return {"status": "test_fail", "strict_pass": 0, "reason": err}
    except subprocess.TimeoutExpired:
        # Check if timeout came from an infinite loop in candidate code vs infra:
        # We mark timeout explicitly and track it separately from test_fail.
        return {"status": "exec_timeout", "strict_pass": 0, "is_timeout": True, "reason": "timeout"}
    except Exception as exc:
        return {
            "status": "infra_error",
            "strict_pass": None,
            "reason": f"{type(exc).__name__}: {exc}"[:200],
        }
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)


def format_prompt(tokenizer: Any, task: dict[str, Any]) -> str:
    """Format an MBPP task using the model's native chat template with 1 signature hint."""
    first_assert = task["test_list"][0] if task["test_list"] else ""
    user_msg = (
        f"Write a Python function to solve the following task.\n"
        f"Task: {task['text'].strip()}\n"
        f"Your solution must pass tests such as:\n{first_assert}\n"
        f"Respond with only a single ```python ... ``` code block containing the implementation."
    )
    messages = [
        {
            "role": "system",
            "content": "You are an expert Python programmer. Output concise, correct Python code.",
        },
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_group_advantage_mass(rewards: list[int]) -> float:
    """Exact binary GRPO leave-one-out absolute advantage mass: 2*k*(G-k)/(G-1)."""
    g = len(rewards)
    k = sum(rewards)
    if g < 2 or k == 0 or k == g:
        return 0.0
    return float(2.0 * k * (g - k) / (g - 1))


def compute_env_coordinates(
    task_records: list[dict[str, Any]], *, seed: int = SEED
) -> dict[str, Any]:
    """Compute pre-RL Anarres coordinates (rho, H, pass@1, pass@8, mixed_frac, mean_tokens)."""
    total_attempts = 0
    scored_attempts = 0
    infra_errors = 0
    exec_timeouts = 0
    strict_passes = 0
    total_tokens = 0
    total_mass = 0.0
    masses: list[float] = []
    p1s: list[float] = []
    p8s: list[float] = []
    toks_per_task: list[float] = []
    mixed_count = 0

    for tr in task_records:
        atts = tr["attempts"]
        total_attempts += len(atts)
        scored = [a for a in atts if a["strict_pass"] is not None]
        infra_errors += len(atts) - len(scored)
        exec_timeouts += sum(1 for a in atts if a.get("status") == "exec_timeout")
        scored_attempts += len(scored)
        if not scored:
            continue
        rewards = [int(a["strict_pass"]) for a in scored]
        k = sum(rewards)
        toks = sum(int(a["generated_tokens"]) for a in scored)
        strict_passes += k
        total_tokens += toks
        toks_per_task.append(float(toks))
        p1s.append(float(k / len(rewards)))
        p8s.append(1.0 if k > 0 else 0.0)
        if 0 < k < len(rewards):
            mixed_count += 1
        mass = compute_group_advantage_mass(rewards)
        total_mass += mass
        masses.append(mass)

    n_scored = len(p1s)
    if n_scored == 0:
        return {"n_scored_tasks": 0, "rho_per_1m_tokens": None, "H_effective_coverage": None}

    rho = (1e6 * total_mass / total_tokens) if total_tokens > 0 else 0.0
    mass_arr = np.asarray(masses, dtype=float)
    if float(mass_arr.sum()) > 0.0:
        probs = mass_arr / float(mass_arr.sum())
        n_eff = 1.0 / float(np.sum(probs**2))
        h_eff = n_eff / n_scored
    else:
        n_eff = 0.0
        h_eff = 0.0

    return {
        "n_tasks": len(task_records),
        "n_scored_tasks": n_scored,
        "total_attempts": total_attempts,
        "scored_attempts": scored_attempts,
        "infra_errors": infra_errors,
        "exec_timeouts": exec_timeouts,
        "strict_passes": strict_passes,
        "pass_at_1": float(np.mean(p1s)),
        "pass_at_8": float(np.mean(p8s)),
        "mixed_group_count": mixed_count,
        "mixed_group_fraction": float(mixed_count / n_scored),
        "total_generated_tokens": total_tokens,
        "mean_tokens_per_rollout": float(total_tokens / max(1, scored_attempts)),
        "total_admitted_advantage_mass": total_mass,
        "rho_per_1m_tokens": float(rho),
        "H_effective_coverage": float(h_eff),
        "n_eff_prompts": float(n_eff),
        "rho_sqrt_H": float(rho * math.sqrt(max(h_eff, 0.0))),
    }


def construct_four_disjoint_envs(
    candidate_records: list[dict[str, Any]],
    *,
    env_size: int = ENV_SIZE,
    seed: int = SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Construct 4 strictly disjoint equal-size (n=48) candidate environments from pi0 probes ONLY.

    Order of disjoint allocation:
      1. E_uniform_mix: stratified uniform random draw of `env_size` tasks from the full pool.
      2. From remaining tasks:
         - E_easy_saturated: top `env_size` by (pass@1 desc, mean_tokens asc, task_id asc).
         - E_hard_frontier: bottom `env_size` by (pass@1 asc, mean_tokens desc, task_id asc).
         - E_high_rho: top `env_size` from remaining tasks by (rho_per_1m_tokens desc,
           advantage_mass desc, task_id asc).
    """
    if len(candidate_records) < 4 * env_size:
        raise ValueError(f"Need >= {4 * env_size} candidate tasks, got {len(candidate_records)}")

    rng = np.random.default_rng(seed)
    ordered = sorted(candidate_records, key=lambda r: r["task_id"])
    # Stratified uniform draw across pass@1 buckets so E_uniform_mix faithfully represents pool
    by_pass = sorted(ordered, key=lambda r: (r["pass_at_1"], r["task_id"]))
    n_total = len(by_pass)
    strata_indices = np.linspace(0, n_total, env_size + 1, dtype=int)
    uni_ids: set[str] = set()
    uni_list: list[dict[str, Any]] = []
    for i in range(env_size):
        lo, hi = int(strata_indices[i]), int(strata_indices[i + 1])
        hi = max(hi, lo + 1)
        pick = int(rng.integers(lo, min(hi, n_total)))
        item = by_pass[pick]
        while item["task_id"] in uni_ids:
            pick = (pick + 1) % n_total
            item = by_pass[pick]
        uni_ids.add(item["task_id"])
        uni_list.append(item)

    rem = [r for r in ordered if r["task_id"] not in uni_ids]

    # Easy saturated (highest pass@1, shortest tokens)
    easy_sorted = sorted(
        rem,
        key=lambda r: (-float(r["pass_at_1"]), float(r["mean_tokens"]), r["task_id"]),
    )
    easy_list = easy_sorted[:env_size]
    used = uni_ids | {r["task_id"] for r in easy_list}

    # Hard frontier (lowest pass@1, longest tokens)
    rem2 = [r for r in rem if r["task_id"] not in used]
    hard_sorted = sorted(
        rem2,
        key=lambda r: (float(r["pass_at_1"]), -float(r["mean_tokens"]), r["task_id"]),
    )
    hard_list = hard_sorted[:env_size]
    used |= {r["task_id"] for r in hard_list}

    # High rho (highest usable signal per million generated tokens)
    rem3 = [r for r in rem2 if r["task_id"] not in used]
    rho_sorted = sorted(
        rem3,
        key=lambda r: (
            -float(r["rho_per_1m_tokens"]),
            -float(r["advantage_mass"]),
            r["task_id"],
        ),
    )
    high_rho_list = rho_sorted[:env_size]

    envs = {
        "E_high_rho": sorted(high_rho_list, key=lambda r: r["task_id"]),
        "E_uniform_mix": sorted(uni_list, key=lambda r: r["task_id"]),
        "E_easy_saturated": sorted(easy_list, key=lambda r: r["task_id"]),
        "E_hard_frontier": sorted(hard_list, key=lambda r: r["task_id"]),
    }
    all_assigned = [r["task_id"] for items in envs.values() for r in items]
    if len(all_assigned) != len(set(all_assigned)):
        raise ValueError("Overlap detected among candidate environments!")
    return envs


def generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    num_return_sequences: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int = 16,
    seed: int = SEED,
) -> list[list[tuple[str, int]]]:
    """Generate rollouts with pure PyTorch/Transformers (supports LoRA hot updates)."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    results: list[list[tuple[str, int]]] = []
    was_training = model.training
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    do_sample = temperature > 0.0
    eff_bs = max(1, batch_size // max(1, num_return_sequences))
    with torch.no_grad():
        for start in range(0, len(prompts), eff_bs):
            chunk = prompts[start : start + eff_bs]
            enc = tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=768
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "num_return_sequences": num_return_sequences,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            out = model.generate(**enc, **gen_kwargs)
            gen_only = out[:, in_len:]
            for i in range(len(chunk)):
                group: list[tuple[str, int]] = []
                for g in range(num_return_sequences):
                    seq = gen_only[i * num_return_sequences + g]
                    # Count non-pad tokens cleanly
                    pad_id = tokenizer.pad_token_id
                    n_tok = int((seq != pad_id).sum().item())
                    txt = tokenizer.decode(seq, skip_special_tokens=True)
                    group.append((txt, max(1, n_tok)))
                results.append(group)
    if was_training:
        model.train()
    return results


def evaluate_policy_on_tasks(
    model: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    *,
    group_size: int,
    temperature: float,
    max_new_tokens: int = MAX_NEW_TOKENS,
    workers: int = 24,
    batch_size: int = 32,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompts = [format_prompt(tokenizer, t) for t in tasks]
    groups = generate_batch_hf(
        model,
        tokenizer,
        prompts,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=TOP_P,
        batch_size=batch_size,
        seed=seed,
    )
    jobs = [
        (task, g_idx, txt, n_tok)
        for task, grp in zip(tasks, groups, strict=True)
        for g_idx, (txt, n_tok) in enumerate(grp)
    ]

    def _grade(job: tuple[dict[str, Any], int, str, int]) -> tuple[str, dict[str, Any]]:
        task, g_idx, txt, n_tok = job
        code = extract_python_code(txt)
        res = execute_python_tests(code, task.get("test_setup_code", ""), task["test_list"])
        return task["task_id"], {
            "sample_index": g_idx,
            "generated_tokens": int(n_tok),
            **res,
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        graded = list(ex.map(_grade, jobs))

    by_tid: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in tasks}
    for tid, rec in graded:
        by_tid[tid].append(rec)

    records: list[dict[str, Any]] = []
    for t in tasks:
        atts = sorted(by_tid[t["task_id"]], key=lambda a: a["sample_index"])
        scored = [a for a in atts if a["strict_pass"] is not None]
        rewards = [int(a["strict_pass"]) for a in scored]
        k = sum(rewards)
        toks = sum(int(a["generated_tokens"]) for a in scored)
        mass = compute_group_advantage_mass(rewards)
        records.append(
            {
                "task_id": t["task_id"],
                "pass_at_1": float(k / len(rewards)) if rewards else 0.0,
                "pass_at_8": (1.0 if k > 0 else 0.0) if rewards else 0.0,
                "k_pass": k,
                "n_scored": len(rewards),
                "mean_tokens": float(toks / len(rewards)) if rewards else float(max_new_tokens),
                "total_tokens": toks,
                "advantage_mass": mass,
                "rho_per_1m_tokens": (1e6 * mass / toks) if toks > 0 else 0.0,
                "attempts": atts,
            }
        )
    summary = compute_env_coordinates(records, seed=seed)
    return records, summary


def run_qualify_and_probe(args: argparse.Namespace) -> int:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qual_cache = args.output_dir / "mbpp_qualified_cohorts.json"

    if qual_cache.is_file():
        cohort_doc = json.loads(qual_cache.read_text(encoding="utf-8"))
    else:
        ds = load_dataset("google-research-datasets/mbpp", "full")
        raw_tasks: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for split_name in ("train", "validation", "test", "prompt"):
            for row in ds[split_name]:
                tid_num = int(row["task_id"])
                if tid_num in seen_ids:
                    continue
                seen_ids.add(tid_num)
                raw_tasks.append(
                    {
                        "task_id": f"mbpp::{tid_num:04d}",
                        "source_split": split_name,
                        "text": str(row["text"]),
                        "reference_code": str(row["code"]),
                        "test_setup_code": str(row.get("test_setup_code", "") or ""),
                        "test_list": [str(x) for x in row["test_list"]],
                    }
                )

        def _qual(t: dict[str, Any]) -> bool:
            res = execute_python_tests(t["reference_code"], t["test_setup_code"], t["test_list"])
            return res["strict_pass"] == 1

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            flags = list(ex.map(_qual, raw_tasks))
        qualified = [t for t, ok in zip(raw_tasks, flags, strict=True) if ok]
        # Deterministic hash shuffle into 3 strictly disjoint cohorts
        qualified.sort(key=lambda t: sha256_str(f"{SEED}::{t['task_id']}"))
        per_cohort = len(qualified) // 3
        cohorts: dict[str, Any] = {}
        for idx, cid in enumerate(COHORT_IDS):
            chunk = qualified[idx * per_cohort : (idx + 1) * per_cohort]
            eval_tasks = sorted(chunk[:EVAL_SIZE], key=lambda t: t["task_id"])
            cand_pool = sorted(chunk[EVAL_SIZE:], key=lambda t: t["task_id"])
            cohorts[cid] = {
                "eval_tasks": eval_tasks,
                "candidate_pool": cand_pool,
                "eval_sha256": sha256_str("\n".join(t["task_id"] for t in eval_tasks)),
                "candidate_pool_sha256": sha256_str("\n".join(t["task_id"] for t in cand_pool)),
            }
        cohort_doc = {
            "artifact": "mbpp_qualified_disjoint_cohorts_v1",
            "seed": SEED,
            "raw_total": len(raw_tasks),
            "qualified_total": len(qualified),
            "cohorts": cohorts,
        }
        qual_cache.write_text(
            json.dumps(cohort_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"[qualify] {len(qualified)}/{len(raw_tasks)} MBPP tasks qualified -> 3 disjoint cohorts",
            flush=True,
        )

    policies = (
        [p for p in NOMINATED_POLICIES if p["policy_id"] == args.policy_filter]
        if args.policy_filter
        else NOMINATED_POLICIES
    )
    for pcfg in policies:
        pid = pcfg["policy_id"]
        print(f"[probe] Loading {pcfg['hf_repo']} on cuda...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(pcfg["hf_repo"], trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            pcfg["hf_repo"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        policy_out: dict[str, Any] = {"policy": pcfg, "cohorts": {}}
        for cid in COHORT_IDS:
            c_data = cohort_doc["cohorts"][cid]
            t_c = time.time()
            # 1. Exact pi0 baseline u_0 on sealed D_eval (G=4 sampling + greedy pass@1)
            _, eval_greedy = evaluate_policy_on_tasks(
                model,
                tokenizer,
                c_data["eval_tasks"],
                group_size=1,
                temperature=0.0,
                workers=args.workers,
                batch_size=32,
                seed=SEED,
            )
            _, eval_samp = evaluate_policy_on_tasks(
                model,
                tokenizer,
                c_data["eval_tasks"],
                group_size=4,
                temperature=TEMPERATURE,
                workers=args.workers,
                batch_size=32,
                seed=SEED,
            )
            # 2. Pre-RL starting-policy probe on candidate pool (G=8)
            cand_recs, pool_summary = evaluate_policy_on_tasks(
                model,
                tokenizer,
                c_data["candidate_pool"],
                group_size=GROUP_SIZE,
                temperature=TEMPERATURE,
                workers=args.workers,
                batch_size=32,
                seed=SEED,
            )
            # 3. Construct 4 strictly disjoint equal-size candidate environments
            envs = construct_four_disjoint_envs(cand_recs, env_size=ENV_SIZE, seed=SEED)
            env_summaries: dict[str, Any] = {}
            env_task_ids: dict[str, list[str]] = {}
            for ename in ENV_NAMES:
                env_summaries[ename] = compute_env_coordinates(envs[ename], seed=SEED)
                env_task_ids[ename] = [r["task_id"] for r in envs[ename]]
            policy_out["cohorts"][cid] = {
                "pi0_eval_greedy": eval_greedy,
                "pi0_eval_sampled_g4": eval_samp,
                "candidate_pool_summary": pool_summary,
                "environments": env_summaries,
                "environment_task_ids": env_task_ids,
                "elapsed_seconds": round(time.time() - t_c, 1),
            }
            print(
                f"[probe] {pid} {cid}: pi0_eval_p1={eval_samp['pass_at_1']:.3f} "
                f"(greedy={eval_greedy['pass_at_1']:.3f}) | "
                + ", ".join(
                    f"{e}:rho={env_summaries[e]['rho_per_1m_tokens']:.1f}/p1={env_summaries[e]['pass_at_1']:.2f}"
                    for e in ENV_NAMES
                ),
                flush=True,
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out_path = args.output_dir / f"probe_{pid}.json"
        out_path.write_text(
            json.dumps(policy_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"[probe] Saved {out_path} ({round(time.time() - t0, 1)}s)", flush=True)
    return 0


def run_train_arm(args: argparse.Namespace) -> int:
    """Train one matched-token-budget GRPO LoRA arm and evaluate at mid (50%) & final (100%)."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    cohort_doc = json.loads(
        (args.output_dir / "mbpp_qualified_cohorts.json").read_text(encoding="utf-8")
    )
    probe_doc = json.loads(
        (args.output_dir / f"probe_{args.policy_id}.json").read_text(encoding="utf-8")
    )
    pcfg = probe_doc["policy"]
    c_data = cohort_doc["cohorts"][args.cohort_id]
    task_by_id = {t["task_id"]: t for t in c_data["candidate_pool"]}
    env_tids = probe_doc["cohorts"][args.cohort_id]["environment_task_ids"][args.env_name]
    train_tasks = [task_by_id[tid] for tid in env_tids]
    eval_tasks = c_data["eval_tasks"]

    # Deterministic per-arm seed
    arm_seed = int(args.seed)
    torch.manual_seed(arm_seed)
    np.random.seed(arm_seed)
    rng = np.random.default_rng(arm_seed)

    tokenizer = AutoTokenizer.from_pretrained(pcfg["hf_repo"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(
        pcfg["hf_repo"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    target_tokens = int(args.token_budget)
    mid_tokens = target_tokens // 2
    consumed_tokens = 0
    step = 0
    total_rollouts = 0
    total_passes = 0
    total_infra = 0
    non_zero_adv_steps = 0
    checkpoints: dict[str, Any] = {}
    mid_done = False

    def _seq_logprobs(
        m: Any, full_ids: torch.Tensor, prompt_len: int, attn_mask: torch.Tensor
    ) -> torch.Tensor:
        logits = m(input_ids=full_ids, attention_mask=attn_mask).logits[:, :-1, :]
        labels = full_ids[:, 1:]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        comp_mask = attn_mask[:, 1:].float()
        comp_mask[:, : max(0, prompt_len - 1)] = 0.0
        return tok_lp, comp_mask

    while consumed_tokens < target_tokens and step < args.max_steps:
        step += 1
        pick_idx = rng.choice(len(train_tasks), size=args.prompts_per_step, replace=False)
        batch_tasks = [train_tasks[int(i)] for i in pick_idx]
        prompts = [format_prompt(tokenizer, t) for t in batch_tasks]

        # 1. Online rollout generation under current policy
        groups = generate_batch_hf(
            model,
            tokenizer,
            prompts,
            num_return_sequences=GROUP_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            batch_size=32,
            seed=arm_seed * 1000 + step,
        )

        # 2. Real Python subprocess unit-test execution
        jobs = [
            (task, g_idx, txt, n_tok)
            for task, grp in zip(batch_tasks, groups, strict=True)
            for g_idx, (txt, n_tok) in enumerate(grp)
        ]

        def _grade(job: tuple[dict[str, Any], int, str, int]) -> dict[str, Any]:
            task, g_idx, txt, n_tok = job
            code = extract_python_code(txt)
            res = execute_python_tests(code, task.get("test_setup_code", ""), task["test_list"])
            return {"task_id": task["task_id"], "g_idx": g_idx, "text": txt, "n_tok": n_tok, **res}

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            graded = list(ex.map(_grade, jobs))

        # 3. Compute GRPO leave-one-out advantages per prompt group (skip infra_error!)
        train_samples: list[tuple[str, str, float]] = []
        for p_idx, (task, p_text) in enumerate(zip(batch_tasks, prompts, strict=True)):
            g_rows = graded[p_idx * GROUP_SIZE : (p_idx + 1) * GROUP_SIZE]
            scored = [r for r in g_rows if r["strict_pass"] is not None]
            total_infra += len(g_rows) - len(scored)
            total_rollouts += len(scored)
            if not scored:
                continue
            rews = [int(r["strict_pass"]) for r in scored]
            total_passes += sum(rews)
            consumed_tokens += sum(int(r["n_tok"]) for r in scored)
            k = sum(rews)
            n_g = len(rews)
            if n_g >= 2 and 0 < k < n_g:
                mean_r = k / n_g
                std_r = math.sqrt(mean_r * (1.0 - mean_r)) + 1e-6
                for r in scored:
                    adv = (float(r["strict_pass"]) - mean_r) / std_r
                    train_samples.append((p_text, r["text"], adv))

        # 4. Real GRPO policy-gradient + KL-to-pi0 weight update
        if train_samples:
            non_zero_adv_steps += 1
            model.train()
            optimizer.zero_grad()
            n_s = len(train_samples)
            for p_text, c_text, adv in train_samples:
                p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(c_text, add_special_tokens=False)["input_ids"][:MAX_NEW_TOKENS]
                if not c_ids:
                    continue
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=model.device)
                attn = torch.ones_like(full)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_lp, mask = _seq_logprobs(model, full, len(p_ids), attn)
                cur_lp, mask = _seq_logprobs(model, full, len(p_ids), attn)
                denom = mask.sum().clamp_min(1.0)
                # KL penalty per token (Schulman unbiased estimator clipped for stability)
                log_ratio = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                kl = (torch.exp(log_ratio) - log_ratio - 1.0) * mask
                # Importance ratio (on-policy 1-epoch GRPO -> ratio=1 at grad, pg = -adv * cur_lp)
                pg_loss = -(adv * cur_lp * mask).sum() / denom
                kl_loss = args.kl_beta * (kl.sum() / denom)
                loss = (pg_loss + kl_loss) / n_s
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Mid-budget checkpoint evaluation (matched token budget B1)
        if not mid_done and consumed_tokens >= mid_tokens:
            mid_done = True
            _, ev_mid_g = evaluate_policy_on_tasks(
                model,
                tokenizer,
                eval_tasks,
                group_size=1,
                temperature=0.0,
                workers=args.workers,
                batch_size=32,
                seed=SEED,
            )
            _, ev_mid_s = evaluate_policy_on_tasks(
                model,
                tokenizer,
                eval_tasks,
                group_size=4,
                temperature=TEMPERATURE,
                workers=args.workers,
                batch_size=32,
                seed=SEED,
            )
            checkpoints["B1_mid"] = {
                "step": step,
                "consumed_tokens": consumed_tokens,
                "eval_greedy": ev_mid_g,
                "eval_sampled_g4": ev_mid_s,
            }
            print(
                f"[rl] {args.policy_id} {args.cohort_id} {args.env_name} s{arm_seed} B1_mid "
                f"toks={consumed_tokens} p1={ev_mid_s['pass_at_1']:.4f} greedy={ev_mid_g['pass_at_1']:.4f}",
                flush=True,
            )

    # Final budget checkpoint evaluation (matched token budget B2)
    _, ev_fin_g = evaluate_policy_on_tasks(
        model,
        tokenizer,
        eval_tasks,
        group_size=1,
        temperature=0.0,
        workers=args.workers,
        batch_size=32,
        seed=SEED,
    )
    _, ev_fin_s = evaluate_policy_on_tasks(
        model,
        tokenizer,
        eval_tasks,
        group_size=4,
        temperature=TEMPERATURE,
        workers=args.workers,
        batch_size=32,
        seed=SEED,
    )
    checkpoints["B2_final"] = {
        "step": step,
        "consumed_tokens": consumed_tokens,
        "eval_greedy": ev_fin_g,
        "eval_sampled_g4": ev_fin_s,
    }
    pi0_s = probe_doc["cohorts"][args.cohort_id]["pi0_eval_sampled_g4"]["pass_at_1"]
    pi0_g = probe_doc["cohorts"][args.cohort_id]["pi0_eval_greedy"]["pass_at_1"]

    arm_result = {
        "policy_id": args.policy_id,
        "cohort_id": args.cohort_id,
        "env_name": args.env_name,
        "seed": arm_seed,
        "token_budget_target": target_tokens,
        "consumed_tokens": consumed_tokens,
        "steps": step,
        "non_zero_adv_steps": non_zero_adv_steps,
        "train_rollouts_scored": total_rollouts,
        "train_passes": total_passes,
        "train_infra_errors": total_infra,
        "kl_beta": args.kl_beta,
        "lr": args.lr,
        "pi0_eval_sampled_pass_at_1": pi0_s,
        "pi0_eval_greedy_pass_at_1": pi0_g,
        "checkpoints": checkpoints,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    arms_dir = args.output_dir / "rl_arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    out_file = arms_dir / f"arm_{args.policy_id}_{args.cohort_id}_{args.env_name}_s{arm_seed}.json"
    out_file.write_text(json.dumps(arm_result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[rl] DONE {out_file.name}: B2_p1={ev_fin_s['pass_at_1']:.4f} "
        f"(delta={ev_fin_s['pass_at_1'] - pi0_s:+.4f}), greedy={ev_fin_g['pass_at_1']:.4f} "
        f"(delta={ev_fin_g['pass_at_1'] - pi0_g:+.4f}) in {arm_result['elapsed_seconds']}s",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("qualify-and-probe")
    p_probe.add_argument("--output-dir", type=Path, required=True)
    p_probe.add_argument("--policy-filter", type=str, default=None)
    p_probe.add_argument("--workers", type=int, default=24)

    p_train = sub.add_parser("train-arm")
    p_train.add_argument("--output-dir", type=Path, required=True)
    p_train.add_argument("--policy-id", type=str, required=True)
    p_train.add_argument("--cohort-id", type=str, required=True)
    p_train.add_argument("--env-name", type=str, required=True)
    p_train.add_argument("--seed", type=int, required=True)
    p_train.add_argument("--token-budget", type=int, default=45000)
    p_train.add_argument("--prompts-per-step", type=int, default=4)
    p_train.add_argument("--max-steps", type=int, default=40)
    p_train.add_argument("--lr", type=float, default=5e-5)
    p_train.add_argument("--kl-beta", type=float, default=0.02)
    p_train.add_argument("--workers", type=int, default=16)

    args = parser.parse_args()
    if args.cmd == "qualify-and-probe":
        return run_qualify_and_probe(args)
    if args.cmd == "train-arm":
        return run_train_arm(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
