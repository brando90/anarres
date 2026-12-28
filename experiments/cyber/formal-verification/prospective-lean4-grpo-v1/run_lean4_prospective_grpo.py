#!/usr/bin/env python3
"""Prospective Lean 4.22 + Mathlib Verifiable GRPO RL Harness (DeepSeek-Prover-V2-7B).

Implements a strictly leak-free, compute-matched, pi0-anchored, multi-seed prospective
RL environment-selection intervention in Formal Verification (Lean 4.22 + Mathlib):
  - Phase 1 (`build-and-freeze`):
      Reads the completed Lean 4.22 starting-policy probe (`lean422_qualified_tasks.json`
      and per-task pi0 rollout records from `open-weight-lean-support-probe-v1`), splits
      the qualified validation pool deterministically into a sealed disjoint held-out
      evaluation set D_eval and 4 strictly disjoint equal-size candidate training
      environments (E_high_rho, E_uniform_mix, E_easy_saturated, E_hard_frontier), logs
      exact pi0 baseline utility u_0 on D_eval, and writes SHA-256-hashed
      `FROZEN_LEAN4_PROSPECTIVE_FORECAST.json` BEFORE any RL gradient step runs.
  - Phase 2 (`train-arm`):
      Runs matched-token-budget pure-bfloat16 LoRA GRPO (r=16, G=8, KL beta=0.02 via
      PEFT disable_adapter() against frozen pi0) on 2x 16 GB GPUs (`device_map="auto"`),
      grading every rollout live with the fail-closed Lean 4.22 + Mathlib kernel
      (rejecting sorry/admit/axiom/unsafe/native_decide and requiring positive `#print axioms`
      confirmation; never folding infra timeouts into scientific reward 0), and evaluates
      D_eval at the matched budget.
  - Phase 3 (`score`):
      Separate process that verifies `FROZEN_LEAN4_PROSPECTIVE_FORECAST.json` SHA-256
      before opening RL outcomes (`rl_arms/*.json`), computing normalized regret,
      absolute lift over pi0, pairwise ordering accuracy, and exact comparators against
      fixed heuristics (Always-Uniform, Always-Easiest, Always-Hardest, Always-Shortest, Random).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
PROBE_DIR = STUDY_DIR.parent / "open-weight-lean-support-probe-v1"
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import run_open_lean_probe as olp  # noqa: E402

SEED = 20261228
POLICY_ID = "goedel_prover_v2_8b"
HF_REPO = "Goedel-LM/Goedel-Prover-V2-8B"
HF_REV = "dfd02e6271a58375dfbf3ece0175277cf6b6a89a"
ENV_NAMES = (
    "env_minif2f_olympiad",
    "env_minif2f_foundations",
    "env_proofnet_undergrad",
    "env_uniform_source_mix",
)
GROUP_SIZE = 8
MAX_NEW_TOKENS = 768
TEMPERATURE = 0.7
TOP_P = 0.95
LEAN_TIMEOUT_S = 25


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_prompt(task: dict[str, Any], tokenizer: Any | None = None) -> str:
    user_msg = (
        "Complete the following Lean 4 code:\n\n"
        f"```lean4\n{task['header']}{task['statement_prefix']}\n  sorry\n```\n\n"
        "Provide the complete Lean 4 proof inside a single ```lean4 ... ``` code block "
        "without using sorry, admit, or custom axioms."
    )
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_msg


def construct_lean_disjoint_split(
    tasks: list[dict[str, Any]],
    pi0_records_by_tid: dict[str, dict[str, Any]],
    *,
    eval_size: int = 36,
    env_size: int = 27,
    seed: int = SEED,
) -> dict[str, Any]:
    """Deterministically partition the 144 probed Lean 4.22 tasks (48/48/48) into:
    - D_eval (36 tasks: 12 foundations + 12 olympiad + 12 undergrad)
    - 4 strictly disjoint equal-size (n=27) NATURAL environments (ZERO pi0 label engineering!):
        1. env_minif2f_olympiad (27 tasks)
        2. env_minif2f_foundations (27 tasks)
        3. env_proofnet_undergrad (27 tasks)
        4. env_uniform_source_mix (27 tasks: 9 foundations + 9 olympiad + 9 undergrad)
    """
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        if t["task_id"] in pi0_records_by_tid:
            by_src[t["environment_id"]].append(t)

    src_map = {
        "minif2f_val_olympiad": "env_minif2f_olympiad",
        "minif2f_val_foundations": "env_minif2f_foundations",
        "proofnet_val_undergrad": "env_proofnet_undergrad",
    }
    eval_per_src = eval_size // 3
    uni_per_src = env_size // 3
    eval_tasks: list[dict[str, Any]] = []
    envs: dict[str, list[dict[str, Any]]] = {e: [] for e in ENV_NAMES}

    for src_id, env_key in src_map.items():
        # Deterministic hash permutation (independent of pi0 outcomes!)
        pool = sorted(by_src[src_id], key=lambda t: sha256_str(f"{seed}::{t['task_id']}"))
        if len(pool) < eval_per_src + env_size + uni_per_src:
            raise ValueError(
                f"Source {src_id} has {len(pool)} tasks, need {eval_per_src + env_size + uni_per_src}"
            )
        eval_tasks.extend(pool[:eval_per_src])
        envs[env_key] = sorted(
            pool[eval_per_src : eval_per_src + env_size], key=lambda t: t["task_id"]
        )
        envs["env_uniform_source_mix"].extend(
            pool[eval_per_src + env_size : eval_per_src + env_size + uni_per_src]
        )

    eval_tasks = sorted(eval_tasks, key=lambda t: t["task_id"])
    envs["env_uniform_source_mix"] = sorted(
        envs["env_uniform_source_mix"], key=lambda t: t["task_id"]
    )

    all_ids = [t["task_id"] for t in eval_tasks] + [r["task_id"] for v in envs.values() for r in v]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Overlap detected between D_eval and natural candidate environments!")
    return {
        "eval_tasks": eval_tasks,
        "environments": envs,
        "env_size": env_size,
        "eval_size": len(eval_tasks),
    }


def generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    num_return_sequences: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int = 8,
    seed: int = SEED,
) -> list[list[tuple[str, int]]]:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    was_training = model.training
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    first_dev = next(model.parameters()).device
    do_sample = temperature > 0.0
    eff_bs = max(1, batch_size // max(1, num_return_sequences))
    results: list[list[tuple[str, int]]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), eff_bs):
            chunk = prompts[start : start + eff_bs]
            enc = tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536
            )
            enc = {k: v.to(first_dev) for k, v in enc.items()}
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
                gen_kwargs["top_p"] = TOP_P
            out = model.generate(**enc, **gen_kwargs)
            gen_only = out[:, in_len:]
            for i in range(len(chunk)):
                grp: list[tuple[str, int]] = []
                for g in range(num_return_sequences):
                    seq = gen_only[i * num_return_sequences + g]
                    n_tok = int((seq != tokenizer.pad_token_id).sum().item())
                    grp.append((tokenizer.decode(seq, skip_special_tokens=True), max(1, n_tok)))
                results.append(grp)
    if was_training:
        model.train()
    return results


def eval_lean_tasks(
    model: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    *,
    lean_project: Path,
    elan_bin: Path | None,
    group_size: int,
    temperature: float,
    workers: int,
    seed: int,
) -> dict[str, Any]:
    prompts = [make_prompt(t, tokenizer) for t in tasks]
    groups = generate_batch_hf(
        model,
        tokenizer,
        prompts,
        num_return_sequences=group_size,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=temperature,
        batch_size=8,
        seed=seed,
    )
    jobs = [
        (t, g_idx, txt, n_tok)
        for t, grp in zip(tasks, groups, strict=True)
        for g_idx, (txt, n_tok) in enumerate(grp)
    ]

    def _checker(code: str) -> tuple[str, str]:
        return olp.lean_check_file(
            code, lean_project=lean_project, elan_bin=elan_bin, timeout_s=LEAN_TIMEOUT_S
        )

    def _grade(job: tuple[dict[str, Any], int, str, int]) -> tuple[str, dict[str, Any]]:
        t, g_idx, txt, n_tok = job
        res = olp.grade_attempt(t, txt, checker_fn=_checker)
        return t["task_id"], {"sample_index": g_idx, "generated_tokens": int(n_tok), **res}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        graded = list(ex.map(_grade, jobs))

    by_tid: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in tasks}
    for tid, rec in graded:
        by_tid[tid].append(rec)

    recs = [{"task_id": t["task_id"], "attempts": by_tid[t["task_id"]]} for t in tasks]
    return olp.compute_env_metrics(recs, seed=seed)


def run_build_and_freeze(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    qdoc = json.loads(args.qualified_json.read_text(encoding="utf-8"))
    rec_doc = json.loads(args.task_records_json.read_text(encoding="utf-8"))
    pi0_list = rec_doc[POLICY_ID]
    pi0_by_tid = {r["task_id"]: r for r in pi0_list}
    all_tasks = [
        t for eid in sorted(qdoc["qualified_selected"]) for t in qdoc["qualified_selected"][eid]
    ]

    split = construct_lean_disjoint_split(
        all_tasks, pi0_by_tid, eval_size=args.eval_size, env_size=args.env_size, seed=SEED
    )

    # Summarize pi0 baseline on D_eval and pre-RL coordinates on each of the 4 disjoint envs
    eval_recs = [pi0_by_tid[t["task_id"]] for t in split["eval_tasks"]]
    pi0_eval_p1 = float(
        np.mean([float(r["pass_at_1"]) for r in eval_recs if r["pass_at_1"] is not None])
    )
    pi0_eval_p8 = float(
        np.mean([float(r["pass_at_8"]) for r in eval_recs if r["pass_at_8"] is not None])
    )

    env_coords: dict[str, Any] = {}
    for ename in ENV_NAMES:
        items = split["environments"][ename]
        tot_toks = sum(int(pi0_by_tid[t["task_id"]]["total_tokens"]) for t in items)
        masses = np.asarray(
            [float(pi0_by_tid[t["task_id"]]["advantage_mass"]) for t in items], dtype=float
        )
        p1s = [float(pi0_by_tid[t["task_id"]]["pass_at_1"] or 0.0) for t in items]
        p8s = [float(pi0_by_tid[t["task_id"]]["pass_at_8"] or 0.0) for t in items]
        m_toks = [float(pi0_by_tid[t["task_id"]]["mean_tokens"] or MAX_NEW_TOKENS) for t in items]
        rho = (1e6 * float(masses.sum()) / tot_toks) if tot_toks > 0 else 0.0
        if float(masses.sum()) > 0:
            probs = masses / float(masses.sum())
            h_eff = (1.0 / float(np.sum(probs**2))) / len(items)
        else:
            h_eff = 0.0
        env_coords[ename] = {
            "n_tasks": len(items),
            "task_ids_sha256": sha256_str("\n".join(t["task_id"] for t in items)),
            "pass_at_1": float(np.mean(p1s)),
            "pass_at_8": float(np.mean(p8s)),
            "mean_tokens_per_rollout": float(np.mean(m_toks)),
            "rho_per_1m_tokens": float(rho),
            "H_effective_coverage": float(h_eff),
            "rho_sqrt_H": float(rho * math.sqrt(max(h_eff, 0.0))),
            "mixed_group_fraction": float(np.mean([1.0 if m > 0 else 0.0 for m in masses])),
        }

    predictors = {
        "anarres_rho": {e: env_coords[e]["rho_per_1m_tokens"] for e in ENV_NAMES},
        "anarres_rho_sqrt_H": {e: env_coords[e]["rho_sqrt_H"] for e in ENV_NAMES},
        "heuristic_always_uniform": {
            e: (1.0 if e == "env_uniform_source_mix" else 0.0) for e in ENV_NAMES
        },
        "heuristic_always_easiest": {e: env_coords[e]["pass_at_1"] for e in ENV_NAMES},
        "heuristic_always_hardest": {e: -env_coords[e]["pass_at_1"] for e in ENV_NAMES},
        "heuristic_always_shortest": {
            e: -env_coords[e]["mean_tokens_per_rollout"] for e in ENV_NAMES
        },
    }

    split_path = args.output_dir / "lean4_prospective_split.json"
    split_path.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    forecast = {
        "artifact": "anarres_lean4_prospective_grpo_forecast_v1",
        "status": "FROZEN_BEFORE_RL_EXECUTION",
        "chronology_tier": "prospective",
        "policy": {"policy_id": POLICY_ID, "hf_repo": HF_REPO, "revision": HF_REV},
        "lean_toolchain": "leanprover/lean4:v4.22.0",
        "token_budget_target": args.token_budget,
        "equal_cardinality_m": 4,
        "eval_size": split["eval_size"],
        "env_size": split["env_size"],
        "eval_task_ids_sha256": sha256_str("\n".join(t["task_id"] for t in split["eval_tasks"])),
        "pi0_probe_eval_pass_at_1_g8": pi0_eval_p1,
        "pi0_probe_eval_pass_at_8_g8": pi0_eval_p8,
        "split_file_sha256": sha256_file(split_path),
        "environment_coordinates": env_coords,
        "predictors": predictors,
    }
    forecast["forecast_content_sha256"] = sha256_obj(forecast["predictors"])
    fc_path = args.output_dir / "FROZEN_LEAN4_PROSPECTIVE_FORECAST.json"
    fc_path.write_text(json.dumps(forecast, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[lean4-freeze] Wrote {fc_path} (eval={split['eval_size']}, env={split['env_size']})")
    for e in ENV_NAMES:
        c = env_coords[e]
        print(
            f"  {e:18s} rho={c['rho_per_1m_tokens']:7.1f} H={c['H_effective_coverage']:.3f} "
            f"p1={c['pass_at_1']:.3f} toks={c['mean_tokens_per_rollout']:.1f}"
        )
    return 0


def run_train_arm(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    split = json.loads(
        (args.output_dir / "lean4_prospective_split.json").read_text(encoding="utf-8")
    )
    train_tasks = split["environments"][args.env_name]
    eval_tasks = split["eval_tasks"]

    arm_seed = int(args.seed)
    torch.manual_seed(arm_seed)
    np.random.seed(arm_seed)
    rng = np.random.default_rng(arm_seed)

    tokenizer = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REV, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(
        HF_REPO,
        revision=HF_REV,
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
    first_dev = next(model.parameters()).device

    def _seq_logprobs(
        m: Any, full_ids: torch.Tensor, prompt_len: int, attn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = m(input_ids=full_ids, attention_mask=attn_mask).logits[:, :-1, :]
        labels = full_ids[:, 1:].to(logits.device)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        comp_mask = attn_mask[:, 1:].to(logits.device).float()
        comp_mask[:, : max(0, prompt_len - 1)] = 0.0
        return tok_lp, comp_mask

    def _checker(code: str) -> tuple[str, str]:
        return olp.lean_check_file(
            code, lean_project=args.lean_project, elan_bin=args.elan_bin, timeout_s=LEAN_TIMEOUT_S
        )

    consumed_tokens = 0
    step = 0
    non_zero_steps = 0
    total_scored = 0
    total_passes = 0
    total_infra = 0

    while consumed_tokens < args.token_budget and step < args.max_steps:
        step += 1
        pick = rng.choice(
            len(train_tasks), size=min(args.prompts_per_step, len(train_tasks)), replace=False
        )
        batch_tasks = [train_tasks[int(i)] for i in pick]
        prompts = [make_prompt(t, tokenizer) for t in batch_tasks]

        groups = generate_batch_hf(
            model,
            tokenizer,
            prompts,
            num_return_sequences=GROUP_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            batch_size=8,
            seed=arm_seed * 1000 + step,
        )
        jobs = [
            (t, g_idx, txt, n_tok)
            for t, grp in zip(batch_tasks, groups, strict=True)
            for g_idx, (txt, n_tok) in enumerate(grp)
        ]

        def _grade(job: tuple[dict[str, Any], int, str, int]) -> dict[str, Any]:
            t, g_idx, txt, n_tok = job
            res = olp.grade_attempt(t, txt, checker_fn=_checker)
            return {"task_id": t["task_id"], "text": txt, "n_tok": int(n_tok), **res}

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            graded = list(ex.map(_grade, jobs))

        samples: list[tuple[str, str, float]] = []
        for p_idx, p_text in enumerate(prompts):
            g_rows = graded[p_idx * GROUP_SIZE : (p_idx + 1) * GROUP_SIZE]
            scored = [r for r in g_rows if r["strict_pass"] is not None]
            total_infra += len(g_rows) - len(scored)
            total_scored += len(scored)
            if not scored:
                continue
            rews = [int(r["strict_pass"]) for r in scored]
            total_passes += sum(rews)
            consumed_tokens += sum(int(r["n_tok"]) for r in scored)
            k, n_g = sum(rews), len(rews)
            if n_g >= 2 and 0 < k < n_g:
                mean_r = k / n_g
                std_r = math.sqrt(mean_r * (1.0 - mean_r)) + 1e-6
                for r in scored:
                    samples.append((p_text, r["text"], (float(r["strict_pass"]) - mean_r) / std_r))

        if samples:
            non_zero_steps += 1
            model.train()
            optimizer.zero_grad()
            n_s = len(samples)
            for p_text, c_text, adv in samples:
                p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"][-1024:]
                c_ids = tokenizer(c_text, add_special_tokens=False)["input_ids"][:MAX_NEW_TOKENS]
                if not c_ids:
                    continue
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=first_dev)
                attn = torch.ones_like(full)
                with torch.no_grad(), model.disable_adapter():
                    ref_lp, mask = _seq_logprobs(model, full, len(p_ids), attn)
                cur_lp, mask = _seq_logprobs(model, full, len(p_ids), attn)
                denom = mask.sum().clamp_min(1.0)
                log_ratio = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                kl = (torch.exp(log_ratio) - log_ratio - 1.0) * mask
                loss = (
                    -(adv * cur_lp * mask).sum() / denom + args.kl_beta * kl.sum() / denom
                ) / n_s
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(
            f"[lean4-rl] {args.env_name} s{arm_seed} step={step} toks={consumed_tokens}/{args.token_budget} "
            f"samples={len(samples)} pass={total_passes}/{total_scored} infra={total_infra}",
            flush=True,
        )

    # Evaluate final post-RL checkpoint on sealed D_eval (G=4 sampled)
    eval_metrics = eval_lean_tasks(
        model,
        tokenizer,
        eval_tasks,
        lean_project=args.lean_project,
        elan_bin=args.elan_bin,
        group_size=4,
        temperature=TEMPERATURE,
        workers=args.workers,
        seed=SEED,
    )
    arms_dir = args.output_dir / "rl_arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "policy_id": POLICY_ID,
        "env_name": args.env_name,
        "seed": arm_seed,
        "token_budget_target": args.token_budget,
        "consumed_tokens": consumed_tokens,
        "steps": step,
        "non_zero_adv_steps": non_zero_steps,
        "train_rollouts_scored": total_scored,
        "train_passes": total_passes,
        "train_infra_failures": total_infra,
        "eval_g4": eval_metrics,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_file = arms_dir / f"lean4_arm_{args.env_name}_s{arm_seed}.json"
    out_file.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[lean4-rl] DONE {out_file.name}: eval_p1={eval_metrics['pass_at_1']:.4f} in {out['elapsed_seconds']}s",
        flush=True,
    )
    return 0


def run_score(args: argparse.Namespace) -> int:
    fc_path = args.output_dir / "FROZEN_LEAN4_PROSPECTIVE_FORECAST.json"
    split_path = args.output_dir / "lean4_prospective_split.json"
    fc = json.loads(fc_path.read_text(encoding="utf-8"))
    if sha256_file(split_path) != fc["split_file_sha256"]:
        raise ValueError("lean4_prospective_split.json SHA-256 mismatch against frozen forecast")
    if sha256_obj(fc["predictors"]) != fc["forecast_content_sha256"]:
        raise ValueError("FROZEN_LEAN4_PROSPECTIVE_FORECAST.json internal content SHA-256 mismatch")

    arms_dir = args.arms_dir
    arm_files = sorted(arms_dir.glob("lean4_arm_*.json"))
    if not arm_files:
        raise FileNotFoundError(f"No lean4_arm_*.json found in {arms_dir}")
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in arm_files]

    by_env: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in arms:
        by_env[a["env_name"]].append(a)

    u0 = float(fc["pi0_probe_eval_pass_at_1_g8"])
    mean_u = {
        e: float(np.mean([float(a["eval_g4"]["pass_at_1"]) for a in by_env[e]]))
        for e in ENV_NAMES
        if by_env[e]
    }
    u_vals = np.asarray([mean_u[e] for e in ENV_NAMES], dtype=float)
    span = float(u_vals.max() - u_vals.min())
    norm_u = {
        e: float((mean_u[e] - float(u_vals.min())) / span) if span > 1e-12 else 1.0
        for e in ENV_NAMES
    }

    pred_scores: dict[str, Any] = {}
    for pname, smap in sorted(fc["predictors"].items()):
        sc = np.asarray([float(smap[e]) for e in ENV_NAMES], dtype=float)
        chosen_idx = np.flatnonzero(np.isclose(sc, sc.max(), rtol=0.0, atol=1e-12))
        chosen_envs = [ENV_NAMES[int(i)] for i in chosen_idx]
        chosen_u = float(np.mean([mean_u[e] for e in chosen_envs]))
        chosen_norm = float(np.mean([norm_u[e] for e in chosen_envs]))
        n_pairs = 0
        c_pairs = 0.0
        for i in range(len(ENV_NAMES)):
            for j in range(i + 1, len(ENV_NAMES)):
                du = mean_u[ENV_NAMES[i]] - mean_u[ENV_NAMES[j]]
                if abs(du) <= 1e-12:
                    continue
                n_pairs += 1
                ds = sc[i] - sc[j]
                if abs(ds) <= 1e-12:
                    c_pairs += 0.5
                elif du * ds > 0:
                    c_pairs += 1.0
        pred_scores[pname] = {
            "chosen_envs": chosen_envs,
            "chosen_eval_pass_at_1": chosen_u,
            "abs_lift_over_pi0": chosen_u - u0,
            "normalized_regret": float(1.0 - chosen_norm),
            "pairwise_ordering_accuracy": float(c_pairs / n_pairs) if n_pairs > 0 else 0.5,
        }
    pred_scores["random_uniform"] = {
        "chosen_envs": list(ENV_NAMES),
        "chosen_eval_pass_at_1": float(u_vals.mean()),
        "abs_lift_over_pi0": float(u_vals.mean() - u0),
        "normalized_regret": float(1.0 - np.mean(list(norm_u.values()))),
        "pairwise_ordering_accuracy": 0.5,
    }

    per_env_detail = {
        e: {
            "n_seeds": len(by_env[e]),
            "seed_pass_at_1": [
                float(a["eval_g4"]["pass_at_1"]) for a in sorted(by_env[e], key=lambda x: x["seed"])
            ],
            "mean_pass_at_1": mean_u[e],
            "sd_pass_at_1": float(np.std([float(a["eval_g4"]["pass_at_1"]) for a in by_env[e]])),
            "abs_lift_over_pi0": mean_u[e] - u0,
            "normalized_utility": norm_u[e],
            "mean_consumed_tokens": float(np.mean([int(a["consumed_tokens"]) for a in by_env[e]])),
            "total_train_infra_failures": int(
                sum(int(a["train_infra_failures"]) for a in by_env[e])
            ),
            "total_eval_infra_failures": int(
                sum(int(a["eval_g4"]["infra_failures"]) for a in by_env[e])
            ),
        }
        for e in ENV_NAMES
    }

    result = {
        "artifact": "anarres_lean4_prospective_grpo_score_v1",
        "chronology_tier": "prospective",
        "forecast_sha256_verified": True,
        "forecast_file_sha256": sha256_file(fc_path),
        "policy": fc["policy"],
        "lean_toolchain": fc["lean_toolchain"],
        "eval_size": fc["eval_size"],
        "env_size": fc["env_size"],
        "completed_rl_arms": len(arms),
        "pi0_probe_eval_pass_at_1_g8": u0,
        "per_environment_outcomes": per_env_detail,
        "predictors": pred_scores,
    }
    out_path = args.output_dir / "LEAN4_PROSPECTIVE_GRPO_SCORE.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[lean4-score] Verified & wrote {out_path} ({len(arms)} arms, pi0={u0:.4f}):")
    for e in ENV_NAMES:
        d = per_env_detail[e]
        print(
            f"  {e:24s} p1={d['mean_pass_at_1']:.4f} (delta={d['abs_lift_over_pi0']:+.4f}, seeds={d['seed_pass_at_1']})"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("build-and-freeze")
    p_f.add_argument("--qualified-json", type=Path, required=True)
    p_f.add_argument("--task-records-json", type=Path, required=True)
    p_f.add_argument("--output-dir", type=Path, required=True)
    p_f.add_argument("--eval-size", type=int, default=36)
    p_f.add_argument("--env-size", type=int, default=27)
    p_f.add_argument("--token-budget", type=int, default=24000)

    p_t = sub.add_parser("train-arm")
    p_t.add_argument("--output-dir", type=Path, required=True)
    p_t.add_argument("--lean-project", type=Path, required=True)
    p_t.add_argument("--elan-bin", type=Path, default=None)
    p_t.add_argument("--env-name", type=str, required=True)
    p_t.add_argument("--seed", type=int, required=True)
    p_t.add_argument("--token-budget", type=int, default=24000)
    p_t.add_argument("--prompts-per-step", type=int, default=2)
    p_t.add_argument("--max-steps", type=int, default=16)
    p_t.add_argument("--lr", type=float, default=3e-5)
    p_t.add_argument("--kl-beta", type=float, default=0.02)
    p_t.add_argument("--workers", type=int, default=16)

    p_s = sub.add_parser("score")
    p_s.add_argument("--output-dir", type=Path, required=True)
    p_s.add_argument("--arms-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "build-and-freeze":
        return run_build_and_freeze(args)
    if args.cmd == "train-arm":
        return run_train_arm(args)
    if args.cmd == "score":
        return run_score(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
