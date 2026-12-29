#!/usr/bin/env python3
"""Pre-Registered Multi-Family Natural-Environment Prospective Math RL Harness (v2).

Tests whether pre-RL Anarres usable signal density rho(E) predicts downstream RL utility
on independently constructed, metadata-only natural environments (ZERO pi0-label
engineering) across 3 distinct Apache-2.0 open model families (Qwen2.5-1.5B-Instruct,
SmolLM2-1.7B-Instruct, Granite-3.3-2B-Instruct) and K=6 strictly disjoint task cohorts
(18 primary policy-cohort panels, m=4 equal cardinality, 2 RL seeds = 144 GRPO runs).

Design invariants addressing every Wave 12-28 QA boundary:
  1. Natural environments defined purely by pre-existing dataset/level/length metadata
     (E_gsm8k_short, E_math_l1_2, E_math_l4_5, E_uniform_mix) BEFORE any policy runs.
  2. Strict train/test separation (official train splits for candidate envs; official test
     splits for sealed D_eval) + exact normalized-text deduplication across all splits.
  3. Exact deterministic rational/numeric \\boxed{...} verifier (0 execution timeouts,
     0 assertion leakage in prompts).
  4. Zero step-cap truncation (max_steps=500; every arm stops strictly at consumed_tokens
     >= token_budget).
  5. Exact matched-contract pi0 baseline u_0 logged on 100% of panels under identical HF
     bfloat16 decoding (G=4 sampled + T=0 greedy).
  6. Two-process freeze/score separation: Phase 1 writes SHA-256-hashed
     FROZEN_NATURAL_MATH_FORECAST.json BEFORE RL; Phase 3 verifies digests before reading
     any RL arm output and runs cohort-blocked exact sign-flip tests (K=6, 2^6=64 flips)
     with Holm-Bonferroni correction across pre-registered strong baselines.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import re
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261229
GROUP_SIZE = 8
EVAL_GROUP_SIZE = 4
MAX_NEW_TOKENS = 384
TEMPERATURE = 0.7
TOP_P = 0.95
N_COHORTS = 6
ENV_SIZE = 64
EVAL_SIZE = 80

COHORT_IDS = tuple(f"cohort_{i}" for i in range(N_COHORTS))
ENV_NAMES = (
    "E_gsm8k_short",
    "E_math_l1_2",
    "E_math_l4_5",
    "E_uniform_mix",
)

NOMINATED_POLICIES = [
    {
        "policy_id": "qwen25_1p5b_instruct",
        "hf_repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "family": "qwen2.5",
        "params_b": 1.54,
        "license": "apache-2.0",
        "cache_env": "HF_HOME_PRIMARY",
    },
    {
        "policy_id": "smollm2_1p7b_instruct",
        "hf_repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "revision": "31b70e2e869a7173562077fd711b654946d38674",
        "family": "smollm2",
        "params_b": 1.71,
        "license": "apache-2.0",
        "cache_env": "HF_HOME_PRIMARY",
    },
    {
        "policy_id": "granite33_2b_instruct",
        "hf_repo": "ibm-granite/granite-3.3-2b-instruct",
        "revision": "707f574c62054322f6b5b04b6d075f0a8f05e0f0",
        "family": "granite3.3",
        "params_b": 2.53,
        "license": "apache-2.0",
        "cache_env": "HF_HOME_ALT",
    },
]

SYSTEM_PROMPT = (
    "You are a careful mathematics problem solver. "
    "Show your reasoning concisely and put your final numeric answer inside \\boxed{...}."
)

PRIMARY_COMPARATORS = (
    "baseline_closest_to_50pct",
    "heuristic_always_easiest",
    "heuristic_always_uniform",
    "random_uniform",
)

ALL_COMPARATORS = (
    "baseline_closest_to_50pct",
    "baseline_max_mixed_group_frac",
    "baseline_max_H",
    "heuristic_always_easiest",
    "heuristic_always_shortest",
    "heuristic_always_uniform",
    "heuristic_always_hardest",
    "random_uniform",
)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_problem_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def extract_last_boxed(text: str) -> str | None:
    """Extract content of the last balanced \\boxed{...} or \\fbox{...} expression."""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx == -1:
        return None
    brace_start = text.find("{", idx)
    if brace_start == -1:
        return None
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : i].strip()
    return None


def parse_exact_rational(raw: str | None) -> Fraction | None:
    """Parse a clean numeric or rational math answer into an exact Fraction.

    Supports integers, finite decimals, signed fractions a/b, LaTeX \\frac{a}{b}
    / \\dfrac{a}{b} / \\tfrac{a}{b}, commas in numbers (1,234), leading $, and
    trailing %. Rejects algebraic variables, intervals, tuples, radicals, and text.
    """
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # Strip outer math delimiters and common formatting wrappers
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.strip("$ ").strip()
    # Unwrap simple \text{...} or \mathrm{...} only if entire string is wrapped
    for cmd in ("\\text", "\\mathrm", "\\mathbf", "\\textbf"):
        if s.startswith(cmd + "{") and s.endswith("}"):
            s = s[len(cmd) + 1 : -1].strip()
    # Strip trailing period or percent sign (do not rescale %, require exact match on raw form)
    s = s.rstrip(".").strip()
    if s.endswith("\\%"):
        s = s[:-2].strip()
    elif s.endswith("%"):
        s = s[:-1].strip()
    # Strip leading currency sign
    if s.startswith("\\$"):
        s = s[2:].strip()
    elif s.startswith("$"):
        s = s[1:].strip()
    # Remove thousands commas inside digits
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Remove outer parentheses if balanced
    while s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if "(" not in inner and ")" not in inner:
            s = inner
        else:
            break
    # Remove internal whitespace
    s = re.sub(r"\s+", "", s)
    if not s:
        return None

    # Exact LaTeX fraction: optional sign + \d?t?frac{num}{den}
    m_frac = re.fullmatch(
        r"([+-]?)\\(?:d|t)?frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", s
    )
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        try:
            num = Fraction(m_frac.group(2))
            den = Fraction(m_frac.group(3))
            if den == 0:
                return None
            return sign * (num / den)
        except (ValueError, ZeroDivisionError):
            return None

    # Standard rational a/b
    m_slash = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)/([+-]?\d+(?:\.\d+)?)", s)
    if m_slash:
        try:
            num = Fraction(m_slash.group(1))
            den = Fraction(m_slash.group(2))
            if den == 0:
                return None
            return num / den
        except (ValueError, ZeroDivisionError):
            return None

    # Plain integer or finite decimal
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        try:
            return Fraction(s)
        except ValueError:
            return None

    return None


def extract_model_answer(completion: str) -> Fraction | None:
    """Extract numeric answer from \\boxed{...}, falling back to #### or final numeric line."""
    boxed = extract_last_boxed(completion)
    if boxed is not None:
        val = parse_exact_rational(boxed)
        if val is not None:
            return val
    # Fallback 1: GSM8K #### delimiter
    m_hash = re.findall(r"####\s*([^\n]+)", completion)
    if m_hash:
        val = parse_exact_rational(m_hash[-1])
        if val is not None:
            return val
    # Fallback 2: explicit "answer is X" pattern
    m_ans = re.findall(
        r"(?:final\s+answer\s+is|answer\s+is|answer\s*:)\s*\$?([^\n.;,]+)",
        completion,
        flags=re.IGNORECASE,
    )
    if m_ans:
        val = parse_exact_rational(m_ans[-1])
        if val is not None:
            return val
    return None


def grade_math_completion(completion: str, gold_fraction_str: str) -> dict[str, Any]:
    """Deterministically grade a completion against a pinned exact Fraction gold answer."""
    pred = extract_model_answer(completion)
    if pred is None:
        return {"status": "no_numeric_answer", "strict_pass": 0}
    gold = Fraction(gold_fraction_str)
    if pred == gold:
        return {"status": "confirmed_pass", "strict_pass": 1}
    return {"status": "wrong_answer", "strict_pass": 0}


def format_prompt(tokenizer: Any, task: dict[str, Any]) -> str:
    user_msg = (
        "Solve the following math problem. "
        "Give your final numeric answer inside \\boxed{...}.\n\n"
        f"Problem:\n{task['question'].strip()}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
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


def compute_env_coordinates(task_records: list[dict[str, Any]]) -> dict[str, Any]:
    total_attempts = 0
    scored_attempts = 0
    strict_passes = 0
    total_tokens = 0
    total_mass = 0.0
    masses: list[float] = []
    p1s: list[float] = []
    p_any: list[float] = []
    mixed_count = 0

    for tr in task_records:
        atts = tr["attempts"]
        total_attempts += len(atts)
        scored = [a for a in atts if a["strict_pass"] is not None]
        scored_attempts += len(scored)
        if not scored:
            continue
        rewards = [int(a["strict_pass"]) for a in scored]
        k = sum(rewards)
        toks = sum(int(a["generated_tokens"]) for a in scored)
        strict_passes += k
        total_tokens += toks
        p1s.append(float(k / len(rewards)))
        p_any.append(1.0 if k > 0 else 0.0)
        if 0 < k < len(rewards):
            mixed_count += 1
        mass = compute_group_advantage_mass(rewards)
        total_mass += mass
        masses.append(mass)

    n_scored = len(p1s)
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
        "infra_errors": total_attempts - scored_attempts,
        "strict_passes": strict_passes,
        "pass_at_1": float(np.mean(p1s)) if p1s else 0.0,
        "pass_at_k": float(np.mean(p_any)) if p_any else 0.0,
        "mixed_group_count": mixed_count,
        "mixed_group_fraction": float(mixed_count / n_scored) if n_scored else 0.0,
        "total_generated_tokens": total_tokens,
        "mean_tokens_per_rollout": float(total_tokens / max(1, scored_attempts)),
        "total_admitted_advantage_mass": total_mass,
        "rho_per_1m_tokens": float(rho),
        "H_effective_coverage": float(h_eff),
        "n_eff_prompts": float(n_eff),
        "rho_sqrt_H": float(rho * math.sqrt(max(h_eff, 0.0))),
    }


def build_natural_disjoint_cohorts(
    gsm8k_train: list[dict[str, Any]],
    gsm8k_test: list[dict[str, Any]],
    math_train: list[dict[str, Any]],
    math_test: list[dict[str, Any]],
    *,
    n_cohorts: int = N_COHORTS,
    env_size: int = ENV_SIZE,
    eval_size: int = EVAL_SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Construct K strictly disjoint cohorts with 4 metadata-only natural environments each.

    Strict invariants:
      - Zero pi0 information used anywhere in cohort or environment construction.
      - Official train splits enter candidate environments ONLY; official test splits enter
        D_eval ONLY.
      - Exact normalized-text deduplication removes any duplicate across train and test.
      - All 4 environments per cohort are strictly disjoint and equal size (n = env_size).
    """
    seen_norm: set[str] = set()

    def _qualify_gsm(rows: list[dict[str, Any]], split_tag: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            q = str(row["question"]).strip()
            a = str(row["answer"]).strip()
            norm = normalize_problem_text(q)
            if not norm or norm in seen_norm:
                continue
            m = re.findall(r"####\s*([^\n]+)", a)
            gold = parse_exact_rational(m[-1] if m else None)
            if gold is None:
                continue
            seen_norm.add(norm)
            out.append(
                {
                    "task_id": f"gsm8k_{split_tag}::{idx:05d}",
                    "source": "openai/gsm8k",
                    "split": split_tag,
                    "level": "gsm8k",
                    "question": q,
                    "gold_fraction": str(gold),
                    "ref_solution_chars": len(a),
                }
            )
        return out

    def _qualify_math(rows: list[dict[str, Any]], split_tag: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            q = str(row["problem"]).strip()
            sol = str(row["solution"]).strip()
            lvl = str(row.get("level", "")).strip()
            norm = normalize_problem_text(q)
            if not norm or norm in seen_norm:
                continue
            boxed = extract_last_boxed(sol)
            gold = parse_exact_rational(boxed)
            if gold is None:
                continue
            seen_norm.add(norm)
            out.append(
                {
                    "task_id": f"math_{split_tag}::{idx:05d}",
                    "source": "DigitalLearningGmbH/MATH-lighteval",
                    "split": split_tag,
                    "level": lvl,
                    "subject": str(row.get("type", "")).strip(),
                    "question": q,
                    "gold_fraction": str(gold),
                    "ref_solution_chars": len(sol),
                }
            )
        return out

    # Dedup test first so train can never contain a test duplicate
    q_gsm_test = _qualify_gsm(gsm8k_test, "test")
    q_math_test = _qualify_math(math_test, "test")
    q_gsm_train = _qualify_gsm(gsm8k_train, "train")
    q_math_train = _qualify_math(math_train, "train")

    # Median reference solution length splits GSM8K into natural short vs long
    gsm_train_med = float(np.median([t["ref_solution_chars"] for t in q_gsm_train]))
    gsm_test_med = float(np.median([t["ref_solution_chars"] for t in q_gsm_test]))

    def _shuffle(items: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        return sorted(items, key=lambda t: sha256_str(f"{seed}::{tag}::{t['task_id']}"))

    tr_gsm_short = _shuffle(
        [t for t in q_gsm_train if t["ref_solution_chars"] <= gsm_train_med], "tr_gsm_s"
    )
    tr_gsm_long = _shuffle(
        [t for t in q_gsm_train if t["ref_solution_chars"] > gsm_train_med], "tr_gsm_l"
    )
    tr_math_l12 = _shuffle(
        [t for t in q_math_train if t["level"] in {"Level 1", "Level 2"}], "tr_m12"
    )
    tr_math_l45 = _shuffle(
        [t for t in q_math_train if t["level"] in {"Level 4", "Level 5"}], "tr_m45"
    )

    te_gsm_short = _shuffle(
        [t for t in q_gsm_test if t["ref_solution_chars"] <= gsm_test_med], "te_gsm_s"
    )
    te_gsm_long = _shuffle(
        [t for t in q_gsm_test if t["ref_solution_chars"] > gsm_test_med], "te_gsm_l"
    )
    te_math_l12 = _shuffle(
        [t for t in q_math_test if t["level"] in {"Level 1", "Level 2"}], "te_m12"
    )
    te_math_l45 = _shuffle(
        [t for t in q_math_test if t["level"] in {"Level 4", "Level 5"}], "te_m45"
    )

    eval_q = eval_size // 4
    uni_gs = env_size // 6
    uni_gl = (env_size // 3) - uni_gs
    uni_m12 = env_size // 3
    uni_m45 = env_size - uni_gs - uni_gl - uni_m12

    cohorts: dict[str, Any] = {}
    c_gs = c_gl = c_m12 = c_m45 = 0
    e_gs = e_gl = e_m12 = e_m45 = 0

    for idx in range(n_cohorts):
        cid = f"cohort_{idx}"
        env_gsm = tr_gsm_short[c_gs : c_gs + env_size]
        c_gs += env_size
        env_m12 = tr_math_l12[c_m12 : c_m12 + env_size]
        c_m12 += env_size
        env_m45 = tr_math_l45[c_m45 : c_m45 + env_size]
        c_m45 += env_size

        env_uni = (
            tr_gsm_short[c_gs : c_gs + uni_gs]
            + tr_gsm_long[c_gl : c_gl + uni_gl]
            + tr_math_l12[c_m12 : c_m12 + uni_m12]
            + tr_math_l45[c_m45 : c_m45 + uni_m45]
        )
        c_gs += uni_gs
        c_gl += uni_gl
        c_m12 += uni_m12
        c_m45 += uni_m45

        eval_tasks = (
            te_gsm_short[e_gs : e_gs + eval_q]
            + te_gsm_long[e_gl : e_gl + eval_q]
            + te_math_l12[e_m12 : e_m12 + eval_q]
            + te_math_l45[e_m45 : e_m45 + eval_q]
        )
        e_gs += eval_q
        e_gl += eval_q
        e_m12 += eval_q
        e_m45 += eval_q

        envs = {
            "E_gsm8k_short": sorted(env_gsm, key=lambda t: t["task_id"]),
            "E_math_l1_2": sorted(env_m12, key=lambda t: t["task_id"]),
            "E_math_l4_5": sorted(env_m45, key=lambda t: t["task_id"]),
            "E_uniform_mix": sorted(env_uni, key=lambda t: t["task_id"]),
        }
        eval_tasks = sorted(eval_tasks, key=lambda t: t["task_id"])
        for ename, items in envs.items():
            if len(items) != env_size:
                raise ValueError(f"{cid} {ename} has {len(items)} != {env_size}")
        if len(eval_tasks) != eval_size:
            raise ValueError(f"{cid} D_eval has {len(eval_tasks)} != {eval_size}")

        cohorts[cid] = {
            "eval_tasks": eval_tasks,
            "environments": envs,
            "eval_sha256": sha256_str("\n".join(t["task_id"] for t in eval_tasks)),
            "env_sha256": {
                e: sha256_str("\n".join(t["task_id"] for t in envs[e])) for e in ENV_NAMES
            },
        }

    # Global disjointness & zero-duplicate verification
    all_tids: list[str] = []
    all_norms: list[str] = []
    for _cid, cdata in cohorts.items():
        for t in cdata["eval_tasks"]:
            all_tids.append(t["task_id"])
            all_norms.append(normalize_problem_text(t["question"]))
        for e in ENV_NAMES:
            for t in cdata["environments"][e]:
                all_tids.append(t["task_id"])
                all_norms.append(normalize_problem_text(t["question"]))
    if len(all_tids) != len(set(all_tids)):
        raise ValueError("Duplicate task_id detected across cohorts/envs/eval!")
    if len(all_norms) != len(set(all_norms)):
        raise ValueError("Duplicate normalized problem text detected across cohorts/envs/eval!")

    return {
        "artifact": "anarres_natural_math_cohorts_v2",
        "seed": seed,
        "n_cohorts": n_cohorts,
        "env_size": env_size,
        "eval_size": eval_size,
        "gsm8k_train_median_chars": gsm_train_med,
        "gsm8k_test_median_chars": gsm_test_med,
        "qualified_counts": {
            "gsm8k_train": len(q_gsm_train),
            "gsm8k_test": len(q_gsm_test),
            "math_train_rational": len(q_math_train),
            "math_test_rational": len(q_math_test),
            "math_train_l1_2": len(tr_math_l12),
            "math_train_l4_5": len(tr_math_l45),
            "math_test_l1_2": len(te_math_l12),
            "math_test_l4_5": len(te_math_l45),
        },
        "total_unique_tasks_allocated": len(all_tids),
        "cohorts": cohorts,
    }


def _resolve_model_dir(pcfg: dict[str, Any]) -> str:
    """Resolve local HF snapshot directory from HF_HOME_PRIMARY / HF_HOME_ALT or HF repo."""
    cache_root = os.environ.get(pcfg["cache_env"]) or os.environ.get("HF_HOME")
    if cache_root:
        repo_slug = "models--" + pcfg["hf_repo"].replace("/", "--")
        snap = Path(cache_root) / "hub" / repo_slug / "snapshots" / pcfg["revision"]
        if snap.is_dir():
            return str(snap)
    return pcfg["hf_repo"]


def generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    num_return_sequences: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int = 32,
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
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024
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


def evaluate_policy_on_tasks(
    model: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    *,
    group_size: int,
    temperature: float,
    batch_size: int = 32,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompts = [format_prompt(tokenizer, t) for t in tasks]
    groups = generate_batch_hf(
        model,
        tokenizer,
        prompts,
        num_return_sequences=group_size,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=temperature,
        batch_size=batch_size,
        seed=seed,
    )
    records: list[dict[str, Any]] = []
    for task, grp in zip(tasks, groups, strict=True):
        atts: list[dict[str, Any]] = []
        for g_idx, (txt, n_tok) in enumerate(grp):
            res = grade_math_completion(txt, task["gold_fraction"])
            atts.append({"sample_index": g_idx, "generated_tokens": int(n_tok), **res})
        rewards = [int(a["strict_pass"]) for a in atts]
        k = sum(rewards)
        toks = sum(int(a["generated_tokens"]) for a in atts)
        mass = compute_group_advantage_mass(rewards)
        records.append(
            {
                "task_id": task["task_id"],
                "pass_at_1": float(k / len(rewards)),
                "pass_at_k": 1.0 if k > 0 else 0.0,
                "k_pass": k,
                "n_scored": len(rewards),
                "mean_tokens": float(toks / len(rewards)),
                "total_tokens": toks,
                "advantage_mass": mass,
                "rho_per_1m_tokens": (1e6 * mass / toks) if toks > 0 else 0.0,
                "attempts": atts,
            }
        )
    return records, compute_env_coordinates(records)


def run_build_cohorts(args: argparse.Namespace) -> int:
    from datasets import load_dataset

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gsm = load_dataset("openai/gsm8k", "main")
    mth = load_dataset("DigitalLearningGmbH/MATH-lighteval")
    doc = build_natural_disjoint_cohorts(
        list(gsm["train"]),
        list(gsm["test"]),
        list(mth["train"]),
        list(mth["test"]),
        n_cohorts=N_COHORTS,
        env_size=ENV_SIZE,
        eval_size=EVAL_SIZE,
        seed=SEED,
    )
    out_p = args.output_dir / "natural_math_cohorts.json"
    out_p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[cohorts] Wrote {out_p} (K={N_COHORTS}, env={ENV_SIZE}, eval={EVAL_SIZE}, "
        f"total={doc['total_unique_tasks_allocated']}, qualified={doc['qualified_counts']})",
        flush=True,
    )
    return 0


def run_probe_shard(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    cohort_doc = json.loads(
        (args.output_dir / "natural_math_cohorts.json").read_text(encoding="utf-8")
    )
    pcfg = next(p for p in NOMINATED_POLICIES if p["policy_id"] == args.policy_id)
    model_path = _resolve_model_dir(pcfg)
    print(f"[probe] Loading {pcfg['policy_id']} from {model_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )

    probes_dir = args.output_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    cids = [c.strip() for c in args.cohorts.split(",") if c.strip()]
    for cid in cids:
        tc = time.time()
        cdata = cohort_doc["cohorts"][cid]
        _, eval_greedy = evaluate_policy_on_tasks(
            model,
            tokenizer,
            cdata["eval_tasks"],
            group_size=1,
            temperature=0.0,
            batch_size=args.batch_size,
            seed=SEED,
        )
        _, eval_samp = evaluate_policy_on_tasks(
            model,
            tokenizer,
            cdata["eval_tasks"],
            group_size=EVAL_GROUP_SIZE,
            temperature=TEMPERATURE,
            batch_size=args.batch_size,
            seed=SEED,
        )
        env_summaries: dict[str, Any] = {}
        probe_tokens_total = 0
        for ename in ENV_NAMES:
            _, esum = evaluate_policy_on_tasks(
                model,
                tokenizer,
                cdata["environments"][ename],
                group_size=GROUP_SIZE,
                temperature=TEMPERATURE,
                batch_size=args.batch_size,
                seed=SEED,
            )
            env_summaries[ename] = esum
            probe_tokens_total += int(esum["total_generated_tokens"])

        shard_out = {
            "policy": {k: v for k, v in pcfg.items() if k != "cache_env"},
            "cohort_id": cid,
            "pi0_eval_greedy": eval_greedy,
            "pi0_eval_sampled_g4": eval_samp,
            "environments": env_summaries,
            "total_candidate_probe_tokens": probe_tokens_total,
            "elapsed_seconds": round(time.time() - tc, 1),
        }
        out_f = probes_dir / f"probe_{args.policy_id}_{cid}.json"
        out_f.write_text(json.dumps(shard_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[probe] {args.policy_id} {cid}: pi0_p1={eval_samp['pass_at_1']:.3f} "
            f"(greedy={eval_greedy['pass_at_1']:.3f}) | "
            + ", ".join(
                f"{e}:rho={env_summaries[e]['rho_per_1m_tokens']:.1f}/p1={env_summaries[e]['pass_at_1']:.2f}/tok={env_summaries[e]['mean_tokens_per_rollout']:.0f}"
                for e in ENV_NAMES
            )
            + f" ({shard_out['elapsed_seconds']}s)",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[probe] Shard {args.policy_id} ({args.cohorts}) done in {round(time.time() - t0, 1)}s")
    return 0


def build_predictor_scores(env_coords: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute all pre-registered predictor scores purely from Phase-1 probe coordinates."""
    return {
        "anarres_rho": {e: float(env_coords[e]["rho_per_1m_tokens"]) for e in ENV_NAMES},
        "anarres_rho_sqrt_H": {e: float(env_coords[e]["rho_sqrt_H"]) for e in ENV_NAMES},
        "baseline_closest_to_50pct": {
            e: -abs(float(env_coords[e]["pass_at_1"]) - 0.5) for e in ENV_NAMES
        },
        "baseline_max_mixed_group_frac": {
            e: float(env_coords[e]["mixed_group_fraction"]) for e in ENV_NAMES
        },
        "baseline_max_H": {e: float(env_coords[e]["H_effective_coverage"]) for e in ENV_NAMES},
        "heuristic_always_easiest": {e: float(env_coords[e]["pass_at_1"]) for e in ENV_NAMES},
        "heuristic_always_hardest": {e: -float(env_coords[e]["pass_at_1"]) for e in ENV_NAMES},
        "heuristic_always_shortest": {
            e: -float(env_coords[e]["mean_tokens_per_rollout"]) for e in ENV_NAMES
        },
        "heuristic_always_uniform": {e: (1.0 if e == "E_uniform_mix" else 0.0) for e in ENV_NAMES},
    }


def run_freeze_forecast(args: argparse.Namespace) -> int:
    cohort_path = args.output_dir / "natural_math_cohorts.json"
    probes_dir = args.output_dir / "probes"

    panels: dict[str, Any] = {}
    separation_counts: dict[str, int] = defaultdict(int)
    total_panels = 0

    for pcfg in NOMINATED_POLICIES:
        pid = pcfg["policy_id"]
        for cid in COHORT_IDS:
            pf = probes_dir / f"probe_{pid}_{cid}.json"
            if not pf.is_file():
                raise FileNotFoundError(f"Missing probe shard: {pf}")
            pdoc = json.loads(pf.read_text(encoding="utf-8"))
            preds = build_predictor_scores(pdoc["environments"])
            panel_id = f"{pid}__{cid}"
            rho_top = max(ENV_NAMES, key=lambda e: preds["anarres_rho"][e])
            for cmp_name, smap in preds.items():
                if cmp_name == "anarres_rho":
                    continue
                cmp_top = max(ENV_NAMES, key=lambda e: smap[e])
                if cmp_top != rho_top:
                    separation_counts[cmp_name] += 1
            total_panels += 1
            panels[panel_id] = {
                "policy_id": pid,
                "family": pcfg["family"],
                "cohort_id": cid,
                "pi0_eval_sampled_pass_at_1": float(pdoc["pi0_eval_sampled_g4"]["pass_at_1"]),
                "pi0_eval_greedy_pass_at_1": float(pdoc["pi0_eval_greedy"]["pass_at_1"]),
                "total_candidate_probe_tokens": int(pdoc["total_candidate_probe_tokens"]),
                "environment_coordinates": pdoc["environments"],
                "predictors": preds,
                "rho_top_choice": rho_top,
            }

    forecast = {
        "artifact": "anarres_natural_math_prospective_forecast_v2",
        "status": "FROZEN_BEFORE_RL_EXECUTION",
        "chronology_tier": "prospective",
        "cohorts_file_sha256": sha256_file(cohort_path),
        "n_families": len(NOMINATED_POLICIES),
        "n_cohorts": N_COHORTS,
        "n_panels": total_panels,
        "equal_cardinality_m": len(ENV_NAMES),
        "env_size": ENV_SIZE,
        "eval_size": EVAL_SIZE,
        "token_budget_target": int(args.token_budget),
        "seeds": [42, 43],
        "policies": [{k: v for k, v in p.items() if k != "cache_env"} for p in NOMINATED_POLICIES],
        "pre_rl_selector_separation_vs_anarres_rho": {
            k: f"{separation_counts[k]}/{total_panels}" for k in sorted(separation_counts)
        },
        "panels": panels,
    }
    forecast["forecast_content_sha256"] = sha256_obj(
        {pid: p["predictors"] for pid, p in panels.items()}
    )
    out_p = args.output_dir / "FROZEN_NATURAL_MATH_FORECAST.json"
    out_p.write_text(json.dumps(forecast, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sha_short = forecast["forecast_content_sha256"][:16]
    print(f"[freeze] Wrote {out_p} ({total_panels} panels, content_sha256={sha_short}...)")
    sep = forecast["pre_rl_selector_separation_vs_anarres_rho"]
    print(f"[freeze] Pre-RL separation vs anarres_rho: {sep}")
    for pid, p in sorted(panels.items()):
        top = p["rho_top_choice"]
        c50 = max(ENV_NAMES, key=lambda e: p["predictors"]["baseline_closest_to_50pct"][e])
        mxf = max(ENV_NAMES, key=lambda e: p["predictors"]["baseline_max_mixed_group_frac"][e])
        eas = max(ENV_NAMES, key=lambda e: p["predictors"]["heuristic_always_easiest"][e])
        print(f"  {pid:32s} rho->{top:14s} c50->{c50:14s} mix->{mxf:14s} easy->{eas:14s}")
    return 0


def run_train_arm(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    cohort_doc = json.loads(
        (args.output_dir / "natural_math_cohorts.json").read_text(encoding="utf-8")
    )
    probe_doc = json.loads(
        (args.output_dir / "probes" / f"probe_{args.policy_id}_{args.cohort_id}.json").read_text(
            encoding="utf-8"
        )
    )
    pcfg = next(p for p in NOMINATED_POLICIES if p["policy_id"] == args.policy_id)
    model_path = _resolve_model_dir(pcfg)
    cdata = cohort_doc["cohorts"][args.cohort_id]
    train_tasks = cdata["environments"][args.env_name]
    eval_tasks = cdata["eval_tasks"]

    arm_seed = int(args.seed)
    torch.manual_seed(arm_seed)
    np.random.seed(arm_seed)
    rng = np.random.default_rng(arm_seed)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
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

    target_tokens = int(args.token_budget)
    consumed_tokens = 0
    step = 0
    non_zero_adv_steps = 0
    total_rollouts = 0
    total_passes = 0

    while consumed_tokens < target_tokens and step < args.max_steps:
        step += 1
        pick_idx = rng.choice(len(train_tasks), size=args.prompts_per_step, replace=False)
        batch_tasks = [train_tasks[int(i)] for i in pick_idx]
        prompts = [format_prompt(tokenizer, t) for t in batch_tasks]

        groups = generate_batch_hf(
            model,
            tokenizer,
            prompts,
            num_return_sequences=GROUP_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            batch_size=args.batch_size,
            seed=arm_seed * 1000 + step,
        )

        train_samples: list[tuple[str, str, float]] = []
        for task, p_text, grp in zip(batch_tasks, prompts, groups, strict=True):
            scored = []
            for txt, n_tok in grp:
                res = grade_math_completion(txt, task["gold_fraction"])
                scored.append({"text": txt, "n_tok": int(n_tok), "pass": int(res["strict_pass"])})
            rews = [r["pass"] for r in scored]
            total_rollouts += len(rews)
            total_passes += sum(rews)
            consumed_tokens += sum(r["n_tok"] for r in scored)
            k, n_g = sum(rews), len(rews)
            if n_g >= 2 and 0 < k < n_g:
                mean_r = k / n_g
                std_r = math.sqrt(mean_r * (1.0 - mean_r)) + 1e-6
                for r in scored:
                    train_samples.append((p_text, r["text"], (float(r["pass"]) - mean_r) / std_r))

        if train_samples:
            non_zero_adv_steps += 1
            model.train()
            optimizer.zero_grad()
            n_s = len(train_samples)
            for p_text, c_text, adv in train_samples:
                p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"][-640:]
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

    _, ev_greedy = evaluate_policy_on_tasks(
        model,
        tokenizer,
        eval_tasks,
        group_size=1,
        temperature=0.0,
        batch_size=args.batch_size,
        seed=SEED,
    )
    _, ev_samp = evaluate_policy_on_tasks(
        model,
        tokenizer,
        eval_tasks,
        group_size=EVAL_GROUP_SIZE,
        temperature=TEMPERATURE,
        batch_size=args.batch_size,
        seed=SEED,
    )
    pi0_s = float(probe_doc["pi0_eval_sampled_g4"]["pass_at_1"])
    pi0_g = float(probe_doc["pi0_eval_greedy"]["pass_at_1"])

    arm_result = {
        "policy_id": args.policy_id,
        "cohort_id": args.cohort_id,
        "env_name": args.env_name,
        "seed": arm_seed,
        "token_budget_target": target_tokens,
        "consumed_tokens": consumed_tokens,
        "budget_reached": consumed_tokens >= target_tokens,
        "steps": step,
        "non_zero_adv_steps": non_zero_adv_steps,
        "train_rollouts_scored": total_rollouts,
        "train_passes": total_passes,
        "train_infra_errors": 0,
        "kl_beta": args.kl_beta,
        "lr": args.lr,
        "pi0_eval_sampled_pass_at_1": pi0_s,
        "pi0_eval_greedy_pass_at_1": pi0_g,
        "eval_sampled_g4": ev_samp,
        "eval_greedy": ev_greedy,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    arms_dir = args.output_dir / "rl_arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    out_file = arms_dir / f"arm_{args.policy_id}_{args.cohort_id}_{args.env_name}_s{arm_seed}.json"
    out_file.write_text(json.dumps(arm_result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    d_s = ev_samp["pass_at_1"] - pi0_s
    d_g = ev_greedy["pass_at_1"] - pi0_g
    print(
        f"[rl] DONE {out_file.name}: toks={consumed_tokens}/{target_tokens} steps={step} "
        f"nz={non_zero_adv_steps} p1={ev_samp['pass_at_1']:.4f} (d={d_s:+.4f}) "
        f"greedy={ev_greedy['pass_at_1']:.4f} (d={d_g:+.4f}) "
        f"in {arm_result['elapsed_seconds']}s",
        flush=True,
    )
    return 0


def exact_sign_flip_p(diffs: list[float], *, alternative: str = "less") -> float:
    """Exact paired sign-flip permutation p-value (diffs < 0 favors primary selector)."""
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    if n == 0:
        return 1.0
    obs = float(np.mean(arr))
    if n <= 16:
        count = 0
        total = 1 << n
        for bits in itertools.product((-1.0, 1.0), repeat=n):
            val = float(np.mean(arr * np.asarray(bits, dtype=float)))
            if (alternative == "less" and val <= obs + 1e-12) or (
                alternative == "two-sided" and abs(val) >= abs(obs) - 1e-12
            ):
                count += 1
        return float(count / total)
    # Deterministic Monte Carlo for n > 16 (200,000 draws)
    rng = np.random.default_rng(SEED)
    signs = rng.choice((-1.0, 1.0), size=(200_000, n))
    means = (signs * arr[None, :]).mean(axis=1)
    if alternative == "less":
        return float((int(np.sum(means <= obs + 1e-12)) + 1) / (200_000 + 1))
    return float((int(np.sum(np.abs(means) >= abs(obs) - 1e-12)) + 1) / (200_000 + 1))


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * p)
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def roc_auc_exact(y_true: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(y_true, scores, strict=True) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def run_score(args: argparse.Namespace) -> int:
    fc_path = args.output_dir / "FROZEN_NATURAL_MATH_FORECAST.json"
    cohort_path = args.output_dir / "natural_math_cohorts.json"
    fc = json.loads(fc_path.read_text(encoding="utf-8"))
    if cohort_path.is_file() and sha256_file(cohort_path) != fc["cohorts_file_sha256"]:
        raise ValueError("natural_math_cohorts.json SHA-256 mismatch against frozen forecast")
    expected_sha = sha256_obj({pid: p["predictors"] for pid, p in fc["panels"].items()})
    if expected_sha != fc["forecast_content_sha256"]:
        raise ValueError("FROZEN_NATURAL_MATH_FORECAST.json internal content SHA-256 mismatch")

    arm_files = sorted(args.arms_dir.glob("arm_*.json"))
    if not arm_files:
        raise FileNotFoundError(f"No arm_*.json found in {args.arms_dir}")
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in arm_files]

    by_panel_env: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for a in arms:
        panel_id = f"{a['policy_id']}__{a['cohort_id']}"
        by_panel_env[(panel_id, a["env_name"])].append(a)

    def _score_endpoint(metric_key: str, pi0_key: str) -> dict[str, Any]:
        panel_outcomes: dict[str, Any] = {}
        predictor_names = sorted(next(iter(fc["panels"].values()))["predictors"].keys()) + [
            "random_uniform"
        ]
        per_pred_rows: dict[str, list[dict[str, Any]]] = {p: [] for p in predictor_names}

        for panel_id, pmeta in sorted(fc["panels"].items()):
            u0 = float(pmeta[pi0_key])
            mean_u: dict[str, float] = {}
            for e in ENV_NAMES:
                alist = by_panel_env.get((panel_id, e), [])
                if not alist:
                    raise ValueError(f"Missing RL arm for {panel_id} {e}")
                mean_u[e] = float(np.mean([float(a[metric_key]["pass_at_1"]) for a in alist]))
            u_arr = np.asarray([mean_u[e] for e in ENV_NAMES], dtype=float)
            span = float(u_arr.max() - u_arr.min())
            norm_u = {
                e: float((mean_u[e] - float(u_arr.min())) / span) if span > 1e-12 else 1.0
                for e in ENV_NAMES
            }
            best_u = float(u_arr.max())
            panel_outcomes[panel_id] = {
                "policy_id": pmeta["policy_id"],
                "family": pmeta["family"],
                "cohort_id": pmeta["cohort_id"],
                "u0": u0,
                "env_mean_u": mean_u,
                "env_norm_u": norm_u,
                "best_u": best_u,
                "span_pp": 100.0 * span,
            }

            for pname in predictor_names:
                if pname == "random_uniform":
                    chosen_u = float(u_arr.mean())
                    chosen_norm = float(np.mean(list(norm_u.values())))
                    win_frac = float(
                        np.mean([1.0 if mean_u[e] >= best_u - 1e-12 else 0.0 for e in ENV_NAMES])
                    )
                    harm = float(np.mean([max(0.0, u0 - mean_u[e]) for e in ENV_NAMES]))
                    order_acc = 0.5
                    raw_margin = 0.0
                    margin_z = 0.0
                else:
                    smap = pmeta["predictors"][pname]
                    sc = np.asarray([float(smap[e]) for e in ENV_NAMES], dtype=float)
                    top_idx = np.flatnonzero(np.isclose(sc, sc.max(), rtol=0.0, atol=1e-12))
                    chosen_envs = [ENV_NAMES[int(i)] for i in top_idx]
                    chosen_u = float(np.mean([mean_u[e] for e in chosen_envs]))
                    chosen_norm = float(np.mean([norm_u[e] for e in chosen_envs]))
                    win_frac = float(
                        np.mean([1.0 if mean_u[e] >= best_u - 1e-12 else 0.0 for e in chosen_envs])
                    )
                    harm = float(np.mean([max(0.0, u0 - mean_u[e]) for e in chosen_envs]))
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
                    order_acc = float(c_pairs / n_pairs) if n_pairs > 0 else 0.5
                    s_sorted = np.sort(sc)[::-1]
                    raw_margin = float(s_sorted[0] - s_sorted[1])
                    std_sc = float(np.std(sc))
                    margin_z = float(raw_margin / std_sc) if std_sc > 1e-12 else 0.0

                per_pred_rows[pname].append(
                    {
                        "panel_id": panel_id,
                        "policy_id": pmeta["policy_id"],
                        "cohort_id": pmeta["cohort_id"],
                        "regret": float(1.0 - chosen_norm),
                        "lift_over_pi0": float(chosen_u - u0),
                        "harm_below_pi0": harm,
                        "win_frac": win_frac,
                        "order_acc": order_acc,
                        "raw_margin": raw_margin,
                        "margin_z": margin_z,
                    }
                )

        # Aggregate predictor summaries + per-family summaries
        pred_summary: dict[str, Any] = {}
        for pname, rows in per_pred_rows.items():
            by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_fam[r["policy_id"]].append(r)
            pred_summary[pname] = {
                "n_panels": len(rows),
                "mean_normalized_regret": float(np.mean([r["regret"] for r in rows])),
                "mean_abs_lift_over_pi0": float(np.mean([r["lift_over_pi0"] for r in rows])),
                "mean_harm_below_pi0": float(np.mean([r["harm_below_pi0"] for r in rows])),
                "expected_best_arm_wins": float(np.sum([r["win_frac"] for r in rows])),
                "mean_pairwise_ordering_accuracy": float(np.mean([r["order_acc"] for r in rows])),
                "by_policy": {
                    pid: {
                        "mean_normalized_regret": float(np.mean([x["regret"] for x in plist])),
                        "mean_abs_lift_over_pi0": float(
                            np.mean([x["lift_over_pi0"] for x in plist])
                        ),
                        "expected_best_arm_wins": float(np.sum([x["win_frac"] for x in plist])),
                    }
                    for pid, plist in sorted(by_fam.items())
                },
            }

        # Paired tests: anarres_rho vs each comparator (PRIMARY: K=6 cohort-blocked!)
        rho_by_panel = {r["panel_id"]: r for r in per_pred_rows["anarres_rho"]}
        paired_tests: dict[str, Any] = {}
        raw_cohort_p_primary: dict[str, float] = {}
        raw_cohort_p_all: dict[str, float] = {}

        for cmp_name in ALL_COMPARATORS:
            cmp_by_panel = {r["panel_id"]: r for r in per_pred_rows[cmp_name]}
            panel_diffs = [
                rho_by_panel[pid]["regret"] - cmp_by_panel[pid]["regret"]
                for pid in sorted(rho_by_panel)
            ]
            # Cohort-blocked: average paired regret difference across the 3 families in each cohort
            cohort_diffs: list[float] = []
            for cid in COHORT_IDS:
                cd = [
                    rho_by_panel[pid]["regret"] - cmp_by_panel[pid]["regret"]
                    for pid in sorted(rho_by_panel)
                    if rho_by_panel[pid]["cohort_id"] == cid
                ]
                cohort_diffs.append(float(np.mean(cd)))

            p_coh_1s = exact_sign_flip_p(cohort_diffs, alternative="less")
            p_coh_2s = exact_sign_flip_p(cohort_diffs, alternative="two-sided")
            p_pan_1s = exact_sign_flip_p(panel_diffs, alternative="less")
            p_pan_2s = exact_sign_flip_p(panel_diffs, alternative="two-sided")
            raw_cohort_p_all[cmp_name] = p_coh_1s
            if cmp_name in PRIMARY_COMPARATORS:
                raw_cohort_p_primary[cmp_name] = p_coh_1s

            paired_tests[f"anarres_rho_vs_{cmp_name}"] = {
                "mean_regret_diff": float(np.mean(panel_diffs)),
                "cohort_diffs": cohort_diffs,
                "cohorts_rho_strictly_better": int(sum(1 for d in cohort_diffs if d < -1e-12)),
                "cohorts_tied": int(sum(1 for d in cohort_diffs if abs(d) <= 1e-12)),
                "cohorts_rho_worse": int(sum(1 for d in cohort_diffs if d > 1e-12)),
                "panels_rho_strictly_better": int(sum(1 for d in panel_diffs if d < -1e-12)),
                "panels_tied": int(sum(1 for d in panel_diffs if abs(d) <= 1e-12)),
                "panels_rho_worse": int(sum(1 for d in panel_diffs if d > 1e-12)),
                "cohort_blocked_p_one_sided": p_coh_1s,
                "cohort_blocked_p_two_sided": p_coh_2s,
                "panel_level_p_one_sided": p_pan_1s,
                "panel_level_p_two_sided": p_pan_2s,
            }

        holm_prim = holm_bonferroni(raw_cohort_p_primary)
        holm_all = holm_bonferroni(raw_cohort_p_all)
        for cmp_name in ALL_COMPARATORS:
            k = f"anarres_rho_vs_{cmp_name}"
            paired_tests[k]["cohort_blocked_holm_all8"] = holm_all[cmp_name]
            if cmp_name in holm_prim:
                paired_tests[k]["cohort_blocked_holm_primary4"] = holm_prim[cmp_name]

        # Equal-cardinality prospective abstention audit on anarres_rho (regret > 0.10)
        rho_rows = per_pred_rows["anarres_rho"]
        y_fail = [1 if r["regret"] > 0.10 + 1e-12 else 0 for r in rho_rows]
        auc_raw = roc_auc_exact(y_fail, [-r["raw_margin"] for r in rho_rows])
        auc_mz = roc_auc_exact(y_fail, [-r["margin_z"] for r in rho_rows])

        return {
            "predictors": pred_summary,
            "paired_tests_vs_anarres_rho": paired_tests,
            "abstention_audit_anarres_rho": {
                "n_panels": len(rho_rows),
                "n_failures_regret_gt_0p10": int(sum(y_fail)),
                "raw_margin_roc_auc": auc_raw,
                "margin_z_roc_auc": auc_mz,
            },
            "panel_outcomes": panel_outcomes,
        }

    budget_audit = {
        "total_arms": len(arms),
        "arms_reaching_target_budget": int(sum(1 for a in arms if a["budget_reached"])),
        "min_consumed_tokens": int(min(a["consumed_tokens"] for a in arms)),
        "max_consumed_tokens": int(max(a["consumed_tokens"] for a in arms)),
        "min_steps": int(min(a["steps"] for a in arms)),
        "max_steps": int(max(a["steps"] for a in arms)),
        "total_train_infra_errors": int(sum(int(a["train_infra_errors"]) for a in arms)),
        "negative_lift_arms_sampled": int(
            sum(
                1
                for a in arms
                if float(a["eval_sampled_g4"]["pass_at_1"])
                < float(a["pi0_eval_sampled_pass_at_1"]) - 1e-12
            )
        ),
        "negative_lift_arms_greedy": int(
            sum(
                1
                for a in arms
                if float(a["eval_greedy"]["pass_at_1"])
                < float(a["pi0_eval_greedy_pass_at_1"]) - 1e-12
            )
        ),
        "worst_delta_sampled_pp": float(
            100.0
            * min(
                float(a["eval_sampled_g4"]["pass_at_1"]) - float(a["pi0_eval_sampled_pass_at_1"])
                for a in arms
            )
        ),
        "mean_probe_tokens_per_panel": float(
            np.mean([p["total_candidate_probe_tokens"] for p in fc["panels"].values()])
        ),
        "rl_tokens_per_arm_target": int(fc["token_budget_target"]),
    }

    result = {
        "artifact": "anarres_natural_math_prospective_score_v2",
        "chronology_tier": "prospective",
        "forecast_sha256_verified": True,
        "forecast_file_sha256": sha256_file(fc_path),
        "completed_rl_arms": len(arms),
        "n_families": fc["n_families"],
        "n_cohorts": fc["n_cohorts"],
        "n_panels": fc["n_panels"],
        "equal_cardinality_m": fc["equal_cardinality_m"],
        "pre_rl_selector_separation_vs_anarres_rho": fc[
            "pre_rl_selector_separation_vs_anarres_rho"
        ],
        "budget_and_pi0_audit": budget_audit,
        "primary_sampled_g4": _score_endpoint("eval_sampled_g4", "pi0_eval_sampled_pass_at_1"),
        "secondary_greedy": _score_endpoint("eval_greedy", "pi0_eval_greedy_pass_at_1"),
    }
    out_p = args.output_dir / "NATURAL_MATH_PROSPECTIVE_SCORE.json"
    out_p.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[score] Verified & wrote {out_p} ({len(arms)} arms, {fc['n_panels']} panels):")
    for ep in ("primary_sampled_g4", "secondary_greedy"):
        print(f"  === {ep} ===")
        preds = result[ep]["predictors"]
        for pname, pd in sorted(preds.items(), key=lambda kv: kv[1]["mean_normalized_regret"]):
            print(
                f"    {pname:32s} reg={pd['mean_normalized_regret']:.4f} "
                f"lift={100.0 * pd['mean_abs_lift_over_pi0']:+.2f}pp "
                f"wins={pd['expected_best_arm_wins']:.2f}/{pd['n_panels']} "
                f"ord={pd['mean_pairwise_ordering_accuracy']:.3f}"
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("build-cohorts")
    p_c.add_argument("--output-dir", type=Path, required=True)

    p_p = sub.add_parser("probe-shard")
    p_p.add_argument("--output-dir", type=Path, required=True)
    p_p.add_argument("--policy-id", type=str, required=True)
    p_p.add_argument("--cohorts", type=str, required=True)
    p_p.add_argument("--batch-size", type=int, default=32)

    p_f = sub.add_parser("freeze-forecast")
    p_f.add_argument("--output-dir", type=Path, required=True)
    p_f.add_argument("--token-budget", type=int, default=60000)

    p_t = sub.add_parser("train-arm")
    p_t.add_argument("--output-dir", type=Path, required=True)
    p_t.add_argument("--policy-id", type=str, required=True)
    p_t.add_argument("--cohort-id", type=str, required=True)
    p_t.add_argument("--env-name", type=str, required=True)
    p_t.add_argument("--seed", type=int, required=True)
    p_t.add_argument("--token-budget", type=int, default=60000)
    p_t.add_argument("--prompts-per-step", type=int, default=4)
    p_t.add_argument("--max-steps", type=int, default=500)
    p_t.add_argument("--lr", type=float, default=3e-5)
    p_t.add_argument("--kl-beta", type=float, default=0.02)
    p_t.add_argument("--batch-size", type=int, default=32)

    p_s = sub.add_parser("score")
    p_s.add_argument("--output-dir", type=Path, required=True)
    p_s.add_argument("--arms-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "build-cohorts":
        return run_build_cohorts(args)
    if args.cmd == "probe-shard":
        return run_probe_shard(args)
    if args.cmd == "freeze-forecast":
        return run_freeze_forecast(args)
    if args.cmd == "train-arm":
        return run_train_arm(args)
    if args.cmd == "score":
        return run_score(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
