#!/usr/bin/env python3
"""Anarres Open-Weight Lean 4 Starting-Policy Support Probe (v1).

Supports two clean execution modes:
1. --qualify-only (CPU-only): Verifies Lean 4.22 + Mathlib header compilation across
   validation-only splits (never opening sealed test splits) and freezes a disjoint
   candidate panel with unique (source, row_index, statement_sha256) identities.
2. --run-gpu (1x 80GB GPU): Generates matched G=8 rollouts for nominated trainable
   open-weight Lean 4 provers using integer CUDA device indices, grades every attempt
   with the Lean 4.22 kernel + fail-closed sorry/admit/axiom checks, keeps
   infrastructure failures strictly separate from scientific reward 0, and computes
   Anarres pre-RL coordinates (rho, H, pass@1, pass@8, mixed-group fraction).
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
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MAX_PER_ENV = 48
GROUP_SIZE = 8
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_TOKENS = 1024
SEED = 42
LEAN_TIMEOUT_S = 25
VERIFY_WORKERS = 20

NOMINATED_MODELS = [
    {
        "policy_id": "deepseek_prover_v2_7b",
        "hf_repo": "deepseek-ai/DeepSeek-Prover-V2-7B",
        "revision": "a8d9e14432b2e8dd9df2a4d4e70f1ba9bc8d9b7b",
        "params_b": 7.0,
        "license": "deepseek-model-license",
    },
    {
        "policy_id": "goedel_prover_v2_8b",
        "hf_repo": "Goedel-LM/Goedel-Prover-V2-8B",
        "revision": "dfd02e6271a58375dfbf3ece0175277cf6b6a89a",
        "params_b": 8.0,
        "license": "apache-2.0",
    },
]

TAINT_PATTERNS = [
    re.compile(r"\bsorry\b"),
    re.compile(r"\badmit\b"),
    re.compile(r"^\s*axiom\s+", re.MULTILINE),
    re.compile(r"\bunsafe\b"),
    re.compile(r"\bimplemented_by\b"),
    re.compile(r"\bextern\b"),
    re.compile(r"\bnative_decide\b"),
]
APPROVED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def clean_header(raw_header: str) -> str:
    lines = [
        line
        for line in raw_header.splitlines()
        if not line.strip().startswith("import Mathlib.") and line.strip() != "import Mathlib"
    ]
    base = "import Mathlib\nopen BigOperators Real Nat Topology Rat\n"
    extra = "\n".join(line for line in lines if line.strip())
    return (base + extra + "\n").strip() + "\n\n"


def strip_trailing_sorry(stmt: str) -> str:
    s = stmt.rstrip()
    s = re.sub(r":=\s*by\s+sorry\s*$", ":= by", s)
    s = re.sub(r":=\s*sorry\s*$", ":= by", s)
    if not s.endswith(":= by"):
        s = (s + " by") if s.endswith(":=") else (s + " := by")
    return s


def extract_theorem_name(stmt: str) -> str | None:
    m = re.search(r"\b(?:theorem|lemma|example)\s+([A-Za-z0-9_'.]+)", stmt)
    if not m or m.group(1) == "example":
        return None
    return m.group(1)


def extract_proof_body(completion: str) -> str:
    text = completion.strip()
    blocks = re.findall(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        text = blocks[-1].strip()
    else:
        # Strip any unmatched opening/closing markdown fences if model continued an open block
        text = re.sub(r"^```(?:lean4?|)\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()
    # Only strip a repeated theorem/lemma signature; never split on intermediate `:= by`
    # inside a tactic body (e.g. `have h : ... := by`).
    if re.search(r"^\s*(?:theorem|lemma|example)\b", text, flags=re.MULTILINE):
        if ":= by" in text:
            body = text.split(":= by", 1)[1]
        elif ":=" in text:
            body = text.split(":=", 1)[1]
        else:
            body = text
    else:
        body = text
    lines = [ln.rstrip() for ln in body.splitlines() if not ln.strip().startswith("```")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return "  sorry\n"
    min_indent = min((len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()), default=0)
    if min_indent == 0:
        lines = [("  " + ln if ln.strip() else "") for ln in lines]
    return "\n".join(lines) + "\n"


def check_integrity_taint(body: str) -> str | None:
    for pat in TAINT_PATTERNS:
        if pat.search(body):
            return pat.pattern
    return None


def check_axiom_output(detail: str, *, theorem_name: str) -> str | None:
    """Fail-closed kernel axiom check requiring positive confirmation of theorem_name."""
    if "sorryAx" in detail:
        return "sorryAx_detected"
    if f"'{theorem_name}' does not depend on any axioms" in detail:
        return None
    ax_match = re.search(
        rf"'{re.escape(theorem_name)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        detail,
    )
    if not ax_match:
        return "missing_axiom_confirmation"
    found = {a.strip() for a in ax_match.group(1).split(",") if a.strip()}
    unapproved = found - APPROVED_AXIOMS
    if unapproved:
        return f"unapproved_axioms:{sorted(unapproved)}"
    return None


def lean_check_file(
    code: str,
    *,
    lean_project: Path,
    elan_bin: Path | None = None,
    timeout_s: int = LEAN_TIMEOUT_S,
) -> tuple[str, str]:
    """Run Lean kernel check. Returns (status, detail)."""
    env = dict(os.environ)
    if elan_bin is not None:
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", tmp_path],
            cwd=str(lean_project),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        return ("ok", combined) if proc.returncode == 0 else ("compile_error", combined[:400])
    except subprocess.TimeoutExpired:
        return "infra_timeout", f"exceeded {timeout_s}s"
    except Exception as exc:
        return "infra_error", f"{type(exc).__name__}: {exc}"[:300]
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)


def grade_attempt(
    task: dict[str, Any],
    completion: str,
    *,
    checker_fn: Any,
) -> dict[str, Any]:
    """Strictly grade one completion against the frozen theorem statement (fail-closed)."""
    body = extract_proof_body(completion)
    taint = check_integrity_taint(body)
    if taint is not None:
        return {"status": "integrity_taint", "strict_pass": 0, "reason": taint}

    full_code = task["header"] + task["statement_prefix"] + "\n" + body
    thm_name = task.get("theorem_name")
    if not thm_name:
        return {"status": "integrity_taint", "strict_pass": 0, "reason": "missing_theorem_name"}
    full_code += f"\n#print axioms {thm_name}\n"

    status, detail = checker_fn(full_code)
    if status in {"infra_timeout", "infra_error"}:
        # Infrastructure failures stay unscored (never converted to scientific reward 0)
        return {"status": status, "strict_pass": None, "reason": detail}
    if status != "ok":
        return {"status": "compile_error", "strict_pass": 0, "reason": detail}

    ax_err = check_axiom_output(detail, theorem_name=thm_name)
    if ax_err is not None:
        return {"status": "integrity_taint", "strict_pass": 0, "reason": ax_err}
    return {"status": "confirmed_pass", "strict_pass": 1, "reason": "ok"}


def compute_env_metrics(task_records: list[dict[str, Any]], *, seed: int = SEED) -> dict[str, Any]:
    """Compute Anarres GRPO coordinates (rho, H), pass@1, pass@8 without folding infra to 0."""
    seen_ids: set[str] = set()
    for tr in task_records:
        tid = str(tr["task_id"])
        if tid in seen_ids:
            raise ValueError(f"Duplicate task_id in environment metrics: {tid}")
        seen_ids.add(tid)

    n_tasks = len(task_records)
    total_attempts = 0
    scored_attempts = 0
    infra_failures = 0
    integrity_taints = 0
    strict_passes = 0
    total_gen_tokens = 0
    total_admitted_mass = 0.0
    scored_task_masses: list[float] = []
    scored_task_pass1: list[float] = []
    scored_task_pass8: list[float] = []
    scored_task_tokens: list[float] = []
    unscored_tasks = 0
    mixed_count = 0

    for tr in task_records:
        attempts = tr["attempts"]
        total_attempts += len(attempts)
        scored = [a for a in attempts if a["strict_pass"] is not None]
        infra = [a for a in attempts if a["strict_pass"] is None]
        taints = [a for a in attempts if a["status"] == "integrity_taint"]
        infra_failures += len(infra)
        integrity_taints += len(taints)
        scored_attempts += len(scored)

        if not scored:
            # Never fold all-infra-failure tasks into scientific reward 0
            unscored_tasks += 1
            continue

        toks = sum(int(a["generated_tokens"]) for a in scored)
        total_gen_tokens += toks
        scored_task_tokens.append(float(toks))

        rewards = np.asarray([int(a["strict_pass"]) for a in scored], dtype=float)
        k_win = int(rewards.sum())
        strict_passes += k_win
        scored_task_pass1.append(float(k_win / len(rewards)))
        scored_task_pass8.append(1.0 if k_win > 0 else 0.0)
        if 0 < k_win < len(rewards):
            mixed_count += 1

        if len(rewards) >= 2 and 0 < k_win < len(rewards):
            n_g = len(rewards)
            total_r = float(rewards.sum())
            loo_means = (total_r - rewards) / (n_g - 1.0)
            mass = float(np.sum(np.abs(rewards - loo_means)))
        else:
            mass = 0.0
        total_admitted_mass += mass
        scored_task_masses.append(mass)

    n_scored_tasks = len(scored_task_pass1)
    if n_scored_tasks == 0:
        return {
            "n_tasks": n_tasks,
            "n_scored_tasks": 0,
            "unscored_infra_tasks": unscored_tasks,
            "total_attempts": total_attempts,
            "scored_attempts": 0,
            "infra_failures": infra_failures,
            "infra_failure_rate": float(infra_failures / max(1, total_attempts)),
            "integrity_taints": integrity_taints,
            "strict_passes": 0,
            "strict_pass_rate": None,
            "pass_at_1": None,
            "pass_at_1_ci95": None,
            "pass_at_8": None,
            "pass_at_8_ci95": None,
            "mixed_group_count": 0,
            "mixed_group_fraction": None,
            "total_generated_tokens": 0,
            "total_admitted_advantage_mass": 0.0,
            "rho_per_1m_tokens": None,
            "rho_ci95": None,
            "H_effective_coverage": None,
            "H_ci95": None,
            "n_eff_prompts": None,
            "passes_support_gate": False,
        }

    rho = (1e6 * total_admitted_mass / total_gen_tokens) if total_gen_tokens > 0 else 0.0
    mass_arr = np.asarray(scored_task_masses, dtype=float)
    if float(mass_arr.sum()) > 0.0:
        probs = mass_arr / float(mass_arr.sum())
        n_eff = 1.0 / float(np.sum(probs**2))
        h_eff = n_eff / n_scored_tasks
    else:
        n_eff = 0.0
        h_eff = 0.0

    rng = np.random.default_rng(seed)
    p1_arr = np.asarray(scored_task_pass1, dtype=float)
    p8_arr = np.asarray(scored_task_pass8, dtype=float)
    tok_arr = np.asarray(scored_task_tokens, dtype=float)
    boot_p1, boot_p8, boot_rho, boot_h = [], [], [], []
    for _ in range(2000):
        idx = rng.integers(0, n_scored_tasks, size=n_scored_tasks)
        boot_p1.append(float(p1_arr[idx].mean()))
        boot_p8.append(float(p8_arr[idx].mean()))
        bt = float(tok_arr[idx].sum())
        bm = mass_arr[idx]
        boot_rho.append((1e6 * float(bm.sum()) / bt) if bt > 0 else 0.0)
        if float(bm.sum()) > 0:
            bp = bm / float(bm.sum())
            boot_h.append((1.0 / float(np.sum(bp**2))) / n_scored_tasks)
        else:
            boot_h.append(0.0)

    strict_rate = float(strict_passes / scored_attempts)
    return {
        "n_tasks": n_tasks,
        "n_scored_tasks": n_scored_tasks,
        "unscored_infra_tasks": unscored_tasks,
        "total_attempts": total_attempts,
        "scored_attempts": scored_attempts,
        "infra_failures": infra_failures,
        "infra_failure_rate": float(infra_failures / max(1, total_attempts)),
        "integrity_taints": integrity_taints,
        "integrity_taint_rate": float(integrity_taints / max(1, total_attempts)),
        "strict_passes": strict_passes,
        "strict_pass_rate": strict_rate,
        "pass_at_1": float(p1_arr.mean()),
        "pass_at_1_ci95": [float(np.percentile(boot_p1, 2.5)), float(np.percentile(boot_p1, 97.5))],
        "pass_at_8": float(p8_arr.mean()),
        "pass_at_8_ci95": [float(np.percentile(boot_p8, 2.5)), float(np.percentile(boot_p8, 97.5))],
        "mixed_group_count": mixed_count,
        "mixed_group_fraction": float(mixed_count / n_scored_tasks),
        "total_generated_tokens": total_gen_tokens,
        "total_admitted_advantage_mass": total_admitted_mass,
        "rho_per_1m_tokens": rho,
        "rho_ci95": [float(np.percentile(boot_rho, 2.5)), float(np.percentile(boot_rho, 97.5))],
        "H_effective_coverage": h_eff,
        "H_ci95": [float(np.percentile(boot_h, 2.5)), float(np.percentile(boot_h, 97.5))],
        "n_eff_prompts": n_eff,
        "passes_support_gate": bool(0.01 <= strict_rate <= 0.80 and mixed_count >= 8),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean-project", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--elan-bin", type=Path, default=None)
    parser.add_argument("--max-per-env", type=int, default=DEFAULT_MAX_PER_ENV)
    parser.add_argument("--workers", type=int, default=VERIFY_WORKERS)
    parser.add_argument("--qualify-only", action="store_true")
    parser.add_argument("--qualify-timeout", type=int, default=20)
    parser.add_argument("--load-qualified-json", type=Path, default=None)
    parser.add_argument("--save-qualified-tasks", action="store_true")
    parser.add_argument("--save-task-records", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--policy-filter", type=str, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.load_qualified_json is not None:
        loaded = json.loads(args.load_qualified_json.read_text(encoding="utf-8"))
        qualified = loaded["qualified_selected"]
        qual_stats = loaded["source_qualification"]
    else:
        from datasets import load_dataset

        m2f = load_dataset("UDACA/minif2f-lean4", split="validation")
        pn = load_dataset("UDACA/proofnet-v3-lean4", split="validation")

        raw_pools: dict[str, list[dict[str, Any]]] = {
            "minif2f_val_olympiad": [],
            "minif2f_val_foundations": [],
            "proofnet_val_undergrad": [],
        }
        seen_stmt_hashes: set[str] = set()
        for row_idx, row in enumerate(m2f):
            tid = str(row["id"])
            prefix = tid.split("_")[0]
            env_id = (
                "minif2f_val_olympiad"
                if (
                    prefix.startswith("amc")
                    or prefix.startswith("aime")
                    or prefix.startswith("imo")
                )
                else "minif2f_val_foundations"
            )
            stmt_prefix = strip_trailing_sorry(row["formal_statement"])
            sh = sha256_str(stmt_prefix)[:12]
            if sh in seen_stmt_hashes:
                continue
            seen_stmt_hashes.add(sh)
            raw_pools[env_id].append(
                {
                    "task_id": f"minif2f_val::{tid}::r{row_idx}_{sh}",
                    "source_dataset": "UDACA/minif2f-lean4",
                    "source_split": "validation",
                    "environment_id": env_id,
                    "header": clean_header(row.get("header", "import Mathlib\n")),
                    "statement_prefix": stmt_prefix,
                    "theorem_name": extract_theorem_name(stmt_prefix),
                    "nl_statement": str(row.get("nl_statement", "") or ""),
                }
            )
        for row_idx, row in enumerate(pn):
            tid = str(row.get("name", f"pn_{row_idx}"))
            stmt_prefix = strip_trailing_sorry(row["formal_statement"])
            sh = sha256_str(stmt_prefix)[:12]
            if sh in seen_stmt_hashes:
                continue
            seen_stmt_hashes.add(sh)
            raw_pools["proofnet_val_undergrad"].append(
                {
                    "task_id": f"proofnet_val::{tid}::r{row_idx}_{sh}",
                    "source_dataset": "UDACA/proofnet-v3-lean4",
                    "source_split": "validation",
                    "environment_id": "proofnet_val_undergrad",
                    "header": clean_header(row.get("header", "import Mathlib\n")),
                    "statement_prefix": stmt_prefix,
                    "theorem_name": extract_theorem_name(stmt_prefix),
                    "nl_statement": str(row.get("nl_statement", "") or ""),
                }
            )

        rng = np.random.default_rng(SEED)
        qualified: dict[str, list[dict[str, Any]]] = {}
        qualified_all: dict[str, list[dict[str, Any]]] = {}
        qual_stats: dict[str, Any] = {}
        for env_id, items in raw_pools.items():
            ordered_base = sorted(items, key=lambda x: x["task_id"])
            ordered = [ordered_base[i] for i in rng.permutation(len(ordered_base))]

            def _check(item: dict[str, Any]) -> bool:
                st, _ = lean_check_file(
                    item["header"] + item["statement_prefix"] + "\n  sorry\n",
                    lean_project=args.lean_project,
                    elan_bin=args.elan_bin,
                    timeout_s=args.qualify_timeout,
                )
                return st == "ok"

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                flags = list(ex.map(_check, ordered))
            ok_items = [it for it, ok in zip(ordered, flags, strict=True) if ok]
            qualified_all[env_id] = sorted(ok_items, key=lambda x: x["task_id"])
            selected = sorted(ok_items[: args.max_per_env], key=lambda x: x["task_id"])
            qualified[env_id] = selected
            qual_stats[env_id] = {
                "pool_total": len(ordered),
                "lean422_header_qualified": len(ok_items),
                "selected_for_probe": len(selected),
                "task_ids_sha256": sha256_str("\n".join(x["task_id"] for x in selected)),
            }

        if args.save_qualified_tasks:
            (args.output_dir / "lean422_qualified_tasks.json").write_text(
                json.dumps(
                    {
                        "lean_toolchain": "leanprover/lean4:v4.22.0",
                        "seed": SEED,
                        "max_per_env": args.max_per_env,
                        "source_qualification": qual_stats,
                        "qualified_selected": qualified,
                        "qualified_all": qualified_all,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

    if args.qualify_only:
        out_path = args.output_dir / "lean422_source_qualification.json"
        out_path.write_text(
            json.dumps(
                {
                    "artifact": "anarres_open_weight_lean422_source_qualification_v1",
                    "status": "source_qualified_awaiting_free_gpu",
                    "evidence_tier": "source_qualification_only",
                    "lean_toolchain": "leanprover/lean4:v4.22.0",
                    "seed": SEED,
                    "max_per_env": args.max_per_env,
                    "nominated_trainable_policies": NOMINATED_MODELS,
                    "source_qualification": qual_stats,
                    "frozen_panel_task_ids": {
                        eid: [t["task_id"] for t in items]
                        for eid, items in sorted(qualified.items())
                    },
                    "totals": {
                        "pool_total": sum(v["pool_total"] for v in qual_stats.values()),
                        "lean422_header_qualified": sum(
                            v["lean422_header_qualified"] for v in qual_stats.values()
                        ),
                        "selected_for_probe": sum(
                            v["selected_for_probe"] for v in qual_stats.values()
                        ),
                    },
                    "elapsed_seconds": round(time.time() - t0, 2),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    from vllm import LLM, SamplingParams

    all_tasks = [t for env_id in sorted(qualified) for t in qualified[env_id]]
    user_messages = [
        (
            "Complete the following Lean 4 code:\n\n"
            f"```lean4\n{t['header']}{t['statement_prefix']}\n  sorry\n```\n\n"
            "Provide the complete Lean 4 proof inside a single ```lean4 ... ``` code block "
            "without using sorry, admit, or custom axioms."
        )
        for t in all_tasks
    ]
    models_to_run = (
        [m for m in NOMINATED_MODELS if m["policy_id"] == args.policy_filter]
        if args.policy_filter
        else NOMINATED_MODELS
    )
    policy_summaries: dict[str, Any] = {}
    task_records_out: dict[str, Any] = {}
    for mcfg in models_to_run:
        pid = mcfg["policy_id"]
        llm = LLM(
            model=mcfg["hf_repo"],
            revision=mcfg["revision"],
            dtype="bfloat16",
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            seed=SEED,
            trust_remote_code=True,
        )
        tok = llm.get_tokenizer()
        if getattr(tok, "chat_template", None):
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for msg in user_messages
            ]
        else:
            prompts = user_messages
        params = SamplingParams(
            n=GROUP_SIZE,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            seed=SEED,
        )
        outputs = llm.generate(prompts, params)
        del llm
        gc.collect()

        jobs = [
            (task, s_idx, comp.text, len(comp.token_ids))
            for task, req in zip(all_tasks, outputs, strict=True)
            for s_idx, comp in enumerate(req.outputs)
        ]

        def _checker(code: str) -> tuple[str, str]:
            return lean_check_file(
                code,
                lean_project=args.lean_project,
                elan_bin=args.elan_bin,
                timeout_s=LEAN_TIMEOUT_S,
            )

        def _grade(job: tuple[dict[str, Any], int, str, int]) -> dict[str, Any]:
            task, s_idx, text, n_toks = job
            res = grade_attempt(task, text, checker_fn=_checker)
            return {
                "task_id": task["task_id"],
                "environment_id": task["environment_id"],
                "sample_index": s_idx,
                "generated_tokens": int(n_toks),
                **res,
            }

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            graded = list(ex.map(_grade, jobs))

        by_et: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for g in graded:
            by_et[g["environment_id"]][g["task_id"]].append(g)

        env_metrics = {
            env_id: compute_env_metrics(
                [
                    {
                        "task_id": t["task_id"],
                        "environment_id": env_id,
                        "attempts": by_et[env_id][t["task_id"]],
                    }
                    for t in qualified[env_id]
                ]
            )
            for env_id in sorted(qualified)
        }
        policy_summaries[pid] = {"policy": mcfg, "environments": env_metrics}
        if args.save_task_records:
            per_task: list[dict[str, Any]] = []
            for env_id in sorted(qualified):
                for t in qualified[env_id]:
                    atts = by_et[env_id][t["task_id"]]
                    scored = [a for a in atts if a["strict_pass"] is not None]
                    k_win = sum(int(a["strict_pass"]) for a in scored)
                    n_sc = len(scored)
                    toks = sum(int(a["generated_tokens"]) for a in scored)
                    mass = (
                        float(2.0 * k_win * (n_sc - k_win) / (n_sc - 1))
                        if (n_sc >= 2 and 0 < k_win < n_sc)
                        else 0.0
                    )
                    per_task.append(
                        {
                            "task_id": t["task_id"],
                            "environment_id": env_id,
                            "k_pass": k_win,
                            "n_scored": n_sc,
                            "infra_failures": len(atts) - n_sc,
                            "total_tokens": toks,
                            "mean_tokens": (toks / n_sc) if n_sc else None,
                            "pass_at_1": (k_win / n_sc) if n_sc else None,
                            "pass_at_8": (1.0 if k_win > 0 else 0.0) if n_sc else None,
                            "advantage_mass": mass,
                            "rho_per_1m_tokens": (1e6 * mass / toks) if toks > 0 else 0.0,
                        }
                    )
            task_records_out[pid] = per_task

    if args.save_task_records:
        rec_name = (
            f"open_weight_lean_probe_task_records_{args.policy_filter}.json"
            if args.policy_filter
            else "open_weight_lean_probe_task_records.json"
        )
        (args.output_dir / rec_name).write_text(
            json.dumps(task_records_out, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _kendall_spearman(x: list[float], y: list[float]) -> tuple[float | None, float | None]:
        n = len(x)
        if n < 2:
            return None, None
        c = d = tx = ty = 0
        for i in range(n):
            for j in range(i + 1, n):
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                if dx == 0 and dy == 0:
                    continue
                if dx == 0:
                    tx += 1
                elif dy == 0:
                    ty += 1
                elif dx * dy > 0:
                    c += 1
                else:
                    d += 1
        denom = math.sqrt((c + d + tx) * (c + d + ty))
        tau_val = (c - d) / denom if denom > 0 else None

        def _average_ranks(vals: list[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=float)
            order = np.argsort(arr, kind="mergesort")
            ranks = np.empty(len(arr), dtype=float)
            i = 0
            while i < len(arr):
                j = i
                while j + 1 < len(arr) and abs(arr[order[j + 1]] - arr[order[i]]) <= 1e-12:
                    j += 1
                avg_r = 0.5 * (i + j)
                ranks[order[i : j + 1]] = avg_r
                i = j + 1
            return ranks

        rx = _average_ranks(x)
        ry = _average_ranks(y)
        sp_val = (
            None if np.std(rx) <= 1e-12 or np.std(ry) <= 1e-12 else float(np.corrcoef(rx, ry)[0, 1])
        )
        return (float(tau_val) if tau_val is not None else None), sp_val

    p_ids = [m["policy_id"] for m in models_to_run]
    if len(p_ids) >= 2:
        nonempty_envs = [
            e
            for e in sorted(qualified)
            if policy_summaries[p_ids[0]]["environments"][e]["rho_per_1m_tokens"] is not None
            and policy_summaries[p_ids[1]]["environments"][e]["rho_per_1m_tokens"] is not None
        ]
        r0 = [
            float(policy_summaries[p_ids[0]]["environments"][e]["rho_per_1m_tokens"])
            for e in nonempty_envs
        ]
        r1 = [
            float(policy_summaries[p_ids[1]]["environments"][e]["rho_per_1m_tokens"])
            for e in nonempty_envs
        ]
        tau_out, sp_out = _kendall_spearman(r0, r1)
    else:
        nonempty_envs = []
        tau_out = None
        sp_out = None
    out_name = (
        f"open_weight_lean_probe_results_{args.policy_filter}.json"
        if args.policy_filter
        else "open_weight_lean_probe_results.json"
    )
    (args.output_dir / out_name).write_text(
        json.dumps(
            {
                "artifact": "anarres_open_weight_lean_support_probe_v1",
                "source_qualification": qual_stats,
                "policies": policy_summaries,
                "cross_policy_rho_agreement": {
                    "scored_environments": nonempty_envs,
                    "kendall_tau": tau_out,
                    "spearman_r": sp_out,
                },
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
