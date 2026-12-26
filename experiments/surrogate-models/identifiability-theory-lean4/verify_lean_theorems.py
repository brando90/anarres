#!/usr/bin/env python3
"""Verify AnarresIdentifiability.lean with the Lean 4 kernel and exact Fraction checks."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
LEAN_FILE = STUDY_DIR / "AnarresIdentifiability.lean"
RESULTS_DIR = STUDY_DIR / "results"
RECEIPT_PATH = RESULTS_DIR / "lean_verification_receipt.json"

APPROVED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
EXPECTED_THEOREMS = [
    "AnarresIdentifiability.minmax_shift_invariant",
    "AnarresIdentifiability.pi0_positive_lift_nonidentifiable",
    "AnarresIdentifiability.reference_retention_zero_harm",
    "AnarresIdentifiability.reference_retention_harm_bound",
    "AnarresIdentifiability.grpo_loo_advantage_mass_exact",
    "AnarresIdentifiability.grpo_loo_zero_iff_saturated",
    "AnarresIdentifiability.grpo_loo_upper_bound",
    "AnarresIdentifiability.random_panel_failure_prob_monotone",
]


def find_lean_binary() -> str:
    found = shutil.which("lean")
    if found:
        return found
    elan = Path.home() / ".elan" / "bin" / "lean"
    if elan.is_file():
        return str(elan)
    raise FileNotFoundError("lean binary not found on PATH or ~/.elan/bin/lean")


def run_exact_fraction_checks() -> dict[str, Any]:
    """Exhaustive exact rational verification of Theorems 1-4."""
    checks = 0

    # Theorem 1: shift invariance of min-max normalization
    for u_min in range(-4, 4):
        for span in range(1, 5):
            u_max = u_min + span
            for pi0 in (-10, 0, 10):
                c_pos = pi0 - u_min + 1
                c_neg = pi0 - u_max - 1
                for u in range(u_min, u_max + 1):
                    norm_orig = Fraction(u - u_min, span)
                    norm_pos = Fraction((u + c_pos) - (u_min + c_pos), span)
                    norm_neg = Fraction((u + c_neg) - (u_min + c_neg), span)
                    assert norm_orig == norm_pos == norm_neg
                    assert u + c_pos > pi0
                    assert u + c_neg < pi0
                    checks += 1

    # Theorem 2: reference retention harm bound
    for u_ref in range(-3, 4):
        for u_cand in range(-3, 4):
            for delta_hat in range(-5, 6):
                chosen = u_cand if delta_hat > 0 else u_ref
                harm = u_ref - chosen
                err = abs(delta_hat - (u_cand - u_ref))
                assert harm <= err
                if delta_hat > 0 and u_cand >= u_ref:
                    assert chosen >= u_ref
                checks += 1

    # Theorem 3: exact GRPO LOO advantage mass = 2*k*(G-k)/(G-1)
    for g_size in range(2, 17):
        for k_wins in range(0, g_size + 1):
            rewards = [Fraction(1)] * k_wins + [Fraction(0)] * (g_size - k_wins)
            total = sum(rewards)
            mass = sum(abs(r - (total - r) / (g_size - 1)) for r in rewards)
            expected = Fraction(2 * k_wins * (g_size - k_wins), g_size - 1)
            assert mass == expected
            assert (mass == 0) == (k_wins in {0, g_size})
            assert mass <= Fraction(g_size * g_size, 2 * (g_size - 1))
            checks += 1

    # Theorem 4: monotonicity of random-selector failure probability (m-1)/m
    for m1 in range(2, 25):
        for m2 in range(m1 + 1, 26):
            assert Fraction(m1 - 1, m1) < Fraction(m2 - 1, m2)
            checks += 1

    return {"exact_fraction_checks_passed": checks}


def verify_lean() -> dict[str, Any]:
    src = LEAN_FILE.read_text(encoding="utf-8")
    for forbidden in (r"\bsorry\b", r"\badmit\b", r"^\s*axiom\s+"):
        if re.search(forbidden, src, flags=re.MULTILINE):
            raise AssertionError(f"Forbidden token matched in Lean source: {forbidden}")

    lean_bin = find_lean_binary()
    ver_proc = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, check=True)
    lean_version = ver_proc.stdout.strip().splitlines()[0]

    proc = subprocess.run([lean_bin, str(LEAN_FILE)], capture_output=True, text=True, timeout=60)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed (rc={proc.returncode}):\n{combined}")

    axioms_by_theorem: dict[str, list[str]] = {}
    for thm in EXPECTED_THEOREMS:
        if f"'{thm}' does not depend on any axioms" in combined:
            axioms_by_theorem[thm] = []
            continue
        m = re.search(rf"'{re.escape(thm)}'\s+depends on axioms:\s*\[([^\]]*)\]", combined)
        if not m:
            raise AssertionError(f"Missing #print axioms confirmation for {thm}")
        found = sorted(a.strip() for a in m.group(1).split(",") if a.strip())
        unapproved = set(found) - APPROVED_AXIOMS
        if unapproved:
            raise AssertionError(f"Unapproved axioms for {thm}: {sorted(unapproved)}")
        axioms_by_theorem[thm] = found

    frac = run_exact_fraction_checks()
    receipt = {
        "artifact": "anarres_identifiability_theory_lean4_receipt_v1",
        "lean_file": (
            "experiments/surrogate-models/identifiability-theory-lean4/AnarresIdentifiability.lean"
        ),
        "lean_file_sha256": hashlib.sha256(LEAN_FILE.read_bytes()).hexdigest(),
        "lean_version": lean_version,
        "theorems_verified": len(EXPECTED_THEOREMS),
        "sorry_count": 0,
        "axioms_by_theorem": axioms_by_theorem,
        "all_axioms_standard_or_empty": True,
        **frac,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    receipt = verify_lean()
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
