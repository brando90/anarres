# Machine-checked Lean 4 identifiability, reference-retention, and GRPO signal theorems

**Status:** Complete, kernel-verified in Lean 4 with zero `sorry` and standard/empty axioms only (12-26-2026).

## Theorems proved (`AnarresIdentifiability.lean`)

1. **`minmax_shift_invariant` & `pi0_positive_lift_nonidentifiable`:** Within-panel
   min-max normalization is shift-invariant; for any non-degenerate panel and
   any starting-policy level `pi0`, there exist shift-equivalent all-positive-lift
   and all-regression panels with identical normalized scores.
2. **`reference_retention_zero_harm` & `reference_retention_harm_bound`:** Retaining
   an observed reference arm `u_ref` guarantees zero harm whenever positive-lift
   sign is correct, and unconditionally bounds worst-case harm by lift-prediction
   error `|delta_hat - delta_true|`.
3. **`grpo_loo_advantage_mass_exact`, `grpo_loo_zero_iff_saturated`, & `grpo_loo_upper_bound`:**
   For binary verifiable rewards in a group of size `G >= 2` with `k <= G`
   successes, the `(G - 1)`-scaled leave-one-out absolute advantage mass equals
   `2 * k * (G - k)`, vanishes iff `k = 0` or `k = G`, and satisfies
   `4 * (2 * k * (G - k)) <= 2 * G * G`.
4. **`random_panel_failure_prob_monotone`:** For panel sizes `2 <= m1 < m2`, the
   random-selector failure probability `(m - 1) / m` strictly increases with `m`.

## Reproduce and verify

```bash
python3 experiments/surrogate-models/identifiability-theory-lean4/verify_lean_theorems.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/identifiability-theory-lean4/tests -p 'test_*.py' -v
```
