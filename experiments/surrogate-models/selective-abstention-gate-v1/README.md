# Nested-CV selective abstention, reference retention, and cost-aware surrogate gate

**Status:** Complete retrospective CPU study (12-23-2026; Light QA fixes applied). Released surrogate files outside this folder are unchanged.

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/surrogate-models/selective-abstention-gate-v1/run_selective_abstention_gate.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/selective-abstention-gate-v1/tests -p 'test_*.py' -v
```

## Key findings

1. **Exact baseline reproduction (`max_abs_diff = 0.0`):** Reproduces `HISTORY_SUPPORT_GATE_RESULTS.json` exactly and passes outer-fold and nested-harm label-scramble leakage guards (`5/5` unit tests).
2. **Domain replay (`51` studies, `89` panels):** `nested_cv_domain_aware_router` achieves the lowest full-panel regret (`0.1365` vs `0.1554` frozen domain route) and matched-84.3% selective regret (`0.0894` vs `0.0956`), but `frozen_domain_route` retains the best study AURC (`0.0617`) and panel E-AURC (`0.0340`), so the strict advancement gate remains closed. Part A inherits the upstream cached-LLM retrieved-history replay boundary.
3. **Starting-policy retention audit (`985` panels):** `984 / 985` domain panels omit a stored starting-policy ($\pi_0$) outcome (`1/985` records native lift).
4. **Marin Grug (`915` mixtures, `162` metrics):** Across the 9 non-reference construction families (excluding the reference's own `core_design` family), retaining the already-trained reference mixture (`mixture-b5f5f18766de58f382ac9774`) cuts allocation regret from `0.2591` to `0.1330` (`+0.1261 [+0.0472, +0.2431]`). With a fixed full-panel normalization denominator, pre-argmin OOD pruning worsens AURC (`-0.0624 [-0.0946, -0.0298]`). Strictly nested inner-LOFO harm calibration reaches `0.7650` target-macro ROC AUC and `0.0782` pooled 10-bin ECE.
