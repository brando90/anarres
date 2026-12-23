# Nested-CV selective abstention, starting-policy retention, and cost-aware surrogate gate

**Status:** Complete retrospective CPU study (12-23-2026). Released surrogate files outside this folder are unchanged.

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/surrogate-models/selective-abstention-gate-v1/run_selective_abstention_gate.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/selective-abstention-gate-v1/tests -p 'test_*.py' -v
```

## Key findings

1. **Exact baseline reproduction (`max_abs_diff = 0.0`):** Reproduces `HISTORY_SUPPORT_GATE_RESULTS.json` exactly and passes an outer-fold label-scramble leakage guard (`4/4` unit tests).
2. **Domain replay (`51` studies, `89` panels):** `nested_cv_ranker_fusion_router` achieves the lowest full-panel regret (`0.1365` vs `0.1554` frozen domain route, `p_holm = 0.4217`), and `nested_cv_selective_abstain_router` fixes `released_history_support_gate`'s matched-84.3% selective regret (`0.1567 -> 0.0972`, `471,784` vs `559,891` tokens). However, `frozen_domain_route` retains the best AURC (`0.0617`), so the strict advancement gate remains closed.
3. **Starting-policy retention audit (`985` panels):** `984 / 985` domain panels omit a stored starting-policy ($\pi_0$) outcome (`1/985` records native lift).
4. **Marin Grug (`915` mixtures, `10` held-out construction families, `162` metrics):** Including an explicit retain-baseline (`no-train`) option cuts allocation regret from `0.2544` to `0.1376` (`+0.1168 [+0.0455, +0.2236]`), whereas pruning the 30% most out-of-distribution mixtures before candidate selection worsens regret (`-0.0553 [-0.1025, -0.0140]`).
