# Selective Abstention, Starting-Policy Retention, and Cost-Aware Surrogate Gate — Results

**Status:** COMPLETE (12-23-2026)
**Last updated:** 12-23-2026 00:48 CST

## Phase Table

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Pre-register `PROTOCOL.json` and pin input SHA-256 digests | DONE |
| 1 | Exact reproduction of `HISTORY_SUPPORT_GATE_RESULTS.json` (`max_abs_diff = 0.0`) | DONE |
| 2 | Part A: Strictly nested-CV selective router, matched-coverage risk-coverage (AURC), & token-cost frontier (89 panels / 51 studies) | DONE |
| 3 | Part B: Starting-policy retention (`delta = 0` / no-train) panel audit (`985` panels) & fallback-regret sensitivity | DONE |
| 4 | Part C: Cross-corpus unseen construction-family abstention, baseline retention, & harm calibration on Marin Grug (`915` mixtures, `162` metrics) | DONE |
| 5 | Unit tests (`4/4` PASS, including outer-fold label-scramble leakage guard) | DONE |

## Part A: 51-Study / 89-Panel Domain Replay

| Route | Ordering | Full Regret | AURC | Matched 84.3% Sel. Regret | Surrogate Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `measurement_only` | 72.03% | 0.2324 | 0.1065 | 0.1911 | 256,017 |
| `always_retrieve` | 74.34% | 0.1672 | 0.0777 | 0.1559 | 697,578 |
| `frozen_domain_route` | 75.90% | 0.1554 | **0.0617** | **0.0956** | 559,891 |
| `released_history_support_gate` | 77.47% | 0.1470 | 0.1339 | 0.1567 | **466,089** |
| `nested_cv_selective_abstain_router` | 77.09% | 0.1470 | 0.1062 | 0.0972 | 471,784 |
| `nested_cv_ranker_fusion_router` | 76.85% | **0.1365** | 0.0930 | 0.0982 | 633,084 |

- `nested_cv_ranker_fusion_router` achieves the lowest full-panel regret (`0.1365`, `+0.0190 [-0.0023, +0.0441]`, `p_holm = 0.4217` vs `frozen_domain_route`; `+0.0308 [-0.0004, +0.0713]`, `p_holm = 0.4071` vs `always_retrieve`), while `nested_cv_selective_abstain_router` fixes `released_history_support_gate`'s matched-84.3% selective regret (`0.1567 -> 0.0972`) at `15.7%` fewer tokens than `frozen_domain_route`.
- **Advancement verdict (Part A):** `FAIL` (neither router passes Holm `p < 0.05` over `frozen_domain_route`, which retains the best AURC `0.0617`).

## Part B & Part C: Starting-Policy Retention & Marin Grug (`915` Mixtures, `10` Families, `162` Targets)

- **Part B (`985` domain panels):** `984 / 985` panels lack a stored starting-policy ($\pi_0$) outcome (`1/985` natively records lift: `financial_advice_grpo_2026:financial_advice_qwen3p5_27b_cate`).
- **Part C — Baseline retention (`no-train` option) on Marin Grug:** Allowing the surrogate to retain the frozen baseline (`mixture-b5f5f18766de58f382ac9774`) when predicted best loss exceeds baseline cuts allocation regret nearly in half: **`0.2544 -> 0.1376`** (reduction **`+0.1168 [+0.0455, +0.2236]`**, strictly excluding zero across all 10 held-out construction families).
- **Part C — Within-fold OOD pruning negative result:** Pruning the 30% most uncertain/distant mixtures *before* argmin *worsens* regret (`-0.0553 [-0.1025, -0.0140]` for Hellinger NN distance; `-0.0356 [-0.0685, -0.0051]` for bootstrap ensemble disagreement) because novel mixtures include true optima.
- **Part C — Calibrated harm triage:** Target-macro ROC AUC `0.7566`, pooled 10-bin ECE `0.0889`.

**TLDR-end:** [anarres: selective-abstention-gate-v1] Completed strictly nested-CV selective abstention study (max_diff=0.0 reproduction, 4/4 tests PASS): fusion router lowers 51-study full regret to 0.1365 (n.s., p_holm=0.42) and fixes matched-84.3% selective regret (0.1567 -> 0.0972), while on Marin Grug (915 mixtures) explicit baseline retention halves regret (0.2544 -> 0.1376, +0.1168 [+0.0455, +0.2236]) whereas pre-argmin OOD pruning hurts (-0.0553).
