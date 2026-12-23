# Selective Abstention, Reference Retention, and Cost-Aware Surrogate Gate: Results

**Status:** COMPLETE (12-23-2026; Light QA fixes applied: 1 model, 1 stage via `vals-codex` `gpt-6-astra` `high`)
**Last updated:** 12-23-2026 01:09 CST

## Phase Table

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Pre-register `PROTOCOL.json` and pin input SHA-256 digests | DONE |
| 1 | Exact reproduction of `HISTORY_SUPPORT_GATE_RESULTS.json` (`max_abs_diff = 0.0`) | DONE |
| 2 | Part A: Strictly nested-CV routers, matched-coverage selective regret, & panel/study AURC (89 panels / 51 studies; upstream cached-LLM boundary disclosed) | DONE |
| 3 | Part B: Starting-policy retention (`delta = 0`) panel audit (`985` panels) & fallback-regret sensitivity | DONE |
| 4 | Part C: Marin Grug fixed-reference OOD pruning, trained-reference retention (`9` non-reference families), & strictly nested inner-LOFO harm calibration | DONE |
| 5 | Unit tests (`5/5` PASS, including outer-fold & nested-harm scramble guards + unequal-study E-AURC check) | DONE |

## Part A: 51-Study / 89-Panel Domain Replay

| Route | Ordering | Full Regret | Study AURC | Panel E-AURC | Matched 84.3% Sel. Regret | Surrogate Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `measurement_only` | 72.03% | 0.2324 | 0.1065 | 0.0665 | 0.1911 | 256,017 |
| `always_retrieve` | 74.34% | 0.1672 | 0.0777 | 0.0476 | 0.1559 | 697,578 |
| `frozen_domain_route` | 75.90% | 0.1554 | **0.0617** | **0.0340** | 0.0956 | 559,891 |
| `released_history_support_gate` | 77.47% | 0.1470 | 0.1339 | 0.1205 | 0.1567 | **466,089** |
| `nested_cv_domain_free_router` | 77.09% | 0.1470 | 0.1075 | 0.1026 | 0.1168 | 471,784 |
| `nested_cv_domain_aware_router` | 76.85% | **0.1365** | 0.0918 | 0.0886 | **0.0894** | 640,350 |

- **Boundary disclosure:** Cached global pairwise-ranker margins were removed; router features use only outcome-free panel metadata and zero-history forecasts. Because upstream `DOMAIN_RECORD_CONDITIONED_PREDICTIONS.jsonl` retrieved-history forecasts were generated per held-out target panel, 47 studies appear in other panels' retrieved histories (development replay boundary shared with `run_history_support_gate.py`).
- **Advancement verdict (Part A):** `FAIL` (neither router passes Holm `p < 0.05` over `frozen_domain_route`, which retains the best study AURC `0.0617` and panel E-AURC `0.0340`).

## Part B & Part C: Reference Retention & Marin Grug (`915` Mixtures, `162` Targets)

- **Part B (`985` domain panels):** `984 / 985` panels lack a stored starting-policy ($\pi_0$) outcome (`1/985` natively records lift: `financial_advice_grpo_2026:financial_advice_qwen3p5_27b_cate`).
- **Part C: Trained-reference retention (`9` non-reference design families, excluding `core_design`):** Retaining the already-trained reference mixture (`mixture-b5f5f18766de58f382ac9774`, not an untrained starting policy) when predicted best loss exceeds reference cuts normalized allocation regret from **`0.2591` to `0.1330`** (reduction **`+0.1261 [+0.0472, +0.2431]`**).
- **Part C: Fixed-reference OOD pruning negative result (`10` families):** Keeping the full-panel oracle/normalization fixed, pruning uncertain/distant mixtures before argmin worsens curve-level AURC across all three signals: `-0.0624 [-0.0946, -0.0298]` (Hellinger NN distance), `-0.0524 [-0.0760, -0.0279]` (bootstrap ensemble disagreement), and `-0.0573 [-0.0833, -0.0311]` (combined).
- **Part C: Strictly nested inner-LOFO harm calibration (`9` non-reference families, verified `0.0` change under held-out scramble):** Target-macro ROC AUC `0.7650`, pooled 10-bin ECE `0.0782`.

**TLDR-end:** [anarres: selective-abstention-gate-v1] Completed post-Light-QA nested-CV selective abstention study (max_diff=0.0 reproduction, 5/5 tests PASS): domain-aware router reaches 0.1365 full regret and 0.0894 matched-84.3% selective regret (n.s. vs frozen_domain_route AURC 0.0617), while on Marin Grug (9 non-reference families) trained-reference retention halves regret (0.2591 -> 0.1330, +0.1261 [+0.0472, +0.2431]), fixed-reference OOD pruning hurts (-0.0624 to -0.0524), and strictly nested harm calibration reaches 0.7650 AUC / 0.0782 ECE.
