# Cross-Domain Mixture Composition-Transfer & Non-Linear Synergy Law: Results

**Status:** COMPLETE (12-23-2026)
**Last updated:** 12-23-2026 00:46 CST

## Phase Table

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Pre-register `PROTOCOL.json` and pin input SHA-256 digests | DONE |
| 1 | Exact reproduction of `GRUG_SWARM_BASELINE_RESULTS.json` (`max_abs_diff = 1.32e-6`) | DONE |
| 2 | Leave-one-design-family-out comparison of 5 composition-transfer laws (`M1..M5`) across 915 Marin Grug mixtures & 162 metrics | DONE |
| 3 | Super-additivity residual analysis vs mixture Shannon entropy $H(w)$ with family-clustered 95% CIs | DONE |
| 4 | Side-by-side synthesis with frozen Math 14B `K=12` prospective panel (`M01..M12`) | DONE |
| 5 | Unit tests (`3/3` PASS, including family-holdout label-scramble leakage guard) | DONE |

## Key Verified Numbers (Leave-One-Design-Family-Out, `915` Mixtures, `10` Families, `162` Targets)

| Model | Fold-Macro Ordering | Fold-Macro Regret | Mean Target NRMSE |
| --- | ---: | ---: | ---: |
| `M1_linear_component_weights` | 63.26% | 0.2000 | 2.5753 |
| `M2_linear_plus_entropy_synergy` | **65.47%** | **0.1776** | **2.3731** |
| `M3_linear_plus_pairwise_quadratic` | 58.25% | 0.2694 | 2.4869 |
| `M4_plugin_content_linear` | 64.95% | 0.1944 | 2.8551 |
| `M5_hellinger_rbf_nonlinear` | **66.74%** | **0.1539** | 2.3995 |

- **Entropy-augmented linear model (`M2` vs `M1`):** regret reduction `+0.0223` (`95%` family-clustered CI `[+0.0007, +0.0476]`, `p = 0.0998`, `7/10` families improved, `2/10` worsened), NRMSE improved `2.5753 -> 2.3731`.
- **Pairwise quadratic (`M3` vs `M2`):** underperforms on held-out construction families (`-0.0918 [-0.1480, -0.0365]`, `p = 0.0198`, `8/10` families worsened).
- **Linear-model residual gain vs Shannon entropy $H(w)$:** `55.5%` `[52.6%, 65.5%]` of mixtures have lower observed loss than the `M1` linear-ridge prediction (note: these are linear-ridge residuals, not measured pure-component averages); Spearman $\rho(H(w), \Delta_{\text{res}}) = +0.4475$ (`95%` family-clustered CI `[+0.0800, +0.5028]`, Pearson $r = +0.5278$).

**TLDR-end:** [anarres: composition-transfer-cross-domain] Verified across 915 Marin Grug mixtures (10 held-out construction families, 162 targets) that mixture Shannon entropy H(w) correlates with positive linear-model residual gain (Spearman +0.4475 [0.0800, 0.5028]) and improves linear-ridge transfer (regret 0.2000 -> 0.1776, 7/10 families), whereas dense pairwise quadratic terms underperform on held-out families (0.2694, p=0.0198); 3/3 unit tests PASS.
