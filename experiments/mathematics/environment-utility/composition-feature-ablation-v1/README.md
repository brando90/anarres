# Ten-model composition feature decomposition on 915 lineage-deduplicated Marin Grug mixtures

**Status:** Complete nested leave-one-family-out (LOFO) ablation on all `915`
lineage-deduplicated Marin Grug mixtures (`934` raw rows, `10` construction
families, `162` held-out metrics; Round-3 v2, 12-26-2026).

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/mathematics/environment-utility/composition-feature-ablation-v1/run_composition_feature_ablation.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/mathematics/environment-utility/composition-feature-ablation-v1/tests -p 'test_*.py' -v
```

## Key verified findings (915 lineages, exact `2^10 = 1,024` sign-flip tests + Holm-Bonferroni)

| Model | Added Features | Family-Macro Regret (down) | Pairwise Order (up) | Mean NRMSE (down) | Raw `p` vs `M1` | Holm `p` vs `M1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_linear_weights` | 0 | 0.2000 | 0.6193 | 1.0499 | -- | -- |
| `M2a_shannon_entropy_only` | 2 | 0.1768 | 0.6397 | 0.9800 | 0.0547 | 0.3828 |
| `M2b_support_size_only` | 2 | 0.1913 | 0.6285 | 1.0038 | 0.3906 | 0.7812 |
| `M2c_effective_sources_only` | 2 | 0.1820 | 0.6336 | 1.0086 | 0.0820 | 0.4922 |
| `M2d_hellinger_shift_only` | 1 | 0.1967 | 0.6234 | 1.0505 | 0.1953 | 0.6406 |
| `M2_full_7feat_bundle` | 7 | 0.1776 | 0.6392 | 0.9759 | 0.0977 | 0.4922 |
| `M3_poly2_quadratic` | 0 | 0.2694 | 0.5742 | 1.0072 | 0.0273 (worse) | 0.2461 |
| `M4_content_linear` | 0 | 0.1944 | 0.6346 | 1.2286 | 0.6641 | 0.7812 |
| `M5_content_hellinger_rbf` | 0 | **0.1539** | 0.6506 | 0.9479 | **0.0273** | 0.2461 |
| `M6_content_hellinger_rbf_plus_entropy` | 2 | 0.1654 | **0.6612** | **0.9426** | 0.1602 | 0.6406 |

### Candid interpretation

1. **Entropy parity within linear models:** Adding only 2 scalar Shannon entropies (`M2a`, `0.1768`) matches the full 7-feature diversity bundle (`M2`, `0.1776`; direct `M2a` vs `M2` sign-flip `p = 0.7422`, `4/10` families), showing no significant gain from the extra 5 diversity features.
2. **Content-projected Hellinger-RBF (`M5`) remains best on regret:** `M5_content_hellinger_rbf` achieves the lowest family-macro regret (`0.1539`, nominal `p = 0.0273` vs `M1`, Holm-Bonferroni `p = 0.2461` across 9 comparisons).
3. **Adding entropy to `M5` does NOT improve regret:** `M6_content_hellinger_rbf_plus_entropy` reaches the highest ordering (`0.6612`) and lowest NRMSE (`0.9426`), but does not improve regret over `M5_content` (`0.1654` vs `0.1539`, diff `-0.0115 [-0.0476, +0.0257]`, exact `p = 0.5859`, `5/10` families).
4. **Multiple-testing transparency:** None of the 9 models reaches `p < 0.05` vs `M1` after Holm-Bonferroni adjustment across the 10-family test set (`min Holm p = 0.2461`), underscoring the small family-level sample size (`n = 10`).

## Claim boundary

Retrospective nested LOFO audit on 915 lineage-deduplicated Marin Grug pretraining mixtures. Prospective RL mixture validation remains pending.
