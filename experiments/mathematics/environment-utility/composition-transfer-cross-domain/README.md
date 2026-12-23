# Cross-domain mixture composition-transfer and synergy law

**Status:** Retrospective CPU study (12-23-2026). Released mathematics and Marin Grug files outside this folder are unchanged.

## Question

In the 14B mathematics reinforcement-learning diagnostic, the uniform mixture exceeded the unweighted mean of its four single-quadrant curves by `+4.45` percentage points at 24 million tokens, causing plug-in `(rho, H)` transfer to miss by `-5.35` percentage points. This study tests across 915 trained Marin Grug mixtures (10 construction families, 162 evaluation metrics) whether mixture super-additivity is a general entropy-driven diversity effect (`M2`) or driven by specific pairwise source interactions (`M3`).

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/mathematics/environment-utility/composition-transfer-cross-domain/run_composition_cross_domain.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/mathematics/environment-utility/composition-transfer-cross-domain/tests -p 'test_*.py' -v
```

## Summary

- **Baseline reproduction:** `M5_hellinger_rbf_nonlinear` reproduces Marin Grug `GRUG_SWARM_BASELINE_RESULTS.json` within `1.32e-6`.
- **Entropy-augmented linear transfer (`M2` vs `M1`):** Adding mixture Shannon entropy $H(w)$, effective source count $\exp(H(w))$, support cardinality, and phase Hellinger shift reduces held-out family regret from `0.2000` to `0.1776` (`+0.0223 [+0.0007, +0.0476]`, `p = 0.0998`, `7/10` families improved), raises pairwise ordering from `63.26%` to `65.47%`, and lowers mean target NRMSE from `2.5753` to `2.3731`.
- **Pairwise quadratic interactions (`M3`):** Underperform on held-out construction families (`0.2694` regret, `-0.0918 [-0.1480, -0.0365]` vs `M2`, `p = 0.0198`, `8/10` families worsened).
- **Linear-model residual gain:** `55.5%` (`95%` family-clustered CI `[52.6%, 65.5%]`) of the 915 mixtures have lower observed loss than the `M1` linear-ridge prediction, with Spearman $\rho(H(w), \Delta_{\text{res}}) = +0.4475$ (`95%` family-clustered CI `[+0.0800, +0.5028]`; Pearson $r = +0.5278$). These are linear-ridge residuals rather than matched pure-component averages.
- **Bridge to frozen Math 14B `K=12` panel:** [`results/math_14b_panel_entropy_bridge.csv`](results/math_14b_panel_entropy_bridge.csv) loads the released 14B uniform-mixture stress-test values (`observed = 4.5810 pp`, `plugin = -2.4197 pp`, `gap = +7.0007 pp`, `H = 1.3863`) directly from `14b_uniform_candidate_stress_test.csv` alongside the 12 frozen prospective mixtures without modifying any frozen file.
