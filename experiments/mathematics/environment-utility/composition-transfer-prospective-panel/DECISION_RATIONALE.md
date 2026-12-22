# Decision rationale

**Status:** Declared before prospective RL runs exist. Evidence tier: prospective protocol with a CPU power harness.

## Why this experiment

The composition-transfer diagnostic recorded a 5.58-point released four-scale plug-in miss and a 6.31-point through-8B plug-in miss on the opened 14B uniform-mixture curve. That single opened curve cannot support a new composition-transfer claim. The `(rho, H)` stress test then showed that a four-quadrant panel is statistically underpowered: `4! = 24`, the exact RMSE permutation floor is `1/24 ≈ 0.0417`, and the exact top-1 regret floor is `6/24 = 0.250`. The same stress test measured a 2.39-point mean absolute 14B two-seed difference and a 5.24-point maximum across the 12 single-quadrant points.

This folder freezes a new multi-mixture panel and a CPU falsification harness before any new 14B mixture RL run exists.

## Why the opened uniform mixture is excluded

The uniform mixture `(0.25, 0.25, 0.25, 0.25)` already has opened 14B post-training outcomes. Including it would reuse an opened curve. The harness reconstructs the uniform-mixture starting-policy coordinates from the released 14B prompt-group probes as a sanity check only. That reconstruction matches `rho = 13.599945045310886` and `H = 0.4177218228709394`. The reconstruction uses the released selection namespace `paper1-14b-uniform-allocation-v1`. Prospective mixtures use the new namespace `anarres-prospective-multi-mixture-panel-v1`.

The loader refuses the opened uniform-mixture outcome files.

## Why four quadrants were underpowered

A four-item ranking test has only 24 label permutations. RMSE can in principle reach `p = 1/24`. Top-1 regret depends only on which item is ranked first, so `(4-1)!` of the 24 labelings share each top-1 choice and the regret floor is `1/4 = 0.250`. That floor sits above `alpha = 0.05`. The same identity holds for every panel size in this protocol: the RMSE floor is `1/K!` and the top-1 regret floor is `1/K`. For `K` in `{4, 6, 8, 12}`, the regret floor remains above 0.05. Primary inference therefore uses mixture-curve RMSE.

## Why these six mixtures

The primary panel uses six non-uniform mixtures with at least two quadrants each:

- HL-heavy and LL-heavy blends
- HH and LH corner tilts
- a high-mixed pair
- a low-admissibility pair

The counts are multiples of 32 prompt groups and sum to 256. The mixtures span distinct reconstructed `(rho_mix, H_mix)` regimes. Plug-in transfer and the component-weighted outcome average differ by 1.65-point predicted curve RMSE on this panel. Plug-in transfer and the component-weighted coordinate average differ by only 0.37 points, so that pair is below the two-seed and three-seed minimum detectable RMSE gaps.

A 12-mixture library supplies nested sensitivity panels of size 4, 8, and 12. The primary claim stays on the six-mixture panel.

## Why the predictors are frozen on through-8B data

The through-8B joint law uses the released coefficients and standardizers fit on 1.7B, 4B, and 8B only. The H-only curve law is fit on the same three scales. Component coordinates and mixture coordinates come from 14B starting-policy probes, which are pre-RL measurements. No 14B RL outcome enters fitting, panel construction, or frozen forecasts.

## Why the GPU recommendation uses three seeds

The empirical 14B seed standard deviation, computed from the released two-seed single-cell trajectories, is 2.12 points. On the primary `K = 6` panel, the two-seed RMSE minimum detectable effect at 80 percent power is 2.00 points. The plug-in versus outcome-average separation is 1.65 points, below that two-seed MDE. The three-seed RMSE MDE is 1.50 points, which sits below 1.65 points. The harness therefore recommends 6 mixtures times 3 seeds, or 18 RL runs, before any 14B mixture training starts.

Two-seed training remains a recorded sensitivity. It is the released single-cell seed count, and it leaves the primary predictor pair below the 80 percent RMSE MDE.

## What this folder does not do

This folder does not launch RL, open prospective mixture outcomes, or revise the released 14B forecast, ledger, or checksums. The scorer dry-run uses synthetic planted receipts only.
