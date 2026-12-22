# Decision rationale

**Status:** Declared before prospective RL runs exist. Evidence tier: prospective protocol with a CPU power harness.

## Why this experiment

The composition-transfer diagnostic recorded a 5.58-point released four-scale plug-in miss and a 6.31-point through-8B plug-in miss on the opened 14B uniform-mixture curve. That single opened curve cannot support a new composition-transfer claim. The `(rho, H)` stress test then showed that a four-quadrant panel is statistically underpowered: `4! = 24`, the exact RMSE permutation floor is `1/24 ≈ 0.0417`, and the exact top-1 regret floor is `6/24 = 0.250`. The same stress test measured a 2.39-point mean absolute 14B two-seed difference and a 5.24-point maximum across the 12 single-quadrant points.

This folder freezes a new multi-mixture panel and a CPU falsification harness before any new 14B mixture RL run exists.

## Why the opened uniform mixture is excluded

The uniform mixture `(0.25, 0.25, 0.25, 0.25)` already has opened 14B post-training outcomes. Including it would reuse an opened curve. The harness reconstructs the uniform-mixture starting-policy coordinates from the released 14B prompt-group probes as a sanity check only. That reconstruction matches `rho = 13.599945045310886` and `H = 0.4177218228709394`. The reconstruction uses the released selection namespace `paper1-14b-uniform-allocation-v1`. Prospective mixtures use the new namespace `anarres-prospective-multi-mixture-panel-v1`.

The loader refuses opened 14B outcome files, including uniform-mixture outcomes and 14B single-cell outcome tables. Seed-noise calibration reads the 14B single-cell seed file through a separate path and never enters fitting or panel construction.

## Why four quadrants were underpowered

A four-item ranking test has only 24 label permutations. RMSE can in principle reach `p = 1/24`. Top-1 regret depends only on which item is ranked first, so `(4-1)!` of the 24 labelings share each top-1 choice and the regret floor is `1/4 = 0.250`. That floor sits above `alpha = 0.05`. The same identity holds for every panel size in this protocol: the RMSE floor is `1/K!` and the top-1 regret floor is `1/K`. For `K` in `{4, 6, 8, 12}`, the regret floor remains above 0.05. Primary inference therefore uses mixture-curve RMSE.

## Why these twelve mixtures

The primary panel uses six non-uniform mixtures with at least two quadrants each:

- M01 HL-heavy and M02 LL-heavy blends
- M03 HH and M04 LH corner tilts
- M05 high-mixed pair
- M06 low-admissibility pair

The sensitivity library adds:

- M07 low-mixed pair-heavy
- M08 high-admissibility pair-heavy
- M09 HL-LL contrast
- M10 HH-LL contrast
- M11 HL-LH contrast
- M12 HL-HH tilt

Primary mixtures M01-M06 use multiples of 32 prompt groups. Sensitivity mixtures M07-M08 use multiples of 32. Sensitivity mixtures M09-M12 use multiples of 16. Every mixture sums to 256 groups. Plug-in transfer and the component-weighted outcome average differ by 1.65-point predicted curve RMSE on the primary panel. Plug-in transfer and the component-weighted coordinate average differ by only 0.37 points.

## Why the predictors are frozen on through-8B data

The through-8B joint law uses the released coefficients and standardizers fit on 1.7B, 4B, and 8B only. The H-only curve law is fit on the same three scales. Component coordinates and mixture coordinates come from 14B starting-policy probes, which are pre-RL measurements. No 14B RL outcome enters fitting, panel construction, or frozen forecasts.

## Why the power test clusters by mixture

The protocol declares one frozen mixture as the independent unit. The three token budgets sit on the same RL trajectory, so the Diebold-Mariano loss differential is averaged within each mixture before the t statistic is formed. The critical value is the two-sided Student-t quantile with `df = K - 1`. Checkpoint-correlation sensitivity uses `rho = 0.0`, `rho = 0.5`, and the empirical within-seed residual correlation `0.032`.

## Why the GPU recommendation uses twelve mixtures and four seeds

On the primary `K = 6` panel, clustered power for the 1.65-point plug-in versus outcome-average pair is 0.511 at three seeds and `rho = 0.0`, and 0.290 at three seeds and `rho = 0.5`. Those values sit below 80 percent. The cheapest design that reaches 80 percent power under both `rho = 0.0` and `rho = 0.5` is the 12-mixture library with four seeds, or 48 RL runs.

A six-mixture launch remains a recorded sensitivity. It does not meet the 80 percent power target for the primary pair.

## What this folder does not do

This folder does not launch RL, open prospective mixture outcomes, or revise the released 14B forecast, ledger, or checksums. The scorer dry-run uses synthetic planted receipts only.
