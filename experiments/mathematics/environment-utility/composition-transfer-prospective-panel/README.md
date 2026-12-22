# Frozen prospective multi-mixture panel

**Status:** Declared before prospective RL runs exist. Protocol version `v1.1-pre-rl`. Released mathematics files, ledgers, checksums, and sibling experiments are unchanged.

This folder freezes a new 14B multi-mixture panel and a CPU power and falsification harness. The opened uniform-mixture curve stays outside the prospective score.

## Question

Can a frozen through-8B composition-transfer rule beat plug-in `(rho, H)` transfer and the starting-policy baseline on new non-uniform mixtures?

## Reproduce

```bash
cd experiments/mathematics/environment-utility/composition-transfer-prospective-panel
python -m pytest -q tests/test_prospective_panel.py
python run_prospective_panel.py
```

The runner is CPU-only. It reads released starting-policy probes, the frozen through-8B forecast, and fit-scale single-quadrant outcomes. Opened 14B single-cell seed trajectories calibrate `sigma_seed` and therefore influence the recommended design size `(K, S)`. Those trajectories never enter predictor fitting, standardizers, mixture coordinates, or frozen forecasts. The runner writes compact JSON and CSV files under [`results/`](results/). The protocol is in [`protocol.json`](protocol.json). The recorded rationale is in [`DECISION_RATIONALE.md`](DECISION_RATIONALE.md).

## Why a new panel is required

The composition-transfer diagnostic reported a 5.58-point released four-scale plug-in miss and a 6.31-point through-8B plug-in miss on the opened uniform mixture. The `(rho, H)` stress test reported that a four-quadrant panel has exact RMSE permutation floor `1/24 ≈ 0.0417` and exact top-1 regret floor `6/24 = 0.250`. The same study measured a 2.39-point mean absolute 14B two-seed difference and a 5.24-point maximum on the 12 single-quadrant points.

A later composition-transfer claim needs mixtures whose RL outcomes do not yet exist.

## Uniform-mixture sanity check

Reconstructing the opened uniform mixture from the released 14B starting-policy probes, using namespace `paper1-14b-uniform-allocation-v1` and 64 groups per quadrant, recovers `rho = 13.599945045310886` and `H = 0.4177218228709394`. Those values match [`../results/independent_candidate/uniform_prerl_measurement.json`](../results/independent_candidate/uniform_prerl_measurement.json). The reconstruction uses starting-policy probes only.

## Protocol amendment

Protocol version `v1.1-pre-rl` records that the powered primary evaluation panel is the 12-mixture library. M01-M06 remain the underpowered 6-mixture subset sensitivity if only six mixtures are run. The amendment is declared before any prospective RL runs exist.

## Underpowered 6-mixture subset

Each mixture uses 256 prompt groups. Counts are `(n_HL, n_HH, n_LH, n_LL)`. Prospective selection uses namespace `anarres-prospective-multi-mixture-panel-v1`. Coordinates are reconstructed from the pooled 14B starting-policy groups. Predicted utilities below are the 24-million-token values in percentage points. Full curves are in [`results/panel_design.csv`](results/panel_design.csv).

| Mixture | Profile | w_HL | w_HH | w_LH | w_LL | rho_mix | H_mix | Plug-in | Outcome avg | Coord avg | H-only | Start | Best cell |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M01 | HL-heavy | 0.625 | 0.125 | 0.125 | 0.125 | 16.25 | 0.606 | -0.10 | 1.13 | 0.14 | 0.34 | 0.00 | 2.64 |
| M02 | LL-heavy | 0.125 | 0.125 | 0.125 | 0.625 | 7.97 | 0.272 | -3.32 | -0.64 | -2.94 | -0.87 | 0.00 | 2.64 |
| M03 | HH corner | 0.125 | 0.625 | 0.125 | 0.125 | 21.03 | 0.585 | -1.80 | -0.30 | -1.56 | 0.26 | 0.00 | 2.64 |
| M04 | LH corner | 0.125 | 0.125 | 0.625 | 0.125 | 9.71 | 0.298 | -3.78 | -1.72 | -3.22 | -0.78 | 0.00 | 2.64 |
| M05 | High-mixed pair | 0.375 | 0.375 | 0.125 | 0.125 | 18.65 | 0.577 | -1.37 | 0.41 | -0.75 | 0.23 | 0.00 | 2.64 |
| M06 | Low-admissibility pair | 0.375 | 0.125 | 0.125 | 0.375 | 12.20 | 0.435 | -2.13 | 0.24 | -1.66 | -0.28 | 0.00 | 2.64 |

The through-8B joint law ranks HL as the best single quadrant. Every ranking rule that uses 24-million-token utility or HL weight selects M01 on this subset. Top-1 choice therefore has limited power to separate those ranking rules. Mixture-curve RMSE remains the primary endpoint.

On the underpowered `K = 6` subset, plug-in transfer and the component-weighted outcome average differ by 1.65-point predicted curve RMSE. On the powered `K = 12` library that separation is 1.76 points.

## Frozen 12-mixture library

The powered primary panel is M01-M12. M01-M06 use multiples of 32 prompt groups. M07-M08 use multiples of 32. M09-M12 use multiples of 16. Nested panels of size 4, 6, and 8 take the leading library entries.

| Mixture | Role | Profile | n_HL | n_HH | n_LH | n_LL |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M01 | underpowered_subset | HL-heavy | 160 | 32 | 32 | 32 |
| M02 | underpowered_subset | LL-heavy | 32 | 32 | 32 | 160 |
| M03 | underpowered_subset | HH corner-tilted | 32 | 160 | 32 | 32 |
| M04 | underpowered_subset | LH corner-tilted | 32 | 32 | 160 | 32 |
| M05 | underpowered_subset | high-mixed pair-heavy | 96 | 96 | 32 | 32 |
| M06 | underpowered_subset | low-admissibility pair-heavy | 96 | 32 | 32 | 96 |
| M07 | powered_library | low-mixed pair-heavy | 32 | 32 | 96 | 96 |
| M08 | powered_library | high-admissibility pair-heavy | 32 | 96 | 96 | 32 |
| M09 | powered_library | HL-LL contrast | 112 | 16 | 16 | 112 |
| M10 | powered_library | HH-LL contrast | 16 | 112 | 16 | 112 |
| M11 | powered_library | HL-LH contrast | 112 | 16 | 112 | 16 |
| M12 | powered_library | HL-HH tilt | 80 | 80 | 48 | 48 |

## Permutation floors

The RMSE permutation floor is `1/K!`. The top-1 regret permutation floor is `(K-1)!/K! = 1/K`. These floors answer different questions and stay separate in every table.

| K | Labelings | RMSE floor `1/K!` | Top-1 regret floor `1/K` |
| ---: | ---: | ---: | ---: |
| 4 | 24 | 0.0417 | 0.250 |
| 6 | 720 | 0.00139 | 0.167 |
| 8 | 40320 | 0.0000248 | 0.125 |
| 12 | 479001600 | 2.09e-9 | 0.0833 |

On every listed panel size, the top-1 regret floor stays above `alpha = 0.05`. Exact top-1 permutation tests cannot reject at that alpha.

## Power and minimum detectable effect

Seed noise is estimated from the released 14B two-seed single-cell trajectories. The sample seed standard deviation is 2.12 points. The two-seed mean standard error is 1.50 points. Monte Carlo uses 4,000 draws and seed `20261222`.

The independent unit is one frozen mixture. The RMSE test is a two-sided clustered Diebold-Mariano test. Each mixture contributes the mean squared-error difference across the three budgets. The critical value is the Student-t quantile with `df = K - 1` at `alpha = 0.05`. Type I error is calibrated on a genuine null: two distinct predictors sit 1.00 point on opposite sides of the planted truth, so both have the same true RMSE.

The headline table uses uncorrelated checkpoints (`rho_checkpoint = 0.0`). Sensitivity tables for `rho_checkpoint = 0.5` and the uninformative 4-cell residual-correlation average `0.032` are in [`results/power_mde.csv`](results/power_mde.csv). That average combines pairwise residual correlations `-0.03`, `-0.59`, and `+0.72` across four cells. An equicorrelated positive-correlation model cannot represent those negative pairwise correlations.

| K | S | RMSE MDE | RMSE power | RMSE MC SE | Type I | Top-1 regret MDE | Top-1 power | Top-1 MC SE | RMSE floor | Regret floor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 3.75 | 0.809 | 0.006 | 0.048 | 3.00 | 0.819 | 0.006 | 0.0417 | 0.250 |
| 4 | 3 | 3.00 | 0.803 | 0.006 | 0.050 | 2.50 | 0.825 | 0.006 | 0.0417 | 0.250 |
| 4 | 4 | 2.75 | 0.834 | 0.006 | 0.048 | 2.00 | 0.800 | 0.006 | 0.0417 | 0.250 |
| 6 | 2 | 2.50 | 0.804 | 0.006 | 0.051 | 3.50 | 0.834 | 0.006 | 0.00139 | 0.167 |
| 6 | 3 | 2.25 | 0.869 | 0.005 | 0.044 | 2.75 | 0.811 | 0.006 | 0.00139 | 0.167 |
| 6 | 4 | 2.00 | 0.884 | 0.005 | 0.052 | 2.50 | 0.840 | 0.006 | 0.00139 | 0.167 |
| 8 | 2 | 2.00 | 0.806 | 0.006 | 0.052 | 3.50 | 0.802 | 0.006 | 0.0000248 | 0.125 |
| 8 | 3 | 1.75 | 0.858 | 0.006 | 0.051 | 3.00 | 0.827 | 0.006 | 0.0000248 | 0.125 |
| 8 | 4 | 1.50 | 0.849 | 0.006 | 0.049 | 2.75 | 0.853 | 0.006 | 0.0000248 | 0.125 |
| 12 | 2 | 1.75 | 0.896 | 0.005 | 0.051 | 4.00 | 0.837 | 0.006 | 2.09e-9 | 0.0833 |
| 12 | 3 | 1.50 | 0.918 | 0.004 | 0.050 | 3.25 | 0.813 | 0.006 | 2.09e-9 | 0.0833 |
| 12 | 4 | 1.25 | 0.899 | 0.005 | 0.051 | 2.75 | 0.820 | 0.006 | 2.09e-9 | 0.0833 |

## Primary-pair power

The primary pair is plug-in transfer versus the component-weighted outcome average. Clustered power on the underpowered `K = 6` subset is 0.389 at `S = 2` and `rho = 0.0`, 0.500 at `S = 3` and `rho = 0.0`, and 0.313 at `S = 3` and `rho = 0.5`. None of the `K = 6` designs reaches 80 percent power.

| Design | rho = 0.0 power | rho = 0.5 power | 4-cell average power |
| --- | ---: | ---: | ---: |
| K=6, S=3 | 0.500 | 0.313 | 0.482 |
| K=8, S=4 | 0.869 | 0.630 | 0.867 |
| K=12, S=2 | 0.870 | 0.611 | 0.861 |
| K=12, S=3 | 0.967 | 0.776 | 0.956 |
| K=12, S=4 | 0.990 | 0.886 | 0.984 |

The 4,000-draw rerun leaves `K = 12`, `S = 3`, `rho = 0.5` at 0.776 power, below 80 percent. The cheapest design that reaches 80 percent power under both `rho = 0.0` and `rho = 0.5` is `K = 12`, `S = 4`. Exact pair-power rows are in [`results/primary_pair_power.csv`](results/primary_pair_power.csv).

## Go or no-go before any 14B mixture RL run

The underpowered `K = 6` subset does not reach 80 percent clustered power for the plug-in versus outcome-average pair at two, three, or four seeds. The `K = 6`, `S = 2` clustered RMSE MDE at `rho = 0.0` is 2.50 points.

**Recommendation:** launch the 12-mixture powered library with four seeds each, 48 RL runs, under the released 14B trainer, verifier, held-out panel, and 8, 16, and 24 million token budgets. A six-mixture launch does not meet the 80 percent power target for the primary pair. Do not treat top-1 regret as a primary rejection test.

The scorer dry-run recovers every planted primary winner, records signed bias and per-budget errors on the predicted-minus-observed convention, reports clustered DM statistics, passes plug-in on a plug-in receipt, and kills plug-in on an outcome-average receipt where another candidate wins.

## Frozen endpoints and kill gates

Primary endpoint: mixture-curve RMSE across the 12-mixture powered library and three budgets.

Secondary endpoints: top-1 allocation at 24 million tokens, mean allocation regret, signed bias predicted minus observed, per-budget mean error predicted minus observed, and the mixture-clustered Student-t Diebold-Mariano statistic with two-sided p-value.

Kill the composition-transfer claim if no primary candidate beats the starting-policy baseline on mixture-curve RMSE. Kill plug-in transfer if plug-in RMSE exceeds starting-policy RMSE. Treat a candidate as supported only if it beats both plug-in transfer and the starting-policy baseline on the primary RMSE endpoint.

## Limitations

The noise model uses Gaussian seed noise calibrated to the released 14B single-cell two-seed spread. Prospective mixture seed noise may differ. Power assumes the better predictor equals exact truth, which is a best-case calculation. Uncertainty in `sigma_seed` estimated from 12 points is not propagated. Checkpoint correlation changes power, and `rho = 0.5` is the conservative sensitivity. The 4-cell residual-correlation average is uninformative for an equicorrelated model. Plug-in transfer and the coordinate-average rule differ by 0.37 points on the 12-mixture library, below every reported RMSE MDE. Power numbers are Monte Carlo estimates with the recorded standard errors. This folder does not revise the released 14B forecast or the opened uniform-mixture record.

## Artifacts

- [`protocol.json`](protocol.json): frozen panel, library, predictors, endpoints, kill gates, and leakage rules
- [`results/panel_design.csv`](results/panel_design.csv): weights, reconstructed coordinates, and frozen curves
- [`results/frozen_forecasts.json`](results/frozen_forecasts.json): laws, sanity reconstruction, and frozen predictions
- [`results/power_mde.csv`](results/power_mde.csv): clustered `K × S × rho` MDE table
- [`results/primary_pair_power.csv`](results/primary_pair_power.csv): primary-pair power
- [`results/permutation_floors.csv`](results/permutation_floors.csv): separate RMSE and regret floors
- [`results/pairwise_distinguishability.csv`](results/pairwise_distinguishability.csv): predictor-pair separations
- [`results/scorer_dry_run.json`](results/scorer_dry_run.json): planted-winner and kill-gate checks
- [`results/go_no_go.json`](results/go_no_go.json): GPU budget recommendation
- [`results/panel_summary.json`](results/panel_summary.json): compact summary
