# Frozen prospective multi-mixture panel

**Status:** Declared before prospective RL runs exist. Released mathematics files, ledgers, checksums, and sibling experiments are unchanged.

This folder freezes a new 14B multi-mixture panel and a CPU power and falsification harness. The opened uniform-mixture curve stays outside the prospective score.

## Question

Can a frozen through-8B composition-transfer rule beat plug-in `(rho, H)` transfer and the starting-policy baseline on new non-uniform mixtures?

## Reproduce

```bash
cd experiments/mathematics/environment-utility/composition-transfer-prospective-panel
python -m pytest -q tests/test_prospective_panel.py
python run_prospective_panel.py
```

The runner is CPU-only. It reads released starting-policy probes, the frozen through-8B forecast, and fit-scale single-quadrant outcomes. Released 14B single-cell seed trajectories are used only for noise calibration. It writes compact JSON and CSV files under [`results/`](results/). The protocol is in [`protocol.json`](protocol.json). The recorded rationale is in [`DECISION_RATIONALE.md`](DECISION_RATIONALE.md).

## Why a new panel is required

The composition-transfer diagnostic reported a 5.58-point released four-scale plug-in miss and a 6.31-point through-8B plug-in miss on the opened uniform mixture. The `(rho, H)` stress test reported that a four-quadrant panel has exact RMSE permutation floor `1/24 ≈ 0.0417` and exact top-1 regret floor `6/24 = 0.250`. The same study measured a 2.39-point mean absolute 14B two-seed difference and a 5.24-point maximum on the 12 single-quadrant points.

A later composition-transfer claim needs mixtures whose RL outcomes do not yet exist.

## Uniform-mixture sanity check

Reconstructing the opened uniform mixture from the released 14B starting-policy probes, using namespace `paper1-14b-uniform-allocation-v1` and 64 groups per quadrant, recovers `rho = 13.599945045310886` and `H = 0.4177218228709394`. Those values match [`../results/independent_candidate/uniform_prerl_measurement.json`](../results/independent_candidate/uniform_prerl_measurement.json). The reconstruction uses starting-policy probes only.

## Frozen primary panel

Each mixture uses 256 prompt groups. Counts are `(n_HL, n_HH, n_LH, n_LL)`. Prospective selection uses namespace `anarres-prospective-multi-mixture-panel-v1`. Coordinates are reconstructed from the pooled 14B starting-policy groups. Predicted utilities below are the 24-million-token values in percentage points. Full curves are in [`results/panel_design.csv`](results/panel_design.csv).

| Mixture | Profile | w_HL | w_HH | w_LH | w_LL | rho_mix | H_mix | Plug-in | Outcome avg | Coord avg | H-only | Start | Best cell |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M01 | HL-heavy | 0.625 | 0.125 | 0.125 | 0.125 | 16.25 | 0.606 | -0.10 | 1.13 | 0.14 | 0.34 | 0.00 | 2.64 |
| M02 | LL-heavy | 0.125 | 0.125 | 0.125 | 0.625 | 7.97 | 0.272 | -3.32 | -0.64 | -2.94 | -0.87 | 0.00 | 2.64 |
| M03 | HH corner | 0.125 | 0.625 | 0.125 | 0.125 | 21.03 | 0.585 | -1.80 | -0.30 | -1.56 | 0.26 | 0.00 | 2.64 |
| M04 | LH corner | 0.125 | 0.125 | 0.625 | 0.125 | 9.71 | 0.298 | -3.78 | -1.72 | -3.22 | -0.78 | 0.00 | 2.64 |
| M05 | High-mixed pair | 0.375 | 0.375 | 0.125 | 0.125 | 18.65 | 0.577 | -1.37 | 0.41 | -0.75 | 0.23 | 0.00 | 2.64 |
| M06 | Low-admissibility pair | 0.375 | 0.125 | 0.125 | 0.375 | 12.20 | 0.435 | -2.13 | 0.24 | -1.66 | -0.28 | 0.00 | 2.64 |

The through-8B joint law ranks HL as the best single quadrant. Every ranking rule that uses 24-million-token utility or HL weight selects M01 on this panel. Top-1 choice therefore has limited power to separate those ranking rules. Mixture-curve RMSE remains the primary endpoint.

Plug-in transfer and the component-weighted outcome average differ by 1.65-point predicted curve RMSE. Plug-in transfer and the component-weighted coordinate average differ by 0.37 points.

## Frozen 12-mixture library

Primary mixtures M01-M06 use multiples of 32 prompt groups. Sensitivity mixtures M07-M08 use multiples of 32. Sensitivity mixtures M09-M12 use multiples of 16. Nested panels of size 4, 8, and 12 take the leading library entries.

| Mixture | Role | Profile | n_HL | n_HH | n_LH | n_LL |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M01 | primary | HL-heavy | 160 | 32 | 32 | 32 |
| M02 | primary | LL-heavy | 32 | 32 | 32 | 160 |
| M03 | primary | HH corner-tilted | 32 | 160 | 32 | 32 |
| M04 | primary | LH corner-tilted | 32 | 32 | 160 | 32 |
| M05 | primary | high-mixed pair-heavy | 96 | 96 | 32 | 32 |
| M06 | primary | low-admissibility pair-heavy | 96 | 32 | 32 | 96 |
| M07 | sensitivity | low-mixed pair-heavy | 32 | 32 | 96 | 96 |
| M08 | sensitivity | high-admissibility pair-heavy | 32 | 96 | 96 | 32 |
| M09 | sensitivity | HL-LL contrast | 112 | 16 | 16 | 112 |
| M10 | sensitivity | HH-LL contrast | 16 | 112 | 16 | 112 |
| M11 | sensitivity | HL-LH contrast | 112 | 16 | 112 | 16 |
| M12 | sensitivity | HL-HH tilt | 80 | 80 | 48 | 48 |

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

Seed noise is estimated from the released 14B two-seed single-cell trajectories. The sample seed standard deviation is 2.12 points. The two-seed mean standard error is 1.50 points. Monte Carlo uses 800 draws and seed `20261222`.

The independent unit is one frozen mixture. The RMSE test is a two-sided clustered Diebold-Mariano test. Each mixture contributes the mean squared-error difference across the three budgets. The critical value is the Student-t quantile with `df = K - 1` at `alpha = 0.05`. Type I error is calibrated on a genuine null: two distinct predictors sit 1.00 point on opposite sides of the planted truth, so both have the same true RMSE.

The headline table uses uncorrelated checkpoints (`rho_checkpoint = 0.0`). Sensitivity tables for `rho_checkpoint = 0.5` and the empirical residual correlation `0.032` are in [`results/power_mde.csv`](results/power_mde.csv).

| K | S | RMSE MDE | RMSE power | RMSE MC SE | Type I | Top-1 regret MDE | Top-1 power | Top-1 MC SE | RMSE floor | Regret floor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 3.75 | 0.831 | 0.013 | 0.058 | 3.00 | 0.840 | 0.013 | 0.0417 | 0.250 |
| 4 | 3 | 3.00 | 0.805 | 0.014 | 0.053 | 2.25 | 0.808 | 0.014 | 0.0417 | 0.250 |
| 4 | 4 | 2.50 | 0.801 | 0.014 | 0.046 | 2.00 | 0.811 | 0.014 | 0.0417 | 0.250 |
| 6 | 2 | 2.50 | 0.805 | 0.014 | 0.066 | 3.25 | 0.809 | 0.014 | 0.00139 | 0.167 |
| 6 | 3 | 2.00 | 0.801 | 0.014 | 0.059 | 2.75 | 0.821 | 0.014 | 0.00139 | 0.167 |
| 6 | 4 | 1.75 | 0.805 | 0.014 | 0.053 | 2.25 | 0.804 | 0.014 | 0.00139 | 0.167 |
| 8 | 2 | 2.25 | 0.886 | 0.011 | 0.058 | 3.75 | 0.823 | 0.014 | 0.0000248 | 0.125 |
| 8 | 3 | 1.75 | 0.861 | 0.012 | 0.043 | 3.00 | 0.833 | 0.013 | 0.0000248 | 0.125 |
| 8 | 4 | 1.50 | 0.834 | 0.013 | 0.030 | 2.75 | 0.853 | 0.013 | 0.0000248 | 0.125 |
| 12 | 2 | 1.50 | 0.800 | 0.014 | 0.064 | 4.25 | 0.878 | 0.012 | 2.09e-9 | 0.0833 |
| 12 | 3 | 1.50 | 0.911 | 0.010 | 0.050 | 3.25 | 0.818 | 0.014 | 2.09e-9 | 0.0833 |
| 12 | 4 | 1.25 | 0.899 | 0.011 | 0.050 | 2.75 | 0.810 | 0.014 | 2.09e-9 | 0.0833 |

## Primary-pair power

The primary pair is plug-in transfer versus the component-weighted outcome average. On the `K = 6` panel that separation is 1.65 points. Clustered power for that pair is 0.398 at `K = 6`, `S = 2`, `rho = 0.0`, 0.511 at `K = 6`, `S = 3`, `rho = 0.0`, and 0.290 at `K = 6`, `S = 3`, `rho = 0.5`. None of the `K = 6` designs reaches 80 percent power.

| Design | rho = 0.0 power | rho = 0.5 power | Empirical rho power |
| --- | ---: | ---: | ---: |
| K=6, S=3 | 0.511 | 0.290 | 0.493 |
| K=8, S=4 | 0.859 | 0.618 | 0.855 |
| K=12, S=2 | 0.878 | 0.606 | 0.841 |
| K=12, S=4 | 0.990 | 0.885 | 0.988 |

The cheapest design that reaches 80 percent power under both `rho = 0.0` and `rho = 0.5` is `K = 12`, `S = 4`. Exact pair-power rows are in [`results/primary_pair_power.csv`](results/primary_pair_power.csv).

## Go or no-go before any 14B mixture RL run

The primary `K = 6` panel does not reach 80 percent clustered power for the 1.65-point plug-in versus outcome-average pair at two, three, or four seeds. The `K = 6`, `S = 2` clustered RMSE MDE at `rho = 0.0` is 2.50 points.

**Recommendation:** if the 12-mixture library is authorized, launch those 12 mixtures with four seeds each, 48 RL runs, under the released 14B trainer, verifier, held-out panel, and 8, 16, and 24 million token budgets. A six-mixture launch does not meet the 80 percent power target for the primary pair. Do not treat top-1 regret as a primary rejection test.

The scorer dry-run recovers every planted primary winner, records signed bias and per-budget errors, passes plug-in on a plug-in receipt, and kills plug-in on an outcome-average receipt where another candidate wins.

## Frozen endpoints and kill gates

Primary endpoint: mixture-curve RMSE across the scored mixtures and three budgets.

Secondary endpoints: top-1 allocation at 24 million tokens, mean allocation regret, signed bias, and per-budget error.

A candidate is supported only if it beats both plug-in transfer and the starting-policy baseline on the primary RMSE. Plug-in transfer is killed if its RMSE exceeds the starting-policy RMSE. The composition-transfer claim is killed if no primary candidate beats the starting-policy baseline.

## Limitations

The noise model uses Gaussian seed noise calibrated to the released 14B single-cell two-seed spread. Prospective mixture seed noise may differ. Checkpoint correlation changes power, and `rho = 0.5` is the conservative sensitivity. Plug-in transfer and the coordinate-average rule differ by 0.37 points, below every reported RMSE MDE. All reported ranking rules select M01 on the primary panel. Power numbers are Monte Carlo estimates with the recorded standard errors. This folder does not revise the released 14B forecast or the opened uniform-mixture record.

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
