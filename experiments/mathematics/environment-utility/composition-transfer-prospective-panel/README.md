# Frozen prospective multi-mixture panel

**Status:** Declared before prospective RL runs exist. Released mathematics files, ledgers, checksums, and sibling experiments are unchanged.

This folder freezes a new 14B multi-mixture panel and a CPU power and falsification harness. The opened uniform-mixture curve stays outside the prospective score.

## Question

Can a frozen through-8B composition-transfer rule beat plug-in `(rho, H)` transfer and the starting-policy baseline on six new non-uniform mixtures?

## Reproduce

```bash
cd experiments/mathematics/environment-utility/composition-transfer-prospective-panel
python -m pytest -q tests/test_prospective_panel.py
python run_prospective_panel.py
```

The runner is CPU-only. It reads released starting-policy probes, the frozen through-8B forecast, fit-scale single-quadrant outcomes, and the released 14B single-cell seed trajectories used only for noise calibration. It writes compact JSON and CSV files under [`results/`](results/). The protocol is in [`protocol.json`](protocol.json). The recorded rationale is in [`DECISION_RATIONALE.md`](DECISION_RATIONALE.md).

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

Seed noise is estimated from the released 14B two-seed single-cell trajectories. The sample seed standard deviation is 2.12 points. The two-seed mean standard error is 1.50 points. Monte Carlo uses 800 draws and seed `20261222`. RMSE power uses a one-sided Diebold-Mariano test at `alpha = 0.05`. Exact figures, including Monte Carlo standard errors, are in [`results/power_mde.csv`](results/power_mde.csv).

| K | S | RMSE MDE | RMSE power | RMSE MC SE | Top-1 regret MDE | Top-1 power | Top-1 MC SE | RMSE floor | Regret floor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 2.25 | 0.809 | 0.014 | 3.00 | 0.820 | 0.014 | 0.0417 | 0.250 |
| 4 | 3 | 2.00 | 0.893 | 0.011 | 2.50 | 0.845 | 0.013 | 0.0417 | 0.250 |
| 4 | 4 | 1.75 | 0.869 | 0.012 | 2.00 | 0.818 | 0.014 | 0.0417 | 0.250 |
| 6 | 2 | 2.00 | 0.886 | 0.011 | 3.25 | 0.814 | 0.014 | 0.00139 | 0.167 |
| 6 | 3 | 1.50 | 0.824 | 0.013 | 2.75 | 0.809 | 0.014 | 0.00139 | 0.167 |
| 6 | 4 | 1.50 | 0.916 | 0.010 | 2.25 | 0.803 | 0.014 | 0.00139 | 0.167 |
| 8 | 2 | 1.75 | 0.908 | 0.010 | 3.50 | 0.808 | 0.014 | 0.0000248 | 0.125 |
| 8 | 3 | 1.50 | 0.911 | 0.010 | 3.00 | 0.848 | 0.013 | 0.0000248 | 0.125 |
| 8 | 4 | 1.25 | 0.888 | 0.011 | 2.75 | 0.874 | 0.012 | 0.0000248 | 0.125 |
| 12 | 2 | 1.50 | 0.906 | 0.010 | 4.00 | 0.810 | 0.014 | 2.09e-9 | 0.0833 |
| 12 | 3 | 1.25 | 0.916 | 0.010 | 3.25 | 0.823 | 0.014 | 2.09e-9 | 0.0833 |
| 12 | 4 | 1.00 | 0.883 | 0.011 | 2.75 | 0.806 | 0.014 | 2.09e-9 | 0.0833 |

## Go or no-go before any 14B mixture RL run

The primary pair is plug-in transfer versus the component-weighted outcome average, with 1.65-point predicted separation. The `K = 6`, `S = 2` RMSE MDE is 2.00 points, so two seeds leave that pair below 80 percent power. The `K = 6`, `S = 3` RMSE MDE is 1.50 points, which sits below 1.65 points.

**Recommendation:** launch the six primary mixtures with three seeds each, 18 RL runs, under the released 14B trainer, verifier, held-out panel, and 8, 16, and 24 million token budgets. Keep two-seed training as a recorded sensitivity. Do not treat top-1 regret as a primary rejection test on this panel.

The scorer dry-run recovers every planted primary winner and triggers the starting-policy kill gate on a zero-utility receipt.

## Frozen endpoints and kill gates

Primary endpoint: mixture-curve RMSE across the six primary mixtures and three budgets.

A candidate is supported only if it beats both plug-in transfer and the starting-policy baseline on that RMSE. The composition-transfer claim is killed if no primary candidate beats the starting-policy baseline.

## Limitations

The noise model uses independent Gaussian seed noise calibrated to the released 14B single-cell two-seed spread. Prospective mixture seed noise may differ. Plug-in transfer and the coordinate-average rule are closer than every reported RMSE MDE, so this panel is unlikely to separate that pair. All reported ranking rules select M01, so top-1 disagreement is a weak secondary contrast. The H-only and starting-policy curves are also close relative to two-seed noise. Power numbers are Monte Carlo estimates with the recorded standard errors. This folder does not revise the released 14B forecast or the opened uniform-mixture record.

## Artifacts

- [`protocol.json`](protocol.json): frozen panel, predictors, endpoints, kill gates, and leakage rules
- [`results/panel_design.csv`](results/panel_design.csv): weights, reconstructed coordinates, and frozen curves
- [`results/frozen_forecasts.json`](results/frozen_forecasts.json): laws, sanity reconstruction, and frozen predictions
- [`results/power_mde.csv`](results/power_mde.csv): `K × S` MDE table
- [`results/permutation_floors.csv`](results/permutation_floors.csv): separate RMSE and regret floors
- [`results/pairwise_distinguishability.csv`](results/pairwise_distinguishability.csv): predictor-pair separations
- [`results/scorer_dry_run.json`](results/scorer_dry_run.json): planted-winner and kill-gate checks
- [`results/go_no_go.json`](results/go_no_go.json): GPU budget recommendation
- [`results/panel_summary.json`](results/panel_summary.json): compact summary
