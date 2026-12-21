# Composition-transfer failure diagnostic

**Status:** Exploratory retrospective CPU study. Released mathematics files, ledgers, and checksums outside this folder are unchanged.

This study diagnoses the frozen 14B uniform-mixture miss. The `(rho, H)` predictor reaches 2.29-point held-out RMSE on the four 14B single-quadrant cells and 5.58-point RMSE on the uniform mixture. The diagnostic uses the released 32 single-cell trajectories, the 14B starting-policy probes, and the opened uniform-mixture curve.

## Question

Why does plug-in transfer of `(rho_mix, H_mix)` miss the opened 14B uniform-mixture curve, and do aggregation rules fixed before scoring reduce that miss?

## Reproduce

```bash
cd experiments/mathematics/environment-utility/composition-transfer-diagnostic
python -m unittest discover -s tests -p 'test_*.py'
python run_diagnostic.py
```

The runner is CPU-only and uses the Python standard library. It reads released study artifacts and writes compact JSON and CSV files under [`results/`](results/). The protocol is frozen in [`protocol.json`](protocol.json). The recorded rationale is in [`DECISION_RATIONALE.md`](DECISION_RATIONALE.md).

## Released artifacts inspected

- [`../results/independent_candidate/uniform_14b_forecast.json`](../results/independent_candidate/uniform_14b_forecast.json)
- [`../results/independent_candidate/14b_uniform_candidate_stress_test.csv`](../results/independent_candidate/14b_uniform_candidate_stress_test.csv)
- [`../results/independent_candidate/audit.json`](../results/independent_candidate/audit.json)
- 32 single-cell trajectories at 1.7B, 4B, 8B, and 14B, two seeds per cell
- `(rho, H)` coordinates in [`../results/sensitivity/prerl_coordinate_table.csv`](../results/sensitivity/prerl_coordinate_table.csv) and the uniform-mixture probe

The runner reproduces the released plug-in forecast exactly. Uniform-mixture RMSE is 5.582162949227 points, which rounds to the released 5.58-point score.

## Why the 5.58-point miss happens

The opened mixture curve rises. Two-seed mean utility is 1.36, 3.66, and 4.58 points at 8, 16, and 24 million generated action tokens. Held-out pass@1 is 0.5906, 0.6136, and 0.6228 against a 14B starting-policy pass@1 of 0.577.

The plug-in forecast falls. Predicted utility is -1.82, -2.20, and -2.42 points. Predicted pass@1 is 0.5588, 0.5550, and 0.5528. Signed bias, defined as mean predicted minus observed utility, is -5.35 points. Observed-minus-predicted error grows from 3.19 to 5.86 to 7.00 points. The observed 24-million-minus-8-million change is +3.22 points. The predicted change is -0.60 points. After removing signed bias, residual shape RMSE is 1.60 points. The miss is therefore a large under-prediction of a rising curve.

The mixture curve sits above the unweighted mean of the four 14B single-cell curves at every budget. Uniform minus that mean is +0.46, +2.83, and +4.45 points. At 24 million tokens the mixture also exceeds the best single-cell curve by 1.03 points. Relative to the four pure cells, the opened mixture shows complementary gain. The 5.58-point miss is a forecast failure on that rising mixture curve.

The four pure 14B cells occupy a high-`rho`/high-`H` or low-`rho`/low-`H` region. The measured mixture has `rho = 13.60` and `H = 0.418`, near the middle of both coordinates. The frozen law has a negative coefficient on standardized `log(rho)` and a positive coefficient on standardized `H`. On those mid-range mixture coordinates the plug-in ranking score is lower than every pure-cell score, including LH. The law therefore ranks the mixture last at every budget.

Averaging the four component predictions reduces RMSE from 5.58 to 3.35 points. The plug-in curve sits 1.55, 2.29, and 2.72 points below that component mean. Nonlinearity in `f_hat(rho, H)` accounts for part of the miss. The component mean still under-predicts the rising mixture curve by 3.16 points on average, so Jensen curvature is a partial account.

Seed-level uniform pass@1 at the three token budgets is absent from the compact release. The released seed record is the paired UNIFORM-minus-HL contrast: seed 9001 is +1.99, +2.84, and -2.12 points, and seed 9002 is -4.57, -1.57, and +4.19 points. Seed signs reverse across budgets, and the two-seed mean remains the scoring unit.

## Aggregation comparison

Every rule below was listed in `protocol.json` before scoring. Signed bias is mean predicted minus observed utility. Per-budget errors are observed minus predicted. Values are percentage points. Exact figures are in [`results/aggregation_comparison.csv`](results/aggregation_comparison.csv).

Released four-scale law, the same frozen coefficients that produced the 5.58-point baseline:

| Rule | RMSE | Signed bias | Error at 8M | Error at 16M | Error at 24M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean of component predictions | 3.35 | -3.16 | 1.63 | 3.57 | 4.28 |
| Min-dominated coordinates | 3.47 | -3.28 | 1.72 | 3.69 | 4.43 |
| 14B starting policy | 3.48 | -3.20 | 1.36 | 3.66 | 4.58 |
| 8B unweighted cell mean | 4.10 | -3.93 | 2.51 | 3.89 | 5.39 |
| Harmonic-mean coordinates | 4.84 | -4.62 | 2.67 | 5.09 | 6.09 |
| Arithmetic-mean coordinates | 4.96 | -4.74 | 2.76 | 5.22 | 6.25 |
| Geometric-mean coordinates | 5.13 | -4.90 | 2.87 | 5.39 | 6.45 |
| Plug-in mixture `(rho_mix, H_mix)` | 5.58 | -5.35 | 3.19 | 5.86 | 7.00 |
| CV-penalized mixture | 5.86 | -5.62 | 3.38 | 6.14 | 7.33 |

Through-8B law, with coefficients and standardizers frozen from 1.7B, 4B, and 8B only:

| Rule | RMSE | Signed bias | Error at 8M | Error at 16M | Error at 24M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14B starting policy | 3.48 | -3.20 | 1.36 | 3.66 | 4.58 |
| 8B unweighted cell mean | 4.10 | -3.93 | 2.51 | 3.89 | 5.39 |
| Mean of component predictions | 4.13 | -4.02 | 2.71 | 4.39 | 4.96 |
| Min-dominated coordinates | 4.55 | -4.43 | 3.00 | 4.82 | 5.47 |
| Arithmetic-mean coordinates | 5.67 | -5.52 | 3.77 | 5.97 | 6.83 |
| Harmonic-mean coordinates | 5.74 | -5.59 | 3.82 | 6.04 | 6.91 |
| Geometric-mean coordinates | 5.93 | -5.78 | 3.96 | 6.23 | 7.15 |
| Plug-in mixture `(rho_mix, H_mix)` | 6.31 | -6.14 | 4.21 | 6.62 | 7.60 |
| CV-penalized mixture | 6.73 | -6.56 | 4.51 | 7.05 | 8.11 |

On the released law, mean of component predictions is the lowest-RMSE aggregation rule. It remains close to the starting-policy baseline. On the through-8B law, the starting-policy baseline has the lowest RMSE, and plug-in mixture transfer is worse than the released 5.58-point score. Harmonic, geometric, arithmetic, and CV-penalized coordinate rules stay in the same under-prediction regime as plug-in transfer. No zero-tuning rule recovers the rising mixture curve.

## Next frozen prospective panel

A later claim needs a new multi-mixture panel whose rules are frozen before outcomes. The opened uniform-mixture run can remain a historical diagnostic.

1. Keep the 14B starting policy, trainer, verifier, held-out panel, two seeds, and the 8, 16, and 24 million token budgets fixed.
2. Freeze four mixture compositions before any new RL: equal 64/64/64/64 allocation, an HL-heavy allocation, a low-coverage-heavy allocation, and one independently assembled OpenR1-Math mixture outside the four-quadrant construction.
3. Measure `(rho, H)` on each mixture and on the four component cells under the 14B starting policy.
4. Freeze three forecasts for every mixture: plug-in `(rho_mix, H_mix)`, mean of component predictions, and the starting-policy baseline.
5. Train two seeds per mixture, then score curve RMSE, signed bias, and budget-shape error.
6. Treat a rule as supported only if it beats both plug-in transfer and the starting-policy baseline on the new mixtures.

The primary endpoint is mixture-curve RMSE. Allocation among mixtures is a secondary endpoint. The already opened uniform-mixture curve stays outside that prospective score.

## Scope

This diagnostic covers one opened 14B uniform mixture, four controlled OpenR1-Math cells, and one frozen `(rho, H)` law. The released composition-transfer failure remains the authoritative record. A new composition-transfer claim requires a later frozen panel.

## Artifacts

- [`protocol.json`](protocol.json): aggregation rules, metrics, and leakage boundaries
- [`results/frozen_predictions.json`](results/frozen_predictions.json): forecasts written before scoring
- [`results/error_decomposition.json`](results/error_decomposition.json): observed versus predicted curve, cell-envelope comparison, and seed contrasts
- [`results/aggregation_comparison.json`](results/aggregation_comparison.json): RMSE, signed bias, and per-budget errors
- [`results/diagnostic_summary.json`](results/diagnostic_summary.json): compact scores
- [`results/trajectory_inventory.json`](results/trajectory_inventory.json): 32 single-cell trajectory counts
