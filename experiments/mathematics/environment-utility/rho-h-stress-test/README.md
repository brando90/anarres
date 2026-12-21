# `(rho, H)` Reviewer-2 stress test

**Status:** Retrospective exploratory CPU study. Released mathematics files, ledgers, and checksums outside this folder are unchanged.

This folder attacks the released `(rho, H)` law on the 32 OpenR1-Math RL trajectories: Qwen3 Base at 1.7B, 4B, 8B, and 14B, four quadrants `HH`, `HL`, `LH`, and `LL`, two seeds per cell.

The 14B outcomes were already open. Every score below is retrospective.

## Question

Does the released law survive leave-one-quadrant-out transfer, a short scale ladder, label-permutation nulls, and finite-sample probe noise?

## Reproduce

```bash
cd experiments/mathematics/environment-utility/rho-h-stress-test
python -m pytest -q tests/test_stress_test.py
python run_stress_test.py
```

The runner is CPU-only. It reads released study artifacts and writes compact JSON and CSV files under [`results/`](results/). The protocol is in [`protocol.json`](protocol.json). The recorded rationale is in [`DECISION_RATIONALE.md`](DECISION_RATIONALE.md).

## Released inputs

- Coordinates: [`../results/sensitivity/prerl_coordinate_table.csv`](../results/sensitivity/prerl_coordinate_table.csv)
- Stage-D probes: [`../data/prerl_measurements/`](../data/prerl_measurements/)
- 1.7B and 4B curves and checkpoint tokens: [`../results/g1/1p7b_4b_policy_summary.csv`](../results/g1/1p7b_4b_policy_summary.csv), [`../results/g1/1p7b_4b_curves.csv`](../results/g1/1p7b_4b_curves.csv), [`../results/mechanism/1p7b_4b_training_checkpoint_budgets.csv`](../results/mechanism/1p7b_4b_training_checkpoint_budgets.csv)
- 8B observed utilities: [`../results/prospective/8b_frozen_forecast_score.json`](../results/prospective/8b_frozen_forecast_score.json)
- Frozen through-8B law and 14B score: [`../results/prospective/14b_final_frozen_forecast.json`](../results/prospective/14b_final_frozen_forecast.json), [`../results/prospective/14b_final_frozen_forecast_score.json`](../results/prospective/14b_final_frozen_forecast_score.json)
- Released summary: [`../results/prospective/summary_scores.json`](../results/prospective/summary_scores.json)

Utility is the two-seed mean change in held-out pass@1, in percentage points, at 8, 16, and 24 million generated action tokens.

## Fit and held-out split

The compact release does not include the original fitter or 8B and 14B checkpoint-token tables. Refits in this folder use ordinary least squares on the released scoring grid. Fit scales and fit quadrants never include the held-out outcomes named by each test. Held-out starting-policy `(rho, H)` measurements are used only at prediction time.

The frozen through-8B forecast remains the released baseline. Applying those coefficients to the released 14B coordinates reproduces 2.2919-point RMSE, which rounds to the released 2.29-point score in [`../results/prospective/summary_scores.json`](../results/prospective/summary_scores.json). Compact-record through-8B OLS scores 2.27-point 14B RMSE. The largest absolute coefficient gap versus the frozen law is 0.0074. Standardizers reconstructed from the 12 fit-scale coordinates match the frozen standardizers.

## Leave-one-quadrant-out

Each fold fits the compact law on three quadrants at 1.7B, 4B, and 8B, then predicts the held-out quadrant at 14B. In-quadrant scale extrapolation fits all four quadrants on the same three scales and scores that same 14B quadrant. Values are percentage-point RMSE. Exact figures are in [`results/loqo_scores.csv`](results/loqo_scores.csv).

| Held-out quadrant | OOD quadrant RMSE | In-quadrant scale RMSE |
| --- | ---: | ---: |
| HH | 1.55 | 1.42 |
| HL | 0.93 | 1.81 |
| LH | 1.26 | 1.60 |
| LL | 5.40 | 3.57 |

Mean OOD RMSE is 2.29 points. Mean in-quadrant scale RMSE is 2.10 points. LL is the breakdown: holding LL out of the fit raises 14B LL RMSE from 3.57 to 5.40. HL and LH OOD folds score better than the in-quadrant scale fit on this opened 14B panel.

## Scale ladder

The short ladder fits on 1.7B and 4B only. The through-8B panel fits on 1.7B, 4B, and 8B. Naive baselines are the fit-scale mean utility at each budget, a starting-policy forecast of zero utility, a `rho`-only ablation, and an `H`-only ablation. Values are percentage-point RMSE. Exact figures are in [`results/scale_ladder.csv`](results/scale_ladder.csv).

| Panel | Model | RMSE |
| --- | --- | ---: |
| 1.7B+4B to 8B | (rho, H) | 2.16 |
| 1.7B+4B to 8B | rho only | 2.87 |
| 1.7B+4B to 8B | H only | 2.74 |
| 1.7B+4B to 8B | Scale-only mean | 1.79 |
| 1.7B+4B to 8B | Starting-policy zero utility | 1.75 |
| 1.7B+4B to 14B | (rho, H) | 1.81 |
| 1.7B+4B to 14B | rho only | 3.02 |
| 1.7B+4B to 14B | H only | 2.91 |
| 1.7B+4B to 14B | Scale-only mean | 2.33 |
| 1.7B+4B to 14B | Starting-policy zero utility | 2.34 |
| Through-8B to 14B | (rho, H) | 2.27 |
| Through-8B to 14B | rho only | 2.50 |
| Through-8B to 14B | H only | 2.50 |
| Through-8B to 14B | Scale-only mean | 2.40 |
| Through-8B to 14B | Starting-policy zero utility | 2.34 |

On the 8B held-out panel, both naive curve baselines beat `(rho, H)`, and `(rho, H)` wins 0 of 3 top-1 decisions. On 14B, `(rho, H)` beats the starting-policy baseline. The 1.7B+4B fit scores 1.81-point 14B RMSE, lower than the through-8B compact refit at 2.27. Adding 8B does not improve this retrospective 14B curve score.

`rho`-only ranking fails on 14B, with mean allocation regret 4.43 points. `H`-only ranking matches the joint law at 0.29-point mean regret and 2 of 3 best-cell wins. Ranking on this panel is carried mainly by `H`.

## Label-permutation nulls

The primary null permutes 14B quadrant labels of `(rho, H)` and applies the frozen through-8B law. The secondary null permutes labels within every scale, refits the compact through-8B law, and scores 14B. Both use seed `20261221` and 1,000 shuffles. The empirical p-value is `(1 + count of null statistics less than or equal to the observed statistic) / 1001`. Exact figures are in [`results/permutation_summary.csv`](results/permutation_summary.csv).

| Null panel | Observed RMSE | Null mean RMSE | RMSE p | Observed regret | Null mean regret | Regret p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen law | 2.29 | 3.17 | 0.133 | 0.29 | 2.76 | 0.245 |
| Compact refit | 2.27 | 2.61 | 0.168 | 0.29 | 2.73 | 0.247 |

Neither p-value is below 0.05. The observed 0.29-point regret is also the minimum regret on the null distribution, because several label assignments still select HL. On this opened 14B panel, curve RMSE and allocation regret are not distinguishable from a within-scale label shuffle at the conventional 0.05 threshold.

## Probe-noise injection

Each draw subsamples prompt groups from the released 14B Stage-D probes, recomputes leave-one-out `rho` and `H`, and applies the frozen through-8B law. If a subsample has non-positive admitted mass, the same shuffled sample expands until mass is positive. The Gaussian arm injects noise matched to the empirical subsample standard deviations. Draws: 400. Seed: `20261221`. Exact figures are in [`results/probe_noise.csv`](results/probe_noise.csv).

| Groups per cell | Subsample mean RMSE | Gaussian mean RMSE | Subsample mean top-1 | Gaussian mean top-1 |
| --- | ---: | ---: | ---: | ---: |
| 32 | 2.31 | 2.87 | 0.65 | 0.57 |
| 48 | 2.29 | 2.52 | 0.66 | 0.62 |
| 64 | 2.29 | 2.42 | 0.67 | 0.65 |
| 128 | 2.29 | 2.35 | 0.67 | 0.67 |
| 256 | 2.29 | 2.29 | 0.67 | 0.67 |

The full 256-group reconstruction matches the released 2.29-point RMSE and 0.67 top-1 accuracy. Realistic 32-group subsampling raises mean RMSE by 0.02 points and lowers mean top-1 accuracy by 0.02. Independent Gaussian noise matched to the 32-group standard deviations is harsher: mean RMSE 2.87 and mean top-1 accuracy 0.57.

## Verdict

The frozen law still reproduces the released 14B curve score, and a 32-group probe leaves that curve score nearly unchanged. The same law loses to naive 8B baselines, fails leave-one-quadrant-out transfer on LL, and does not clear a 0.05 label-permutation threshold on the opened 14B panel. Compact-record OLS also fails to recover the frozen coefficients from the released scoring grid alone.

## Scope

This study covers one dense model family, four controlled OpenR1-Math quadrants, and already opened outcomes. It does not revise the frozen 14B forecast, the uniform-mixture stress test, or the released ledger.

## Artifacts

- [`protocol.json`](protocol.json): splits, baselines, seeds, and leakage rules
- [`results/baseline_reproduction.json`](results/baseline_reproduction.json): frozen-law reconstruction
- [`results/loqo_scores.csv`](results/loqo_scores.csv): leave-one-quadrant-out scores
- [`results/scale_ladder.csv`](results/scale_ladder.csv): scale-ladder and baseline scores
- [`results/permutation_summary.csv`](results/permutation_summary.csv): permutation p-values
- [`results/probe_noise.csv`](results/probe_noise.csv): probe-noise scores
- [`results/stress_summary.json`](results/stress_summary.json): compact summary
