# `(rho, H)` Reviewer-2 stress test

**Status:** Retrospective exploratory CPU study. Released mathematics files, ledgers, and checksums outside this folder are unchanged.

This folder attacks the released `(rho, H)` law on the 32 OpenR1-Math RL trajectories: Qwen3 Base at 1.7B, 4B, 8B, and 14B, four quadrants `HH`, `HL`, `LH`, and `LL`, two seeds per cell.

The 14B outcomes were already open. Every score below is retrospective.

## Question

Does the released law survive leave-one-quadrant-out transfer, a short scale ladder, label-permutation nulls, and finite-sample probe noise?

## Reproduce

```bash
cd experiments/mathematics/environment-utility/rho-h-stress-test
python -m pytest -q tests/test_rho_h_stress_test.py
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

`budget_reference_tokens = 14366510` is taken from the frozen through-8B forecast. That constant was tuned on data through 8B across all quadrants, so it mildly touches the short ladder to 8B and the leave-one-quadrant-out folds.

Starting-policy pass@1, computed as `mean_pass_at_1 - delta_from_pi0`, is constant across checkpoints at every scale. Two 1.7B seed trajectories clamp at the 24-million-token budget because that budget lies above the last checkpoint: HH seed 9002 ends at 23,567,382 tokens, and LH seed 9001 ends at 19,686,634 tokens. No 4B budget clamps. The audit is in [`results/data_prep_audit.json`](results/data_prep_audit.json).

The frozen through-8B forecast remains the released baseline. Applying those coefficients to the released 14B coordinates reproduces 2.2919-point RMSE, which rounds to the released 2.29-point score in [`../results/prospective/summary_scores.json`](../results/prospective/summary_scores.json). Compact-record through-8B OLS scores 2.27-point 14B RMSE. The largest absolute coefficient gap versus the frozen law is 0.0074. Standardizers reconstructed from the 12 fit-scale coordinates match the frozen standardizers.

## Leave-one-quadrant-out

Each fold fits the compact law on three quadrants at 1.7B, 4B, and 8B, then predicts the held-out quadrant at 14B. In-quadrant scale extrapolation fits all four quadrants on the same three scales and scores that same 14B quadrant. The headline LOQO score is the pooled 12-point RMSE across the four held-out folds. Exact figures are in [`results/loqo_scores.csv`](results/loqo_scores.csv) and [`results/loqo.json`](results/loqo.json).

| Held-out quadrant | OOD quadrant RMSE | In-quadrant scale RMSE |
| --- | ---: | ---: |
| HH | 1.55 | 1.42 |
| HL | 0.93 | 1.81 |
| LH | 1.26 | 1.60 |
| LL | 5.40 | 3.57 |

Pooled 12-point OOD RMSE is 2.92 points. Pooled 12-point in-quadrant scale RMSE is 2.27 points. The mean of per-quadrant 3-point RMSEs is 2.29 points for OOD folds and 2.10 points for in-quadrant scale folds. LL is the weak fold: holding LL out of the fit raises 14B LL RMSE from 3.57 to 5.40. These 3-point fold scores use two seeds and three correlated budgets.

## Scale ladder

The short ladder fits on 1.7B and 4B only. The through-8B panel fits on 1.7B, 4B, and 8B. Naive baselines are the fit-scale mean utility at each budget, a starting-policy forecast of zero utility, a `rho`-only ablation, an `H`-only ablation, and an always-HL ranking rule. Values are percentage points. Exact figures are in [`results/scale_ladder.csv`](results/scale_ladder.csv).

| Panel | Model | RMSE | Mean regret | Top-1 |
| --- | --- | ---: | ---: | ---: |
| 1.7B+4B to 8B | (rho, H) | 2.16 | 0.63 | 0.00 |
| 1.7B+4B to 8B | rho only | 2.87 | 0.70 | 0.67 |
| 1.7B+4B to 8B | H only | 2.74 | 0.63 | 0.00 |
| 1.7B+4B to 8B | Scale-only mean | 1.79 |  |  |
| 1.7B+4B to 8B | Starting-policy zero utility | 1.75 |  |  |
| 1.7B+4B to 8B | Always HL | 1.79 | 0.63 | 0.00 |
| 1.7B+4B to 14B | (rho, H) | 1.81 | 0.29 | 0.67 |
| 1.7B+4B to 14B | rho only | 3.02 | 4.43 | 0.00 |
| 1.7B+4B to 14B | H only | 2.91 | 0.29 | 0.67 |
| 1.7B+4B to 14B | Scale-only mean | 2.33 |  |  |
| 1.7B+4B to 14B | Starting-policy zero utility | 2.34 |  |  |
| 1.7B+4B to 14B | Always HL | 2.06 | 0.29 | 0.67 |
| Through-8B to 14B | (rho, H) | 2.27 | 0.29 | 0.67 |
| Through-8B to 14B | rho only | 2.50 | 4.43 | 0.00 |
| Through-8B to 14B | H only | 2.50 | 0.29 | 0.67 |
| Through-8B to 14B | Scale-only mean | 2.40 |  |  |
| Through-8B to 14B | Starting-policy zero utility | 2.34 |  |  |
| Through-8B to 14B | Always HL | 2.06 | 0.29 | 0.67 |

Each curve score uses 12 correlated cell-by-budget points from two seeds. Across those 12 points, the mean absolute seed-to-seed utility difference is 2.39 points and the maximum is 5.24 points. Frozen-law seed RMSE is 2.26 on seed 9001 and 3.11 on seed 9002. Starting-policy seed RMSE is 2.66 on seed 9001 and 2.86 on seed 9002. The two-seed mean compact through-8B RMSE is 2.27 and the two-seed mean starting-policy RMSE is 2.34. That 0.07-point difference is smaller than the observed seed spread. Exact figures are in [`results/seed_spread.json`](results/seed_spread.json).

On held-out 8B, the starting-policy zero-utility RMSE is 1.75 and the `(rho, H)` RMSE is 2.16, and `(rho, H)` selects the observed best cell at 0 of 3 budgets. The 1.7B+4B fit scores 1.81-point 14B RMSE. The through-8B compact refit scores 2.27.

Always-HL is a trivial constant-decision baseline. It always selects HL. Its regret depends only on that fixed choice: 0.63 points on 8B and 0.29 points on 14B. The 2.06-point always-HL 14B curve RMSE comes from the dummy scoring convention that assigns `+1` percentage point to HL and `0` to the other quadrants. That dummy RMSE is a ranking artifact. The informative always-HL number is the regret.

`rho`-only 14B ranking regret is 4.43 points. `H`-only 14B ranking regret is 0.29 points, with top-1 accuracy 0.67. On this panel the ranking statistic is carried mainly by `H`, and always-HL already attains the same 14B regret.

## Label-permutation nulls

The primary null enumerates all `4! = 24` labelings of 14B `(rho, H)` and applies the frozen through-8B law. The exact p-value is the share of those 24 statistics that are less than or equal to the observed statistic. RMSE takes 24 distinct values, so the minimum attainable exact RMSE p-value is `1/24 ≈ 0.0417`. Regret takes 4 distinct values, each appearing 6 times, so the minimum attainable exact regret p-value on this panel is `6/24 = 0.250`. This is an underpowered 4-quadrant test. The secondary null permutes labels within every scale, refits the compact through-8B law, and scores 14B with seed `20261221` and 1,000 Monte Carlo shuffles. Exact figures are in [`results/permutation_summary.csv`](results/permutation_summary.csv).

| Null panel | Observed RMSE | Null mean RMSE | RMSE p | Observed regret | Null mean regret | Regret p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen law | 2.29 | 3.15 | 0.125 | 0.29 | 2.72 | 0.250 |
| Compact refit | 2.27 | 2.61 | 0.168 | 0.29 | 2.73 | 0.247 |

The frozen-law exact RMSE p-value is 0.125, which is 3 of 24 labelings, above the RMSE floor of 0.0417. The frozen-law exact regret p-value is 0.250, which is 6 of 24 labelings and sits on the regret floor of 0.250. The observed 0.29-point regret is already the minimum regret in the 24-labeling null. Always-HL already attains that same regret.

## Probe-noise injection

Each draw uses 32, 48, 64, 128, or 256 prompt groups from the released 14B Stage-D probes, recomputes leave-one-out `rho` and `H`, and applies the frozen through-8B law. Primary draws sample without replacement from 256 groups. Invalid draws are rejected and redrawn at the exact requested group size and sampling mode. The finite-population factor `sqrt((256-n)/(256-1))` is reported for each size. A with-replacement bootstrap arm and a Gaussian arm matched to the empirical subsample standard deviations are also scored. Draws: 400. Seed: `20261221`. Monte Carlo standard errors and rejection counts are in [`results/probe_noise.csv`](results/probe_noise.csv).

| Groups per cell | Subsample mean RMSE | Subsample RMSE SE | Bootstrap mean RMSE | Gaussian mean RMSE | Subsample mean top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 2.31 | 0.01 | 2.32 | 2.87 | 0.64 |
| 48 | 2.26 | 0.01 | 2.28 | 2.52 | 0.66 |
| 64 | 2.28 | 0.01 | 2.27 | 2.43 | 0.67 |
| 128 | 2.28 | 0.01 | 2.31 | 2.35 | 0.67 |
| 256 | 2.29 | 0.00 | 2.29 | 2.29 | 0.67 |

The full 256-group reconstruction matches the released 2.29-point RMSE and 0.67 top-1 accuracy. A 32-of-256-group without-replacement probe has mean RMSE 2.31 with Monte Carlo SE 0.01. That arm rejected 1 invalid cell sample and redrew it. The with-replacement bootstrap rejected 3 invalid cell samples across the five group sizes, all at 32 groups. No draw changed group size or sampling mode. Independent Gaussian noise matched to the 32-group standard deviations has mean RMSE 2.87 and mean top-1 accuracy 0.57.

## Verdict

The frozen law still reproduces the released 14B curve score. A 32-of-256-group probe leaves that curve score nearly unchanged. On this opened panel, pooled leave-one-quadrant-out RMSE is 2.92 points, always-HL matches 14B regret, the 8B short ladder has higher RMSE than the starting-policy baseline, and the exact 24-labeling regret p-value sits on its 0.250 floor. Compact-record OLS also does not recover the frozen coefficients from the released scoring grid alone.

## Scope

This study covers one dense model family, four controlled OpenR1-Math quadrants, and already opened outcomes. It does not revise the frozen 14B forecast, the uniform-mixture stress test, or the released ledger.

## Artifacts

- [`protocol.json`](protocol.json): splits, baselines, seeds, and leakage rules
- [`results/data_prep_audit.json`](results/data_prep_audit.json): starting-policy constancy, budget-reference check, and clamp audit
- [`results/seed_spread.json`](results/seed_spread.json): 14B two-seed utility spread and seed-level RMSE
- [`results/baseline_reproduction.json`](results/baseline_reproduction.json): frozen-law reconstruction
- [`results/loqo_scores.csv`](results/loqo_scores.csv): leave-one-quadrant-out scores
- [`results/scale_ladder.csv`](results/scale_ladder.csv): scale-ladder and baseline scores
- [`results/permutation_summary.csv`](results/permutation_summary.csv): permutation p-values
- [`results/probe_noise.csv`](results/probe_noise.csv): probe-noise scores
- [`results/stress_summary.json`](results/stress_summary.json): compact summary
