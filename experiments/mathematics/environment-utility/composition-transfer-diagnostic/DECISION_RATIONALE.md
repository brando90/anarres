# Decision rationale

**Status:** Recorded after the 14B uniform-mixture outcomes were already open. Evidence tier: exploratory retrospective.

## Why this experiment

Composition transfer is the open scientific boundary after the three fork pull requests already merged on `brando90/anarres`.

- Pull request 1 recorded Issue 122 Stage 1. The selected dark-matter joint power law produced 11.53-point uniform-mixture RMSE on [`../dark-matter-stage1/results/stage1_summary.json`](../dark-matter-stage1/results/stage1_summary.json). The released four-scale `(rho, H)` plug-in score on that same mixture is 5.58 points in [`../results/independent_candidate/audit.json`](../results/independent_candidate/audit.json).
- Pull request 2 audited cheaper prompt-group sampling of the same 14B allocation rule. That note left the uniform-mixture stress test unchanged.
- Pull request 3 drafted a Lean starting-policy protocol in a different domain.

The released mathematics ledger still records `composition-transfer-failed`. The coding-environment study also names composition transfer as the immediate boundary. Diagnosing the opened mixture miss is the highest-leverage CPU study that can run on released artifacts alone.

The benchmark numbers belong to named laws and files:

- 2.29-point held-out 14B single-cell RMSE is the through-8B law in [`../results/prospective/summary_scores.json`](../results/prospective/summary_scores.json) and [`../results/prospective/14b_final_frozen_forecast_score.json`](../results/prospective/14b_final_frozen_forecast_score.json).
- 5.58-point uniform-mixture RMSE is the released four-scale plug-in forecast in [`../results/independent_candidate/uniform_14b_forecast.json`](../results/independent_candidate/uniform_14b_forecast.json) and [`../results/independent_candidate/audit.json`](../results/independent_candidate/audit.json).
- 6.31-point uniform-mixture RMSE is the through-8B plug-in score computed in this diagnostic from [`../results/prospective/14b_final_frozen_forecast.json`](../results/prospective/14b_final_frozen_forecast.json).
- 11.53-point uniform-mixture RMSE is the dark-matter Stage 1 score in [`../dark-matter-stage1/results/stage1_summary.json`](../dark-matter-stage1/results/stage1_summary.json).

## Leakage scope of the two law panels

The released four-scale law was fit using 14B single-cell outcomes. The four-scale panel is therefore zero-leakage with respect to 14B mixture outcomes only.

The through-8B panel uses coefficients and standardizers from 1.7B, 4B, and 8B only. That panel is the strict zero-14B-outcome panel.

Aggregation itself uses 14B starting-policy probes. Those probes are pre-RL measurements.

## Why the aggregation rules were fixed before running this script

The uniform-mixture outcomes were already open. The rules, metrics, and budgets were fixed before running this script, after the 14B uniform-mixture outcomes were already open. That timing keeps the comparison reproducible. It does not make the ranking a prospective result.

No aggregation rule introduces a free parameter fitted on 14B mixture outcomes. Coordinate aggregations use arithmetic, geometric, harmonic, and minimum summaries of the four 14B starting-policy probes. The dispersion rule uses the chosen form `x / (1 + CV)`. The component-mean rule averages the four component predictions.

Because LL has both the minimum `rho` and the minimum `H` on this 14B panel, `min_dominated_coordinates` is identical to the LL component prediction.

Nine rules scored on two laws against one 3-point, 2-seed curve create a multiplicity and winner's-curse problem. The ranking remains descriptive and supplies no support for any rule.

Predictions are written to `results/frozen_predictions.json` before scoring. Unit tests check that through-8B reconstruction uses 1.7B, 4B, and 8B coordinates only.

## Why the results stay exploratory and retrospective

The single 14B uniform-mixture run is already opened. This folder diagnoses that opened curve. A new prospective claim requires later evidence. The released ledger, forecast, stress test, and checksums remain the authoritative composition-transfer record.

A later prospective claim requires a new frozen multi-mixture panel, with aggregation rules locked before those mixture outcomes are opened. The design sketch for that panel is in [`README.md`](README.md).
