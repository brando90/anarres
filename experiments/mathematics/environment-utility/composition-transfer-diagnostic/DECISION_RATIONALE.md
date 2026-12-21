# Decision rationale

**Status:** Recorded before diagnostic scoring. Evidence tier: exploratory retrospective.

## Why this experiment

Composition transfer is the open scientific boundary after the three fork pull requests already merged on `brando90/anarres`.

- Pull request 1 recorded Issue 122 Stage 1. Dark-matter power laws missed the held-out 14B comparison and produced 11.53-point uniform-mixture RMSE, against 5.58 points for the frozen `(rho, H)` predictor.
- Pull request 2 audited cheaper prompt-group sampling of the same 14B allocation rule. That note left the uniform-mixture stress test unchanged.
- Pull request 3 drafted a Lean starting-policy protocol in a different domain.

The released mathematics ledger still records `composition-transfer-failed`. The coding-environment study also names composition transfer as the immediate boundary. On the 32 released Qwen3 Base math trajectories, `(rho, H)` reaches 2.29-point held-out 14B RMSE on single-quadrant cells and 5.58-point RMSE on the frozen uniform-mixture curve. Diagnosing that miss is the highest-leverage CPU study that can run on released artifacts alone.

## Why the aggregation rules were fixed before scoring

The uniform-mixture outcomes are already open. Any rule chosen after inspecting those outcomes would be a retrospective fit. The protocol therefore lists every aggregation rule, metric, and budget before the runner scores the opened curve.

The released plug-in baseline is reproduced from the frozen four-scale law and the measured mixture coordinates `(rho_mix, H_mix)`. That law used 14B single-cell scores and excluded uniform-mixture RL. Alternative rules reuse the same frozen coefficients. A second panel applies the through-8B law, whose coefficients and standardizers come from the 1.7B, 4B, and 8B single cells only.

No aggregation rule introduces a free parameter fitted on 14B mixture outcomes. Coordinate aggregations use arithmetic, geometric, harmonic, and minimum summaries of the four 14B starting-policy probes. The dispersion rule shrinks the measured mixture coordinates by the component coefficients of variation. The Jensen test averages the four component predictions. Reference baselines use the 8B unweighted cell mean and the 14B starting policy.

Predictions are written to `results/frozen_predictions.json` before scoring. Unit tests check that fit-scale coordinates exclude 14B and the uniform mixture.

## Why the results stay exploratory and retrospective

The single 14B uniform-mixture run is already opened. This folder diagnoses that opened curve. A new prospective claim requires later evidence. The released ledger, forecast, stress test, and checksums remain the authoritative composition-transfer record.

A later prospective claim requires a new frozen multi-mixture panel, with aggregation rules locked before those mixture outcomes are opened. The design sketch for that panel is in [`README.md`](README.md).
