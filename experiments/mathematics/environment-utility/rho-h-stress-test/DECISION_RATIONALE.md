# Decision rationale

**Status:** Recorded after the 14B single-cell outcomes were already open. Evidence tier: exploratory retrospective.

## Why this experiment

The released mathematics record reports a frozen through-8B `(rho, H)` forecast with 2.29-point held-out 14B RMSE in [`../results/prospective/summary_scores.json`](../results/prospective/summary_scores.json). Later isolated studies already recorded a uniform-mixture transfer miss and a dark-matter Stage 1 comparison. The remaining Reviewer-2 question is whether the single-cell `(rho, H)` law itself survives harder retrospective checks on the same 32 trajectories.

This folder keeps that attack inside one isolated directory. Released study files, ledgers, and checksums stay unchanged.

## Why the compact-record fitter is declared separately

The frozen forecast supplies coefficients, standardizers, and 14B predictions. The compact release does not supply the original fitting program or 8B and 14B checkpoint-token tables. A through-8B ordinary-least-squares refit on the released 8, 16, and 24 million-token grid recovers the frozen standardizers and a nearby 14B RMSE, and it does not recover the frozen coefficients. The largest absolute coefficient gap is 0.0074.

All leave-one-quadrant-out, scale-ladder, ablation, and compact-refit permutation scores therefore belong to the declared compact-record fitter. The released 2.29-point score remains the frozen-law baseline.

## Why the four tests were fixed before running this script

The 14B outcomes were already open. The splits, baselines, seeds, group counts, and metrics were fixed in [`protocol.json`](protocol.json) before running this script. That timing keeps the comparison reproducible. It does not make any ranking a prospective result.

Leave-one-quadrant-out asks whether the law can score a quadrant that never entered the fit. The scale ladder asks whether 1.7B and 4B alone can predict 8B and 14B, and whether `(rho, H)` beats scale-only, starting-policy, `rho`-only, and `H`-only baselines. The permutation null asks whether the opened 14B RMSE and regret are unusual after the quadrant labels of `(rho, H)` are shuffled. Probe noise asks whether finite-sample `(rho, H)` estimates change 14B curve error and top-1 selection.

## Why the verdict stays retrospective

The frozen law still reproduces 2.2919-point 14B RMSE. Several attacks weaken the broader claim.

- Holding LL out of the fit raises 14B LL RMSE from 3.57 to 5.40 points.
- On held-out 8B, the starting-policy zero-utility baseline scores 1.75-point RMSE, and `(rho, H)` wins 0 of 3 top-1 decisions.
- Frozen-law permutation p-values are 0.133 for RMSE and 0.245 for allocation regret.
- `H`-only ranking matches the joint-law 14B regret, while `rho`-only ranking does not.

A later prospective claim needs a new frozen panel. The released 14B forecast, ledger, and checksums remain the authoritative single-cell record.
