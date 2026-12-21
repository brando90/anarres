# Decision rationale

**Status:** Recorded after the 14B single-cell outcomes were already open. Evidence tier: exploratory retrospective.

## Why this experiment

The released mathematics record reports a frozen through-8B `(rho, H)` forecast with 2.29-point held-out 14B RMSE in [`../results/prospective/summary_scores.json`](../results/prospective/summary_scores.json). Later isolated studies already recorded a uniform-mixture transfer miss and a dark-matter Stage 1 comparison. The remaining Reviewer-2 question is whether the single-cell `(rho, H)` law itself survives harder retrospective checks on the same 32 trajectories.

This folder keeps that attack inside one isolated directory. Released study files, ledgers, and checksums stay unchanged.

## Why the compact-record fitter is declared separately

The frozen forecast supplies coefficients, standardizers, and 14B predictions. The compact release does not supply the original fitting program or 8B and 14B checkpoint-token tables. A through-8B ordinary-least-squares refit on the released 8, 16, and 24 million-token grid recovers the frozen standardizers and a nearby 14B RMSE, and it does not recover the frozen coefficients. The largest absolute coefficient gap is 0.0074.

All leave-one-quadrant-out, scale-ladder, ablation, and compact-refit permutation scores therefore belong to the declared compact-record fitter. The released 2.29-point score remains the frozen-law baseline.

`budget_reference_tokens` is copied from the frozen through-8B forecast. That constant was tuned on data through 8B across all quadrants, so the short ladder to 8B and the leave-one-quadrant-out folds inherit a mild dependence on the original through-8B panel.

## Why the four tests were declared before the final script run

The 14B outcomes were already open. The splits, baselines, seeds, group counts, and metrics were declared in [`protocol.json`](protocol.json) before the final script run. That declaration is self-attested. It keeps the comparison reproducible. It does not make any ranking a prospective result.

Leave-one-quadrant-out asks whether the law can score a quadrant that never entered the fit. The headline score is the pooled 12-point RMSE. The scale ladder asks whether 1.7B and 4B alone can predict 8B and 14B, and how `(rho, H)` compares with scale-only, starting-policy, `rho`-only, `H`-only, and always-HL baselines. The primary permutation null enumerates all 24 labelings of the four 14B quadrants. Probe noise asks whether finite-sample `(rho, H)` estimates change 14B curve error and top-1 selection.

## Why the verdict stays retrospective

The frozen law still reproduces 2.2919-point 14B RMSE. Several attacks weaken the broader claim.

- Pooled 12-point leave-one-quadrant-out RMSE is 2.92 points, against 2.27 points for in-quadrant scale extrapolation. Holding LL out of the fit raises 14B LL RMSE from 3.57 to 5.40 points.
- On held-out 8B, the starting-policy zero-utility baseline scores 1.75-point RMSE, and `(rho, H)` selects the observed best cell at 0 of 3 budgets.
- Always-HL attains the same 0.29-point 14B regret as `(rho, H)`, and its 14B curve RMSE is 2.06 points.
- The compact through-8B 14B RMSE of 2.27 points and the starting-policy RMSE of 2.34 points differ by 0.07 points on 12 correlated points from two seeds.
- Exact frozen-law permutation p-values are 0.125 for RMSE and 0.250 for allocation regret. With four quadrants the minimum attainable exact p-value is 0.0417, so this is an underpowered 4-quadrant test.
- `H`-only ranking matches the joint-law 14B regret. `rho`-only ranking regret is 4.43 points.

A later prospective claim needs a new frozen panel. The released 14B forecast, ledger, and checksums remain the authoritative single-cell record.
