# Dark-matter Stage 1 retrospective evaluation

**Status:** Retrospective exploratory CPU check for [Issue #122](https://github.com/anarres-organization/anarres/issues/122). Stage 2 RFC promotion is closed.

This folder tests whether single-term, two-term, and nested joint power laws fitted on the released 1.7B, 4B, and 8B Qwen3 Base RL trajectories improve held-out 14B prediction relative to the frozen `(rho, H)` predictor. The released study files, ledgers, and checksums outside this folder are unchanged.

## Question

Issue #122 asks whether dark-matter Hypothesis 6, a second power-law term, improves RL scaling extrapolation on Anarres trajectories before any repository merge. Stage 1 is the CPU retrospective gate.

## Protocol

The protocol is frozen in [`protocol.json`](protocol.json).

- Fit scale: `1 - pass@1` on seed-level G=1 checkpoints.
- Fit partition: 1.7B, 4B, and 8B only. That is 24 trajectories and 144 seed-checkpoint rows.
- Held out: all 14B trajectories and the frozen 14B uniform-mixture run. Model selection uses leave-one-fit-scale-out RMSE on 1.7B, 4B, and 8B.
- Comparison grid: the released 12 cell-by-budget utility points at 8, 16, and 24 million generated action tokens.
- Two-term convention: `L(x) = E + A x^(-alpha) + B x^(-beta)` with fast exponent `alpha` and slow exponent `beta < alpha`.
- Controls first: parametric bootstrap likelihood-ratio tests with additive i.i.d. and AR(1) null ladders, plus a planted-power gate. A two-term detection is interpreted only if those gates pass.

1.7B and 4B cumulative generated-token budgets come from the released checkpoint table. 8B checkpoint budgets are linear in step from each run's released final token total, because the 8B record does not include a checkpoint-budget table.

## Reproduce

```bash
cd experiments/mathematics/environment-utility/dark-matter-stage1
uv pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py'
python run_stage1.py
```

The runner writes JSON and CSV artifacts under `results/`. Seeds are fixed in `protocol.json`.

## Controls

The N-only two-term test is not testable. The fit partition has three model scales, and a two-term N law has five free parameters.

Token-ladder calibration used the 8B HH seed-checkpoint design, 24 null ladders, 16 planted two-term ladders, and 39 bootstrap refits:

| Gate | Outcome | Threshold |
| --- | --- | --- |
| Additive null rejection | 0.000 | at most 0.10 |
| AR(1) null rejection | 0.042 | reported, at most 0.10 |
| Planted two-term power | 0.000 | at least 0.80 |

The additive and AR(1) null gates passed. The power gate failed. On this short token design the test did not detect the planted second term, so a two-term improvement is not interpretable.

On the real fit trajectories, every token-axis and nested joint likelihood-ratio test returned no detection. Token-axis p-values were 1.0 in all four cells. Nested joint p-values were 0.30, 0.35, 0.30, and 0.90 for HH, HL, LH, and LL.

## Held-out 14B comparison

Leave-one-fit-scale-out selection on 1.7B, 4B, and 8B chose the joint law `L(N, D) = E + A N^(-alpha) + B D^(-beta)`. Mean leave-one-fit-scale-out RMSE was 4.95 points for that family, 5.05 for the nested joint law, and 14.40 for the budget-wise one-term N law.

| Predictor | 14B curve RMSE | Mean allocation regret | Pairwise rank accuracy | Best-cell wins | Uniform-mixture RMSE |
| --- | --- | --- | --- | --- | --- |
| Selected joint power law | 9.41 | 4.43 | 0.50 | 0/3 | 11.53 |
| `(rho, H)` predictor | 2.29 | 0.29 | 0.78 | 2/3 | 5.58 |
| 8B utility persistence | 2.63 | 3.62 | 0.61 | 0/3 | |
| Fit-scale mean utility | 1.84 | 0.29 | 0.83 | 2/3 | |

All values except rank accuracy and best-cell wins are percentage points. The `(rho, H)` 2.29-point RMSE and 5.58-point uniform-mixture RMSE are the released study scores.

The selected joint law predicts mean 14B pass@1 of 0.494 against an observed mean of 0.583. Absolute pass@1 error and utility error have the same 9.41-point RMSE on this grid because both use the 14B starting-policy pass@1 of 0.577. The law tracks the strong rise of absolute pass@1 from 1.7B to 8B and then under-predicts 14B capability. Utility at 14B stays within a few points of the 14B starting policy, so that absolute miss becomes a large utility error.

The fit-scale mean-utility baseline has 1.84-point RMSE on the already released 14B grid. That retrospective comparison does not replace the frozen `(rho, H)` prospective score.

## Uniform-mixture transfer

The released `(rho, H)` uniform-mixture forecast remains the composition-transfer failure recorded by the study, with 5.58-point RMSE. The power-law transfer rule averages the four cell predictions, because a scale-and-token law has no mixture features. That rule has 11.53-point RMSE. Observed uniform utilities were 1.36, 3.66, and 4.58 points. The power-law averages were -8.82, -8.18, and -7.85 points. Two-term or joint power laws do not repair the uniform-mixture stress test.

## Stage 2 verdict

**Do not open a Stage 2 RFC.**

The power gate failed, so two-term detections cannot be interpreted. The selected power law also missed the held-out 14B RMSE gate and the uniform-mixture transfer comparison against `(rho, H)`. Null and negative Stage 1 results are the decision record for this bridge. Pretraining ladders and dark-matter fitting utilities stay outside `packages/` until a later protocol clears both the controls and the held-out comparison.

## Artifacts

- [`protocol.json`](protocol.json): frozen Stage 1 contract
- [`results/model_selection.json`](results/model_selection.json): leave-one-fit-scale-out selection
- [`results/controls.json`](results/controls.json): null calibration, power gate, and real-data tests
- [`results/frozen_14b_predictions.json`](results/frozen_14b_predictions.json): predictions written before 14B scoring
- [`results/heldout_14b_scores.json`](results/heldout_14b_scores.json): held-out scores
- [`results/comparison_table.csv`](results/comparison_table.csv): comparison table
- [`results/stage1_summary.json`](results/stage1_summary.json): Stage 2 verdict
