# Held-out regret of math environment selectors, 01-01-2027

**Decision.** Signal density was dominant over maximum effective coverage
on this retrospective replay. Mean regret fell by 136.75 units of corrected
signal mass per million generated tokens and by 1.90 effective-coverage
percentage points relative to the respective held-out oracles. Both upper
interval bounds were below zero, meeting the [preregistered rule](PREREG.md).

## Held-out regret

Each score is the loss from the best of four candidates on the evaluation
half for that metric. Smaller values are better. The selectors choose on
the complementary half. Uniform choice averages over all four possible
choices on the same evaluation half.

| Selection policy or paired difference | Density regret, corrected mass per million generated tokens | Effective-coverage regret, pp |
| --- | ---: | ---: |
| Signal density | 201.54 [140.71, 253.72] | 9.46 [7.24, 11.38] |
| Maximum effective coverage | 338.28 [257.91, 410.09] | 11.36 [9.14, 13.45] |
| Uniform choice | 701.71 [631.79, 781.59] | 21.30 [19.30, 23.54] |
| Density minus coverage | −136.75 [−192.36, −75.47] | −1.90 [−2.92, −0.76] |
| Density minus uniform | −500.18 [−635.38, −386.88] | −11.83 [−16.25, −8.04] |
| Coverage minus uniform | −363.43 [−505.13, −236.43] | −9.94 [−14.39, −5.91] |

Both selectors had lower regret than uniform choice on both metrics.
The bracketed values are 95% percentile intervals from 10,000 paired
bootstrap samples of eight whole cohorts. Each cohort mean includes all
three models and both directions of every split. The intervals assume
exchangeable cohorts and condition on the saved outputs, models, and
split draws. They are individual intervals with no multiplicity
adjustment. A density-regret interval reaching zero or a coverage-regret
interval allowing a positive increase would remove the dominance call.

## Denominator and evidence boundary

The replay used all 24 four-candidate panels and 2,048 complementary
question splits per panel. This gives 49,152 split pairs and 98,304
directed evaluations per policy, with eight cohorts as the units of
inference. Each half contains 64 attempts per candidate across eight questions
and 256 attempts per panel. These splits reuse 512 distinct questions
and 12,288 scored attempts carrying 3,182,696 unique generated tokens.
The replay generated zero tokens. Equal attempt counts allow unequal
realized token counts, and density uses the actual generated-token
denominator.

The held-out halves come from exposed archived probe panels. This result
measures transfer of probe scores across questions within those panels.
It leaves transfer to fresh cohorts or new models and downstream
training utility unmeasured. The
[Experiment 09 stop](../09_math_fixed_cohort_power_start_31Dec2026/README.md)
still applies. Its smallest attainable Holm-adjusted value for the
coverage comparison is 0.0625 against 0.05. Reopening that design
requires verified fresh eligible disjoint cohorts and a passing
five-comparator disagreement screen.

## Reproduction

The [code](heldout_regret.py) reads the pinned local Git objects used by
Experiment 10. It checks all 24 panel digests, the roster and question
alignment, full-panel choices and token counts. The replay matched
Experiment 10 by cohort, including density agreement (29,107 pairs),
coverage agreement (21,141 pairs), between-selector disagreement
(25,076 halves), and the split token totals. A source or replay-check
failure exits before emitting a decision. The [aggregate receipt](summary.json)
contains the cohort means and all estimates.

Run from the fork root with Python 3.11 or newer, using the standard library.
A sparse checkout needs this directory and Experiment 10's
`split_stability.py` in the worktree. The pinned source revisions must be
present in the local Git object store.

```bash
set -o pipefail
study=experiments/11_math_selector_heldout_regret_start_01Jan2027
prior=experiments/10_math_selector_split_stability_start_01Jan2027
python3 -B -m experiments.11_math_selector_heldout_regret_start_01Jan2027.heldout_regret \
  | diff - "$study/summary.json"
python3 -B -m unittest discover -s "$study" -v
python3 -B -m unittest discover -s "$prior" -v
```

Verification passed for 10 new regression tests and 16 Experiment 10
tests. Python 3.11.6 and 3.12.3 reproduced the aggregate receipt byte for
byte. The new tests cover the split schedule, both directions, the
held-out oracle and uniform expectation, ties, model grouping,
paired contrasts and the decision thresholds.
