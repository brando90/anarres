# Experiment 11. Held-out regret of math environment selectors

**Registered 01-01-2027 before computing held-out regret.**

## Question and evidence

Does the more stable signal-density selector lose less signal on disjoint
questions than maximum effective coverage? This is a retrospective replay
of the [Experiment 10 question splits](../10_math_selector_split_stability_start_01Jan2027/PREREG.md)
at `c2886b87052c7583007c183c06d869db64548e17`. Experiment 10's agreement
rates and the full-panel choices are already known. The inputs are all
24 scored [Experiment 08 panels](../08_math_selector_feasibility_start_30Dec2026/results.md)
at `e209ecfd1a3a7c46241a4edc813a13cbee867567`, with four candidates, three
fixed models, and eight cohorts. Use archived binary scores and generated
token counts, with IDs for alignment only. The
[Experiment 09 stop](../09_math_fixed_cohort_power_start_31Dec2026/README.md)
still applies. Reserved questions, new probes and training are outside scope.

## Estimands

Replay each of Experiment 10's 2,048 draws using its seed, order, and random
number consumption, including the intervening attempt-partition draws.
Each question half has eight questions with eight scored attempts per
question per candidate. Use the same positional partitions for all three
models in a cohort. For each draw, pick a candidate on the first half and
score it on the complementary half, then swap the roles. Select by maximum
signal density or maximum effective coverage, using Experiment 10's corrected
mass, exact scores and frozen first-candidate tie rule.

For a policy and metric, regret is the evaluation half's maximum score
among the four candidates minus the chosen candidate's score on that
half. Report absolute regret in corrected signal mass per million
generated tokens for density and percentage points on the unit coverage
scale. Compute the uniform-choice expectation as the arithmetic mean of
the four candidates' regrets in that evaluation half. Report each policy's
mean regret on both metrics and all three paired policy contrasts per
metric. The policy contrasts subtract the second policy's regret from
the first policy's regret.

Average over both directions, all draws, and all three models within
each cohort, then give every cohort equal weight. Use the same 10,000
bootstrap index draws for all estimates and contrasts. For each draw,
resample eight whole cohorts with replacement using `random.Random(20270102)`.
Use two-sided 95% percentile intervals with linear interpolation, taking
contrasts within each cohort before resampling. The intervals treat cohorts
as exchangeable and condition on the observed models, panels, and splits.
Split draws reuse questions and scored attempts. Their counts describe
replay volume.

## Decision rule and falsifier

Call density dominant over coverage only if the upper bound of the paired
density-minus-coverage interval is strictly below zero on density regret
and at most zero on effective-coverage regret. A density interval reaching
zero or a coverage interval allowing a positive increase prevents the
dominance call. A density interval entirely below zero and a coverage
interval entirely above zero establish the trade-off. Otherwise report
the observed directions and any uncertainty. Uniform-choice contrasts
are descriptive and do not affect this decision.

Require the source panel digest, roster, full-choice and token checks to
pass, and reconcile the question split counts, agreement counts and token
totals with the prior replay. A failed integrity check blocks the scientific
decision. A gate change would require the fresh eligible disjoint cohorts
and passing five-comparator screen specified by Experiment 09.
