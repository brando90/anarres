# Experiment 10. Split stability of math selectors, 01-01-2027

**Doc link** <https://github.com/brando90/anarres/blob/main/experiments/10_math_selector_split_stability_start_01Jan2027/PREREG.md>

**TLDR** Compare decision stability when changing the questions or changing the sampled attempts at the same number of scored attempts per candidate.

As of 01-01-2027. This registers a retrospective reanalysis before computing
its split statistics. The published full-panel choices and nested
eight-question results are already known.

## Inputs

Use the 24 saved panel records at source revision
`e209ecfd1a3a7c46241a4edc813a13cbee867567` from
[experiments/08_math_selector_feasibility_start_30Dec2026](../08_math_selector_feasibility_start_30Dec2026/results.md).
The records cover eight cohorts, three models and four candidates per panel,
with 16 training questions and eight scored attempts per question. Use prior
binary scoring and generated-token counts. Consume the released summary for
full-panel checks. The calculation uses no question text, answer content,
evaluation roster, new probes or training outcomes. The
[Experiment 09 stop](../09_math_fixed_cohort_power_start_31Dec2026/README.md)
continues to apply.

## Splits and scoring

For each of 2,048 draws, use Python's `random.Random(20270101)`. Traverse
cohorts 6 through 13 and then candidates in the frozen order below. Sample
eight of the 16 question positions without replacement and assign the
complement to the other half. Each half retains all eight attempts on its
questions. Independently sample four of the eight attempt positions without
replacement for each of the 16 questions, in saved question order, and
assign the complements to the other half. Retain all 16 questions in each
attempt half. Use the same positional split across models for a given
cohort and candidate. Both designs use 64 attempts per candidate and
256 per panel half, with a shared ceiling of 98,304 generated tokens.
Actual generated tokens vary with saved sequence lengths.

For each half, use question mass `2k(g-k)/(g-1)` for `k` successes in a
group of size `g`. Signal density is total mass per million generated
tokens. Effective coverage is the squared mass sum divided by the sum
of squared masses and the number of questions, and is zero for zero total
mass. Use exact ratios so mathematical ties resolve to the first candidate
in the frozen order `E_gsm8k_short`, `E_math_l1_2`, `E_math_l4_5`,
`E_uniform_mix`. Reconcile full choices by panel and total tokens with the
released Experiment 08 summary before drawing splits.

Check the group-size correction explicitly. Enumerate the four-attempt
subsets of an eight-attempt group at each possible count of successes.
Check that mean corrected mass per attempt equals full-group mass per
attempt. Contrast the corrected mass with the plug-in mass `2k(g-k)/g`.
Recompute both selectors with the plug-in denominator for every half
and count changed picks. A positive factor common to all questions in a
half should scale density scores uniformly and cancel out of coverage.
Compare rank choices within a fixed design. Four-attempt groups can
still yield zero observed mass for questions with mixed eight-attempt outcomes.

## Estimands and interpretation

For each design, report the fraction of panel and draw pairs where the
two complementary halves pick the same candidate, separately for density
and coverage. Report density agreement minus coverage agreement within
each design. Compare those paired gaps by subtracting the attempt gap
from the question gap. Report the fraction of half panels where the
selectors disagree, pooling both halves, and its question-minus-attempt
difference. Report exact event numerators and denominators.

Report mean generated tokens per half, observed half-token range, mean
absolute token difference between complementary halves, its
question-minus-attempt difference, and total unique reused tokens. Use
10,000 percentile bootstrap draws with Python's `random.Random(20270102)`
and linear percentile interpolation. Reduce each statistic to one mean
per cohort, weight all eight cohorts equally, and resample eight cohorts
with replacement. Keep models, draws, halves and split designs together
in every resampled cohort.

A negative density-minus-coverage gap under one design describes lower
density agreement there. A negative question-minus-attempt gap difference
describes a larger relative density deficit when changing questions.
Show the interval for each and report uncertainty if it spans both
directions. This comparison does not identify separate variance components.
The question halves sample different prompts with their associated saved
rollout noise. Attempt halves reuse prompts and reallocate a finite set of
saved sequences. Intervals condition on the observed panels and split
draws, with only eight cohorts for between-cohort uncertainty. New
generations, strictly matched realized token budgets, training outcomes,
and generalization to other models or question sources are unmeasured.
The analysis sets no decision threshold and cannot reopen the stopped design.
