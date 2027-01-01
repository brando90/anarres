# Math selector split stability, 01-01-2027

**Doc link** <https://github.com/brando90/anarres/blob/main/experiments/10_math_selector_split_stability_start_01Jan2027/results.md>

**Status** Completed offline retrospective analysis as of 01-01-2027.

Signal density was more reproducible than maximum coverage on both views of
the saved probes. Replacing questions reduced agreement for both selectors
more than replacing sampled attempts did at the same attempt count. The
difference between those reductions is uncertain across the eight cohorts.

## Agreement and disagreement

Each of the 24 panels from
[experiments/08_math_selector_feasibility_start_30Dec2026](../08_math_selector_feasibility_start_30Dec2026/results.md)
contains four candidate environments. Each half uses 64 scored attempts per
candidate and 256 per panel. We drew 2,048 balanced splits per panel in each
design. Every pair of halves is disjoint in its scored attempts. The
attempt split keeps the questions fixed.

| Metric | Complementary questions, 8 × 8 per candidate | Complementary attempts, 16 × 4 per candidate |
| --- | ---: | ---: |
| Density agrees between halves | 29,107/49,152, 59.22% [47.80%, 71.75%] | 37,051/49,152, 75.38% [65.79%, 85.49%] |
| Coverage agrees between halves | 21,141/49,152, 43.01% [33.59%, 52.95%] | 29,893/49,152, 60.82% [50.45%, 72.16%] |
| Density minus coverage agreement | +16.21 pp [+6.73, +24.48] | +14.56 pp [+6.42, +23.44] |
| Selectors disagree within a half | 25,076/98,304, 25.51% [20.19%, 31.23%] | 22,459/98,304, 22.85% [15.46%, 30.01%] |

Brackets give 95% percentile bootstrap intervals across eight cohorts,
with all three models and both split designs paired in each resampled cohort.
The agreement denominator counts panel pairs across split draws. The
disagreement denominator counts individual halves. The split draws reuse
observations and do not supply independent replications.

| Paired comparison, questions minus attempts | Difference in percentage points and 95% interval |
| --- | ---: |
| Density agreement | −16.16 [−18.81, −13.05] |
| Coverage agreement | −17.81 [−21.45, −14.25] |
| Density-minus-coverage agreement gap | +1.64 [−3.42, +7.38] |
| Between-selector disagreement | +2.66 [−0.53, +5.80] |

The larger agreement loss with complementary questions is consistent with
sensitivity to which questions the probe includes. The paired gap interval
includes both directions. This design cannot separate question effects from
the rollout noise carried by each question. Attempt halves estimate stability
under reallocation of saved outcomes on the same prompts. New generations,
generalization to other starting models or training pools, and downstream
utility remain unmeasured.

## Generated-token costs

| Quantity | Complementary questions | Complementary attempts |
| --- | ---: | ---: |
| Mean tokens per half panel, with 95% interval | 66,306 [65,185, 67,404] | 66,306 [65,185, 67,404] |
| Observed half-panel token range | 47,042 to 83,555 | 52,550 to 78,378 |
| Mean absolute token difference between halves, with 95% interval | 3,604 [3,447, 3,752] | 966 [951, 983] |

The mean absolute token difference is 2,638 tokens larger for the question
split [2,469, 2,795]. Equal attempt budgets imply a common 98,304-token
ceiling per half. Both designs partition the same saved tokens in each
draw, so their mean costs coincide exactly. The realized costs of the
individual halves vary, especially across question splits. The 12,288
unique saved attempts consumed 3,182,696 generated tokens across 512
distinct questions. The offline replay generated zero tokens. Actual input
processing and training costs are outside this measure.

## Group-size correction

For binary scores with `k` successes in `g` attempts, the frozen
leave-one-out mass is `2k(g-k)/(g-1)`. Over the 70 four-attempt subsets at
each of the nine possible full-group success counts, the mean corrected
mass per attempt always equals the full-group mass per attempt. With
four successes among eight attempts it is `4/7` for both group sizes. The
plug-in mass with denominator `g` gives `3/7` in expectation for groups
of four and `1/2` for groups of eight in the same example.

The plug-in version scales every density score in a given half by
`3/4` or `7/8`, according to group size. Effective coverage cancels the
common scale. Recomputing with the plug-in denominator changed zero of
98,304 picks per selector in each design. The correction does not remove
the noise from estimating question masses with four attempts. A mixed
eight-attempt group can yield a four-attempt half with zero mass.

## Reproduction and remaining gate

The loader checks all 24 source panel digests against the published
summary, validates the recorded probe contract and question alignment,
and reconciles both full-panel choices and token counts by panel. The
full-panel selectors differed on 5/24 panels in 4/8 cohorts, matching the
released result. Those counts come from the original full probes.

Run from the fork root with Python 3.11 or newer. The reference run used
Python 3.11.6. The script reads the pinned local Git objects and uses only
the standard library.

```bash
study=experiments/10_math_selector_split_stability_start_01Jan2027
python3 -B "$study/split_stability.py" | diff - "$study/summary.json"
python3 -B -m unittest discover -s "$study" -v
```

The [preregistration](PREREG.md) specifies the estimands and seeds. The
[aggregate receipt](summary.json) includes the cohort means and all
bootstrap intervals. The implementation has 16 synthetic unit tests.

**Reproduction check, 01-01-2027.** Python 3.12 changed the built-in floating-point
sum. Adding each sampled cohort in draw order preserves the Python 3.11.6
reference values on both Python 3.11.6 and 3.12.3. The stored intervals and
reported conclusions are unchanged.

The [Experiment 09 stop](../09_math_fixed_cohort_power_start_31Dec2026/README.md)
still applies. A future training comparison requires a verified supply of
fresh eligible disjoint cohorts and a passing five-comparator disagreement
screen. These retrospective stability results do not satisfy either gate.

**TLDR-end:** [anarres: Wave 6] Density agreement exceeded coverage agreement under both equal-attempt splits. The relative effect of changing questions remains uncertain.
