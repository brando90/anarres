# Math selector sample-size planning, 12-31-2026

As of 12-31-2026. The [preregistration](PREREG.md) defines the five
comparisons, synthetic alternative and stopping rule. This calculator uses
Python 3.11+ with the standard library. It reads no training outcomes.

## Decision from dated receipts

The eight [Wave 4 cohorts](../08_math_selector_feasibility_start_30Dec2026/results.md)
cannot support the five-comparator decision. Maximum coverage differs from
signal density in only four cohorts. Under ideal outcomes its Holm-adjusted
p-value is 0.0625, above the preregistered cutoff of 0.05.

If D cohorts differ, each of the other cohorts contributes a forced zero
and can be flipped without changing the statistic. The minimum raw p-value
is therefore 2^(-D), including ties. Assigning utility one to the density
choice and zero to the other candidates attains all five minima together.
An exact final sign-flip test requires independent, sign-symmetric
cohort contrasts under the null.

The original task sources cannot supply even the mathematical minimum of
seven fresh cohorts. The [natural-math eligibility receipt](../surrogate-models/prospective-natural-math-rl-v2/PREREG.md)
reports 1,563 qualified MATH levels 1 and 2 training problems. Each cohort
uses 85, with 64 for the dedicated candidate and 21 for the uniform mixture.
The source supports at most 18 total cohorts. The six original cohorts and
eight Wave 4 cohorts have already used 1,190 of those problems. That leaves
at most four fresh cohorts under the same rules. Even if all five
comparators differ in every one of the four, every minimum Holm-adjusted
p-value is 0.3125 and all-rejection power is zero for any training effect.
The dated counts give an upper bound. No fresh roster or exact remaining
eligible supply was verified.

## Hypothetical planning result

With a 0.10 absolute mean reduction in normalized regret against each
comparator, **174 independent cohorts** is the first N in the registered
search with a lower bound of at least 80% for rejecting all five under
Holm. The modeled power is bounded by **81.08% to 98.90%**. These bounds
integrate over the number of disagreements before any probe. They allow
arbitrary dependence across comparisons and assume independent cohorts,
the stated disagreement probabilities and a contrast of magnitude 1/3 in
each informative cohort. The historical fractions supply scenario inputs
from eight cohorts. Their future values and the magnitude distribution
are unknown.

| Comparator | Wave 4 informative cohorts | Wave 4 Holm minimum | At 174, illustrative informative cohorts | At 174, illustrative Holm minimum | At 174, raw rejection at 0.01 | At 174, raw rejection at 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closest to 50% | 8/8 | 0.01953125 | 174 | 2.0881e-52 | 95.28% | 98.90% |
| Easiest | 8/8 | 0.01953125 | 174 | 2.0881e-52 | 95.28% | 98.90% |
| Fixed uniform mixture | 8/8 | 0.01953125 | 174 | 2.0881e-52 | 95.28% | 98.90% |
| Uniform random expectation | 8/8 | 0.01953125 | 174 | 2.0881e-52 | 95.28% | 98.90% |
| Maximum coverage | 4/8 | 0.0625 | 87 | 6.4623e-27 | 99.98% | 99.999% |

The illustrative minima condition on the floor of N times each scenario
disagreement rate. Under best-case disagreement in all 174 cohorts, all
five Holm minima are 2.0881e-52. These are attainable bounds from a
simultaneous ideal outcome. The power columns instead use the stipulated
alternative and average over possible disagreement counts. The lower power
bound counts the event that all five raw p-values are at most 0.01 using a
union bound on its complement. The upper bound uses the smallest marginal
probability of reaching 0.05, which each comparison must reach for Holm to
reject all five.

At a coverage disagreement probability of 0.75, the minimum is also 174,
with power bounds of 80.01% to 98.90%. At 0.25, the assumed coverage
magnitudes can produce at most 0.0833 mean regret reduction. The 0.10
alternative is infeasible under that scenario at every N. These checks
hold the mean effect fixed, so changing the disagreement rate also changes
the probability of a positive contrast conditional on disagreement.

## Run locally

Run these commands from the fork root.

```bash
study=experiments/09_math_fixed_cohort_power_start_31Dec2026
python3 -B "$study/sample_size.py" plan
python3 -B "$study/sample_size.py" receipt
python3 -B "$study/sample_size.py" plan --cohorts 4
python3 -B "$study/sample_size.py" plan --disagreement-rate baseline_max_H=0.25
python3 -B "$study/sample_size.py" plan --disagreement-rate baseline_max_H=0.75
python3 -B -m unittest discover -s "$study" -v
```

`plan` emits a JSON report. Use `--cohorts N` for a fixed sample size or
omit it to search from 8 through 512. `--regret-reduction` and repeatable
`--disagreement-rate COMPARATOR=RATE` set scenario assumptions. The random
expectation has disagreement rate one. `receipt` reproduces the dated
eight-cohort bounds from the released cohort-level disagreement flags.

Use this command to screen a separately frozen eligible roster.

```bash
python3 -B "$study/sample_size.py" gate frozen_roster.json disagreements.json
```

The roster is a JSON array of unique cohort IDs. The disagreement receipt
is a JSON object with one entry for each roster ID, including cohorts
where every deterministic rule agrees. Each entry maps the five comparator
keys printed by `receipt` to booleans. Set a flag when at least one of the
three pinned model-family panels differs from the signal-density choice.
The receipt producer must verify all three panels per cohort using the
registered choices and tie rule. The calculator checks complete roster and
comparator coverage and excludes the 14 previous IDs. A mathematical pass
returns 0, an infeasible family returns 1, and invalid input returns 2.
Passing this screen establishes attainable p-values conditional on the
receipt. Eligibility and disjointness must be established before probing.

**Remaining gate.** The unchanged source capacity rules out this larger
study. A future sample needs a verified supply of eligible disjoint cohorts
before any probe and a passing realized-disagreement screen before
training. The [historical scorer](../surrogate-models/prospective-natural-math-rl-v2/run_natural_math_prospective_rl.py)
uses Monte Carlo above 16 cohorts. A later study needs a frozen, validated
inference implementation suitable for unequal cohort contrasts at its
chosen N. The equal-magnitude calculator supplies planning power only.
