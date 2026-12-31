# Experiment 09. Fixed-cohort math selector design, 12-31-2026

As of 12-31-2026. This protocol governs an offline calculation from dated
aggregate receipts and synthetic alternatives. The source is
`91a7ceec26e1f7227e3838fba3585a33f36e390b` on `brando90/anarres` main.
The Wave 4 selection results are already known. This registration makes no
claim about training efficacy. It authorizes no probe, training or access
to held-out outcomes.

## Family and primary decision

Keep the five [Wave 4 comparators](../08_math_selector_feasibility_start_30Dec2026/PREREG.md)
to signal density. They are closest to 50% success, easiest, fixed uniform
mixture, uniform random expectation and maximum coverage. Keep the four
candidate environments, three model families, choice and first-choice tie
rules, immutable revisions and eligibility restrictions of that protocol.
Each independent unit is a cohort. Average the comparator-minus-density
normalized regret differences across the three model families within a cohort.
Retain the entire fixed roster, including agreement-only cohorts. A later
study must freeze a fresh disjoint roster before probe generation. Prior
cohorts 0 through 13 stay outside that roster. Never increase N or filter
cohorts after seeing probe disagreements. Missing or invalid panels prevent
a primary decision.

For comparator j, let D_j count cohorts with at least one distinct choice.
Uniform random expectation is distinct on every panel. A cohort with only
identical choices forces a zero contrast. The one-sided test flips cohort
signs and includes ties. The simultaneous raw minima are 2^(-D_j), attained
by assigning utility one to the density choice and zero to the other
candidates on every panel. Apply Holm at familywise 0.05 to all five minima.
A largest adjusted minimum above 0.05 stops the design before training.
The historical audit uses only the released choice disagreements. The
prospective gate consumes a complete choice-disagreement receipt keyed by
the independently frozen roster.

## Power planning and source capacity

Illustrate a reduction of 0.10 on the 0 to 1 normalized regret scale against
each comparator, averaged over all enrolled cohorts. Set a planning target
of 0.80 probability of rejecting all five. These are planning assumptions.
Under the synthetic alternative, each cohort independently has a distinct
choice for comparison j with probability q_j. Agreement-only cohorts have
contrast zero. A distinct cohort has contrast +1/3 or -1/3, with positive
probability (1 + 0.10 / (q_j / 3)) / 2. For the main scenario use q=0.5
for coverage and q=1 for each other comparator, from the eight-cohort
disagreement fractions. They are illustrative plug-ins from eight cohorts.
Also report q=0.25 and 0.75 for coverage with the same target reduction.
Flag alternatives outside the support of the model.

Conditional on D_j, the equal-magnitude sign-flip p-value is the inclusive
Binomial(D_j, 0.5) upper tail at the number of positive contrasts. Integrate
over D_j ~ Binomial(N, q_j) before the probe. Report marginal rejection
probabilities at 0.05 / 5 and 0.05. For the actual Holm all-rejection event,
a union bound on failures at 0.05 / 5 gives a lower power bound, and the
smallest marginal rejection probability at 0.05 gives an upper bound. This
avoids a dependence assumption across comparisons. These are probability
bounds under the stipulated marginals and equal magnitudes. Empirical
power and the final test for unequal contrasts are outside this calculation. Select the first N from 8 through 512 meeting the 0.80 lower
bound in the main planning scenario. Show the best-case adjusted minima
at that N and the conditional minima at floor(N q_j) as a labeled
disagreement-count scenario. Report the four-fresh-cohort capacity case even
if the power calculation calls for a much larger cohort count.

Use the dated [natural-math eligibility counts](../surrogate-models/prospective-natural-math-rl-v2/PREREG.md)
and the [Wave 4 disjoint-split receipt](../08_math_selector_feasibility_start_30Dec2026/results.md)
to bound supply for the unchanged eligibility rules. MATH levels 1 to 2
supply at most 1,563 qualified training tasks. Each cohort requires 85 of
them, including 21 for the uniform mixture. Count all 14 previous cohorts
against supply. Treat the resulting remainder as an upper bound. No new
source qualification or live supply verification is part of this design.
A positive future decision requires a verified exact roster, the intact
eligibility rules and a passing realized-disagreement gate. An unsupported
sample size remains a hypothetical planning result.
