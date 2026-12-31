# Experiment 08. Can a budgeted probe distinguish the selectors? 12-30-2026

As of 12-30-2026. Freeze this document on the fork before building any new
cohort, generating a rollout or scoring a new comparison. No amendments.
The six-cohort results at 4a29e75 are known. Their corrected primary test
failed. We use those data only to motivate this design and as a labeled
historical cross-check. We never pool them with the new cohorts.

## Decision and estimand

Would it be possible for all five one-sided, cohort-blocked exact tests to
reject at familywise 0.05 on eight fresh cohorts, after accounting for
selectors choosing the same training environment? If even ideal outcomes
cannot do so, stop before spending 192 training runs on that design. If
possible, retain the frozen choices for a separately registered training
study. No training, evaluation of held-out answers, model fitting, judge
calls or claims of utility in this experiment. Zero paid spend.

Primary hypothesis F is that the full family can clear Holm under a
simultaneously attainable ideal outcome. This is a deterministic feasibility
check conditional on the sampled probes. It has no sampling p-value or
confidence interval and does not estimate power. No additional efficacy
tests. A pass leaves power and effect size unresolved.

## Inputs fixed before measurement

Use run_natural_math_prospective_rl.py from the sibling study
experiments/surrogate-models/prospective-natural-math-rl-v2 at 4a29e75
(SHA-256 bd582a75dd395e43f5c4ea5fa06651e69df7eb4253170d5e7d4ab60edeb4fad2).
Use openai/gsm8k main 740312add88f781978c0658806c59bc2815b9866
and DigitalLearningGmbH/MATH-lighteval 0530c78699ea5e8eb5530600900e1f328b48acad.
Run its deterministic cohort builder for 14 cohorts, seed 20261229,
64 tasks per environment and 80 held-out per cohort. Require the first
six to reproduce the old split exactly, with unique IDs and normalized
text across all 14. Retain cohorts 6 through 13 only. Exclude all held-out
items from generation. Within each of the four training environments,
order by ascending SHA-256 of the UTF-8 string "w4::" followed by task_id.
Probe the first 16. This quarter sample caps 4 x 16 x 8 x 384 = 196,608
generated tokens per panel, below 240,000 for training one seed of each
candidate at 60,000 target tokens each. This is a modified probe budget.
We keep the original training pools and never select cohorts for disagreement.

Use native tokenizer chat templates with add_generation_prompt=True.
The exact system message is

    You are a careful mathematics problem solver. Show your reasoning concisely and put your final numeric answer inside \boxed{...}.

The exact user message follows, including one blank line. Replace the
placeholder with the stripped original problem.

    Solve the following math problem. Give your final numeric answer inside \boxed{...}.

    Problem:
    {question}

Use the three instruction checkpoints in this order.

| Model | Immutable revision |
| --- | --- |
| Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 31b70e2e869a7173562077fd711b654946d38674 |
| ibm-granite/granite-3.3-2b-instruct | 707f574c62054322f6b5b04b6d075f0a8f05e0f0 |

Transformers in evaluation mode, bfloat16, left padding, 1,024 input
tokens maximum, 384 new tokens maximum, temperature 0.7, top-p 0.95,
all other generation defaults inherited from the pinned snapshots.
Eight independent sampled sequences per prompt using the inherited
generator, batch of 128 sequences per environment (32 if memory limited,
record any change). Reset the torch seed to 20261230 + 1000 times the
zero-based policy index + 10 times the cohort number + zero-based
environment index for every batch of 16 prompts. Use the inherited
exact-rational parser, retaining parse failures as wrong answers. Require
all 24 panels and 12,288 scored attempts. Abort the primary decision on
incomplete data. Resume only missing cells under the same protocol.
Log infrastructure failures separately. Record task IDs, successes,
generated tokens, candidate selections and model versions.

## Analysis frozen before data

Use the inherited group mass 2k(8-k)/7 for k successes. Select maximum
total mass per million generated tokens (rho). Compare to closest mean
success rate to 0.5, easiest (highest success), fixed uniform mixture,
random (uniform expectation over all four) and max H (largest effective
coverage, squared mass sum divided by sum of squared masses and by
task count, zero for no mass). Use the inherited numeric scores and break
ties by first occurrence in E_gsm8k_short, E_math_l1_2, E_math_l4_5,
E_uniform_mix order.

For each comparator count panels with distinct choices and cohorts D
with at least one distinct choice across the three families. Random is
a distribution distinct on every panel. A future test would use mean
comparator minus rho normalized regret within cohort, then the sum over
cohorts, counting all 256 sign assignments at least as favorable including
ties. Every agreement-only cohort forces a zero contrast. The best possible
one-sided p is 2^(-D). Verify all five bounds simultaneously by assigning
utility one to each rho pick, zero elsewhere, and enumerating all sign
flips. These are logical witnesses only. Sort raw bounds increasingly,
multiply by 5, 4, 3, 2, 1 in order and take capped running maxima (Holm).
F passes iff the largest adjusted bound is at most 0.05. Report each bound.
For historical context apply the same diagnostic to the frozen six-cohort
forecast at 4a29e75 for both the original four and expanded five, using
64 assignments. No new tests on old training outcomes.

Secondary descriptive endpoints are mean and range of probe token cost
divided by 240,000 and by 60,000, and stability of rho and max H picks
when restricting to the first eight ordered prompts per environment.
Report panel counts and 95% percentile intervals for the mean cost ratios
and stability fractions from 10,000 bootstrap draws of eight cohorts with
replacement (NumPy default_rng seed 20261230, families kept together).
These intervals condition on models and draws. No secondary tests, no
selection of a budget or baseline from secondary results.

## ICML 2027 p-hacking and preregistration answer

Partly. We knew the six-cohort results when designing this study. We
specified the new feasibility analysis, sampling budget, prompts, models,
decoding and multiplicity correction in version control before drawing new
data. Earlier exploratory analyses remain exploratory. This is a design
check, with no new test of training benefit. We make no claim of an
independent registry deposit or prospective registration of the entire paper.
