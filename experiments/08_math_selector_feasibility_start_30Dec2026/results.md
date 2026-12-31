# Can eight math cohorts distinguish signal density from five alternatives?

**Status:** DONE (started 12-30-2026 19:48 CST, completed 12-30-2026 20:17 CST)
**Last updated:** 12-30-2026 20:31 CST

**TLDR:** We stopped before the proposed 192 training runs. Density and coverage differed on 5/24 panels across 4/8 cohorts. Even if density always picked the best environment, this comparison could reach only p = 0.0625. The five planned tests cannot all reject at familywise 0.05.

## What changed on 12-30-2026

We checked whether the proposed replication could answer its primary question before training any models. In the [earlier 144 runs](../surrogate-models/prospective-natural-math-rl-v2/results.md), signal density had lower regret than four baselines on average but had slightly higher regret than maximum coverage (0.2406 versus 0.2355). Five wins in six cohorts against each primary baseline gave a one-sided p of 0.03125 and Holm-adjusted p of 0.125. The minimum adjusted value with four comparisons was 0.0625. The primary hypothesis remains unconfirmed.

We [froze the design](https://github.com/brando90/anarres/commit/9e40aa1dd674a73cdb8f9bba43e08e285e129fca) before constructing the new cohorts. We reproduced the old split exactly and checked 4,704 distinct tasks by ID and normalized text. Each of the eight new cohorts contains four pools of 64 training questions and 80 reserved evaluation questions. We probed a deterministic quarter of each pool. Three models answered each of 512 selected questions eight times, for **12,288/12,288 scored answers** across 24/24 model–cohort panels. No answers to the 640 reserved questions were generated. No training outcomes were collected or pooled.

## Can all five tests reject?

The primary check fails. All five comparisons would need to clear the 0.05 threshold after Holm adjustment. Each row reports a **minimum attainable value**, conditional on the frozen choices. These are mathematical bounds. They have no sampling confidence interval and say nothing about the probability of rejection or actual training benefit.

| Comparator to signal density | Differing panels | Cohorts with a difference | Raw minimum | Holm minimum |
| --- | ---: | ---: | ---: | ---: |
| Closest to 50% | 17/24 | 8/8 | 0.00390625 | 0.01953125 |
| Easiest | 11/24 | 8/8 | 0.00390625 | 0.01953125 |
| Uniform mixture | 22/24 | 8/8 | 0.00390625 | 0.01953125 |
| Random expectation | 24/24 | 8/8 | 0.00390625 | 0.01953125 |
| Maximum coverage | 5/24 | 4/8 | 0.0625 | 0.0625 |

A cohort where all three models receive the same choice under both rules contributes exactly zero whatever the training outcomes. If D cohorts have at least one different choice, flipping signs on the other 8 − D leaves at least 2⁻ᴰ of assignments tied with or above the observed statistic. To attain all five minima together, assign hypothetical utility one to the density choice on each panel and zero elsewhere. A differing deterministic choice then incurs regret one, and uniform random selection incurs 0.75 in expectation. We enumerated all 256 assignments, kept ties, sorted the minima and applied Holm step-down correction across five comparisons. This argument conditions on first-choice tie breaking. A future sign-flip test also needs independent, sign-symmetric cohort contrasts under the null.

**Historical check.** Under the same first-choice tie rule, the original six cohorts gave 6, 4, 6, 6 and 3 informative cohorts in table order. The largest minimum after adjustment was 0.0625 with the original four and 0.125 with five. The original scoring code averaged tied choices. On SmolLM2 cohort 1, short GSM8K and MATH levels 1–2 both scored 0.4609375. They tied for easiest and closest to 50%. Averaging their utilities allows a fifth nonzero contrast for easiest. Closest already differed in all six cohorts. Replaying the original scoring process reproduced its saved scores byte for byte. We kept its primary conclusion unchanged.

## Cost and stability

The 24 probes used **3,182,696 generated tokens**, averaging 132,612.3 per panel. Training targets are token budgets. They exclude input processing, gradient computation, infrastructure overhead and evaluation. The ratios do not establish a wall-time or energy saving.

| Quantity | Estimate | Panel range | 95% cohort bootstrap interval |
| --- | ---: | ---: | ---: |
| Probe / 240,000 tokens for one seed of each candidate | 0.553 | 0.460 to 0.643 | [0.543, 0.562] |
| Probe / 60,000 tokens for one candidate | 2.210 | 1.841 to 2.574 | [2.171, 2.247] |
| Same density choice with 8 versus 16 questions per pool | 16/24 (0.667) | binary | [0.417, 0.917] |
| Same coverage choice with 8 versus 16 questions per pool | 14/24 (0.583) | binary | [0.417, 0.792] |

We used 10,000 percentile bootstrap draws of eight cohorts, always keeping the three model families together (seed 20261230). Intervals condition on the models and sampled answers. The smaller probe uses a nested subset of the larger probe. Agreement measures sensitivity to this reduction and cannot establish accuracy against the full pool. No secondary tests or post hoc rule selection.

## Reproduction

Qwen2.5-1.5B, SmolLM2-1.7B and Granite-3.3-2B ran on one H200 with PyTorch 2.7.0+cu126, Transformers 4.55.4, bfloat16 and 128 sequences per batch. We used temperature 0.7, top-p 0.95, an eight-answer group and a 384-token cap. Infrastructure failures were zero. New paid spend was $0.00. The process exited and released the GPU at 20:17 CST. All 25 local SHA-256 checksums matched the originals.

## Verification on 12-30-2026

Light QA (1 model, 1 stage) independently recovered the denominators, five disagreement counts and bounds from the panel files. We removed an identifying filename from the supplement and extended the anonymity check. We also clarified the protocol and code timeline, the historical tie for two rules, the Holm stopping condition and the four forced zeros. The measurements and frozen protocol are unchanged. Both anonymous PDFs now pass the checks. The main PDF is eight pages including references.

[Protocol](PREREG.md) · [Input manifest](observations/manifest.json) · [Panel records](observations/) · [All bounds and intervals](summary.json) · [Reproduction commands and ICML disclosure](README.md) · [Checkpoint](CKPT_wave4.md)

**TLDR-end:** [anarres: Wave 4] The eight-cohort replication cannot answer the full question. The effect of training on these choices remains unknown.
