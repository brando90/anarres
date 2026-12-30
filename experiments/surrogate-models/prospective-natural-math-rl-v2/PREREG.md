# Pre-Registration Protocol: Multi-Family Natural-Environment Prospective Math RL (`prospective-natural-math-rl-v2`)

**Date frozen:** `12-29-2026` (committed to `brando90/anarres:main` BEFORE any RL gradient step executes)
**Experiment folder:** `experiments/surrogate-models/prospective-natural-math-rl-v2/`
**Chronology tier:** `prospective` (strict two-process freeze/score separation; `0` RL outcomes exist at commit time)
**Cash API spend:** `$0.00` (open-weight Apache-2.0 checkpoints on local cluster GPUs only)

## 1. Immutable Artifact Digests (Pre-RL Freeze)

- `natural_math_cohorts.json` SHA-256: `6ee2db9c2077eade3a9779f95a7f4f6712b1881f0a8c7926a81e6b6a4952c38c`
- `FROZEN_NATURAL_MATH_FORECAST.json` file SHA-256: `ca3ada67ea41f5b4e2244afb2998168f4740042624b989aa045bb5a52a2eff6c`
- `FROZEN_NATURAL_MATH_FORECAST.json` `forecast_content_sha256`: `331e0ac080ab98fa1cff776416f4aa58845e55cc9d9a3b37b6317b1686ad6bae`

## 2. Research Question and Pre-Registered Hypotheses

We test whether pre-RL usable signal density $\rho(E) = 10^6 \sum_{q,i} |A_{q,i}| / \sum_{q,i} T_{q,i}$ measured under a fixed starting policy $\pi_0$ lowers held-out normalized allocation regret relative to strong simple baselines on **independently constructed, metadata-only natural environments** (zero $\pi_0$-label environment engineering) across **three distinct open-weight model families** and **$K = 6$ strictly disjoint task cohorts** (`18` policy-cohort panels, equal cardinality $m = 4$).

- **Primary Hypothesis (`H1`, cohort-blocked):** Across the $K = 6$ strictly disjoint cohorts (averaging paired regret differences across the 3 model families inside each cohort to eliminate cross-family task-sharing dependence), `anarres_rho` achieves lower mean normalized allocation regret on primary seed-averaged sampled `pass@1` (`G = 4`) than each of the four primary pre-registered baselines: `baseline_closest_to_50pct`, `heuristic_always_easiest`, `heuristic_always_uniform`, and `random_uniform`.
- **Secondary Hypothesis (`H2`, greedy decoding & $\pi_0$-anchored lift):** `anarres_rho` achieves lower mean normalized regret on secondary greedy `pass@1` (`T = 0`), higher mean absolute lift $\Delta u = u - u_0$ over matched-contract $\pi_0$, and lower expected harm $\max(0, u_0 - u)$ than `random_uniform` and `heuristic_always_uniform`.
- **Secondary Hypothesis (`H3`, equal-cardinality abstention):** Under fixed cardinality $m = 4$ and zero ties, we test whether `anarres_rho` score margin (`raw_margin` and `margin_z`) discriminates high-regret failures (`regret > 0.10 + 1e-12`) above chance (`ROC AUC > 0.50`).

## 3. Models, Revisions, Prompts, and Exact Decoding / RL Settings

### Nominated open-weight model families (all Apache-2.0, pinned immutable revisions)

| Policy ID | HF Repository | Pinned Revision | Family | Params |
| --- | --- | --- | --- | ---: |
| `qwen25_1p5b_instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `qwen2.5` | `1.54B` |
| `smollm2_1p7b_instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | `smollm2` | `1.71B` |
| `granite33_2b_instruct` | `ibm-granite/granite-3.3-2b-instruct` | `707f574c62054322f6b5b04b6d075f0a8f05e0f0` | `granite3.3` | `2.53B` |

### Exact prompt template (identical for all probes, RL rollouts, and evaluations)

- **System prompt:** `You are a careful mathematics problem solver. Show your reasoning concisely and put your final numeric answer inside \boxed{...}.`
- **User prompt:** `Solve the following math problem. Give your final numeric answer inside \boxed{...}.\n\nProblem:\n{question}`
- Formatted via each tokenizer's native `apply_chat_template(..., tokenize=False, add_generation_prompt=True)`. Explicit system message prevents wall-clock date injection in Granite's default template.

### Natural candidate environments and disjoint cohorts (zero $\pi_0$ engineering)

- Sources: `openai/gsm8k` (`main`: `7,473` qualified train, `1,319` qualified test) and `DigitalLearningGmbH/MATH-lighteval` (`5,851` exact-rational train, `3,873` exact-rational test; `1,563` train L1-2, `3,063` train L4-5, `1,068` test L1-2, `1,922` test L4-5).
- Exact normalized-text deduplication (`test` deduplicated first, then `train`) guarantees `0` duplicate problem strings across all train and eval splits.
- Official `train` splits populate candidate environments only; official `test` splits populate sealed `D_eval` only.
- $K = 6$ strictly disjoint cohorts (`cohort_0`..`cohort_5`), totaling `2,016` unique tasks (`0` overlap):
  - Sealed `D_eval` (`n = 80` per cohort): `20` GSM8K-short + `20` GSM8K-long + `20` MATH L1-2 + `20` MATH L4-5.
  - Four strictly disjoint natural candidate environments (`n = 64` per environment per cohort):
    1. `E_gsm8k_short`: GSM8K train tasks with reference solution character length $\le$ median.
    2. `E_math_l1_2`: MATH train tasks labeled `Level 1` or `Level 2`.
    3. `E_math_l4_5`: MATH train tasks labeled `Level 4` or `Level 5`.
    4. `E_uniform_mix`: Stratified uniform mix (`10` GSM8K-short + `11` GSM8K-long + `21` MATH L1-2 + `22` MATH L4-5 = `64` tasks).

### Decoding, verifier, and GRPO hyperparameters

- **Inference backend (matched across $\pi_0$ probe, $\pi_0$ `D_eval`, RL rollouts, and post-RL `D_eval`):** HuggingFace `transformers` `bfloat16`, `max_new_tokens = 384`, `temperature = 0.7`, `top_p = 0.95` for sampled (`G = 8` probe/train, `G = 4` eval), `temperature = 0.0` (`G = 1`) for greedy eval, fixed `SEED = 20261229`.
- **Verifier:** Deterministic exact `fractions.Fraction` matcher extracting the last balanced `\boxed{...}` (with `####` and explicit `answer is` fallback). Zero subprocess timeouts and zero infrastructure failures.
- **GRPO RL:** Pure `bfloat16` LoRA (`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`), `AdamW` (`lr = 3e-5`, `weight_decay = 0.01`, `grad_clip = 1.0`), `kl_beta = 0.02` via PEFT `disable_adapter()` against frozen $\pi_0$, `prompts_per_step = 4`, `G = 8`, within-group standardized binary advantages on mixed groups (`0 < k < G`), **target `token_budget = 60,000` generated tokens with `max_steps = 500` (zero step-cap truncation)**, `2` RL seeds (`{42, 43}`) = **`144` complete GRPO trajectories**.

## 4. Pre-RL Selector Separation (Observed Before Any RL Runs)

On the frozen `18` pre-RL panels (`FROZEN_NATURAL_MATH_FORECAST.json`), `anarres_rho` selects `E_math_l1_2` on `4 / 6` `Granite-3.3-2B` cohorts (where `E_gsm8k_short` saturates at `89%-93%`) and `E_gsm8k_short` on `2 / 6` `Granite-3.3-2B`, `6 / 6` `Qwen2.5-1.5B`, and `6 / 6` `SmolLM2-1.7B` cohorts, separating from every comparator prior to RL:
- vs `baseline_closest_to_50pct`: separates on `12 / 18` panels (`6/6` Granite, `6/6` Qwen2.5)
- vs `heuristic_always_uniform`: separates on `18 / 18` panels
- vs `heuristic_always_hardest`: separates on `18 / 18` panels
- vs `heuristic_always_easiest` and `heuristic_always_shortest`: separates on `4 / 18` panels (`4/6` Granite)
- vs `baseline_max_mixed_group_frac` and `baseline_max_H`: separates on `3 / 18` panels (`3/6` Granite)

## 5. Exact Statistical Tests and Multiple-Comparison Plan

- **Primary endpoint:** Seed-averaged held-out `D_eval` sampled `pass@1` (`G = 4`) normalized allocation regret ($n = 18$ panels across $K = 6$ strictly disjoint cohorts).
- **Primary inferential test:** Exact cohort-blocked one-sided paired sign-flip permutation test ($2^6 = 64$ sign flips across the $K = 6$ disjoint cohorts, where each cohort block averages paired regret differences across the 3 model families). Two-sided cohort-blocked $p$-values and panel-level ($n = 18$, `200,000`-draw deterministic sign-flip) $p$-values are reported alongside as secondary context.
- **Multiple-comparison correction:** Holm-Bonferroni step-down adjustment across the `4` primary comparators (`baseline_closest_to_50pct`, `heuristic_always_easiest`, `heuristic_always_uniform`, `random_uniform`), plus full `8`-comparator Holm-Bonferroni adjustment (`baseline_max_mixed_group_frac`, `baseline_max_H`, `heuristic_always_shortest`, `heuristic_always_hardest`) reported transparently.
- **Decision rule:** Report all outcomes verbatim (positive, mixed, or negative) without altering the frozen forecast, split, or test definitions.

## 6. Anonymous OSF / AsPredicted Draft and ICML 2027 Form Answer

- **Ready-to-paste anonymous OSF / AsPredicted summary:** "Before executing any reinforcement learning updates, we froze a SHA-256-verified forecast across 18 natural-environment panels (3 open-weight Apache-2.0 model families x 6 strictly disjoint task cohorts from deduplicated official train/test splits of GSM8K and MATH-lighteval; 4 metadata-only candidate environments of 64 tasks each; 80-task disjoint held-out evaluation per cohort; 144 matched 60,000-token LoRA GRPO runs across 2 seeds). Primary analysis compares pre-RL usable signal density rho(E) against 4 primary baselines (closest-to-50% pass rate, Always-Easiest, Always-Uniform, Random) via exact K=6 cohort-blocked sign-flip tests with Holm-Bonferroni correction on seed-averaged held-out sampled pass@1 normalized regret; greedy decoding, matched-contract pi0 lift/harm, probe-token cost, and equal-cardinality abstention AUC are secondary endpoints."
- **Accurate ICML 2027 pre-registration form answer:** "Yes, for the multi-family natural-environment math RL study (`prospective-natural-math-rl-v2`), prompts, pinned model revisions, decoding/RL hyperparameters, cohort splits, predictor forecasts (SHA-256 hashed), and statistical tests with Holm-Bonferroni corrections were frozen in `PREREG.md` and `FROZEN_NATURAL_MATH_FORECAST.json` prior to executing RL training and scored in a separate verification process. Earlier retrospective audits and exploratory ablations are explicitly labeled by chronology tier."

## 7. Post-Score Addendum (`12-30-2026`; no new hypotheses or analyses)

- Scoring ran exactly as frozen in Sections 2 and 5 (`144/144` arms, forecast SHA-256 verified, process-separated). No test, decoding setting, prompt, or comparator was added or changed after seeing outcomes.
- Reported outcome: `H1` not confirmed (raw cohort-blocked `p=0.03125`, Holm-4 `p=0.125`); `H2` no Holm-4 `p < 0.05`; `H3` unsupported (AUC `0.525`).
- Disclosed design floor: with `K=6` blocks the smallest attainable Holm-4 `p` is `4/64 = 0.0625`, so this test could not reach `0.05`. This follows from the test definition alone (no outcome data used).
- Post-hoc and exploratory only: `anarres_rho_sqrt_H` regret, `max_H` tie analysis, and the probe-vs-training token ratio (`2.2x`). None is a confirmatory claim.
- Any replication needs its own frozen `PREREG.md` before launch: at least `8` new disjoint cohorts and `max_H` as a fifth primary comparator (minimum Holm-5 `p = 5/256 = 0.0195`), and compute-matched probing cost as a pre-registered secondary endpoint.
