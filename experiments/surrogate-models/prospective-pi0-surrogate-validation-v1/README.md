# Post-Freeze, $\pi_0$-Anchored, Equal-Cardinality ($m = 4$) Prospective Surrogate & Verifiable Coding RL Validation

**Status:** Complete post-freeze prospective validation (`12-28-2026`, `$0.00` paid API spend).
- **Pre-RL Freeze Commit (immutable GitHub timestamp before any RL ran):** [`3a435496`](https://github.com/brando90/anarres/commit/3a4354961170e26fad82b1288f789df520543b78)
- **Frozen inputs SHA-256:** `592d484332f6...` (`PROSPECTIVE_INPUTS.jsonl`)
- **Frozen forecast content SHA-256:** `896b0aa1b999...` (`FROZEN_PROSPECTIVE_FORECAST.json`, verified in separate `--score` process before opening outcomes)
- **Historical overlap:** `0` MBPP / `SmolLM2` / `Qwen2.5-1.5B` records in the 51-study historical archive (`DOMAIN_AWARE_UTILITY_INPUTS.jsonl`)

## Experimental design

1. **Deterministic source qualification (custom repartitioned MBPP):** `971 / 974 (99.7%)` `google-research-datasets/mbpp` tasks (pooled across official splits) passed isolated Python unit-test execution (`2.0s` cap); `969` entered **3 strictly disjoint task cohorts** (`cohort_A`, `cohort_B`, `cohort_C`; `80` sealed held-out `D_eval` tasks + disjoint candidate pool per cohort; `0` historical overlap with the 51-study archive). Note three post-QA caveats disclosed candidly: (a) the first unit-test assertion is visible in the prompt and also scored, (b) one duplicate problem description (`mbpp::0217` / `mbpp::0602`) crosses train/eval in `cohort_C`, and (c) execution timeouts (`46` sampled, `2` greedy eval timeouts) were scored as reward `0`.
2. **Two distinct open model families:** `Qwen/Qwen2.5-1.5B-Instruct` (`qwen2.5`, 1.54B, Apache-2.0) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`smollm2_llama`, 1.71B, Apache-2.0), trained with pure `bfloat16` LoRA (`r = 16, alpha = 32`) GRPO (`G = 8`, KL $\beta = 0.02$ via PEFT `disable_adapter()` against frozen $\pi_0$, live Python subprocess unit-test rewards, target `45,000`-token budget capped at `40` steps, `2` seeds `{42, 43}` = **`48` complete RL trajectories**). Because `E_easy_saturated` rollouts are shorter (`32.8-41.5` tokens), `6 / 12` `E_easy_saturated` arms hit `steps = 40` early (`35,546-42,602` tokens, up to `-21.0%` under-run vs `45,001-46,341` on `E_high_rho`).
3. **Strict equal cardinality ($m = 4$) & 100% $\pi_0$ / cost logging:** Every panel contains exactly `4` disjoint 48-task engineered curricula (`E_high_rho`, `E_uniform_mix`, `E_easy_saturated`, `E_hard_frontier`) with explicit $\pi_0$ baseline utility $u_0$ and realized token budget logged on `96 / 96 (100%)` arm-budget cells (`0 / 985` in the historical archive). Because `E_high_rho` was constructed using $\pi_0$ probe rollouts, `anarres_rho`, `max H`, `max mixed-group fraction`, and `closest-to-50% pass rate` all select `E_high_rho` on `6 / 6` panels.

## Key verified post-freeze results (`48 / 48` RL trajectories, `6` primary `B2_final` panels; post-QA scoring amendment `v2`)

| Selector | Primary Sampled (`G=4`) Regret ($\downarrow$) | Sampled Lift vs $\pi_0$ | Sampled Wins | Greedy (`T=0`) Regret ($\downarrow$) | Greedy Lift vs $\pi_0$ | Greedy Wins | Exact $p$ vs `anarres_rho` (Samp. / Greedy / Cohort-blocked Greedy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`anarres_rho` / `anarres_rho_sqrt_H`** | **`0.2255`** | **`+3.28 pp`** | **`4 / 6`** | **`0.1111`** | **`+3.65 pp`** | **`4 / 6`** | -- |
| Historical 51-study surrogates (4 models)\* | `0.2255` | `+3.28 pp` | `4 / 6` | `0.1111` | `+3.65 pp` | `4 / 6` | degenerate match\* |
| `heuristic_always_easiest` / `shortest` | `0.2993` | `+2.37 pp` | `2 / 6` | `0.5524` | `+1.56 pp` | `2 / 6` | `0.3750` / `0.0781` / `0.2500` |
| `heuristic_always_uniform` | `0.3607` | `+2.29 pp` | `1 / 6` | `0.7262` | `+1.46 pp` | `0 / 6` | `0.2969` / `0.0156` / `0.1250` |
| `random_uniform` | `0.4398` | `+1.95 pp` | `1.75 / 6` | `0.5811` | `+1.77 pp` | `1.50 / 6` | `0.1250` / `0.0156` / `0.1250` |
| `heuristic_always_hardest` | `0.8737` | `-0.16 pp` | `0 / 6` | `0.9345` | `+0.42 pp` | `0 / 6` | `0.0312` / `0.0156` / `0.1250` |

\*Candid surrogate caveat: all four historical 51-study surrogates (`measurement_only_ridge`, `structured_pairwise_ranker`, `structured_plus_tfidf_ranker`, `empirical_bayes_domain_shrinkage_ranker`) match, rather than improve upon, domain-native `anarres_rho` due to a `5,000x` `MaxAbsScaler` mismatch (mapping raw $\rho \in [0, 10{,}632]$ into historical `source_native_measurement_score` $\in [-1, 2]$), explicit `policy_aligned_progression` / text indicators, and out-of-vocabulary `generated_token_budget` (`B1 == B2` forecasts).

### Additional verified findings (post-QA amendment `v2`)

1. **Family-specific contrast and dependence sensitivity:** On primary `B2_final` sampled `pass@1`, `E_high_rho` sweeps `3 / 3` disjoint cohorts on `Qwen2.5-1.5B-Instruct` (regret `0.0000` vs `0.5569` `Always-Easiest`, lift `+5.00` vs `+1.56 pp`), but **underperforms `Always-Easiest` on `SmolLM2-1.7B-Instruct`** (regret `0.4510` vs `0.0417`, lift `+1.56` vs `+3.18 pp`). Pooled primary $n = 6$ sampled regret is non-significant vs `Always-Easiest` (`p = 0.3750`), `Always-Uniform` (`p = 0.2969`), and `Random` (`p = 0.1250`); under 3-cohort-blocked sensitivity analysis (jointly flipping both models per cohort, min attainable $p = 0.1250$), even the `6 / 6` greedy sweep yields `p = 0.1250`. Exploratory 12-panel (`B1 + B2`) and 24-panel (seed-level) comparisons reuse checkpoints and seeds and are not independent replications.
2. **Prospective $\pi_0$ negative-lift audit (`96 / 96` cells logged):** `25 / 96 (26.0%)` sampled arm-budget cells (`20 / 96 = 20.8%` greedy) regress below $\pi_0$ (worst regression `-6.25 pp` on `Qwen2.5-1.5B cohort_B E_hard_frontier s42`). `random_uniform` incurs expected harm `0.2734 pp` (sampled) and `0.2604 pp` (greedy), whereas `anarres_rho` incurs `0.00 pp` harm on `6 / 6` primary greedy panels (`0.0781 pp` mean harm on primary sampled).
3. **Prospective abstention hypothesis (`H3`) unsupported:** With cardinality fixed identically at $m = 4$ (`cardinality_only` undefined) and `0` ties, correcting the strict floating-point boundary `regret > 0.10 + 1e-12` (so exact `0.10 = (220 - 219) / (220 - 210)` on `SmolLM2 cohort_A B1_mid` is not misclassified as a failure) gives `4 / 12` failures, `raw_margin` ROC AUC `0.3125` (`p_perm = 0.809`), and `margin_z` ROC AUC `0.3750` (exploratory 12-panel set, noting `B1 == B2` margins duplicate the 6 primary margins). Thus `H3` is unsupported.

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/run_prospective_surrogate_protocol.py \
  score \
  --arms-dir experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/results/rl_arms \
  --results-dir experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/results
```
