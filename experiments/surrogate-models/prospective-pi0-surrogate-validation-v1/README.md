# Post-Freeze, $\pi_0$-Anchored, Equal-Cardinality ($m = 4$) Prospective Surrogate & Verifiable Coding RL Validation

**Status:** Complete post-freeze prospective validation (`12-28-2026`, `$0.00` paid API spend).
- **Pre-RL Freeze Commit (immutable GitHub timestamp before any RL ran):** [`3a435496`](https://github.com/brando90/anarres/commit/3a4354961170e26fad82b1288f789df520543b78)
- **Frozen inputs SHA-256:** `592d484332f6...` (`PROSPECTIVE_INPUTS.jsonl`)
- **Frozen forecast content SHA-256:** `896b0aa1b999...` (`FROZEN_PROSPECTIVE_FORECAST.json`, verified in separate `--score` process before opening outcomes)
- **Historical overlap:** `0` MBPP / `SmolLM2` / `Qwen2.5-1.5B` records in the 51-study historical archive (`DOMAIN_AWARE_UTILITY_INPUTS.jsonl`)

## Experimental design

1. **Deterministic source qualification:** `971 / 974 (99.7%)` `google-research-datasets/mbpp` tasks passed isolated Python unit-test execution (`2.0s` cap) and were partitioned by deterministic SHA-256 hash into **3 strictly disjoint task cohorts** (`cohort_A`, `cohort_B`, `cohort_C`; `0` shared tasks across cohorts; `80` sealed held-out `D_eval` tasks + disjoint candidate pool per cohort).
2. **Two distinct open model families:** `Qwen/Qwen2.5-1.5B-Instruct` (`qwen2.5`, 1.54B, Apache-2.0) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`smollm2_llama`, 1.71B, Apache-2.0), trained with pure `bfloat16` LoRA (`r = 16, alpha = 32`) GRPO (`G = 8`, KL $\beta = 0.02$ via PEFT `disable_adapter()` against frozen $\pi_0$, live Python subprocess unit-test rewards, matched `45,000`-token budget, `2` seeds `{42, 43}` = **`48` complete RL trajectories**, `0` training infrastructure errors).
3. **Strict equal cardinality ($m = 4$) & 100% $\pi_0$ / cost logging:** Every panel contains exactly `4` disjoint 48-task candidate environments (`E_high_rho`, `E_uniform_mix`, `E_easy_saturated`, `E_hard_frontier`) with explicit $\pi_0$ baseline utility $u_0$ and token budget $B$ logged on `96 / 96 (100%)` arm-budget cells (`0 / 985` in the historical archive).

## Key verified post-freeze results (`48 / 48` RL trajectories, `6` disjoint multi-seed primary `B2_final` panels)

| Selector | Primary Sampled (`G=4`) Regret ($\downarrow$) | Sampled Lift vs $\pi_0$ | Sampled Wins | Greedy (`T=0`) Regret ($\downarrow$) | Greedy Lift vs $\pi_0$ | Greedy Wins | Exact $p$ vs Anarres (Greedy Regret / Lift) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`anarres_rho` / `anarres_rho_sqrt_H`** | **`0.2255`** | **`+3.28 pp`** | **`4 / 6`** | **`0.1111`** | **`+3.65 pp`** | **`4 / 6`** | -- |
| Historical 51-study surrogates (4 models)\* | `0.2255` | `+3.28 pp` | `4 / 6` | `0.1111` | `+3.65 pp` | `4 / 6` | tie (driven by `source_native_measurement_score = rho`) |
| `heuristic_always_easiest` / `shortest` | `0.2993` | `+2.37 pp` | `2 / 6` | `0.5524` | `+1.56 pp` | `2 / 6` | `0.0781` / `0.1250` (`4W/0T/2L`) |
| `heuristic_always_uniform` | `0.3607` | `+2.29 pp` | `1 / 6` | `0.7262` | `+1.46 pp` | `0 / 6` | **`0.0156`** / **`0.0156`** (`6W/0T/0L`) |
| `random_uniform` | `0.4398` | `+1.95 pp` | `0 / 6` | `0.5811` | `+1.77 pp` | `0 / 6` | **`0.0156`** / **`0.0156`** (`6W/0T/0L`) |
| `heuristic_always_hardest` | `0.8737` | `-0.16 pp` | `0 / 6` | `0.9345` | `+0.42 pp` | `0 / 6` | **`0.0156`** / **`0.0156`** (`6W/0T/0L`) |

\*Candid surrogate caveat: all four historical 51-study surrogates (`measurement_only_ridge`, `structured_pairwise_ranker`, `structured_plus_tfidf_ranker`, `empirical_bayes_domain_shrinkage_ranker`) match, rather than improve upon, domain-native `anarres_rho` because the portable `agentic_coding` schema maps `source_native_measurement_score` to $\rho(E)$.

### Additional verified findings

1. **Multi-panel sampled significance:** Across all `12` seed-averaged (`B1_mid + B2_final`) panels, `anarres_rho` reduces sampled regret vs `random_uniform` (`0.2591` vs `0.4537`, exact $p = 0.0464$; lift `+2.59` vs `+1.57 pp`, $p = 0.0344$) and vs `heuristic_always_hardest` (`0.9108`, $p = 0.0015$); across all `24` seed-level panels, regret vs `random_uniform` is `0.3661` vs `0.5171` ($p = 0.0346$, lift $p = 0.0111$). On `Qwen2.5-1.5B-Instruct`, `E_high_rho` sweeps `3 / 3` disjoint cohorts on sampled `pass@1` (`+6.41`, `+2.81`, `+5.78 pp`), while on `SmolLM2-1.7B-Instruct` it wins `cohort_A` (`+2.03 pp`), finishes second on `cohort_C` (`+3.12 pp` vs `-0.31 pp` for `Always-Uniform`), and regresses slightly on `cohort_B` (`-0.47 pp`).
2. **Prospective $\pi_0$ negative-lift audit (`96 / 96` cells logged):** `25 / 96 (26.0%)` sampled arm-budget cells (`20 / 96 = 20.8%` greedy) regress below $\pi_0$ (worst regression `-6.25 pp` on `Qwen2.5-1.5B cohort_B E_hard_frontier s42`). On greedy `pass@1`, `anarres_rho` achieves positive lift on `6 / 6` primary panels (`0.00 pp` harm), whereas `Always-Uniform` regresses on `2 / 6` panels.
3. **Prospective confirmation of equal-cardinality abstention null (`H3`):** With cardinality fixed identically at $m = 4$ (`cardinality_only` undefined / constant) and `0` tied panels, un-z-scored `raw_margin` ROC AUC is `0.4714` (`p_perm = 0.602`, 12 seed-averaged panels) and `0.4580` (`p_perm = 0.576`, 24 seed-level panels), and `margin_z` is `0.5286` / `0.4860`, prospectively confirming Round 4's negative diagnostic that raw ranking margins do not reliably predict panel regret once tie and cardinality confounds are removed.

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/run_prospective_surrogate_protocol.py \
  score \
  --arms-dir experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/results/rl_arms \
  --results-dir experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/results
```
