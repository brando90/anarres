# Prospective Natural-Environment Lean 4.22 GRPO RL Study (`Goedel-Prover-V2-8B`)

**Status:** Complete post-freeze harvest (`12-29-2026`, `8 / 8` GRPO runs completed, `$0.00` cash spend, RAMDISK cleaned and GPUs released).
- **Pre-RL Freeze Commit (before RL execution):** [`77a5bf9`](https://github.com/brando90/anarres/commit/77a5bf9)
- **Frozen forecast SHA-256:** `e5797b6a278b653436225c6a08d09dafd3c5ecf03c776151f7c9e5b6f267f96e` (verified in separate `--score` process)
- **Chronology tier:** `prospective_negative` (frozen forecast failed prospectively under an under-budgeted `24,000`-token regime yielding `0-3` gradient updates per arm)

## Experimental design

1. **Zero $\pi_0$-label environment engineering:** From the `144` qualified validation tasks (`48` each from `minif2f_val_foundations`, `minif2f_val_olympiad`, and `proofnet_val_undergrad`; `0` test tasks opened), deterministic hash partitioning created a sealed balanced held-out `D_eval` (`36` tasks: `12` per source) and `4` strictly disjoint natural candidate environments (`n = 27` tasks each): `env_minif2f_foundations`, `env_minif2f_olympiad`, `env_proofnet_undergrad`, and `env_uniform_source_mix` (`9` per source).
2. **RL protocol:** `Goedel-LM/Goedel-Prover-V2-8B` (`dfd02e6271a58375dfbf3ece0175277cf6b6a89a`, Apache-2.0) trained with pure `bfloat16` LoRA (`r = 16, alpha = 32`, `lr = 3e-5`, KL $\beta = 0.02$ via PEFT `disable_adapter()`), `G = 8`, `prompts_per_step = 2`, target budget `24,000` generated tokens (`max_new_tokens = 768`), live fail-closed Lean 4.22 + Mathlib RAMDISK kernel grading (`25s` timeout, `0` infra timeouts folded into reward `0`), across `2` seeds (`{42, 43}`) = `8` complete RL trajectories.

## Harvested outcomes (`8 / 8` arms, `D_eval = 36` tasks, `eval_g4` `HF bfloat16 G = 4`, `max_new_tokens = 768`)

| Candidate environment | Pre-RL $\rho$ (1M tok) | Pre-RL `pass@1` | Seed 42 `eval_g4` (nz steps) | Seed 43 `eval_g4` (nz steps) | Mean `eval_g4` `pass@1` | Delta vs zero-update control (`21.53%`) | Delta vs unmatched vLLM probe (`29.17%`) | Norm. utility | Train / Eval infra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `env_minif2f_foundations` | `216.9` | `76.4%` | `25.69%` (`3`) | `21.53%` (`1`) | **`23.61%`** | `+2.08 pp` | `-5.56 pp` | `1.0000` | `0 / 3` |
| `env_proofnet_undergrad` | `79.3` | `8.3%` | `22.92%` (`1`) | `21.53%` (`0`*) | `22.22%` | `+0.69 pp` | `-6.94 pp` | `0.2941` | `0 / 1` |
| `env_minif2f_olympiad` | `216.7` | `29.9%` | `20.83%` (`1`) | `22.92%` (`2`) | `21.88%` | `+0.35 pp` | `-7.29 pp` | `0.1176` | `11 / 0` |
| `env_uniform_source_mix` | **`227.9`** | `41.5%` | `22.22%` (`2`) | `21.06%` (`2`) | `21.64%` | `+0.12 pp` | `-7.52 pp` | `0.0000` | `0 / 2` |

\*`env_proofnet_undergrad s43` executed `0` non-zero-advantage gradient updates (`B = 0` initialized LoRA weights remained identically equal to unmodified $\pi_0$), providing an exact matched-contract zero-update control (`30 / 143` scored attempts, `pass@1 = 21.53%`, `pass@4 = 33.33%`).

## Predictor scorecard (frozen pre-RL forecast verified before opening outcomes)

| Predictor | Chosen environment | Eval `pass@1` | Normalized regret ($\downarrow$) | Pairwise ordering ($\uparrow$) |
| --- | --- | ---: | ---: | ---: |
| `heuristic_always_shortest` | `env_minif2f_foundations` | `23.61%` | **`0.0000`** | **`0.6667`** |
| `heuristic_always_easiest` | `env_minif2f_foundations` | `23.61%` | **`0.0000`** | `0.5000` |
| `random_uniform` | Uniform over 4 | `22.34%` | `0.6471` | `0.5000` |
| `heuristic_always_hardest` | `env_proofnet_undergrad` | `22.22%` | `0.7059` | `0.5000` |
| `anarres_rho` | `env_uniform_source_mix` | `21.64%` | `1.0000` | `0.3333` |
| `anarres_rho_sqrt_H` | `env_uniform_source_mix` | `21.64%` | `1.0000` | `0.1667` |
| `heuristic_always_uniform` | `env_uniform_source_mix` | `21.64%` | `1.0000` | `0.2500` |

## Candid scientific diagnosis

1. **Severe under-budgeting (`0-3` gradient updates):** At `24,000` generated tokens (`3-4` steps of `16` rollouts), arms completed `0-3` non-zero-advantage updates (`mean = 1.5`). All `8 / 8` arms achieved identical `pass@4 = 33.33%` (`12 / 36`), and total inter-environment `pass@1` spread (`1.97 pp`) was smaller than within-environment seed spread on `env_minif2f_foundations` (`4.17 pp`).
2. **Decoding-contract shift in unmatched probe baseline:** Comparing `HF bfloat16` (`G = 4`, `max_new_tokens = 768`) post-RL evaluations against the earlier `vLLM` probe baseline (`G = 8`, `max_tokens = 1024`, `29.17%`) induced an apparent `-5.56` to `-7.52 pp` drop even on the `0`-update control (`21.53%`), underscoring why $\pi_0$ must be evaluated under the exact matched post-RL decoding contract.
3. **Near-tied pre-RL $\rho$ on the top three natural slices:** Pre-RL $\rho$ on `env_uniform_source_mix` (`227.9`), `env_minif2f_foundations` (`216.9`), and `env_minif2f_olympiad` (`216.7`) fell well within overlapping bootstrap intervals, so this tiny-budget natural Lean 4.22 panel stands as an honest prospective negative boundary result.

## Reproduce

```bash
uv run python experiments/cyber/formal-verification/prospective-lean4-grpo-v1/run_lean4_prospective_grpo.py score \
  --output-dir experiments/cyber/formal-verification/prospective-lean4-grpo-v1/results \
  --arms-dir experiments/cyber/formal-verification/prospective-lean4-grpo-v1/results/rl_arms
```
