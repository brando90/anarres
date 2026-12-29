# Results: Prospective Lean 4.22 Natural-Environment GRPO RL (`Goedel-Prover-V2-8B`)

**Doc link:** `experiments/cyber/formal-verification/prospective-lean4-grpo-v1/results.md`
**Status:** COMPLETE (`12-29-2026`, `8 / 8` GRPO runs harvested, RAMDISK cleaned, GPUs released)
**Last updated:** `12-29-2026`

## Phase Table

| Phase | Status | Evidence |
| --- | --- | --- |
| Phase 1: Deterministic natural split + pre-RL forecast freeze | DONE | `results/FROZEN_LEAN4_PROSPECTIVE_FORECAST.json` (`sha256: e5797b6a278b6534...`) |
| Phase 2: 8-arm `Goedel-Prover-V2-8B` Lean 4.22 GRPO RL (`24,000` tok) | DONE | `results/rl_arms/lean4_arm_*.json` (`8 / 8` arms, `0-3` non-zero updates) |
| Phase 3: Process-separated SHA-256-verified scoring & matched-control audit | DONE | `results/LEAN4_PROSPECTIVE_GRPO_SCORE.json` (`forecast_sha256_verified = true`) |

## Bottom Line

Across `8 / 8` completed `Goedel-Prover-V2-8B` Lean 4.22 + Mathlib natural-environment GRPO runs (`4` natural environments x `2` seeds, `D_eval = 36`, `24,000` target tokens, `0` infra timeouts folded into reward `0`), frozen `anarres_rho` (`227.9` on `env_uniform_source_mix`) and `anarres_rho_sqrt_H` (`131.5`) incurred normalized regret `1.0000` (pairwise ordering `0.3333` / `0.1667`), whereas `heuristic_always_easiest` and `heuristic_always_shortest` selected `env_minif2f_foundations` (`23.61%`, regret `0.0000`). All `8 / 8` arms completed only `0-3` non-zero-advantage gradient updates (`pass@4 = 33.33%` identically across all `8` arms, total inter-env `pass@1` spread `1.97 pp` vs `4.17 pp` within-env seed spread on foundations), and the `0`-update `env_proofnet_undergrad s43` arm (`21.53%`) proved that the apparent `-5.56` to `-7.52 pp` drop against the earlier `vLLM G = 8` probe (`29.17%`) reflects decoding-contract shift rather than RL collapse.

**TLDR-end:** [anarres: prospective-lean4-grpo-v1] Harvested all 8/8 natural Lean 4.22 Goedel-8B GRPO runs (SHA-256 verified), confirmed an honest prospective negative under-budgeted boundary (`anarres_rho` regret `1.0000`, `0-3` gradient updates, zero-update matched control `21.53%`), verified RAMDISK cleanup and GPU release.
