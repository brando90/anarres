# Results: Pre-Registered Multi-Family Natural-Environment Prospective Math RL (`prospective-natural-math-rl-v2`)

**Doc link:** `experiments/surrogate-models/prospective-natural-math-rl-v2/results.md`
**Status:** DONE (`144 / 144` arms harvested and scored `12-30-2026`; pre-registered `H1` NOT confirmed after Holm correction)
**Last updated:** `12-30-2026`

## Phase Table

| Phase | Status | Evidence |
| --- | --- | --- |
| Phase 0: Exact-rational qualification & 6-cohort natural split (`2,016` unique tasks) | DONE | `cohorts_file_sha256: 6ee2db9c2077eade...` |
| Phase 1: 3-family x 6-cohort pre-RL probes & matched-contract $\pi_0$ `D_eval` (`18/18`) | DONE | `results/probes/probe_*.json` (`18/18`) |
| Pre-RL Freeze & Pre-Registration (`PREREG.md` + SHA-256 forecast committed) | DONE | `results/FROZEN_NATURAL_MATH_FORECAST.json` (`content_sha256: 331e0ac080ab98fa...`) |
| Phase 2: 144 matched-budget (`60,000` tok) GRPO RL runs (`3` families x `6` cohorts x `4` envs x `2` seeds) | DONE | `144/144` arms, `0` infra errors, `60,002-71,540` tokens/arm; `results/rl_arms/` (mercury2 GPUs `2,3,8,9`, `12-29-2026` to `12-30-2026`) |
| Phase 3: Process-separated SHA-256-verified scoring & cohort-blocked Holm tests | DONE | `results/NATURAL_MATH_PROSPECTIVE_SCORE.json`; local rescoring byte-identical to the mercury2 score; forecast SHA-256 verified |

## Pre-RL Summary

All `18 / 18` Phase-1 starting-policy probes across `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`, and `Granite-3.3-2B-Instruct` completed cleanly (`0` execution errors) and froze before RL. Pre-RL `anarres_rho` separates from `baseline_closest_to_50pct` on `12 / 18` panels, `heuristic_always_uniform` and `heuristic_always_hardest` on `18 / 18`, `heuristic_always_easiest` and `heuristic_always_shortest` on `4 / 18` (`4/6` Granite cohorts where `E_gsm8k_short` saturates at `89%-93%`), and `baseline_max_mixed_group_frac` on `3 / 18`.

## Final Results (scored `12-30-2026`, exactly as pre-registered)

Primary endpoint: seed-averaged sampled `pass@1` (`G=4`) normalized allocation regret, `n=18` panels, `K=6` cohort blocks, one-sided cohort-blocked sign-flip test (`2^6`), Holm over the 4 primary baselines.

| Selector | Sampled regret | Lift (pp) | Cohorts won by `anarres_rho` | Raw `p` | Holm-4 `p` | Greedy regret | Greedy Holm-4 `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anarres_rho` | `0.2406` | `+2.14` | - | - | - | `0.2608` | - |
| `baseline_closest_to_50pct` | `0.4038` | `+1.21` | `5/6` | `0.0312` | `0.125` | `0.3604` | `0.141` |
| `heuristic_always_easiest` | `0.4296` | `+1.35` | `5/6` | `0.0312` | `0.125` | `0.4414` | `0.125` |
| `heuristic_always_uniform` | `0.6405` | `+0.94` | `5/6` | `0.0312` | `0.125` | `0.5403` | `0.094` |
| `random_uniform` | `0.5211` | `+1.10` | `5/6` | `0.0312` | `0.125` | `0.5020` | `0.062` |
| `baseline_max_H` (= `max_mixed_group_frac`, non-primary) | `0.2355` | `+2.08` | `2/6` (3 ties) | `0.6250` | - | `0.3150` | - |
| `anarres_rho_sqrt_H` (post-hoc, exploratory) | `0.1909` | `+2.29` | - | - | - | `0.3164` | - |

- **H1 (primary): NOT confirmed.** Every raw cohort-blocked `p` is `0.0312` and every Holm-4 `p` is `0.125 > 0.05`.
- **Design floor (found after scoring, pure arithmetic):** with `K=6` blocks the smallest raw one-sided `p` is `1/64`, so Holm over 4 comparators cannot go below `4/64 = 0.0625`. The pre-registered test could not confirm `H1` at `0.05` even with a perfect sweep. This is a power flaw in the design, not evidence for or against `rho`.
- **H2 (greedy, lift, harm):** lowest greedy regret (`0.2608`), but no Holm-4 `p` below `0.05` (best: Random `0.0625`).
- **H3 (equal-cardinality abstention): unsupported.** `raw_margin` ROC AUC `0.525`, `margin_z` AUC `0.500` (primary) and `0.3625` (greedy); `8/18` failures with regret `> 0.10`.
- **Not separable from simple rules:** `max_H` and `max_mixed_group_frac` select the same arm; they are nominally lower in sampled regret (`0.2355` vs `0.2406`) with `3/6` cohorts tied and raw `p=0.625`, so they are statistically indistinguishable from `anarres_rho`. Post-hoc `rho*sqrt(H)` (`0.1909`) is exploratory only.
- **Harm:** `43/144` sampled and `42/144` greedy arms finish below `pi0` (worst sampled `-7.19` pp, worst greedy `-10.00` pp).
- **Cost:** mean `525,339` probe tokens per panel, `2.2x` the `4 x 60,000` target tokens of training one seed of every candidate (`2.0x` the realized mean of `64,204` tokens per arm; generated-token accounting only).
- **Pre-RL separation (frozen before RL):** `12/18` vs closest-to-50%, `18/18` vs Uniform and Hardest, `4/18` vs Easiest and Shortest, `3/18` vs `max_H` and `max_mixed_group_frac`.

## Provenance

- Score JSON SHA-256 verified against `forecast_file_sha256: ca3ada67ea41f5b4...`; local rescoring equals the mercury2 score exactly.
- Run directory (mercury2, kept): `anarres_wave1229/` on the scratch volume (logs, queue, arms). GPUs `2,3,8,9` free; no RAMDISK in use.
- Cash spend: `$0.00`.

**TLDR-end:** [anarres: prospective-natural-math-rl-v2] `144/144` arms scored; pre-registered `H1` not confirmed after Holm (`p=0.125`), `rho` is statistically indistinguishable from `max_H`, probing costs `2.2x` the target tokens of one training sweep; `$0.00`.
