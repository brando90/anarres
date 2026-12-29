# Results: Pre-Registered Multi-Family Natural-Environment Prospective Math RL (`prospective-natural-math-rl-v2`)

**Doc link:** `experiments/surrogate-models/prospective-natural-math-rl-v2/results.md`
**Status:** RUNNING (pre-RL forecast and `PREREG.md` frozen `12-29-2026`; `0 / 144` RL arms launched yet)
**Last updated:** `12-29-2026`

## Phase Table

| Phase | Status | Evidence |
| --- | --- | --- |
| Phase 0: Exact-rational qualification & 6-cohort natural split (`2,016` unique tasks) | DONE | `cohorts_file_sha256: 6ee2db9c2077eade...` |
| Phase 1: 3-family x 6-cohort pre-RL probes & matched-contract $\pi_0$ `D_eval` (`18/18`) | DONE | `results/probes/probe_*.json` (`18/18`) |
| Pre-RL Freeze & Pre-Registration (`PREREG.md` + SHA-256 forecast committed) | DONE | `results/FROZEN_NATURAL_MATH_FORECAST.json` (`content_sha256: 331e0ac080ab98fa...`) |
| Phase 2: 144 matched-budget (`60,000` tok) GRPO RL runs (`3` families x `6` cohorts x `4` envs x `2` seeds) | PENDING | Launching after freeze commit |
| Phase 3: Process-separated SHA-256-verified scoring & cohort-blocked Holm tests | PENDING | After `144/144` arms complete |

## Pre-RL Summary

All `18 / 18` Phase-1 starting-policy probes across `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`, and `Granite-3.3-2B-Instruct` completed cleanly (`0` execution errors) and froze before RL. Pre-RL `anarres_rho` separates from `baseline_closest_to_50pct` on `12 / 18` panels, `heuristic_always_uniform` and `heuristic_always_hardest` on `18 / 18`, `heuristic_always_easiest` and `heuristic_always_shortest` on `4 / 18` (`4/6` Granite cohorts where `E_gsm8k_short` saturates at `89%-93%`), and `baseline_max_mixed_group_frac` on `3 / 18`.

**TLDR-end:** [anarres: prospective-natural-math-rl-v2] Pre-RL freeze and `PREREG.md` complete (`18/18` probes, SHA-256 `331e0ac080ab98fa...`); launching `144` matched-budget GRPO RL runs next.
