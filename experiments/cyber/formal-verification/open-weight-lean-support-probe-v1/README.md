# Open-weight Lean 4 starting-policy qualification and dual-prover support probe

**Status:** `dual_prover_gpu_probe_complete` (`12-28-2026`). Lean 4.22 + Mathlib
source qualification (`363 / 426 = 85.2%` qualified on a quiet RAMDISK host,
`144` unique tasks across all 3 validation environments: `48 / 48 / 48`; `0`
test tasks opened) and full GPU rollouts (`G = 8`, `1,152` rollouts per policy,
`2,304` total kernel-checked attempts) are complete for both nominated
open-weight provers (`deepseek-ai/DeepSeek-Prover-V2-7B` and
`Goedel-LM/Goedel-Prover-V2-8B`).

## Why this exists

In Vero formal-verification development measurements, Leanstral v5 achieved
`0 / 2,776` strict successes under its 50-turn contract, while GPT-5.6 Sol
achieved `1,653 / 2,776` strict successes and passed readiness but is hosted
and untrainable. Qualifying trainable open-weight Lean 4 policies requires:

1. deterministic Lean 4.22 kernel header qualification before spending GPU compute,
2. strict integrity taint rejection (`sorry`, `admit`, custom axioms, `unsafe`,
   `native_decide`, unapproved kernel axioms),
3. strict separation of infrastructure timeouts/errors from scientific reward 0,
4. exact pre-RL Anarres GRPO coordinates (`rho` usable signal density per 1M
   generated tokens, `H` effective coverage, `pass@1`, `pass@8`, mixed groups).

## Source-qualification finding (Lean 4.22 + Mathlib, 426 validation tasks)

| Candidate environment | Source split | Pool total | Lean 4.22 qualified (25s RAMDISK) | Qualification rate | Frozen probe panel |
| --- | --- | ---: | ---: | ---: | ---: |
| `minif2f_val_foundations` | `UDACA/minif2f-lean4` (`validation`) | 164 | 142 | 86.6% | 48 |
| `minif2f_val_olympiad` | `UDACA/minif2f-lean4` (`validation`) | 80 | 56 | 70.0% | 48 |
| `proofnet_val_undergrad` | `UDACA/proofnet-v3-lean4` (`validation`) | 182 | 165 | 90.7% | 48 |
| **Total** | **Validation only (0 test tasks)** | **426** | **363** | **85.2%** | **144 (unique)** |

An earlier shared-host 20s-cap pass qualified `271 / 426 (63.6%)` (`0 / 80`
olympiad under host contention), confirming cold-import wall-clock sensitivity.
Re-qualifying on a quiet RAMDISK host recovered `363 / 426 (85.2%)` and filled
all three 48-task probe environments (`144` unique tasks).

## Dual-prover GPU starting-policy support results (`G = 8`, `max_tokens = 1024`, Lean 4.22 kernel)

| Policy | Environment | Strict pass (`scored`) | `pass@1` (95% CI) | `pass@8` | Mixed groups | `rho` / 1M toks | `H` | Infra fails | Support gate |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Goedel-Prover-V2-8B` | `minif2f_val_foundations` | `269 / 378` | `70.8%` `[59.3%, 82.0%]` | `81.3%` | `15 / 48` | `209.6` | `0.274` | `6` (`1.6%`) | **PASS** |
| `Goedel-Prover-V2-8B` | `minif2f_val_olympiad` | `122 / 375` | `32.4%` `[22.4%, 42.4%]` | `52.1%` | `20 / 48` | **`239.5`** | **`0.387`** | `9` (`2.3%`) | **PASS** |
| `Goedel-Prover-V2-8B` | `proofnet_val_undergrad` | `25 / 384` | `6.5%` `[1.8%, 12.5%]` | `12.5%` | `6 / 48` | `69.6` | `0.119` | `0` (`0.0%`) | FAIL |
| `DeepSeek-Prover-V2-7B` | All 3 environments | `0 / 1,152` | `0.0%` | `0.0%` | `0 / 144` | `0.0` | `0.000` | `0` (`0.0%`) | FAIL |

### Key scientific findings

1. **Trainable open-weight support gate unlocked:** `Goedel-LM/Goedel-Prover-V2-8B`
   (Apache-2.0) achieves `416 / 1,137 (36.6%)` strict Lean 4.22 + Mathlib kernel
   passes (`15` infra timeouts kept strictly unscored; `34` integrity taints
   rejected) and passes the support gate on both miniF2F environments.
2. **Non-monotone signal density (`rho`) vs naive difficulty/length heuristics:**
   Under `Goedel-Prover-V2-8B`, `minif2f_val_olympiad` achieves the highest usable
   signal density (`rho = 239.5`, `H = 0.387`, `41.7%` mixed groups) despite lower
   `pass@1` (`32.4%`) and longer rollouts than `minif2f_val_foundations` (`70.8%`,
   `rho = 209.6`, `H = 0.274`), while `proofnet_val_undergrad` fails the support
   gate (`6.5%`, `6/48` mixed groups, `rho = 69.6`).
3. **Starting-policy failure mode caught before spending RL compute:** Under the
   exact same 1,024-token non-CoT Lean 4.22 contract (even with its native chat
   template), `DeepSeek-Prover-V2-7B` collapses (`0 / 1,152` passes, `0` infra
   failures) due to repetitive `<;> norm_num <;> ring` tactic loops, directly
   demonstrating why Anarres's pre-RL support probe prevents wasted RL sweeps.

## Reproduce and test

```bash
uv run --group surrogate-test python -m unittest discover \
  -s experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/tests \
  -p 'test_*.py' -v
```
