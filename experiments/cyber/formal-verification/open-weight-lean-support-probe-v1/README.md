# Open-weight Lean 4 starting-policy qualification and probe harness

**Status:** `source_qualified_awaiting_free_gpu` (12-26-2026). Lean 4.22 +
Mathlib source qualification is complete across all 426 validation-only tasks
(`minif2f-lean4` validation and `proofnet-v3-lean4` validation; sealed test
splits remain untouched). GPU rollouts for the two nominated trainable
open-weight provers (`deepseek-ai/DeepSeek-Prover-V2-7B` and
`Goedel-LM/Goedel-Prover-V2-8B`) are staged and ready for 1-command execution
once an 80 GB GPU is free.

## Why this exists

In Vero formal-verification development measurements, Leanstral v5 achieved
`0 / 2,776` strict successes under its 50-turn contract, while GPT-5.6 Sol
achieved `1,653 / 2,776` strict successes and passed readiness but is hosted
and untrainable. Qualifying trainable open-weight Lean 4 policies requires:

1. deterministic Lean 4 kernel header qualification before spending GPU compute,
2. strict integrity taint rejection (`sorry`, `admit`, custom axioms, `unsafe`,
   `native_decide`, unapproved kernel axioms),
3. strict separation of infrastructure timeouts/errors from scientific reward 0,
4. exact pre-RL Anarres GRPO coordinates (`rho` usable signal density per 1M
   generated tokens, `H` effective coverage, `pass@1`, `pass@8`, mixed groups).

## Source-qualification finding (Lean 4.22 + Mathlib, 426 validation tasks)

| Candidate environment | Source split | Pool total | Lean 4.22 qualified (20s cap) | Qualification rate | Frozen probe panel |
| --- | --- | --- | --- | --- | --- |
| `minif2f_val_foundations` | `UDACA/minif2f-lean4` (`validation`) | 164 | 106 | 64.6% | 48 |
| `minif2f_val_olympiad` | `UDACA/minif2f-lean4` (`validation`) | 80 | 0 | 0.0% | 0 |
| `proofnet_val_undergrad` | `UDACA/proofnet-v3-lean4` (`validation`) | 182 | 165 | 90.7% | 47 (unique) |
| **Total** | **Validation only (0 test tasks)** | **426** | **271** | **63.6%** | **95 (unique)** |

Even after normalizing legacy granular `Mathlib.*` imports to `import Mathlib`,
`271 / 426 (63.6%)` validation statements compile within a 20-second per-task
timeout on a shared host: `90.7%` (`165 / 182`) on `proofnet_val_undergrad` and
`64.6%` (`106 / 164`) on `minif2f_val_foundations`, versus `0.0%` (`0 / 80`) on
`minif2f_val_olympiad` (an earlier quieter-host pass qualified `30 / 80`
olympiad and `142 / 164` foundations headers, demonstrating both Lean 4.22
header fragility and cold-import wall-clock sensitivity under host contention).
Skipping source qualification would therefore conflate broken or timed-out
theorem headers with policy inability.

## Reproduce and test

Unit tests (CPU-only, deterministic):

```bash
uv run --group surrogate-test python -m unittest discover \
  -s experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/tests \
  -p 'test_*.py' -v
```

Execute the GPU starting-policy probe once an 80 GB GPU is free (note: pass an
integer index to `CUDA_VISIBLE_DEVICES` for `vllm 0.9.2`):

```bash
CUDA_VISIBLE_DEVICES=0 python \
  experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/run_open_lean_probe.py \
  --lean-project /path/to/lean422_mathlib_project \
  --output-dir experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/results
```

## Claim boundary

This record verifies Lean 4.22 + Mathlib source qualification across 426
validation-only tasks (`271 / 426` qualified under a 20s per-task cap) and
freezes 95 unique tasks across 2 nonempty candidate environments (`48`
`minif2f_val_foundations`, `47` `proofnet_val_undergrad`; `0/80`
`minif2f_val_olympiad`) with a tested fail-closed kernel-grading harness. It
does not open sealed test splits, contains no GPU rollout outcomes yet, and
does not establish trainable-policy support or downstream RL training utility.
