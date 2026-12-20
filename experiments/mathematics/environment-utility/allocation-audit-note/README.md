# Allocation-audit note

**Status:** Retrospective CPU study note. The released mathematics record, ledgers, and checksums outside this folder are unchanged.

This note asks whether the frozen 14B `(rho, H)` allocation rule can keep low allocation regret after reading a sublinear sample of prompt groups. Issue #122 Stage 1 ruled out dark-matter power laws as a replacement for `(rho, H)`, so a cheaper probe of the same coordinates is the remaining positive follow-up on this panel.

## Question

Each 14B candidate environment contains 256 prompt groups. The released confirmation probe reads all 256 groups, then the frozen forecast selects one environment for the 8, 16, and 24 million generated-action-token budgets. Allocation regret is the observed best utility minus the selected utility, in percentage points.

The audit samples `q` groups per cell, recomputes leave-one-out `rho` and `H`, applies the frozen 14B forecast, and scores regret against the released two-seed mean utilities. A draw succeeds when regret stays within 1 percentage point at every budget.

## Reproduce

```bash
cd experiments/mathematics/environment-utility/allocation-audit-note
python -m unittest discover -s tests -p 'test_*.py'
python run_audit.py
```

The runner is CPU-only and uses the Python standard library. It reads the released 14B probe files, the frozen forecast, the decision-margin table, and the held-out evaluation IDs. Seed `20261214` and 10,000 draws are fixed in `run_audit.py`. Compact output is written to [`results/audit_summary.json`](results/audit_summary.json).

## Local reconstruction

The full 256-group reconstruction matches the released 14B coordinates and frozen forecast to floating-point tolerance. The held-out panel still contains 1,000 prompts with no exact overlap against the 14B training cells. The full-panel forecast selects HL, with mean allocation regret 0.288 percentage points. That matches the released 14B score.

| Groups per cell | Probe-token share | Draws within 1 pp | Mean allocation regret (pp) |
| ---: | ---: | ---: | ---: |
| 16 | 6.25% | 8,499 / 10,000 (84.99%) | 0.629 |
| 32 | 12.50% | 9,477 / 10,000 (94.77%) | 0.378 |
| 48 | 18.75% | 9,845 / 10,000 (98.45%) | 0.311 |
| 64 | 25.00% | 9,956 / 10,000 (99.56%) | 0.293 |
| 128 | 50.00% | 10,000 / 10,000 (100%) | 0.288 |
| 256 | 100% | 10,000 / 10,000 (100%) | 0.288 |

At 48 of 256 groups, 9,845 of 10,000 local draws stayed within 1 percentage point of the observed best at all three budgets. Mean sampled probe cost was 18.75% of the full 14B confirmation tokens. On this release, success at that sample size also equals agreement with the full-panel HL choice, because only HL keeps worst-budget regret within 1 percentage point.

These draws reuse the released prompts, trajectories, and outcomes. They measure sampling variation on one frozen panel.

## External reference

The 14 Dec 2026 result in [`brando90/sublinear-scalable-oversight` experiment 06](https://github.com/brando90/sublinear-scalable-oversight/blob/main/experiments/06_sublinear_audit_of_anarres_environment_utility_start_14Dec2026/results.md) reported that probing 48 of 256 prompt groups kept allocation regret within 1 percentage point in 9,840 of 10,000 test draws (98.4%). That cited figure is the external record. The table above is the local reconstruction on the current released files, with a separate sampler and a single 10,000-draw stream.

Experiment 06 also reported that a conservative unread-record certificate first passed at 254 groups, and that always choosing HL tied the full forecast. Those certification and baseline findings stay in the external record.

## Scope

This note does not change the frozen mathematics protocol, the 14B forecast, or the uniform-mixture stress test. It does not certify utility on a new composition or domain. Probe-cost savings here are counterfactual reads of saved Stage-D records.
