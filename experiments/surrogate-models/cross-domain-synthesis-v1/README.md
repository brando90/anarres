# Cross-domain synthesis, publication figures, and LaTeX macro pipeline

**Status:** Complete reproducible synthesis pipeline (Round-3 v2, 12-26-2026).

## Purpose

Aggregates verified results across all 18 independent Anarres interventions
across 10 domains directly from 27 authoritative SHA-256-hashed JSON artifacts (zero hardcoded
numbers), enforces strict per-intervention chronology separation
(`prospective`, `prospective_with_caveat`, `prospective_negative`, `shadow`,
`retrospective`, `source_qualification_only`), renders five publication-ready
Okabe-Ito TrueType vector figures (PDF and PNG, `pdf.fonttype = 42`), and emits
`results/paper_macros.tex` so the ICML 2027 manuscript never drifts from
measured outputs.

## Reproduce and verify

```bash
python3 experiments/surrogate-models/cross-domain-synthesis-v1/build_cross_domain_synthesis.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/cross-domain-synthesis-v1/tests -p 'test_*.py' -v
```

## Outputs

- `results/cross_domain_synthesis_summary.json`: 21-file SHA-256 provenance
  ledger and 13-intervention per-intervention chronology table.
- `results/paper_macros.tex`: auto-generated LaTeX `\newcommand` macros for all
  headline numerical claims.
- `results/figures/fig1_cross_domain_chronology_evidence.{pdf,png}`
- `results/figures/fig2_zero_leakage_surrogate_risk_coverage.{pdf,png}`
- `results/figures/fig3_composition_entropy_and_scale_transfer.{pdf,png}`
- `results/figures/fig4_formal_verification_qualification_and_support.{pdf,png}`
- `results/figures/fig5_pi0_recovery_intervention.{pdf,png}`
