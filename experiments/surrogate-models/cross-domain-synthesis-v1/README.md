# Cross-domain synthesis, publication figures, and LaTeX macro pipeline

**Status:** Complete reproducible synthesis pipeline (Round-5 Wave 12-28, 12-28-2026).

## Purpose

Aggregates verified results across all 19 evidence entries across 11 domain
labels directly from 30 authoritative SHA-256-hashed JSON artifacts, enforces
strict per-entry chronology separation (`prospective`,
`prospective_with_caveat`, `prospective_negative`, `shadow`, `retrospective`,
`source_qualification_only`), renders six publication-ready Okabe-Ito TrueType
vector figures (PDF and PNG, `pdf.fonttype = 42`), and emits
`results/paper_macros.tex` so the ICML 2027 manuscript stays synchronized with
measured outputs.

## Reproduce and verify

```bash
uv run --with matplotlib --group surrogate-test python \
  experiments/surrogate-models/cross-domain-synthesis-v1/build_cross_domain_synthesis.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/cross-domain-synthesis-v1/tests -p 'test_*.py' -v
```

## Outputs

- `results/cross_domain_synthesis_summary.json`: 30-file SHA-256 provenance
  ledger and 19-entry per-entry chronology table.
- `results/paper_macros.tex`: auto-generated LaTeX `\newcommand` macros for all
  headline numerical claims.
- `results/figures/fig1_cross_domain_chronology_evidence.{pdf,png}`
- `results/figures/fig2_zero_leakage_surrogate_risk_coverage.{pdf,png}`
- `results/figures/fig3_composition_entropy_and_scale_transfer.{pdf,png}`
- `results/figures/fig4_formal_verification_qualification_and_support.{pdf,png}`
- `results/figures/fig5_pi0_recovery_intervention.{pdf,png}`
- `results/figures/fig6_mbpp_prospective_pi0_surrogate.{pdf,png}`
