# Cross-domain synthesis, publication figures, and LaTeX macro pipeline

**Status:** Complete reproducible synthesis pipeline (12-26-2026).

## Purpose

Aggregates verified results across all ten Anarres research workstreams directly
from authoritative released JSON artifacts, verifies SHA-256 digests, enforces
strict chronology separation (`prospective`, `prospective_with_caveat`,
`prospective_negative`, `retrospective`, `source_qualification_only`), renders
four publication-ready Okabe-Ito vector figures (PDF and PNG), and emits
`results/paper_macros.tex` so the ICML 2027 manuscript never drifts from
measured outputs.

## Reproduce and verify

```bash
python3 experiments/surrogate-models/cross-domain-synthesis-v1/build_cross_domain_synthesis.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/cross-domain-synthesis-v1/tests -p 'test_*.py' -v
```

## Outputs

- `results/cross_domain_synthesis_summary.json`: SHA-256 provenance ledger and
  10-workstream chronology table.
- `results/paper_macros.tex`: auto-generated LaTeX `\newcommand` macros for all
  headline numerical claims.
- `results/figures/fig1_cross_domain_chronology_evidence.{pdf,png}`
- `results/figures/fig2_zero_leakage_surrogate_risk_coverage.{pdf,png}`
- `results/figures/fig3_composition_entropy_and_scale_transfer.{pdf,png}`
- `results/figures/fig4_formal_verification_qualification_and_support.{pdf,png}`
