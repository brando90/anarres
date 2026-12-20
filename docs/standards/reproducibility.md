# Reproducibility standard

A released experiment must identify enough information to reconstruct its main scientific claims.

## Required elements

- Experiment and protocol version
- Primary estimand and experimental units
- Development and prospective partitions
- Source and task identities
- Model, tokenizer, and software revisions
- Training and evaluation contracts
- Random seeds
- Generated-token accounting
- Checkpoint schedule
- Infrastructure and scientific failure accounting
- Artifact references and content digests
- Analysis entry point
- Known deviations and superseded runs

## Prospective work

Forecasts and candidate identities are frozen before prospective outcomes are inspected. A correction creates a new artifact with an explicit relationship to the previous version. It does not modify the original freeze in place.

## Failure semantics

Infrastructure failures, verifier failures, context-limit events, scientific reward zero, and excluded observations are distinct outcomes. Aggregation must not silently convert between them.

## Inspectable evidence releases

A mature study may provide a compact evidence index that maps each scoped claim and boundary to its supporting artifacts. The index should identify the evidence tier, independent experimental unit, reproduction command, and measurement-cost scope. It remains a navigational layer over the originating forecasts, outcomes, and analyses rather than a new source of scientific truth.

Study-local evidence indexes do not create a universal predictive schema. Shared forecast and score records should be introduced only after multiple native study lifecycles establish a stable common contract, as described in [RFC 0004](../rfcs/0004-predictive-decision-records.md). The [mathematics environment-utility release](https://github.com/anarres-organization/anarres/tree/main/experiments/mathematics/environment-utility#inspect-the-study) provides the reference implementation.

## Repository checks

Software conformance and scientific reproduction remain separate:

```bash
make check
make study-check
```

The first command tests maintained code, schemas, and interfaces. The second
recomputes compact claim-bearing records and maintained adapter outputs, then
checks that reproduction leaves tracked artifacts unchanged. The extended
suite adds exhaustive isolated releases:

```bash
make study-check-extended
```
