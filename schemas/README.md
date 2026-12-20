# Schemas

Schemas are versioned contracts between data systems, packages, experiments, and external artifacts.

Schema identifiers are immutable. Backward-compatible clarification may update documentation, while a structural or semantic change creates a new schema version. Claim-bearing artifacts must record the exact schema identifier they use.

The first release uses JSON Schema for portability. High-volume records may use Parquet or Arrow while retaining equivalent metadata contracts.

The adapter descriptor under `schemas/adapters/` governs compatibility between
the native CLI and separately installed domain tools. Environment records under
`schemas/environments/` preserve measured evidence independently of the
executable that produced it.

Workflow plans under `schemas/workflows/` describe deterministic, outcome-blind
execution plans. They do not authorize submission to a scheduler or replace a
domain runtime.

Domain decision schemas retain the inputs needed by evidence-bound adapters.
[`finance-candidate-panel.v1.schema.json`](finance-candidate-panel.v1.schema.json)
describes complete finance candidate panels for ranking, baseline comparison,
and abstention.

Evaluation schemas preserve portable diagnostic inputs without replacing
domain-native evidence. The behavioral-pressure input pins trait definitions,
detectors, reference-set validation, context, missingness, reinforcement, and
readout identity while keeping descriptive pressure separate from downstream
trait prediction.
