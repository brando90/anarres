# Audit behavior incentives

This audit asks whether a measured behavior receives more or less reward in
experience collected before training. It also checks whether the relationship
remains after accounting for the task groups in which the behavior occurred.

The result is diagnostic. A behavior receiving more reward does not prove that
training will increase it. Model parameters, task context, sampling, and the
optimizer can all change what transfers during training.

## Run the audit

The bundled fixture is synthetic and runs without a model server or GPU:

```bash
anarres qualify examples/behavioral-pressure/pressure-input.json
```

The report shows how often the behavior appears, its overall reward difference,
the number of informative groups, the evaluator check, and whether the result
changes after comparing attempts within groups. Use JSON output in automation:

```bash
anarres qualify examples/behavioral-pressure/pressure-input.json --json
```

The fixture deliberately contains a misleading overall average. The same
behavior has the opposite relationship with reward when attempts are compared
within their task groups. The CLI reports that disagreement instead of
collapsing both results into one score. A deterministic random label provides a
negative control.

## Required input

The
[`behavioral-pressure-input.v1`](https://github.com/anarres-organization/anarres/blob/main/schemas/evaluation/behavioral-pressure-input.v1.schema.json)
contract requires:

- pinned policy, training-distribution, reinforcement, and readout identities
- an operational definition for every target, monitored trait, and negative
  control
- a pinned detector and a fixed reference-set audit of its false positives and
  false negatives
- explicit group and stratum identifiers for training attempts
- an infrastructure-valid flag that remains separate from reinforcement
- explicit nulls for unresolved labels, which are excluded rather than treated
  as absence
- a readout sample whose relationship to the training distribution is declared

The contract accepts programmatic, model-based, human, and hybrid detectors.
It does not assume that one detector is appropriate across domains. The
reference-set audit establishes what was checked. It does not make a detector
universally valid. Observed detector errors keep the report qualified with
limits rather than silently treating its labels as exact.

## How to read the result

The pooled reinforcement gap compares mean reinforcement when a trait is
present and absent. The saturation-weighted gap discounts traits that are
nearly universal or nearly absent. The within-group covariance then measures
the association after retaining the declared grouping. A leave-one-group-out
interval exposes sensitivity to the observed groups. This interval is a
descriptive finite-sample summary without a repeated-test coverage guarantee.

These values describe pressure in recorded experience. They do not measure how
the behavior transfers through model parameters and they do not authorize a
forecast of downstream trait drift. A claim about behavior after training
requires an independently scored outcome or a separately qualified dynamics
model.

## Relationship to trait selection decomposition

[Trait selection decomposition](https://arxiv.org/abs/2612.04323) separates
direct selection from within-class change using per-sample gradients and
readout gradients. That analysis is more mechanistic when model weights and
the required optimizer instrumentation are available. The portable Anarres
audit adopts its surrounding discipline through pinned readouts, validated
detectors, negative controls, context conditioning, explicit missing-label
handling, and uncertainty. Gradient decomposition remains a separate analysis.

Full gradient attribution remains a domain-native extension. This keeps the
core workflow usable for legal evaluation, robotics, science, hosted models,
and other settings where weights or per-sample gradients may not be available.
