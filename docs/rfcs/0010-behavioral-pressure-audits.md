# RFC 0010: Portable behavioral-pressure audits

- Status: proposed
- Date: 2026-12-08

## Context

Existing qualification checks whether an environment is valid, executable,
and capable of producing usable evidence under a pinned policy. It does not
show whether reinforcement favors a monitored behavior or whether an apparent
association is created by pooling unlike contexts.

Recent work on trait selection decomposition shows why this distinction
matters. A positive reinforcement gap is neither necessary nor sufficient for
downstream trait change. The result can also depend on how traits are defined,
which readout distribution is used, how unresolved labels are handled, and
whether analysis conditions on context.

## Decision

The core CLI accepts a portable behavioral-pressure input through the existing
`anarres qualify` command. The input pins the policy, training distribution,
reinforcement contract, readout, trait definitions, and detector revisions. It
also requires a detector reference-set audit, explicit missing labels,
infrastructure validity, group and stratum identifiers, and the declared
relationship between training and readout samples.

The Rust core computes trait rates, pooled reinforcement gaps,
saturation-weighted gaps, equal-group within-context covariances, stratum
diagnostics, and leave-one-group-out intervals. It flags sign disagreement
between pooled and conditioned results. Negative controls are supported and a
report without one remains qualified with limits.

Every report carries an interpretation boundary. The quantities are
descriptive diagnostics under the recorded policy and contract. They do not
measure gradient transfer and do not predict trait drift without downstream
validation or a separately qualified dynamics model.

Trait inference remains domain-specific. Adapters may use programmatic checks,
human review, model-based detectors, or hybrids, but must expose their pinned
identity and reference-set errors. Gradient-based decomposition may remain in
a domain study when weights, per-sample gradients, and optimizer semantics are
available. The portable core provides the descriptive audit shared across
weight-accessible and black-box systems.

## Consequences

Qualification can now expose pressure on target behaviors and negative
controls without replacing domain-native evidence or requiring model weights.
Context artifacts and detector uncertainty remain visible. The same record can
be checked quickly in local workflows and CI.

The audit adds no causal claim. It cannot determine whether a behavior will
increase after training, distinguish every source of within-class change, or
validate a detector beyond its declared reference set. Those questions require
additional experiments.

## References

- [RL Dynamics: A New Perspective on RLHF and Emergent Misalignment](https://www.apolloresearch.ai/science/rl-dynamics-trait-selection-decomposition)
- [Trait selection decomposition paper](https://arxiv.org/abs/2612.04323)
- [Apollo Research RL dynamics code](https://github.com/ApolloResearch/rl-dynamics)
