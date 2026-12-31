# Experiments

Experiments are organized by scientific domain. Each directory explains its
scientific question, connects study evidence to reusable implementations,
and provides the configurations and analyses needed to inspect its results.

The root [research-program table](../README.md#research-program) summarizes the
released scientific work. The [workstream registry](../WORKSTREAMS.md) connects
each program to its GitHub issue queue and discussion channel.

Cross-domain research designs remain separate from released domain evidence.
The [surrogate-model program](surrogate-models/) studies whether cross-domain
experimental records and pre-training evidence can forecast environment
utility, regressions, and cost under a fixed research budget. Its current
artifacts specify a replay benchmark and learned multimodal model program; they
do not release a validated general predictor.

The [12-30-2026 math design check](08_math_selector_feasibility_start_30Dec2026/results.md)
tests whether a cheaper probe makes five comparisons possible before training.
Density and coverage differed in four of eight cohorts, too few to establish
superiority at the planned significance threshold.

The [healthcare program](healthcare/) begins with clinical-documentation
environment selection on public synthetic and mock encounters. It currently
releases source and evaluation-data qualification, starting-model measurement
and scoring code, and a prospective protocol. It does not release trained-model
outcomes or evidence of clinical effectiveness.
