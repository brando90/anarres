# Predictable post-training for healthcare AI

Healthcare systems must preserve clinically important facts while adapting to
specialties, workflows, documentation styles, and local policies. Aggregate
benchmark gains can hide regressions in medication details, allergies,
diagnoses, or plans.

This program asks whether measurements collected from a starting model can
predict which healthcare training environment will improve a held-out workflow
at a fixed training budget and where performance may regress.

## Current project

[`clinical-documentation-environment-selection/`](clinical-documentation-environment-selection/)
defines the first study. It uses public synthetic or mock clinical encounters
to compare cost-matched note-generation environments. The protocol keeps
benchmark performance, overall note quality, correction burden, and
clinically important regressions separate.

The project currently releases source and evaluation-data qualification,
starting-model measurement and scoring code, automatic-evaluator and
clinician-agreement gates, and a prospective study protocol. It does not
release a trained clinical model or evidence that one candidate environment is
best.

## Scope

The current work concerns clinical documentation research on public data. It
does not provide medical advice, automate care decisions, or evaluate the
appropriateness of treatment. Any claim about real clinical use requires
separate evaluation with qualified clinicians and representative deployment
data.
