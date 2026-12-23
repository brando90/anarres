# Domain support

Anarres works across domains through adapters. An adapter may check source data,
run a starting model, reproduce a released study, or support a later training
comparison. The available stages differ by domain.

## What support means

- **Data checks** validate the tasks, evaluator inputs, and declared source.
- **Starting-model runs** collect repeated attempts before training.
- **Released evidence** reproduces a checked-in study result.
- **Outcome tests** compare a decision with later training outcomes.

Support for one stage does not imply support for the next. In particular, a
working data adapter does not establish that its measurements predict training
outcomes.

## Available workflows

| Domain | What you can run | Evidence available |
| --- | --- | --- |
| Mathematical reasoning | Process completed groups of repeated attempts | A four-scale environment-utility study |
| Formal verification | Check proof-task data and model-free tool execution | Training comparisons across Dafny and Verus. Vero remains at the pre-training measurement stage |
| Robotics | Check Can v1.4.1 data and inspect candidate environments | Prospective PushT, Can, and Square tests plus retrospective studies |
| Legal reasoning | Check a pinned LAB task set and inspect SylloGym environments | A prospective SylloGym test and a separate LAB regression-risk study |
| Materials science | Check OMat24 atomistic data and inspect MLIP candidates | Phonon studies and a scored prospective MLIP test |
| Molecular design | Check a reaction bank and prepare a starting-model run | Prospective reaction-flow, antibody, and protein-acquisition tests |
| Vulnerability exploitation | Check a sanitized CyberGym task panel | No validation result is currently released. Earlier exploit outcomes were [withdrawn](https://github.com/anarres-organization/anarres/blob/main/experiments/cyber/qualification/EXPLOIT_OUTCOME_ERRATUM.md) |
| Finance agents | Check a pinned Business Bench process | Retrospective tests only. No prospective training outcome is released |
| Coding agents | Export environment records and reproduce the Marin validation audit | Source-selection tests and task-level regression analysis. Starting-model execution is not yet released |
| Customer-support agents | Check the pinned STATE-Bench learning track | Source checks only. No candidate-training outcome is released |
| Healthcare | Check pinned clinical-documentation data and evaluator-test data | Starting-model measurement and prospective scoring tools. No candidate-training outcome or clinical-effectiveness claim is released |

Run `anarres adapter doctor <name>` to see the formats and capabilities of an
installed adapter. The [adapter guide](adapters.md) lists commands for each
released domain.

An unlisted domain can use Anarres after it defines an adapter that preserves
its tasks, measurements, costs, failures, and outcome rules. See
[adapter authoring](architecture/adapter-authoring.md).
