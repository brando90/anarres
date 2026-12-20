# Environment-level bridge audit

The trace-level baselines do not answer the Anarres question by themselves. A
behavior can help identify the outcome of one attempt without predicting how
training on that environment will change the model. We therefore audited the
released Anarres studies for a panel that contains all three requirements:

1. candidate-specific measurements made before optimizer updates
2. matched trained candidates that differ only in the environment decision
3. trace fields that add information beyond the existing measurements

## Released panels

| Study | Pre-training measurement | Matched outcomes | Additional public trace content | Decision |
| --- | --- | --- | --- | --- |
| SylloGym mixture selection | Yes | Three candidates, three seeds | No raw attempts; released aggregates already include format, length, and truncation | Not an incremental trace test |
| Coding environment selection | Yes | Multiple retrospective and prospective panels | Candidate-level aggregates; no common raw trace panel | Not an incremental trace test |
| Customer-support utility | Native trajectories available | Candidate-learning outcomes not yet released | Yes | Await the prospective learning test |
| Marin Snowball turn-budget sweep | Three candidate-specific step-zero evaluations | Three matched trained candidates | One additional public field: loop-span count | Audited below |

## Marin public-data audit

The Snowball turn-budget release contains 897 per-response records across
16,384-, 32,768-, and 49,152-token candidates at optimizer steps 0, 1, and 2.
The step-zero records provide response length, termination state, verifier
state, starting-policy outcome, and loop-span count. The first four quantities
are already present in the released Anarres measurements.

| Turn cap | Step-zero records | Length stops | Mean output tokens | Records with a loop span |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 100 | 22.0% | 5,942.81 | 0.0% |
| 32,768 | 100 | 20.0% | 9,608.29 | 0.0% |
| 49,152 | 99 | 14.1% | 11,992.23 | 1.0% |

Loop-span count is nonzero for one of 299 step-zero records. It cannot support a
meaningful trace ablation on this panel. The full response archives contain
response text and verifier details but require Marin credentials; they are not
public evidence. The panel is also one independent training decision, so it
cannot provide a complete-intervention development and test split.

The correct result is an abstention: the public turn-budget panel is useful for
testing the environment-level plumbing, but it does not test whether trace
measurements improve candidate selection. The deterministic receipt is
[`ENVIRONMENT_BRIDGE_AUDIT.json`](../evidence/ENVIRONMENT_BRIDGE_AUDIT.json).

## Next qualified test

The first claim-bearing comparison needs at least one development decision and
one untouched training decision. Each candidate must retain prediction-time
response or tool-event traces. Before the untouched outcomes open, the study
must freeze:

- the existing Anarres condition
- the trace-only condition
- the existing-plus-trace condition
- candidate ordering, regression probabilities, uncertainty, and abstention
- allocation regret and trace-extraction cost

Customer support is the nearest existing study because its released source has
native trajectories and its planned experiment already separates measurement,
candidate learning, and held-out scoring. Until those outcomes exist, a new
matched intervention is required. A larger trace model does not repair the
missing independent decision.
