# Can agent traces predict which training environments will help?

**Status:** development study. Two public trace datasets have passed the source
checks, and the first comparisons are released. The current predictors do not
yet transfer reliably enough to guide a new training decision.

An agent trace is the record of what a model did while solving a task: its tool
calls, actions, observations, errors, and checks. This project tests whether
those records reveal more than a final reward. In particular, it asks whether
behavior observed **before training** can help predict:

1. whether an individual attempt will succeed, and
2. how training on a candidate environment will change later performance.

The second question is the goal. Predicting whether one attempt succeeds is a
useful check, but it does not show that the same task provides useful training
experience.

Here, a training environment is the set of tasks, feedback, and sampling rules
used to improve a model.

## Why this matters

Two training environments can have the same pass rate while producing very
different experience. In one, a model may explore, recover from errors, and
verify its work. In another, it may repeat the same failed action. These
differences could help explain which environment will improve the model, which
skills may regress, and when the evidence is too weak to justify training.

The experiment must also guard against shortcuts. A predictor should not see
the final reward, later actions, the completed trace length, or an identity that
reveals the answer indirectly. We call this **outcome leakage**.

## What we test

```text
starting model attempts candidate tasks
                    |
                    v
      keep only the first fixed number of steps
                    |
                    v
      remove future outcomes and identity shortcuts
                    |
                    v
      summarize repetition, recovery, checks, and tool use
                    |
                    v
       test on tasks, models, and sources left out of fitting
                    |
                    v
     aggregate by candidate training environment
                    |
                    v
 predict improvement and regressions, or decline to choose
```

Native traces remain the source of record. The shared structure is only used to
compare datasets; it does not replace each dataset's original format.

## Public datasets

| Dataset | Records used | What it contributes |
| --- | ---: | --- |
| *Failure as a Process* | 1,794 analyzed traces; 1,569 remain active after 8 steps, spanning 88 tasks, 7 models, and 3 agent harnesses | A controlled first test of behavior observed after a fixed number of steps |
| *Wild-Trajectory* | 8,575 traces across 12 sources, 73 models, 27 agent harnesses, and 11 task types | A harder test of whether the same measurements transfer across datasets and systems |

An agent harness is the software that connects a model to its tools and task
environment. The [source record](SOURCES.json) pins the public revisions,
licenses, and hashes used by this study.

## What we found

Whether a trace can predict success depends on what information is available.
The literature supports two distinct settings:

- **New-task prediction:** forecast an unfamiliar task without labeled attempts
  from that task.
- **Task-supported prediction:** use labeled attempts from the new task to learn
  which action and observation patterns distinguish success from failure there.

The second setting is easier and has produced strong published results. The
first is the setting needed when Anarres measures a completely new environment.
Our present evidence is not yet strong enough for that use.

| Test | Result | Decision |
| --- | --- | --- |
| New tasks in *Failure as a Process* | A paper-aligned boosted-tree predictor using every observed prefix, richer process measurements, and fold-local text features did not beat the training-fold outcome rate. At step 8, its log loss was 0.665 versus 0.631 for that baseline. | Do not use this predictor for new-task decisions. |
| Labeled attempts from the same task | With at least three successes and three failures per task, the behavior condition reached 0.583 mean AUROC at step 8 across 40 tasks. | Evidence of task-specific signal, but too weak for deployment. |
| New models or harnesses in the same dataset | A few comparisons improved slightly, but the gains were small or inconsistent. | Treat as system-specific evidence only. |
| New sources in *Wild-Trajectory* | Pass/fail forecasts did not improve reliably. | Do not claim transfer across datasets. |
| Partial-credit outcomes in *Wild-Trajectory* | Prediction improved when entire sources were left out, but worsened when entire task types were left out. | The pattern is tied to particular sources and is not yet general. |
| Released labels for behavior categories | They helped distinguish some models, but did not improve forecasts across sources, task types, and harnesses. | Do not add a more complex behavior model yet. |
| Post-training environment effects | Existing public panels do not contain enough independent training decisions and useful trace variation for a valid test. | Decline to choose and design a future-facing comparison. |

These are development results: the trace measurements were chosen after the
outcomes were public. Complete numerical results and uncertainty intervals are
in [`evidence/`](evidence/).

## What comes next

The next trace-prediction test should reproduce a learned representation under
the setting where it is known to work: multiple labeled attempts from an unseen
task. It must then remove that support progressively to determine whether the
representation transfers to a new task, model, and harness. This separates a
real reproduction from the harder Anarres requirement.

The final test must compare multiple training environments that differ in a
controlled way. For each candidate, the starting model will attempt repeated
tasks before training changes the model. We will compare two forecasts:

1. a baseline using existing Anarres measurements, and
2. the same forecast with trace measurements added.

Predictions will be written before training outcomes are opened. The comparison
will score candidate ordering, the cost of choosing the wrong environment,
regression detection, uncertainty, measurement cost, and the option not to
train. Trace measurements advance only if they improve a decision on a new
training run.

## How this fits Anarres

If the next test succeeds, traces can add a behavior-level view to the Anarres
workflow:

```text
measure the starting model
    -> identify useful or harmful behavior
    -> compare candidate environments
    -> predict improvement and regressions
    -> select an environment or decline to choose
    -> verify the prediction after training
```

This would support a bounded improvement loop. It would not establish that an
open-ended self-improvement system is reliable or safe.

## Project guide

| Path | Purpose |
| --- | --- |
| [`PROTOCOL.json`](PROTOCOL.json) | The questions, data splits, metrics, and advancement rules fixed for this study |
| [`SOURCES.json`](SOURCES.json) | Public source revisions, licenses, and file hashes |
| [`docs/METHODOLOGY_AUDIT.md`](docs/METHODOLOGY_AUDIT.md) | Detailed design choices and checks against the source papers |
| [`docs/LITERATURE.md`](docs/LITERATURE.md) | Prior work that informed the experiment |
| [`docs/ENVIRONMENT_BRIDGE_AUDIT.md`](docs/ENVIRONMENT_BRIDGE_AUDIT.md) | Why the current public environment panels cannot support the final test |
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | Commands for rebuilding the released evidence |
| [`evidence/`](evidence/) | Data checks, numerical results, and audit records |
| [`scripts/`](scripts/) | Deterministic qualification, feature extraction, scoring, and audit code |
| [`tests/`](tests/) | Tests for the data boundaries and released calculations |

Generated trace rows remain outside Git because they contain outcome-bearing
development records. The repository releases compact result files with hashes
instead.

## Evidence boundary

This release does not show that trace measurements predict post-training
improvement. It does not justify early stopping, reward shaping, data filtering,
or environment selection. Infrastructure failures remain separate from model
failures in every source and future experiment.
