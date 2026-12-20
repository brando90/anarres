# Evidence index

This directory contains the compact records released with the trace study. The
[project page](../README.md) gives the plain-language result and should be the
starting point for new readers.

## Source checks

- [`SOURCE_QUALIFICATION.json`](SOURCE_QUALIFICATION.json) checks the released
  *Failure as a Process* corpus.
- [`WILD_TRAJECTORY_QUALIFICATION.json`](WILD_TRAJECTORY_QUALIFICATION.json)
  records which *Wild-Trajectory* rows were included or excluded.
- [`WILD_BEHAVIOR_ANNOTATION_QUALIFICATION.json`](WILD_BEHAVIOR_ANNOTATION_QUALIFICATION.json)
  checks the join between trace prefixes and released behavior labels.
- [`WILD_PREFIX_EXPORT.json`](WILD_PREFIX_EXPORT.json) records the deterministic
  prefix export without releasing outcome-bearing rows.
- [`UPSTREAM_T_COMMIT_AUDIT.json`](UPSTREAM_T_COMMIT_AUDIT.json) records what
  could and could not be reproduced from the upstream behavior study.

## Development results

- [`DEVELOPMENT_BASELINE.json`](DEVELOPMENT_BASELINE.json) contains the first
  within-dataset comparison.
- [`DEVELOPMENT_LANDMARK_SWEEP.json`](DEVELOPMENT_LANDMARK_SWEEP.json) repeats
  that comparison after different numbers of observed steps.
- [`DEVELOPMENT_PREFIX_SWEEP.json`](DEVELOPMENT_PREFIX_SWEEP.json) is a
  completed-trace sensitivity analysis and is excluded from live prediction
  claims.
- [`CROSS_SOURCE_DEVELOPMENT_BASELINE.json`](CROSS_SOURCE_DEVELOPMENT_BASELINE.json)
  tests the same summaries across public trace sources.
- [`CROSS_SOURCE_BEHAVIOR_BASELINE.json`](CROSS_SOURCE_BEHAVIOR_BASELINE.json)
  adds released labels for behavior categories.
- [`BEHAVIOR_SCORE_CONTRACT.json`](BEHAVIOR_SCORE_CONTRACT.json) records how
  those trace measurements are computed and evaluated.
- [`PREFIX_OUTCOME_PREDICTOR_V2.json`](PREFIX_OUTCOME_PREDICTOR_V2.json)
  summarizes the paper-aligned new-task predictor and the task-supported
  comparison at fixed observed-step landmarks.

## Environment bridge

- [`ENVIRONMENT_BRIDGE_AUDIT.json`](ENVIRONMENT_BRIDGE_AUDIT.json) checks
  whether existing Anarres environment panels can support the next
  trace-to-training comparison. The accompanying
  [audit note](../docs/ENVIRONMENT_BRIDGE_AUDIT.md) explains why the study
  does not make that claim yet.
