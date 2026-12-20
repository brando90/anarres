# Reproducing the released trace evidence

Run these commands from
`experiments/agentic/trace-behavior-environment-prediction` after downloading
the public files pinned in [`../SOURCES.json`](../SOURCES.json).

## Failure as a Process

Verify the three raw archive hashes and extract them so that
`merged_trajectories/` contains the task, harness, and model directories. Then
run:

```bash
python scripts/trace_study.py qualify \
  --source-root /path/to/merged_trajectories \
  --annotations /path/to/data/traj_data_v2_all89tasks.json \
  --source-accounting /path/to/validation/corpus_filtering/filtering_audit.json \
  --source-revision d80f527918762bdb2dc0c6746964d908198ee10b \
  --landmark-step 8 \
  --output evidence/SOURCE_QUALIFICATION.json

python scripts/trace_study.py export \
  --source-root /path/to/merged_trajectories \
  --annotations /path/to/data/traj_data_v2_all89tasks.json \
  --landmark-step 8 \
  --output /tmp/anarres-trace-prefixes.jsonl

uv run --group surrogate-test python scripts/trace_study.py score \
  --input /tmp/anarres-trace-prefixes.jsonl \
  --output evidence/DEVELOPMENT_BASELINE.json

uv run --group surrogate-test python scripts/trace_study.py landmark-sweep \
  --source-root /path/to/merged_trajectories \
  --annotations /path/to/data/traj_data_v2_all89tasks.json \
  --source-revision d80f527918762bdb2dc0c6746964d908198ee10b \
  --output evidence/DEVELOPMENT_LANDMARK_SWEEP.json
```

Run the richer new-task predictor at the eight-step landmark:

```bash
uv run --group surrogate-test python scripts/prefix_outcome_predictor.py \
  --source-root /path/to/merged_trajectories \
  --annotations /path/to/data/traj_data_v2_all89tasks.json \
  --tasks /path/to/data/merged_tasks.json \
  --regime zero-shot \
  --split task \
  --landmark-step 8 \
  --output /tmp/anarres-prefix-outcome-task.json
```

Run the task-supported comparison at the released landmarks:

```bash
for step in 4 8 16; do
  uv run --group surrogate-test python scripts/prefix_outcome_predictor.py \
    --source-root /path/to/merged_trajectories \
    --annotations /path/to/data/traj_data_v2_all89tasks.json \
    --tasks /path/to/data/merged_tasks.json \
    --regime task-support \
    --landmark-step "$step" \
    --output "/tmp/anarres-prefix-outcome-support-step${step}.json"
done
```

The compact released values are in
[`PREFIX_OUTCOME_PREDICTOR_V2.json`](../evidence/PREFIX_OUTCOME_PREDICTOR_V2.json).
The full outputs remain temporary because they include per-task development
results.

## Wild-Trajectory

Use the four pinned Parquet files and the released behavior annotations:

```bash
python scripts/qualify_wild_trajectory.py \
  /path/to/wild-trajectory/data/train-00000-of-00004.parquet \
  /path/to/wild-trajectory/data/train-00001-of-00004.parquet \
  /path/to/wild-trajectory/data/train-00002-of-00004.parquet \
  /path/to/wild-trajectory/data/train-00003-of-00004.parquet \
  --source-revision 4c48e7f26b6cacf925ad2663653ed49ca3292b8b \
  --output evidence/WILD_TRAJECTORY_QUALIFICATION.json

python scripts/wild_trace_study.py export \
  /path/to/wild-trajectory/data/train-00000-of-00004.parquet \
  /path/to/wild-trajectory/data/train-00001-of-00004.parquet \
  /path/to/wild-trajectory/data/train-00002-of-00004.parquet \
  /path/to/wild-trajectory/data/train-00003-of-00004.parquet \
  --landmark-step 8 \
  --output /tmp/anarres-wild-prefixes-step8.jsonl \
  --receipt evidence/WILD_PREFIX_EXPORT.json

uv run --group surrogate-test python scripts/wild_trace_study.py score \
  --input /tmp/anarres-wild-prefixes-step8.jsonl \
  --output evidence/CROSS_SOURCE_DEVELOPMENT_BASELINE.json

python scripts/wild_behavior_features.py qualify \
  --prefixes /tmp/anarres-wild-prefixes-step8.jsonl \
  --annotations /path/to/wild-trajectory-annotations/annotations.jsonl \
  --turns /path/to/wild-trajectory-annotations/turns.parquet \
  --source-revision 89f5888230b402f0cb4fbd1a9edb51962d960d39 \
  --output evidence/WILD_BEHAVIOR_ANNOTATION_QUALIFICATION.json

python scripts/wild_behavior_features.py enrich \
  --prefixes /tmp/anarres-wild-prefixes-step8.jsonl \
  --annotations /path/to/wild-trajectory-annotations/annotations.jsonl \
  --output /tmp/anarres-wild-prefixes-step8-abd.jsonl

uv run --group surrogate-test python scripts/wild_trace_study.py score \
  --input /tmp/anarres-wild-prefixes-step8-abd.jsonl \
  --output evidence/CROSS_SOURCE_BEHAVIOR_BASELINE.json
```

## Environment bridge audit

Run the audit from the repository root because it joins this study to the
released Marin selector record:

```bash
python experiments/agentic/trace-behavior-environment-prediction/scripts/audit_environment_bridge.py \
  --eval-records /path/to/turn-budget-sweep/publication/eval_records.csv \
  --selector-audit experiments/surrogate-models/prospective-marin-rl-mixture-v1/SNOWBALL_TURN_BUDGET_SELECTOR_AUDIT.json \
  --output experiments/agentic/trace-behavior-environment-prediction/evidence/ENVIRONMENT_BRIDGE_AUDIT.json
```

The temporary prefix exports contain outcome-bearing development records and
must remain outside Git. Only the compact evidence records belong in the
repository.
