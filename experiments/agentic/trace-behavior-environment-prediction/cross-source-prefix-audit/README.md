# Cross-source and proper-score decoupling audit of trace predictors

**Status:** Complete retrospective audit (12-23-2026). Operates strictly on the six checked-in evidence JSONs in `../evidence/`; zero trace rows are fabricated.

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/agentic/trace-behavior-environment-prediction/cross-source-prefix-audit/run_cross_source_prefix_audit.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/agentic/trace-behavior-environment-prediction/cross-source-prefix-audit/tests -p 'test_*.py' -v
```

## Findings

1. **ROC-AUC vs proper log-loss decoupling (`6,584` Wild-Trajectory records):** Adding structural and functional behavioral features raises ROC AUC across all four holdout axes (`model`, `harness`, `source`, `task_type`), yet degrades log loss on three of four axes (`harness`, `source`, `task_type`) and passes the 95% group-bootstrap log-loss CI only on `model` holdout (`+0.0083 [+0.0016, +0.0161]`).
2. **Survivor attrition (`1,794` Failure-as-a-Process trajectories):** Active trajectories drop by `32.5%` from step 4 (`1,725`) to step 16 (`1,164`), task-supported AUC is non-monotonic (`0.552 -> 0.583 -> 0.517`), and new-task step-8 log loss trails the training-fold base rate (`0.6654` vs `0.6305`).
3. **Environment-bridge gate (`299` Marin Snowball step-0 records):** Only `1` independent training decision and `1/299 (0.33%)` nonzero loop spans exist publicly, failing the advancement gate for surrogate inclusion.
