# Agent Trace Cross-Source & Proper-Score Decoupling Audit — Results

**Status:** COMPLETE (12-23-2026)
**Last updated:** 12-23-2026 00:47 CST

## Phase Table

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Pre-register `PROTOCOL.json` and pin SHA-256 digests of all 6 checked-in evidence JSONs | DONE |
| 1 | Cross-source / cross-harness ROC-AUC vs proper log-loss decoupling audit (`6,584` Wild-Trajectory records) | DONE |
| 2 | Survivor attrition & new-task proper-score audit (`1,794` Failure-as-a-Process trajectories) | DONE |
| 3 | Public environment-bridge readiness gate (`299` step-0 Marin Snowball records) | DONE |
| 4 | Unit tests (`2/2` PASS) | DONE |

## Key Verified Numbers

- **Wild-Trajectory (`6,584` records, `4` holdout axes):** Behavioral features raise ROC AUC by `+0.056` to `+0.066` across all 4 axes, **yet degrade strictly proper log loss on `3/4` axes** (`harness`, `source`, `task_type`) and strictly pass the 95% group-bootstrap log-loss CI on only `1/4` axes (`model`: `+0.0083 [+0.0016, +0.0161]`).
- **Failure-as-a-Process (`1,794` trajectories):** `32.5%` survivor attrition from step 4 (`1,725`) to step 16 (`1,164`), non-monotonic ROC AUC (`0.552 -> 0.583 -> 0.517`), and new-task step-8 log loss trails the training-fold base rate (`0.6654` vs `0.6305`, `-0.0349` loss).
- **Environment bridge (`ENVIRONMENT_BRIDGE_AUDIT.json`):** `1` independent training decision, `1/299 (0.33%)` nonzero loop spans -> gate `FAIL`.
- **Verdict:** Do not add trace features to the cross-domain surrogate until cross-harness calibration and >= 2 dense multi-candidate training decisions exist.

**TLDR-end:** [anarres: trace-cross-source-prefix-audit] Verified across 6,584 Wild-Trajectory and 1,794 Failure-as-a-Process records that behavioral trace features exhibit ROC-AUC vs log-loss decoupling on 3/4 holdout axes and fail the environment-bridge density gate (1/299 nonzero loop spans); 2/2 unit tests PASS.
