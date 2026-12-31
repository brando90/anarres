# Anarres selector feasibility, 12-30-2026
Created: 12-30-2026 19:48 CST
Last updated: 12-30-2026 20:05 CST

## Goal
Check if a budgeted probe leaves enough cohort disagreements for Holm across five comparisons.
## What ran
Protocol 9e40aa1, exact split prefix check and Transformers probe. Codex (vals-codex) owns the run and notices.
## Results
4,704 distinct tasks verified. Verified 16/24 panels. Cash cap USD 0.
## Stuck / blocked
Nothing. Use RAM scratch and read-only caches. The shared disk is nearly full.
## Next steps
1. Fetch completed panels with scp from the run output directory to observations/.
2. Verify all 24 files before analysis. One H200, index 6, timeout PID 1585997.
Estimate 10 to 50 GiB, high utilization during generation, 10 to 30 minutes.
Stop polling by 20:29 CST. No inference server or training job.
## Brando to-do
None.
## Log
12-30-2026 19:48 CST -- Verified gateway reuse, direct node, empty scheduler queue and old study provenance.
12-30-2026 19:50 CST -- Freeze verified. Qwen loaded, 91% GPU utilization. Start mail verified.
12-30-2026 19:57 CST -- Verified Qwen2.5-1.5B outputs and hashes. 8/24 panels complete.
12-30-2026 20:05 CST -- SmolLM2 hashes matched on all 8 panels. Granite loaded.
