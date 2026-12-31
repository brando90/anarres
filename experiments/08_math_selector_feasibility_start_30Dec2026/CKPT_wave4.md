# Anarres selector feasibility, 12-30-2026
Created: 12-30-2026 19:48 CST
Last updated: 12-30-2026 20:31 CST

## Goal
Check if a budgeted probe leaves enough cohort disagreements for Holm across five comparisons.
## What ran
Protocol 9e40aa1, exact split prefix check and Transformers probe. Codex (vals-codex) owns the run and notices.
## Results
Verified 24/24 panels and 12,288/12,288 scored responses. The prespecified feasibility criterion failed. Coverage disagreed on 5/24 panels in 4/8 cohorts, so its minimum p is 0.0625. The other four adjusted minima are 0.01953125. The probe used 3,182,696 generated tokens. See [results](results.md).
## Stuck / blocked
The original training claim remains unconfirmed. The proposed 192 runs cannot settle all five tests with these choices. No active jobs, no inference server, no new paid spend.
## Next steps
The study is complete. Reproduce it with the [local checks](README.md). Any new study needs its own protocol before further data collection. Keep coverage in the primary family and fix a larger independent sample before probing.
## Brando to-do
None.
## Log
12-30-2026 19:48 CST -- Verified gateway reuse, direct node, empty scheduler queue and old study provenance.
12-30-2026 19:50 CST -- Freeze verified. Qwen loaded, 91% GPU utilization. Start mail verified.
12-30-2026 19:57 CST -- Verified Qwen2.5-1.5B outputs and hashes. 8/24 panels complete.
12-30-2026 20:05 CST -- SmolLM2 hashes matched on all 8 panels. Granite loaded.
12-30-2026 20:17 CST -- Granite completed. The exit check showed zero allocated MiB. All 25 file hashes matched, including the manifest. Removed the private RAM directory.
12-30-2026 20:18 CST -- Replayed the exact bounds, independent rational choices and cohort bootstrap. The stopping rule applied. No training or held-out generation.
12-30-2026 20:22 CST -- Pushed the anonymous eight-page main draft, supplement, report and ranked experiments at eca8111.
12-30-2026 20:25 CST -- Restored the missing clean worktree at the identical fork commit and checked that the rebuilt paper matched. The reviewer confirmed the commit again before continuing.
12-30-2026 20:29 CST -- Stanford Claude Light QA (1 model, 1 stage) reproduced the measurements and flagged the supplementary identifier plus four wording issues.
12-30-2026 20:31 CST -- Removed the identifying filename, strengthened the anonymity check and clarified the analysis timeline, tied rules, Holm stopping condition and worked example. Verified the old PDF fails the new check and the rebuilt PDF passes.
