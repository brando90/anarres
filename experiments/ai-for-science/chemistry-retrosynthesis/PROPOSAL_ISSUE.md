# GitHub Proposal Draft: Chemistry Retrosynthesis Subproject (`RetroEnv`)

Paste this parent issue and sub-issues into `anarres-organization/anarres` (or
a dedicated `anarres-organization` repository if maintainers decide to split
subprojects out of the monorepo) under label `area:molecular-design` or a new
`area:chemistry` label.

## Parent Issue Title

`[Research Program] Chemistry retrosynthesis environment selection on RetroEnv (78,505 tasks, 343,665 reactions)`

## Parent Issue Body

### Summary

We propose adding **chemistry retrosynthesis** as an AI for Science research
program built around the Hugging Face FineEnvs x LiteFold **RetroEnv** release
(`https://huggingface.co/collections/FineEnvs/retroenv`), which pairs a
deterministic OpenEnv verifier with 78,505 retrosynthesis tasks, 343,665 corpus
reactions, and 42 released Group Relative Policy Optimization (GRPO)
checkpoints on `Qwen/Qwen3.8-27B`.

### Organization Note (Monorepo vs Dedicated Repository)

The initial implementation lives in a self-contained directory
(`experiments/ai-for-science/chemistry-retrosynthesis/`) with its own
`pyproject.toml`, `anarres.toml`, adapter package, tests, and compact verified
artifacts. It runs inside the `anarres` monorepo today and can be moved into a
standalone `anarres-organization` repository cleanly if maintainers prefer
per-subproject repositories.

### Sub-Issues

1. **Source qualification (`status:done` in initial PR):** Pin `LiteFold/RetroEnv`
   and `LiteFold/RetroEnv-Curated` revisions, verify non-heldout SHA-256
   checksums, keep the 300-task `heldout` split sealed, and run live CPU
   qualification checks (oracle witness routes, no-op rejection, first-step
   reward-hack cap under v8, determinism, `train`-split precedent-hiding
   invariant, `unaided` toolset toggle, and infrastructure-failure separation).
2. **Retrospective evidence bridge (`status:done` in initial PR):** Audit the
   42 released `Qwen/Qwen3.8-27B` GRPO checkpoints across `train-easy2k`,
   `train-mixed2k`, and `train-mixed-fresh`, quantify post-peak collapse under
   zero KL penalty, and separate safety refusals from scientific accuracy in the
   frontier evaluation (`claude-opus-5-5`).
3. **Candidate pool measurement (`status:done` in initial PR):** Construct 4
   equal-size (`N=2,000`) candidate training pools from `LiteFold/RetroEnv-Curated`
   `train` and export Anarres `environment-profile-input.v1` records validated
   with `anarres measure` and `anarres design`.
4. **Prospective execution (`status:needs-design` until the run plan is
   approved):** Run matched-budget AsyncGRPO training from the base policy
   across the 4 frozen candidate pools, 2 KL values (`beta=0.0` vs `beta=0.02`)
   and 3 seeds as written in `PROSPECTIVE_RUN_PLAN.json` (24 runs, 38,400
   episodes each), selecting checkpoints strictly on `validation` (150 tasks).
5. **Scoring and release (`status:blocked` on Step 4):** After the completeness
   gate in the run plan passes, perform one-shot final evaluation on the sealed
   300-task `heldout` split, score the predicted ranking with the primary
   metrics in the run plan, and publish compact results.
