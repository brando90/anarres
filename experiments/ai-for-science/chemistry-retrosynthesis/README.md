# Predictable post-training for chemical retrosynthesis (RetroEnv)

Date: 11-29-2026

This self-contained subproject applies Anarres to **RetroEnv**
(`https://huggingface.co/collections/FineEnvs/retroenv`), the open
retrosynthesis reinforcement-learning (RL) environment released by FineEnvs and
LiteFold (`78,505` tasks, `343,665` corpus reactions, `28,619` `rdchiral`
templates, `102,915` purchasable building blocks, and `42` Group Relative Policy
Optimization (GRPO) checkpoints on `Qwen/Qwen3.8-27B`).

## Organization (Monorepo-compatible and extractable)

Everything for this subproject lives inside
`experiments/ai-for-science/chemistry-retrosynthesis/` (`pyproject.toml`,
`anarres.toml`, adapter code, scripts, compact JSON evidence, and unit tests).
It integrates into the `anarres` monorepo today and can move into a dedicated
`anarres-organization` repository cleanly if maintainers split subprojects out.

## Evidence status

- **Source qualification (`SOURCE_AUDIT.json`):** Pinned all 8 upstream
  revisions, verified SHA-256 checksums for all downloaded non-heldout files in
  `LiteFold/RetroEnv-Curated`, and confirmed the `300`-task `heldout` split
  remains sealed and uninspected. Preserved the upstream `LiteFold/RetroEnv`
  `audit.json` finding (`passed: false` due to shared scaffold
  `C1CCC2(CC1)OCCO2` between two held-out parents) and `177,822 / 343,665`
  train-visible reaction coverage.
- **Live CPU qualification (`LIVE_QUALIFICATION.json`):** Passed `8/8` contract
  gates across `24` stratified `train` + `validation` tasks (`24/24` compliant
  witness routes solved at v8 reward `1.0`, `0/24` no-op passes, `0/24` malformed
  passes or crashes, first-step reward-hack probe capped at max `0.10876` / mean
  `0.040503` vs the upstream `50`-task pre-v8 mean of `0.595` on a different
  sample, `0.0` drift and `0` solved
  flips across `3` repeats of both oracle and first-step probes, `9 -> 8` tool
  count under `unaided`, `3/3` sampled `train` tasks hiding precedents vs `0`
  when renamed away from `"train"` plus live `reaction_precedent_search`, and
  `infrastructure_failure` separation).
- **Retrospective bridge (`RETROSPECTIVE_BRIDGE.json`):** Audited all `42`
  released GRPO checkpoints (`40` complete, `2` incomplete), quantified
  post-peak collapse under `beta=0` (`-0.1033` on `train-easy2k`, `-0.1433` on
  `train-mixed2k`, `-0.0861` on `train-mixed-fresh`) while noting sequential
  continuation confounding (`r2@125 -> r3 -> r4`), and separated safety
  refusals from scientific accuracy for `claude-opus-5-5` (`78/120 = 0.65` or
  `65.0%` declined on `core30` with `39/42 = 0.9286` solved among answered
  within at most `12` unique tasks, and `112/150 = 0.747` or `74.7%` declined
  on `core150` with `31/38 = 0.8158` solved among answered).
- **Frozen prospective study (`PROSPECTIVE_STUDY_PROTOCOL.json`):** Constructed
  4 equal-size (`N=2,000`) candidate training environments from
  `LiteFold/RetroEnv-Curated` `train`, exported Anarres
  `environment-profile-input.v1` records under `PROSPECTIVE_PROFILES/`, and
  verified compatibility with `anarres measure` and `anarres design`.
- **Prospective run plan (`PROSPECTIVE_RUN_PLAN.json`):** Records the full
  claim-bearing experiment before any training: the `24`-run matrix (`4`
  candidates x `2` KL values x `3` seeds) and fixed episode budget, checkpoint
  cadence, the validation-only selection rule, evaluation and scoring settings,
  the primary ordering, regression and regret metrics, the predicted candidate
  ranking with an abstain on one pair, and the completeness gate that keeps the
  sealed `heldout` split closed until every run is valid. It awaits review, and
  prospective training has not started.

## Quick start (offline)

```bash
PYTHONPATH="packages/core/src:packages/environments/src:experiments/ai-for-science/chemistry-retrosynthesis/src" \
  uv run python -m unittest discover -s experiments/ai-for-science/chemistry-retrosynthesis/tests -p "test_*.py" -v

PYTHONPATH="packages/core/src:packages/environments/src:experiments/ai-for-science/chemistry-retrosynthesis/src" \
  uv run python -m anarres_chemistry_adapter.cli --repository . status
```

## Scientific boundary

RetroEnv's verifier checks reaction support against a frozen PaRoutes/USPTO
corpus and leaf membership in a frozen building-block stock. It establishes
synthetic-route plausibility within that library rather than experimental
yield, regioselectivity, stereoselectivity, or wet-lab safety.
