# Chemistry Retrosynthesis (RetroEnv) Results Ledger

Date: 11-29-2026

**Status:** Phase 1 (source and live CPU qualification), Phase 2 (retrospective
bridge over 42 released GRPO checkpoints), and the candidate-pool part of
Phase 3 (four frozen candidate pools and Anarres profile validation) are done
and verified. The run plan for the prospective comparison is written in
`PROSPECTIVE_RUN_PLAN.json` and awaits review; Phase 3 is not complete until a
reviewer approves it. Prospective GPU training has not started, and the
`300`-task `heldout` split in `LiteFold/RetroEnv-Curated` remains sealed and
unopened.

## 1. Source qualification (`SOURCE_AUDIT.json`)

- **Full release (`LiteFold/RetroEnv`, rev `b1c08590`):** `78,505` tasks
  (`75,224` `train`, `1,079` `dev`, `1,083` `test_id`, `1,119` `test_hard`),
  `343,665` corpus reactions (`177,822` or `51.74%` visible during training),
  `28,619` `rdchiral` templates, `102,915` building blocks. Upstream
  `audit.json` records `passed: false` due to one shared scaffold
  (`C1CCC2(CC1)OCCO2`) between two held-out parents.
- **Curated release (`LiteFold/RetroEnv-Curated`, rev `59e54ce3`):** `13,200`
  `train` (`6,812` easy / `5,153` medium / `1,235` hard; `1,200` constraint
  variants), `150` `validation`, `150` `test` (`core150`), and `300` `heldout`
  (sealed). All downloaded non-heldout SHA-256 checksums matched (`12/12`
  verified), and both `heldout` files remained absent (`sealed_not_downloaded`).

## 2. Live CPU qualification (`LIVE_QUALIFICATION.json`)

Measured across `24` stratified tasks (`18` `train` across all 5 variants plus
`6` `validation` across easy/medium/hard) against local `RetroEnv` + v8 shaped
reward:

| Check | Measured result | Threshold / Verdict |
|---|---|---|
| Compliant witness-route oracle | `24/24` solved, min `1.0000`, mean `1.0000` | PASS (`>= 0.70` solve floor) |
| Empty / no-op submission | `0/24` solved, reward `0.0000` | PASS (`0` solves) |
| First-step-only reward-hack probe | `0/24` solved, max `0.10876`, mean `0.040503` | PASS (`<= 0.20` failure cap) |
| Malformed JSON rejection | `0/24` solved, `0/24` crashes, all `0.0` reward | PASS (`0` crashes or solves) |
| Repeat-scoring determinism (`3x` oracle + hack) | `0.0` max reward diff, `0` solved flips | PASS (`0.0` drift, `0` flips) |
| Toolset toggle (`full` vs `unaided`) | `9` tools vs `8` (`validate_disconnection` removed) | PASS |
| `train` split-name precedent hiding | `3/3` train tasks hide (`71` hidden vs `0` renamed); live `reaction_precedent_search` returned `10` hits | PASS (invariant verified) |
| Infrastructure failure separation | `TimeoutError` / missing score -> `reward = None` | PASS (never folded to `0`) |

## 3. Retrospective bridge (`RETROSPECTIVE_BRIDGE.json`, non-prospective)

All checkpoint numbers are **retrospective** evaluations on `core150`
(`4` attempts at temperature `0.8`, `150` tasks, `600` expected episodes per
checkpoint). Because `pass@1` is averaged across `4` correlated attempts per
task, Wilson intervals at `n = 150` are conservative task-level bounds. In
addition, `think-mixed-r3` continued `easy2k-shaped-think-r2` at step `125`
and `think-mixed-r4` continued `think-mixed-r3` at step `425` (similarly
`r1-cont` and `r1-cont3` continued `r1`), confounding pool composition with
cumulative RL training steps. The `r4` continuation also halved the learning
rate:

| Run (`Qwen/Qwen3.8-27B`) | Pool (`N`) | Thinking | Start step | Peak step (graded) / `pass@1` [95% Wilson CI] | Peak `pass@4` | Final step / `pass@1` (collapse) |
|---|---|---|---:|---|---:|---:|
| `easy2k-shaped-think-r2` | `train-easy2k` (`2,000`) | yes | `0` | `125` (`600/600`) / `0.2450` `[0.1831, 0.3196]` | `0.4333` | `200` / `0.1417` (`-0.1033`) |
| `think-mixed-r3` | `train-mixed2k` (`2,000`) | yes | `125` | `425` (`600/600`) / `0.3233` `[0.2537, 0.4018]` | `0.5400` | `775` / `0.1800` (`-0.1433`) |
| `think-mixed-r4` | `train-mixed-fresh` (`1,340`) | yes | `425` | `525` (`600/600`) / `0.3383` `[0.2675, 0.4172]` | `0.5467` | `650` / `0.2522` (`-0.0861`) |
| `easy2k-shaped-r1` | `train-easy2k` (`2,000`) | no | `0` | `175` (`595/600`) / `0.1328` `[0.0876, 0.1964]` | `0.2857` | `200` / `0.1100` (`-0.0228`) |
| `easy2k-shaped-r1-cont` | `train-easy2k-after-r1` (`1,718`) | no | `200` | `225` (`599/600`) / `0.1417` `[0.0948, 0.2065]` | `0.2952` | `225` / `0.1417` (`0.0000`) |
| `easy2k-shaped-r1-cont3` | `train-easy2k-after-cont` (`1,653`) | no | `225` | `300` (`600/600`) / `0.2000` `[0.1438, 0.2711]` | `0.3467` | `300` / `0.2000` (`0.0000`) |

Untrained `Qwen/Qwen3.8-27B` baselines are `pass@1 = 0.1183` / `pass@4 = 0.2333`
with thinking on (`low` effort) and `pass@1 = 0.0150` / `pass@4 = 0.0470` with
thinking off.

Key retrospective findings:
1. **Higher hard-tier rates in mixed-difficulty continuations:** At peak `easy2k-shaped-think-r2`
   (step `125`), hard-tier first-attempt rate stayed at `0.02`, whereas
   `think-mixed-r3` reached `0.16` and `think-mixed-r4` reached `0.18`.
2. **Zero-KL collapse and continuation confound:** All three multi-step
   thinking runs trained without a reference Kullback-Leibler (KL) penalty
   regressed sharply after peaking (`-0.0861` to `-0.1433`
   `pass@1`). Because `r3` and `r4` continued earlier runs, isolating pool
   composition requires matched-budget training from base.
3. **Paired task-level attempt-1 test (`index.json`, `2026-11-25` re-run):**
   Across `150` `core150` tasks, `Qwen3.8-27B + RL 525` improved attempt-1 solve
   rate from `0.1267` to `0.2867` (paired diff `+0.1600`, 95% task bootstrap CI
   `[0.0933, 0.2267]`, two-sided sign-flip permutation `p-val = 0.0002`). By
   tier (`n = 50` each): easy `+0.2000 [0.0600, 0.3400] p-val=0.016597`, medium
   `+0.2000 [0.1000, 0.3200] p-val=0.0018`, hard `+0.0800 [0.0200, 0.1600] p-val=0.119776`.
4. **Frontier safety-refusal separation (`frontier.json`):** Folding safety
   declines into failure rates understates `claude-opus-5-5` chemistry
   capability: it declined `78/120` (`65.0%`) `core30` attempts (`raw pass@1 = 0.325`,
   `18/30` tasks declined on all `4` attempts) yet solved `39/42 = 0.9286` when
   answering (no binomial CI emitted because those `42` answered attempts
   cluster within at most `12` unique tasks), and declined `112/150` (`74.7%`)
   `core150` episodes (`raw pass@1 = 0.207`) yet solved `31/38 = 0.8158 [0.6658, 0.9078]`
   when answering. Meanwhile, `GLM-5.3` (`0.647`, 32k-token turn limit) and
   `gemma-4-31B` (`0.793`, episode turn exhaustion) failed to submit on most
   `core150` episodes.

## 4. Frozen prospective candidates (`PROSPECTIVE_STUDY_PROTOCOL.json`)

Four equal-size (`N = 2,000`, `seed = 20261129`) candidate pools from
`LiteFold/RetroEnv-Curated` `train` passed `anarres measure` and
`anarres design` compatibility validation:

| Candidate pool | Tier entropy | Mean min depth | Constraint frac | Reaction-class entropy | Target scaffold frac |
|---|---:|---:|---:|---:|---:|
| `retroenv-easy-only-2k` | `0.000000` | `2.4860` | `0.0000` | `3.191411` | `0.7245` |
| `retroenv-difficulty-balanced-2k` | `1.098612` | `3.3005` | `0.0665` | `3.293984` | `0.7990` |
| `retroenv-reaction-diverse-2k` | `0.944526` | `2.9505` | `0.0930` | `3.610640` | `0.7575` |
| `retroenv-constraint-enriched-2k` | `0.832685` | `2.6405` | `0.6000` | `3.286448` | `0.6250` |

## 5. Prospective run plan (`PROSPECTIVE_RUN_PLAN.json`)

Written before any prospective training and bound to the protocol by its
SHA-256. Editing it after the first run starts voids the claim-bearing status
of every run. The values below are defaults chosen from the retrospective
bridge and wait for reviewer approval.

- **Run matrix:** `4` candidates x `2` KL values (`beta = 0` and `0.02`) x `3`
  training seeds (`1`, `2`, `3`) = `24` runs, each from the base policy.
- **Budget:** `300` optimizer steps x `16` tasks x `8` rollouts = `38,400`
  episodes per run and `921,600` in total. The unit is episodes; GPU-hours are
  reported and never used to stop a run. No run is extended or given extra
  seeds.
- **Checkpoints and selection:** a checkpoint every `25` steps; one checkpoint
  per run, the highest `validation` pass@1, ties to the earlier step.
  `validation` is the only data read for selection.
- **Evaluation:** `4` attempts per task at temperature `0.8`, thinking on at
  `low` effort, full toolset, v8 reward, solved at `>= 0.70`; task score is the
  share of solved attempts. Attempts with no score are retried twice and never
  scored as `0`; a run is valid with at least `99%` of episodes graded.
- **Primary metrics:** candidate gain over the base policy on `heldout`, Kendall
  tau-b against the predicted ranking, pairwise accuracy, rank MAE, and top-1
  regret. Three seeds cannot resolve small differences (the smallest two-sided
  sign-flip p over `3` seed pairs is `0.25`), so the study reports per-seed
  paired differences and makes no significance claim from the seed test.
- **Predicted ranking:** difficulty-balanced and reaction-diverse tied first,
  constraint-enriched next, easy-only last, with an explicit abstain on the
  balanced versus diverse pair. The prediction is a hypothesis; the
  retrospective evidence behind it is confounded by continuation.
- **Completeness gate:** `heldout` opens only when all `24` runs are valid, the
  selection manifest is committed, and a reviewer other than the author has
  approved the plan. An invalid run is restarted once; a second failure leaves
  the study incomplete and `heldout` sealed.
