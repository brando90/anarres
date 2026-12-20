# Marin development evidence

This document records the public Marin evidence used to develop and stress-test
the environment surrogate. None of these retrospective results is presented as
an independent prospective validation.

## Why Marin is a useful test

Marin has released the ingredients that earlier Anarres studies often lacked:
content-addressed task pools, explicit RL recipes, source-level holdouts,
checkpoint records, retained traces, cost accounting, and broad evaluation.
Its published Snowball and Mochi runs also show why environment selection is a
vector-valued decision. The same training campaign can improve one benchmark
and reduce performance on another.

The existing results are development evidence, not a prospective comparison.
The model, starting checkpoint, task mixture, sampler, optimizer, learning
rate, run length, checkpoint rule, and evaluation policy differ across runs.
The [historical RL inventory](HISTORICAL_RL_INVENTORY.json) records which
comparisons can train a surrogate, which are descriptive only, and which are
invalid for ordering candidates. The [public source audit](SOURCE_AUDIT.json)
records the remaining readiness blockers.

The public record also contains completed task-selection comparisons that are
closer to the proposed decision than another training run would be. The
[sampler evidence audit](MARIN_PUBLIC_SAMPLER_EVIDENCE.json) normalizes two
Qwen curriculum studies and matched-spend Qwen and Snowball comparisons from
Marin's adaptive-sampling work. These records show why a general surrogate
needs more than reward variation alone: useful-group yield, response cost, and
termination behavior sometimes point in different directions. They are
development evidence for selecting an environment policy, not a score of the
fixed-mixture proposal below.

A second [intervention evidence audit](MARIN_PUBLIC_INTERVENTION_EVIDENCE.json)
normalizes six additional public records. Two shared-initializer panels contain
six trained candidates and four native targets each, yielding 24 target-specific
within-panel ordering labels without rerunning training. Other records preserve
an aggregate-gain/structural-regression contrast, matched-progress behavioral
drift, trace-format effects, and a confounded Snowball-to-Mochi comparison that
requires abstention. These records broaden the development corpus, but they do
not become mixture labels when the learning operator or several recipe fields
also changed.

## What can be reconstructed publicly

The study does not require experiment owners to restate information that Marin
has already published. Public issues, pinned recipes, model releases, campaign
archives, and evaluation seals already identify much of the Snowball and Mochi
history. The reconstruction stage extracts those records first and reports any
field that cannot be verified from a public artifact.

The [model-ladder audit](MODEL_LADDER_AUDIT.json) distinguishes three kinds of
evidence:

1. Marin's five-rung Grug pretraining ladder, from 61 million to 22.8 billion
   active parameters, establishes a genuine same-recipe pretraining scale
   sequence.
2. Snowball is a 67B-total, approximately 2B-active Grug model used by Marin as
   the smaller post-training proxy for Mochi. Mochi is the post-trained 535B
   Hero model. Snowball and Mochi therefore support a cross-scale transfer
   test.
3. The public record does not contain matched RL environment interventions at
   every pretraining rung. Snowball and Mochi alone do not establish an RL
   scaling law. The smaller rungs must first be checked for artifact access and
   post-training runtime compatibility, then run under one matched contract if
   they are to become scaling-law observations.

Marin's completed Delphi RL scaling study is useful for testing the analysis
and uncertainty machinery, but it is a different model family and cannot stand
in for Grug-family transfer.

Marin also has a closer intermediate check. Its public
[mixture-swap ladder](https://github.com/marin-community/marin/issues/9126)
compares two pretraining environments at d768, d1024, and d1536, with a
three-seed d512 development comparison from one common checkpoint. This is
useful for backtesting cross-scale environment representation on the same model
family. It remains separate from the RL claim: pretraining mixture transfer
does not establish Snowball-to-Mochi post-training transfer.

The pinned d512 mixture-search swarm is a substantially larger development
set. It contains 934 trained continuations representing 915 distinct two-phase
mixtures. Every run belongs to the same from-10%-checkpoint swarm and training
recipe and reports the same 54 capability metrics plus 108 held-out loss and
bits-per-byte metrics. The public comparison explicitly verifies the exact
shared step-393 checkpoint for its three selected-mixture and three baseline
runs; the broader swarm metadata does not restate that checkpoint for every
row. The
[Grug swarm corpus](GRUG_SWARM_CORPUS.json) preserves the full 200-mixture design
for each of two phases and stores outcomes separately from model inputs.
Repeated runs of the same mixture share one lineage identifier and must remain
in the same fold.

This is the first Marin archive large enough to train an environment surrogate
rather than only replay its record format. It is still development evidence:
the swarm helped select the published mixture, contains one model and one
budget, and tests pretraining mixtures rather than RL environments. Evaluation
must hold out complete mixture lineages and complete design families. The
larger mixture-swap ladder then tests whether the learned d512 ordering transfers
to d768, d1024, and d1536 before any Snowball-to-Mochi claim is considered.

The checked-in corpus can be inspected without optional dependencies. To
rebuild it, download the four files named in
[`GRUG_SWARM_SOURCE.json`](GRUG_SWARM_SOURCE.json) from the pinned Hugging Face
revision and run:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_grug_swarm_corpus.py \
  --source-dir /path/to/h100-d512-from10pct-store-4d2e363d
python -m unittest \
  experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_grug_swarm_corpus.py
```

## First mixture-surrogate result

Marin had already developed and preregistered a content-aware Hellinger
surrogate in [issue 7067](https://github.com/marin-community/marin/issues/7067)
and its linked implementation. The analysis here reproduces that model family
for Anarres and extends the readout to all 162 native targets, repeated-run
lineage grouping, complete design-family holdouts, allocation regret,
support-based abstention, and target-level relative harm. The modeling method
originates in Marin; the grouped decision and harm audit is the Anarres
extension.

The [transparent baseline audit](GRUG_SWARM_BASELINE_RESULTS.json) compares a
training-fold mean, linear ridge, and two Hellinger-RBF kernels. The first
kernel uses the 400 raw mixture weights. The second maps each phase through
Marin's released 200-by-1,000 lexical content basis before fitting. Identical
mixtures stay in the same fold, and repeated runs are averaged by mixture
before ordering or allocation is scored.

When the held-out mixtures come from represented construction families, the
content kernel reaches 78.9% pairwise ordering and 0.059 normalized allocation
regret. When one complete construction family is absent from training, it
reaches 66.7% family-macro ordering and 0.154 regret, compared with 50.0% and
0.297 for the training-fold mean. The raw kernel reaches 76.4% and 63.1%
ordering on the same splits. The content representation therefore helps under
both tests without introducing protected outcomes, but extrapolation to a new
construction process remains substantially harder.

The support gate uses only the candidate content representation's distance
from the training mixtures. It accepts 95.0% of ordinary lineage holdouts;
accepted predictions have 0.22 mean standardized absolute error, compared
with 1.85 for rejected predictions. When a complete construction family is
held out, acceptance falls to 64.6%. Accepted error is 0.32 and rejected error
is 1.54. The gate therefore detects higher-error extrapolations and gives the
surrogate a concrete abstention path.

The published selected mixture and Harrier baseline provide a separate
development diagnostic. With both lineages excluded from fitting, the kernel
predicts the direction of 70.4% of the 54 capability metrics and 98.1% of the
108 held-out loss or bits-per-byte metrics. These metrics are related outcomes,
not 162 independent experiments. The swarm was also used to select the
published mixture, so this is not independent validation.

The [relative-harm audit](GRUG_SWARM_RELATIVE_HARM_RESULTS.json) extends this
comparison to all 914 non-reference mixture lineages and 162 native targets.
The released Harrier mixture is excluded from fitting and used as an
already-run reference. Under complete design-family holdout, the content
kernel reaches 0.803 target-macro ROC AUC and 0.801 average precision for
identifying target metrics that are worse than the reference. The highest-risk
20% contains 29.5% of observed regressions, a 1.48-fold recall lift. This is a
retrospective triage result, not calibrated risk: targets are correlated, only
three reference runs are available, and the zero-margin regression label does
not distinguish small changes from material harm. A prospective panel must
freeze that margin before candidate outcomes are opened.

The Grug kernel audits require every non-floating-point field to reproduce
exactly. Floating-point summaries use an absolute tolerance of 0.001 because
dense linear algebra can differ slightly across BLAS implementations. This is
below the precision used for the reported scientific conclusions and prevents
platform-specific numerical noise from masquerading as a stale artifact.

The [scale-transfer stress test](GRUG_SCALE_TRANSFER_RESULTS.json) compares the
d512 predictions with the released d768, d1024, and d1536 mixture-swap ladder.
Direction accuracy is 56.2%, 62.5%, and 81.2%, respectively, matching the
transfer of the observed d512 directions on this 16-subset comparison. The
larger runs start the selected schedule after 25% of training, while the d512
swarm starts from a checkpoint after 10%. These are useful transfer
diagnostics, but not an identical-contract scale test.

## First executable replay

The [Snowball closure replay](SNOWBALL_CLOSURE_REPLAY.json) converts one public
campaign into the record structure required by the surrogate proposal. It
contains three separately trained two-update recipes from one initializer.
Each recipe has four matched capability outcomes, while the six serving
repetitions per capability remain nested observations rather than additional
training records.

The builder writes prediction-time inputs and protected outcomes to separate,
content-addressed JSON Lines files. Starting-policy measurements and candidate
configuration are available to a predictor; candidate results are not. The
replay also keeps regressions target-specific: it does not average BFCL,
HumanEval+, IFBench, and MATH500 into a new utility score.

This replay tests the multi-target record contract. It does not establish
cross-study transfer, and it is not added to the existing scalar utility corpus.
Mochi outcomes remain absent from this replay.

## Mochi decision boundary

The first Mochi RL result is now useful retrospective evidence, but it is not a
prospective Anarres test. Snowball round one improved its Micro210 summaries,
while Mochi `.123` regressed under a different starting model, recipe, optimizer,
batch geometry, checkpoint rule, evaluator, and serving stack. Copying the
Snowball direction would therefore have failed. The comparison instead
establishes a required behavior for the surrogate: transfer historical evidence
only inside its measured support and abstain otherwise.

[`MOCHI_DECISION_READINESS.json`](MOCHI_DECISION_READINESS.json) turns that
lesson into a gate for the next Mochi comparison. A forecast cannot be frozen
until the identified starting checkpoint is available with a model digest, four
qualified candidates are selected from the public campaign, and the common
learning contract, budget, probes, targets, regression margins, and seeds are
fixed. The predictor follows the same measurement-first pattern as the released
domain studies. For this Marin decision, the current evidence blocks are
model-relative signal, effective coverage, target affinity, reliability, and
cost. They are not a universal fixed representation: domain-native measurements
and stronger models may be added or substituted when their prediction-time
availability is fixed and their incremental value passes complete-intervention
holdouts. Static source metadata remains a qualification input and transparent
baseline, not a substitute for measuring Mochi before training. The
already-observed `.123` outcome cannot select any of these choices.

## Mochi abstention replay

Marin subsequently completed a bounded exact-loop FTPO experiment on Mochi.
The public record freezes the starting-policy panel before training and later
reports a paired 128-prompt pilot. After two applied optimizer updates, full
credit fell from 75 to 66 and exact loops increased from 6 to 11. The declared
correctness guard stopped the run, and the starting checkpoint remained the
best candidate.

The [FTPO replay](MOCHI_FTPO_RETROSPECTIVE_REPLAY.json) applies the released
surrogate support policy to this record. It abstains because no qualified
Mochi route or matched intervention history existed at the information cutoff,
then falls back to retaining the starting policy. Inputs and outcomes are stored
in separate artifacts. The replay does not claim a numeric prediction: the
surrogate policy was frozen after the outcome existed, so this is a
retrospective test of abstention behavior rather than prospective evidence.

## Mochi carry-forward baseline

The same public campaign supports a post hoc carry-forward baseline. Marin
reported S1 before it launched S2. Both runs start from Mochi SFT step 400407,
use exact-loop FTPO, and evaluate the same 128-task pilot. The baseline copies
the aggregate count changes from S1 to S2.

S1 changed the aggregate pilot by `+5` exact loops and `-8` full-credit
answers. Those changes are the prediction; S2's step-zero counts remain hidden
until scoring. Once opened, the prediction corresponds to 11 loops and 67
correct answers. S2 ended with 11 loops and 66 correct answers. The loop change
is predicted exactly, the correctness change is within one of 128 examples,
and retaining the starting policy has zero observed allocation regret.

This baseline uses no Anarres starting-checkpoint measurements. It was written
after both outcomes were public, and S1 and S2 differ in training data, update
count, and evaluation token budget. It is therefore development evidence, not
a forecast issued before S2. A no-change baseline misses the five added loops
and nine lost correct answers.

The replay also records the limitation. S1's published math summary was flat,
so it predicts no math-specific change. S2 instead lost four of 64 math answers
and added one loop. Under this baseline, the aggregate prediction would retain
the initializer, but it does not localize the regression. Family-level starting
traces are the next required input.

An earlier support check reaches the same risk direction without using S1.
Relative to three successful two-update regimes from Marin's Dr. Doom
campaign, Mochi used a 15-times higher learning rate while its starting loop
rate was 3.7 to 12.3 times lower. These are separate measured inputs rather
than a combined dose metric. Together they place Mochi outside the successful
reference range and explain why a negative prediction was warranted before
training.

Reproduce the result with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_mochi_ftpo_chronological_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_mochi_ftpo_chronological_replay.py
```

The inputs, later labels, historical reference, and scored result are stored
separately in
[`MOCHI_FTPO_CHRONOLOGICAL_INPUTS.json`](MOCHI_FTPO_CHRONOLOGICAL_INPUTS.json),
[`MOCHI_FTPO_S2_LABELS.json`](MOCHI_FTPO_S2_LABELS.json),
[`DR_DOOM_FTPO_REFERENCE.json`](DR_DOOM_FTPO_REFERENCE.json), and
[`MOCHI_FTPO_CHRONOLOGICAL_REPLAY.json`](MOCHI_FTPO_CHRONOLOGICAL_REPLAY.json).

The installed surrogate adapter exposes that boundary directly:

```bash
anarres surrogate status --repository .
anarres surrogate mochi-replay --repository .
anarres surrogate verify --repository .
```

The next Mochi prediction must compare fixed candidate environments under one
learning and evaluation contract. Data filtering, rollout stopping, reward
penalties, and decoding changes are different interventions; combining them in
one candidate would prevent Anarres from identifying why an outcome changed.

## Live Mochi RL data-campaign freeze

Marin's public RL data campaign now provides a direct prospective boundary:
100 equal-weight candidate mixtures share the V5 SFT step-2100 initializer and
a 50-update contract. At the 2026-11-29 03:23:35 UTC cutoff, seven candidates
had completed Micro210 results and 93 had not.

[`MOCHI_RL_CAMPAIGN_PROSPECTIVE_FREEZE_V3.json`](MOCHI_RL_CAMPAIGN_PROSPECTIVE_FREEZE_V3.json)
records the corrected decision before those 93 outcomes open. The campaign
values are pooled partial-credit verifier rewards. The published 0.5971 score
for SFT step 400407 and 0.5819 score for the V5 step-2100 initializer are binary
pass@1, so subtracting either from the campaign values would mix different
statistics. Marin separately reports a 0.5693 mean verifier score over 421
attempts for the V5 initializer. Its later BixBench repair adds ten verdicts
with reward mass two. Accounting for the published value's four-decimal
rounding places the comparable initializer in 0.56068--0.56078. All seven
completed candidates are above that interval, although the smallest margin is
only 0.06 points. The candidates define a campaign base-rate score of 0.5883
and an observed range of 0.5614--0.6119. A source-overlap baseline achieves 47.6%
leave-two-candidate-out pairwise ordering and fails its advancement gate. The
freeze therefore retains the best observed candidate and abstains from ranking
unopened mixtures.

The original and v2 freezes are retained as superseded records. The original
used the wrong starting-policy identity. V2 corrected the identity but still
subtracted pass@1 from pooled verifier reward. V3 corrects both errors without
changing the information cutoff, observed candidate ordering, or prospective
abstention.

This is a useful prospective result even though it is not yet a successful
surrogate. Static mixture metadata does not replace candidate-specific
starting-policy measurements. Opening the ranking gate requires source-level
success and mixed-outcome measurements, cost and infrastructure-valid
coverage, target affinity, and protected-capability coverage. Post-cutoff
training reward and outcomes cannot revise the frozen artifact.

Marin attempted
[step-zero evaluations](https://github.com/marin-community/marin-logbooks/issues/91#issuecomment-7204071616)
for three campaign mixtures before their first optimizer updates. All three
completed 200 attempts, but only 155, 100, and 152 attempts received scores.
Their 77.5%, 50.0%, and 76.0% coverage is below Marin's unchanged 180-of-200
eligibility rule. Infrastructure failures and unavailable outcomes were not
converted to failures. They therefore cannot open the candidate-ranking gate
or show that the starting policy failed the underlying tasks.

The campaign launch configuration nevertheless requested full evaluation
dumps. It set
[`dump_eval_results: true`](https://github.com/marin-community/marin/blob/976ff9395d7d9f5c779b2990732ca39437909853/experiments/post_training/long_loop/campaign/mochi131.yaml#L164)
and used the evaluator's default of
[`eval_n_samples_per_prompt: 1`](https://github.com/marin-community/marin/blob/976ff9395d7d9f5c779b2990732ca39437909853/vendor/skyrl/skyrl-train/skyrl_train/config/ppo_base_config.yaml#L469).
The evaluator writes source-specific JSONL with prompt and response tokens,
score, failure state, task identity, and verification fields. The public
campaign record does not provide a content-addressed receipt for those three
dump roots, so their existence and completeness remain unverified. If they are
recovered, they can support one-sample source success, cost, and failure
diagnostics. They cannot recover within-prompt reward variation, effective
prompt-group coverage, admitted advantage mass, or exact admission state: each
prompt has only one attempt, and the dump schema does not retain loss or
baseline eligibility.

The training telemetry has a separate and stronger recovery limit. The
[campaign audit](https://github.com/marin-community/marin-logbooks/issues/91#issuecomment-7246490961)
shows that consumed-batch dumps omit rejected groups and the retained group
events lack several rejection fields; a
[separate reward audit](https://github.com/marin-community/marin-logbooks/issues/91#issuecomment-7200478229)
reports that final dumps discard source identities. Marin's
[forward-only telemetry repair](https://github.com/marin-community/marin/pull/12450)
preserves those fields for future runs; it does not alter completed runs. The
complete rejected training population therefore cannot be reconstructed after
the fact. [`MOCHI_MEASUREMENT_RECOVERY_AUDIT.json`](MOCHI_MEASUREMENT_RECOVERY_AUDIT.json)
records the distinction. The next predictor should first recover and audit the
one-sample evaluation dumps if possible, then use new repeated,
source-stratified probes that pass a fixed coverage gate, keep infrastructure
outcomes separate, and record generated-token cost and admission state by
source. This is the same measurement-first pattern used by the strongest
Anarres domain studies.

[`MOCHI_STARTING_POLICY_PROBE_PLAN.json`](MOCHI_STARTING_POLICY_PROBE_PLAN.json)
turns that requirement into a bounded measurement plan. The seven development
mixtures span 26 sources. Sampling 16 prompt groups per source with eight
attempts per group requires 3,328 source-level attempts, generated once and
reweighted across mixtures. A second layer directly probes 64 prompt groups
from each development mixture and four prospective candidates. It checks
whether source-level measurements survive the native mixture sampler,
verification, admission, and shared runtime. Failed composition transfer sends
the predictor to the direct mixture measurement rather than silently trusting
source averages.

The execution plan uses Marin's existing generation-only entry point. It loads
the pinned SFT step-2100 export, runs the campaign task and verifier contract,
and retains trajectories without allocating a trainer or applying an optimizer
update. The plan records the model-manifest, configuration, tokenizer, recipe,
and minimum runtime revisions. Target selection remains blocked until every
source in the candidate passes qualification.

Reproduce the freeze with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_mochi_rl_campaign_freeze.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_mochi_rl_campaign_freeze.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_mochi_starting_policy_probe_plan.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_mochi_starting_policy_probe_plan.py
```

[`NEXT_MOCHI_SFT_PANEL_PROPOSAL.json`](NEXT_MOCHI_SFT_PANEL_PROPOSAL.json)
turns the two data changes in Marin's public loop-guard proposal into a four-way
factorial comparison: current mixture, loop filtering, wait demonstrations,
and both changes. The starting checkpoint, training contract, compute, seeds,
and evaluation must match. Rollout stopping, RL penalties, and decoding remain
outside this panel.

The revised validation path first predicts and runs all four environments on
Snowball at Marin's one-hour and eight-hour development budgets. Snowball is a
development model, not the authority for the Mochi choice. The primary Mochi
forecast uses measurements from the fixed Mochi starting checkpoint,
candidate affinity to Mochi's observed failures, and only time-ordered results
from earlier Mochi interventions. A second forecast adds Snowball outcomes as
a gated ablation. Snowball may affect the decision only if that rule improves
complete-intervention validation, remains inside a prespecified transfer
envelope, and earns its measurement cost before any Mochi candidate outcome is
opened.

This ordering follows the strongest evidence in this program. Target-policy
measurements and whole-study holdouts carry the successful robotics,
materials, legal, and finance comparisons. Marin also records a direction
reversal between Snowball and Mochi post-training changes, while its accurate
Terminal-Bench extrapolation used multiple checkpoints from the same Snowball
training trajectory. The minimum prospective comparison runs the selected
environment and the unchanged control; running all four would additionally
score complete ordering and allocation regret. The proposal is not frozen or
authorized. It advances only after the checkpoints, candidate measurements,
target margins, execution contract, seeds, and prediction receipts are fixed.

### Public loop-source measurement

The candidate definitions require one earlier correction. Marin's public
AgentTrove audit distinguishes an empty command list from an explicit wait, but
the current runtime treats both as waiting. An empty list sends nothing and
waits zero seconds. A training filter built on that definition can miss a stuck
agent, while a wait-demonstration environment can accidentally learn no-op
behavior.

[`measure_public_loop_sources.py`](measure_public_loop_sources.py) independently
reproduces the strict Marin conversion over the 15 pinned public AgentTrove row
groups. The resulting
[`MOCHI_PUBLIC_LOOP_SOURCE_MEASUREMENTS.json`](MOCHI_PUBLIC_LOOP_SOURCE_MEASUREMENTS.json)
matches the released audit exactly: 10,398 accepted traces, 122 with at least
eight consecutive empty-command turns, 30 of those detected by the current
filter, and 11 with at least eight explicit waits. After unchanged output, the
sample contains 1,690 empty no-ops and 108 explicit waits.

Reproduce the artifact with:

```bash
uv run --no-project --with pyarrow --with fsspec --with aiohttp \
  python experiments/surrogate-models/prospective-marin-rl-mixture-v1/measure_public_loop_sources.py \
  --output /tmp/MOCHI_PUBLIC_LOOP_SOURCE_MEASUREMENTS.json \
  --audit-bank-output /tmp/MOCHI_PUBLIC_LOOP_AUDIT_BANK.json \
  --review-output /tmp/MOCHI_PUBLIC_LOOP_BLINDED_REVIEW.json
cmp /tmp/MOCHI_PUBLIC_LOOP_SOURCE_MEASUREMENTS.json \
  experiments/surrogate-models/prospective-marin-rl-mixture-v1/MOCHI_PUBLIC_LOOP_SOURCE_MEASUREMENTS.json
```

The optional audit bank assigns stable identities to all 133 records with at
least eight consecutive empty-command or explicit-wait turns. It retains only
source metadata and compact span features, not raw conversations. The checked-in
[`MOCHI_PUBLIC_LOOP_AUDIT_BANK_RECEIPT.json`](MOCHI_PUBLIC_LOOP_AUDIT_BANK_RECEIPT.json)
fixes its digest and aggregate counts. The bank has no manual labels: it makes
the remaining review reproducible but does not determine which records should
be filtered.

The local review export follows Marin's released review discipline: it orders
records deterministically, bounds long trace fields, and hides source, teacher,
model, outcome, and current-filter behavior. Reviewers assign one of four
defined labels: genuine stall, legitimate polling, conversion artifact, or
unclear. The review file contains trace excerpts and is intentionally not a
checked-in release artifact.

Marin also released a sealed 823-trial Mochi starting-policy baseline. It keeps
27 infrastructure-invalid trials separate from 796 assessed trials and reports
loop and correctness outcomes across four benchmarks. Together, the baseline
and source audit provide useful target-policy evidence, but they do not define
four training environments. The
[`MOCHI_LOOP_CANDIDATE_READINESS.json`](MOCHI_LOOP_CANDIDATE_READINESS.json)
gate therefore blocks prediction freezing and Snowball training until the
loop-filtered and wait-demonstration mixtures have content-addressed
memberships, correct behavior definitions, matched token counts, and
source-level error audits.

The completed loop-guard study now provides outcomes for two inference-time
guards and one matched four-update RL comparison. The normalized
[`MOCHI_LOOP_GUARD_RESULTS.json`](MOCHI_LOOP_GUARD_RESULTS.json) keeps these
intervention classes separate. Stall stopping missed one of three registered
loop gates, and repetition penalty missed all three. The RL treatment also
missed its loop gates, but its antithrash penalty fired on zero measured
trajectories at every update. That pair is therefore a negative control for
mechanism exposure, not evidence about an actively applied penalty and not a
training-environment ranking example.

The original mixture composition is public. The pinned
[`MOCHI_PUBLIC_SFT_MANIFEST_AUDIT.json`](MOCHI_PUBLIC_SFT_MANIFEST_AUDIT.json)
contains 216 stores and 968,596 packed sequences. AgentTrove contributes 19,988
packed sequences, or 2.06% of the released manifest. The AgentTrove result is
therefore a source qualification, not a measurement of the complete mixture.
All 216 entries point to object-storage caches, and none provides a declared
SHA-256, credential-free retrieval URL, or per-record membership. The manifest
therefore cannot independently reconstruct the filtered and wait-demonstration
candidates.

Marin also published bounded audits of 1,998 Nemotron-Terminal traces and 2,500
traces from each of the OpenHands and SWE-agent Qwen3.6 sources. Neither rule
fired on Nemotron or OpenHands; Marin's port fired once on SWE-agent, and manual
review found that case was a harness-specific false positive. The pinned
[`MOCHI_PUBLISHED_CROSS_SOURCE_LOOP_AUDIT.json`](MOCHI_PUBLISHED_CROSS_SOURCE_LOOP_AUDIT.json)
records the published results. The independent
[`MOCHI_PUBLIC_CROSS_SOURCE_LOOP_MEASUREMENTS.json`](MOCHI_PUBLIC_CROSS_SOURCE_LOOP_MEASUREMENTS.json)
reproduces the two complete 2,500-row Open-SWE shards: zero fires on OpenHands
and one `terminus8` fire on SWE-agent. That fired record contains 131 assistant
turns and 119 distinct action identities, confirming that identical empty
assistant content can trigger the text rule even when the actions differ.

Marin did not publish its Nemotron sample memberships. The independent audit
therefore uses a declared replacement sample: the first 1,998 records in file
order that pass Marin's strict conversion in the pinned
`dataset_adapters/code.parquet` file. It also produces zero fires, but it is not
reported as a reproduction of Marin's 1,998 records. These samples establish
source dependence, not full-mixture coverage.

After downloading the three files and verifying the SHA-256 values recorded in
the measurement artifact, reproduce the audit with:

```bash
uv run --no-project --with duckdb \
  python experiments/surrogate-models/prospective-marin-rl-mixture-v1/measure_public_cross_source_loops.py \
  --nemotron /path/to/dataset_adapters-code.parquet \
  --openhands /path/to/openhands-swe-rebench-v2-00000.parquet \
  --sweagent /path/to/sweagent-swe-rebench-v2-00000.parquet \
  --output /tmp/MOCHI_PUBLIC_CROSS_SOURCE_LOOP_MEASUREMENTS.json
cmp /tmp/MOCHI_PUBLIC_CROSS_SOURCE_LOOP_MEASUREMENTS.json \
  experiments/surrogate-models/prospective-marin-rl-mixture-v1/MOCHI_PUBLIC_CROSS_SOURCE_LOOP_MEASUREMENTS.json
```

Reproduce the manifest summary with:

```bash
curl -L \
  https://raw.githubusercontent.com/marin-community/marin/719175800443d6ef07057f8ad0ae746103694142/experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json \
  -o /tmp/hero_sft_stores_2026_09_29.json
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/audit_public_mochi_sft_manifest.py \
  --manifest /tmp/hero_sft_stores_2026_09_29.json \
  --output /tmp/MOCHI_PUBLIC_SFT_MANIFEST_AUDIT.json
cmp /tmp/MOCHI_PUBLIC_SFT_MANIFEST_AUDIT.json \
  experiments/surrogate-models/prospective-marin-rl-mixture-v1/MOCHI_PUBLIC_SFT_MANIFEST_AUDIT.json
```

The measurement representation also follows the domain results rather than
reducing every candidate to one generic score. It keeps model-relative signal,
coverage and target affinity, behavioral-contract alignment, trace and
feedback integrity, retention coverage, and cost and reliability separate.
The first selector is a fixed-direction rule over those blocks. A compact
target-conditioned fit must beat that rule, the unchanged mixture, a
starting-performance-only ranking, and a Snowball-rank-only transfer before a
more flexible trace representation is considered.

Regression prediction is stratified before outcomes by task family, tool and
structured-output behavior, waiting and abstention opportunities, long-context
and instruction-following requirements, and starting-policy failure and
retention bands. Static task structure, candidate exposure, target shift, and
trace integrity enter alongside starting behavior. Starting-policy failure
multiplied by representation distance is not used as a complete risk score:
that construction failed prospectively in the robotics Square comparison.
Predictions also cover prespecified intermediate checkpoints because the legal
record shows that the best aggregate checkpoint can occur before training
ends.

## Trace modality decision

The public closure archive contains content-addressed step-zero traces with the
prompt, response, token sequences, verifier result, environment metrics,
termination state, and infrastructure errors. Those records provide a real
trajectory modality for development. Post-update evaluations and online
training trajectories cannot be inputs when predicting the same run because
they reveal behavior created by the intervention.

[`MARIN_TRACE_MODALITY_AUDIT.json`](MARIN_TRACE_MODALITY_AUDIT.json) fixes this
cutoff. The first comparison will derive deterministic trace features and test
them against the structured baseline on complete-study holdouts. It will not
begin with a larger multimodal model. A stronger text, code, or multimodal
backbone becomes justified only if the corresponding prediction-time evidence
exists and improves ordering, regret, regression warnings, or abstention after
its cost is counted.

Rebuild and check it with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_closure_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_closure_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_snowball_closure_replay.py
```

## Second executable replay

The [CruxEval transfer replay](SNOWBALL_CRUX_TRANSFER_REPLAY.json) adds three
trained interventions from a shared Snowball initializer: plain SFT,
rejection-sampled SFT, and on-policy distillation. Prediction-time records
contain the starting-policy measurements, planned contract, learning operator,
and data-selection rule. Selected checkpoints, realized cost, and four native
outcomes remain in a separate protected-label file.

This replay makes the efficiency tradeoff explicit. Rejection-sampled SFT and
on-policy distillation reached similar CruxEval performance, while the selected
on-policy checkpoint used more than four times the H100-hours. It also preserves
retention outcomes rather than collapsing target learning and regression risk
into one score. The CruxEval prompts were used to construct training examples,
so this is a transfer-on-seen-prompts study rather than a generalization result.

Rebuild and check it with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_crux_transfer_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_crux_transfer_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_snowball_crux_transfer_replay.py
```

## Third executable replay

The [turn-budget replay](SNOWBALL_TURN_BUDGET_REPLAY.json) is the closest public
Marin record to the intended Anarres workflow. One Snowball starting checkpoint
was measured under 16K, 32K, and 48K per-turn rollout contracts before any
optimizer update. Each candidate then received two updates under a shared data,
optimizer, resource, and verifier contract.

The prediction-time inputs include an 8,192-response pre-update probe, reward
variation, response length, termination shares, and starting performance across
16 task families. Protected labels retain the common 99-prompt final comparison
and four outcome or coverage metrics for every task family. This produces 192
target-specific within-panel ordering labels from public artifacts. It remains
a short, single-replicate development study; it does not establish a general
context-length optimum or long-run learning stability.

The [transparent selector audit](SNOWBALL_TURN_BUDGET_SELECTOR_AUDIT.json)
shows why the additional measurements matter. Informative-group density per
generated token selects 16K and incurs regret of seven positive outcomes, six
exact passes, and four additional length stops. Informative-group coverage,
starting success, and termination-aware rules select 48K. This is a
retrospective one-panel diagnostic, not validation of any selector.

Rebuild and check it with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_turn_budget_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_turn_budget_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_snowball_turn_budget_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/audit_snowball_turn_budget_selectors.py --check
```

## Fourth executable replay

The [staged-SFT replay](SNOWBALL_STAGED_SFT_REPLAY.json) broadens the development
evidence beyond RLVR. It follows the public 5.7T Snowball checkpoint through
Chat, Thinking, and Nemotron-Terminal SFT. Each row is one transition from the
current checkpoint into the next training environment. The stages are a
dependency chain, not three alternatives from one initializer.

Prediction-time records contain the current model's 17-benchmark score vector,
the next environment, planned data volume, steps, tokens, and training FLOPs.
The resulting checkpoint, realized training-loop H100-hours, and next score
vector remain protected. Across the three transitions, 30 target scores rise
and 21 fall. This makes the replay useful for capability-change and regression
prediction without treating SFT and RLVR as the same learning operator.

Some endpoints remain sensitive to answer extraction, generation limits, and
small evaluation samples. Those limitations stay attached to the study rather
than being converted into clean capability labels. The separate OpenCode and
Nemotron-Terminal agentic scores are also excluded from causal transition
labels because the harnesses differ and their common parent was not evaluated
under both protocols.

The same public score table contains the corresponding trajectory from
Snowball's earlier 2T cooldown. The
[scale-transfer audit](SNOWBALL_STAGED_SFT_SCALE_TRANSFER.json) uses each 2T
stage direction as a retrospective prediction of the matched 5.7T direction.
It agrees on 37 of 51 target changes (72.5%). Agreement is 76.5% for Chat,
82.4% for Thinking, and 58.8% for terminal specialization. Smaller-scale
outcomes therefore carry useful signal, but the weakest stage shows why a
surrogate must also use the current policy and environment rather than copy a
prior-scale ordering. The 2T base weights are not publicly released, so this
remains a score-table audit rather than an executable checkpoint comparison.

Rebuild and check it with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_staged_sft_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_staged_sft_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_snowball_staged_sft_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/audit_snowball_staged_sft_scale_transfer.py --check
```

## Target gain and broad regression replay

Marin's one-hour Snowball SFT comparison provides a separate matched data
intervention. Both candidates start from the same checkpoint, use the same
FP32 training policy, optimizer, learning rate, 60 updates, 1,920 packs, and
planned FLOPs. The treatment replaces 164 general packs with 41 targeted
edit-call packs and 123 TMax trace packs. It uses 1.39% fewer supervised target
tokens than the control, so token exposure remains an explicit difference.

The treatment improves the targeted edit-call evaluation by 13.22 points over
the starting policy and 13.45 points over the matched control. It simultaneously
falls 1.71 points below the starting policy on the Micro210 suite and 4.64
points on its agent subset. Relative to the matched control, the corresponding
declines are 2.13 and 5.01 points. Final held-out loss is also slightly higher.
This is the decision pattern the surrogate must preserve: a targeted gain does
not erase broader regressions.

The [one-hour SFT replay](SNOWBALL_ONE_HOUR_SFT_REPLAY.json) keeps candidate
construction and starting-policy scores in prediction inputs while storing
candidate outcomes separately. Micro210 repeats remain nested evaluations of
one trained checkpoint per candidate. The replay is retrospective development
evidence, not a prospective prediction. The public record does not contain the
candidate-independent starting-policy probes needed to claim that Anarres
would have forecast the result.

Rebuild and check the replay with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_one_hour_sft_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_one_hour_sft_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_snowball_one_hour_sft_replay.py
```

Marin then announced a later matched intervention before publishing its
outcomes. That panel starts from the pretraining base and isolates the 41 E12-B
packs from TMax. The [chronological replay](SNOWBALL_E12_CHRONOLOGICAL_REPLAY.json)
uses only the earlier panel and the announced design at its information cutoff.
Its support rule transfers the targeted edit-call direction, abstains on the
broad Micro210 direction, and does not select a candidate without target
weights. The later result confirms the targeted direction: Run A gains 6.67
points over its matched control. Aggregate Micro210 rises 1.09 points, while 5
of 20 native sources decline. This is a retrospective time-ordered test of
support and abstention, not a prospective forecast or a calibrated regression
model.

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_e12_chronological_replay.py
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/build_snowball_e12_chronological_replay.py --check
python -m unittest experiments/surrogate-models/prospective-marin-rl-mixture-v1/test_snowball_e12_chronological_replay.py
```
