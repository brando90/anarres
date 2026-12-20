# Methodology audit

This audit compares the study with the released papers, source code, and data
that motivate it. It distinguishes reproductions from new analyses and records
the evidence each source can support.

## Questions that must remain separate

Four prediction targets appear in the trace literature:

1. **Attempt outcome:** predict the final result from information observed by a
   fixed execution landmark.
2. **Prefix risk:** predict whether an observed prefix has crossed a descriptive
   failure boundary.
3. **Continuation value:** estimate the probability of success when the policy
   continues from an executable intermediate state.
4. **Environment effect:** predict how training on an environment will change a
   model's held-out performance.

The current development baseline addresses only the first target. A good
attempt-outcome predictor does not establish a causal failure point or predict a
training effect.

## Source audit

### Failure as a Process

Audited revision:
`d80f527918762bdb2dc0c6746964d908198ee10b`.

The released validator reproduces 1,794 analyzed trajectories, including 1,184
failures and 610 successes, with no annotation-invariant violations. The
released corpus statistics reproduce 89 tasks, 63,276 steps, a median of 22
steps, and a 28% silent-failure rate among failed runs.

The upstream filtering audit starts from 1,869 intended
task-scaffold-model combinations. Nine trajectories are missing, 66 released
trajectories have no usable outcome, and 1,794 enter the analysis. Six analyzed
failures have no native `is_resolved` value and receive their outcome from the
annotation file. This study follows that published boundary and records the
six overrides explicitly.

The released summaries do not contain a uniform timeout or abnormal-termination
field. The 66 runs without outcomes therefore cannot be divided reliably into
infrastructure failures and other missing verdicts. They remain excluded. They
are not counted as task failures.

The paper's `t_commit` label is descriptive: it marks the earliest point after
which the agent does not meaningfully revisit the failing decision in the
observed continuation. A counterfactual point of no return would require
executing alternative continuations. The released oracle experiment samples
prefixes relative to `t_commit`; that supports descriptive failure monitoring.
Live attempt-outcome prediction requires a prefix rule available during a run.

The upstream sample builder and request builder reproduce from the pinned
release. They select 300 failed and 300 passing trajectories, construct 2,659
prefix labels, and build 2,659 calibrated requests with task requirements. The
sample contains 84 silent failures and covers all 21 scaffold-model cells.

The released aggregate result files report 71.9% precision and 28.8% recall for
the calibrated monitor with task requirements, and 86.1% agreement within two
steps of `t_commit` when the monitor emits a decisive step. The release omits
the raw model responses consumed by the scorer. Those aggregate metrics are
therefore recorded as released results rather than independently reproduced
scores. [`UPSTREAM_T_COMMIT_AUDIT.json`](../evidence/UPSTREAM_T_COMMIT_AUDIT.json) records
the reconstructed artifact hashes and missing inputs.

### EarlyEval

Audited code revision:
`7fd1a8e5b755e1f7ab642bcae77473b53e2bf1d0`.

EarlyEval uses substantially richer process features than the current Anarres
baseline. Its released feature pipeline includes cumulative tool and test
counts, first-event times, time since recent events, error types, repeated
actions, reasoning and assistant-content features, and text features. It fits
feature transforms on training data and includes task-disjoint and model-holdout
checks.

The current Anarres structural condition is therefore a small transparent
baseline, not a reproduction of EarlyEval. A later comparison must either run
the released EarlyEval pipeline on a compatible source or implement and test a
clearly named adapter for the same feature contract.

The v2 predictor implements the transferable training contract more closely.
It expands every trajectory into observed prefixes, gives each trajectory equal
total weight, fits text transforms inside each training fold, uses a separate
task-disjoint validation split, and calibrates predictions before evaluation.
It does not use reference solutions or benchmark-specific feature parsers.

At the eight-step landmark, 1,569 attempts remain active. Under complete-task
holdout, the behavior-and-text condition has log loss 0.665, compared with
0.631 for the training-fold outcome rate. The behavior-only and surface
conditions are also worse on log loss. Richer features therefore do not solve
new-task transfer on this source.

### Precog-RM

Audited code revision:
`6dab52861df38d3f47ea490f2064e7cff9664421`.

[Divergent Paths](https://arxiv.org/abs/2610.19614) evaluates a different
information regime. Precog-RM learns a shared action-observation encoder, then
uses labeled success and failure attempts from each new task as support. The
released model compares query prefixes with task-specific prototypes. Its
strongest results therefore do not establish prediction on an unseen task with
no labeled attempts.

The Anarres support comparison keeps the information boundary explicit. It
includes tasks with at least three successful and three failed attempts and
fits the outcome-dependent classifier only within each task fold. At step 8,
the behavior condition reaches 0.583 mean AUROC across 40 tasks. The result is
above chance but much weaker than the released Precog-RM setting. Adding
TF-IDF text features lowers the mean to 0.567. At step 4, text helps; at step
16, both conditions weaken. These landmarks contain different surviving
attempts and eligible tasks, so the comparison is not a learning curve.

This identifies a concrete next experiment: reproduce Precog-RM with its
released representation and support protocol before modifying the architecture.
If that succeeds, remove support attempts progressively and measure the point at
which task transfer fails. A larger generic language embedding is not treated
as a substitute for this representation-learning test.

### Observable trajectory monitoring

[Monitoring Web Agents Without Internal
Signals](https://arxiv.org/abs/2609.02057) defines a prefix after an observed
action and its returned environment feedback. Its predictors use only events
available through that step. It evaluates task-grouped folds and normalizes
cumulative counts by observed prefix length.

Its prefix-risk labels use the first critical error that remains uncorrected in
the observed continuation. Those labels depend on later events, but the
predictor features do not. This distinction is sound for supervised monitoring
and must be stated whenever those labels are used. The paper also reports human
and repeated-judge agreement; any Anarres behavior scorer needs an analogous
reliability check before its scores can support a claim.

### Automata from Agent Traces

[Automata from Agent Traces](https://arxiv.org/abs/2608.23670) maps native
messages to a bounded activity alphabet, builds a directly-follows automaton,
and derives structural features from state visits and transitions. It reports
length-only ablations, held-out failure prediction, cross-model transfer, and
online monitoring. It also finds that topology often reflects the harness.

Anarres now includes a paper-based reimplementation with a deterministic
eight-activity alphabet, transition and state features, a length-controlled
surface condition, and grouped evaluation. No executable upstream
implementation was identified, so the result is not called a reproduction.

### Executable prefix values

[Executable Prefix Values for Locating Agent
Failures](https://arxiv.org/abs/2610.17633) restarts agents from reconstructed
intermediate states and estimates continuation success. It shows that
descriptive first-error labels often identify symptoms rather than the step that
changes continuation value. Anarres therefore treats `t_commit`, taxonomy
labels, and discovered behaviors as observational. Causal language requires an
executed restart, replay, environment edit, or training intervention.

### MAST

Audited repository revision:
`a70542e541b2104ef8fcd785778179e173fb8d70`.

The repository releases heterogeneous native traces, taxonomy definitions, an
LLM-judge notebook, and links to separate Hugging Face datasets. MAST is useful
for testing whether a behavior scorer recognizes established failure modes in
multi-agent traces. Admission as a prediction source requires a pinned dataset
artifact, taxonomy version, record identity, outcome field, license, and
duplicate policy. Taxonomy labels alone provide neither an attempt outcome nor
a post-training effect.

### Wild-Trajectory and A-B-D

Audited dataset revision:
`4c48e7f26b6cacf925ad2663653ed49ca3292b8b`.

Audited code revision:
`1dd8f77df70f6b3a044895440cf65993a381208c`.

The pinned Wild-Trajectory release contains 27,803 ATIF-v1.8 trajectories from
19 public sources. The Anarres qualifier admits 8,575 full-fidelity trajectories
with a valid normalized outcome and an admitted license label. The
admitted panel covers 12 sources, 73 models, 27 harnesses, and 11 task types.
It contains 7,538 binary outcomes and 1,037 partial-credit outcomes.

The remaining 19,228 rows are excluded by one mutually exclusive rule: 10,361
are lossy exports, 7,445 do not carry an admitted license label, and 1,422 lack
a valid normalized outcome. Missing outcomes are not converted into failures.
The complete receipt and shard hashes are recorded in
[`WILD_TRAJECTORY_QUALIFICATION.json`](../evidence/WILD_TRAJECTORY_QUALIFICATION.json).

A-B-D releases a 10-group, 46-subaction functional taxonomy and annotations for
947,383 agent steps. Its feature pipeline measures behavior frequency,
co-occurrence, transitions, and stage. Its trait analysis then controls for
task type and harness before testing stability, cross-task consistency, and
model distinctiveness. These controls address a different question from
Anarres: a stable model trait may still add no value for an outcome forecast.
The released annotations enter as a named baseline, truncated at
the same fixed observed-step landmarks as every other feature family.

The binary and partial-credit outcomes remain separate. Binary outcomes support
log loss and calibration. Partial-credit outcomes retain their native values
and receive a separate continuous-score analysis. Thresholding them would erase
benchmark-specific information and create an artificial pass/fail boundary.

At the eight-step landmark, 7,534 admitted trajectories remain active. On the
6,584 binary outcomes, the generic structural features reduce
held-out-source log loss by 0.002 relative to surface features; the
source-bootstrap interval [-0.009, 0.020] includes zero. Both learned
conditions are worse than the fold-mean forecast. On 950 partial-credit
outcomes, the structural features reduce held-out-source mean squared error by
0.0276 relative to surface features and 0.0070 relative to the fold mean. The
source-bootstrap interval for the former comparison is [0.0057, 0.0435]. The
same features worsen held-out-task-type error by 0.0119.

This result establishes that the common exporter preserves some transferable
partial-credit signal. It does not establish a general representation: binary
calibration does not improve across sources, and partial-credit performance
does not transfer to unseen task types. The result is exploratory because the
features and sources were selected after the outcomes were public.

The released A-B-D annotations cover all 60,272 expected prefix steps, with
121,529 valid behavior spans and no missing or duplicate keys. The prefix-safe
condition retains the paper's group frequencies and group transitions but omits
features defined by final trajectory position. It improves binary
held-out-model log loss by 0.003 over surface features and by 0.008 when joined
with the generic structural features. The grouped interval for the latter is
[0.0016, 0.0161]. The condition worsens the held-out-source, held-out-task-type,
and held-out-harness comparisons, and it does not improve partial-credit
prediction.

This pattern supports a narrow conclusion: the published annotations contain
model-attributable behavior, as intended by A-B-D, but do not provide a portable
attempt-outcome representation. It also shows why a direct environment-level
test remains necessary. A behavior distribution could predict what a candidate
environment teaches even when it does not predict whether one attempt succeeds.

### Environment-bridge audit

The released SylloGym, coding, customer-support, and Marin panels were audited
for candidate-specific prediction-time traces, matched training outcomes, and
trace information beyond the existing Anarres measurements. None currently
supports an incremental trace-feature test with a complete-intervention
holdout.

The closest completed panel is Marin's three-candidate Snowball turn-budget
sweep. Its public step-zero records contain response length, termination state,
verifier state, starting-policy outcome, and loop-span count. The first four
quantities already enter the released measurements. Loop-span count is nonzero
for one of 299 step-zero records. The full response archives are not public,
and the sweep is one independent training decision. Fitting or validating a
trace-aware environment predictor on this panel would therefore overstate the
evidence.

The audit result is an abstention, not a negative test of trace value. It
identifies the missing evidence: candidate-specific response or tool-event
traces for at least one development decision and one untouched training
decision. [`ENVIRONMENT_BRIDGE_AUDIT.md`](ENVIRONMENT_BRIDGE_AUDIT.md) records
the panel comparison and qualification rule.

## Correction to the first baseline

The first implementation sampled a fixed fraction of each completed trajectory.
That requires final trajectory length, which is unavailable during execution.
The content features were outcome-blind, but the sampling rule was not valid for
a live forecast.

The claim-bearing development baseline now uses fixed observed-step landmarks:
1, 2, 4, 8, and 16. At each landmark, the population contains only attempts
still active at that step. Runs that already ended are reported separately.
Fractions of final length remain only as post-hoc sensitivity analyses.

At the eight-step landmark, 1,569 attempts remain active. Adding the current
structural features worsens task-held-out log loss by 0.017. The task-clustered
95% bootstrap interval is [-0.039, 0.001]. The features improve complete-model
holdout log loss by 0.002, but its interval [-0.012, 0.016] includes zero. The
baseline does not pass the transfer gate.

The state-transition reimplementation is more informative but still fails the
transfer gate. At step eight, it improves log loss by 0.004 under complete-model
holdout and 0.016 under complete-scaffold holdout. It worsens complete-task
holdout by 0.018, with a task-clustered 95% interval of [-0.033, -0.004]. At
step 16, the scaffold improvement is 0.069 with an interval of [0.017, 0.115],
while the task improvement is 0.006 with an interval of [-0.010, 0.022]. This
pattern is consistent with the paper's warning that trace topology can reflect
the harness. The evidence supports model- and harness-specific structure only.

The paper's class-weighted sparse classifier is retained as a ranking
sensitivity analysis. It modestly improves AUROC on model and scaffold holdouts
but degrades log loss and calibration. The primary state-transition comparison
therefore uses an unweighted sparse classifier and evaluates probability loss.

## What the present evidence supports

- The released source and its analyzed population are reproducible.
- Fixed-step trace extraction is deterministic and avoids final-length leakage.
- Generic action counts are not sufficient for transferable outcome prediction
  on this source.
- The richer state-transition representation captures model- and
  scaffold-specific signal but does not transfer to unseen tasks.
- A paper-aligned boosted-tree predictor with richer process and text features
  also fails to improve new-task log loss on this source.
- Labeled attempts from the same task contain modest outcome-predictive signal,
  but the released baseline is not yet useful enough for stopping or selection.
- The generic cross-source representation carries partial-credit signal across
  sources but not task types, and it does not improve binary calibration.
- The result does not test discovered behaviors, continuation value, or
  environment-effect prediction.

## Next experiments

The next work should reduce uncertainty in this order:

1. Reproduce Precog-RM on a released supported-task benchmark using its pinned
   representation and evaluation contract.
2. Sweep the number of support attempts and add complete model, harness, and
   task-family holdouts. Report calibration and stopping cost, not AUROC alone.
3. Complete the customer-support candidate-learning experiment, or qualify
   another matched intervention with candidate-specific prediction-time traces.
4. Freeze the existing, trace-only, and existing-plus-trace conditions before
   the untouched training outcomes open.
5. Score candidate ordering, allocation regret, localized regression
   calibration, uncertainty coverage, measurement cost, and abstention.

Regenerating the unavailable `t_commit` oracle responses remains a reproduction
task. It does not block the cross-source transfer test because its target is a
descriptive failure boundary rather than the attempt outcome.

Repeated black-box features, LLM-discovered behaviors, inverse reward models,
and restart experiments remain useful extensions. They are not substitutes for
the supported-task reproduction or the held-out training intervention.
