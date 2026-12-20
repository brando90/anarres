# Prospective Mochi protocol

This document defines the candidate environments, measurement stages, forecast
freeze, and outcome scoring for the proposed Mochi comparison. Training remains
blocked until every stated readiness gate passes.

## Candidate environment

One candidate environment is one probability distribution over the same
pinned RL task populations under one fixed rollout, verifier, sampler, and
training contract. The initial source vocabulary follows Marin's Exp4
curriculum:

| Source family | Published Exp4 share |
| --- | ---: |
| Agentic software repair | 34.4% realized quota |
| Nemotron instruction following | 15.0% |
| TaskTrove | 12.0% |
| Reasoning Gym | 10.4% |
| OpenScience | 10.4% |
| Nemotron Ultra | 6.2% |
| Snowball Smartie | 5.8% |
| Eurus | 5.2% |

The shares are descriptive, not the candidate panel. The final study should
contain three or four mixtures chosen without reading their training outcomes.
Every candidate must use the same source revisions and task eligibility rules.
Only the mixture weights may differ.

[`CANDIDATE_PANEL_PROPOSAL.json`](CANDIDATE_PANEL_PROPOSAL.json) gives a
four-candidate design for review. It fixes nine Exp5 source shares at a
combined 65% and exchanges only agentic software-repair experience for
instruction-following experience within the remaining 35%. One candidate is
the released Exp5 allocation; the other three lie on the same mixture axis.
This is a proposal, not a frozen panel.

[`PROBE_BANK_PROPOSAL.json`](PROBE_BANK_PROPOSAL.json) specifies the smallest
shared starting-policy bank that can measure those candidates without changing
sample size. Each candidate contains 200 prompt groups and eight attempts per
group. Largest-remainder allocation fixes source quotas, while a seeded hash
orders prompt groups within each source. Fixed-source memberships are identical
across candidates, and the two exchanged sources use nested prefixes. The
shared bank therefore needs 245 unique prompt groups and 1,960 attempts rather
than four separately sampled candidate banks.

After the starting-policy bank is complete, a new immutable contract must bind
the panel, bank, selection seed, source mapping, and derivation implementation.
[`derive_snowball_candidate_measurements.py`](derive_snowball_candidate_measurements.py)
then computes equal-size candidate profiles. It refuses an unfrozen contract,
changed input, missing source support, malformed group, or duplicate identity.
The derivation creates prediction-time measurements only and cannot authorize
candidate training or open outcomes.

[`freeze_snowball_measurement_contract.py`](freeze_snowball_measurement_contract.py)
implements the earlier measurement freeze. It requires a portable starting
checkpoint and content digest, tokenizer digest, passed rollout-runtime checks,
and a qualified manifest for all eleven sources. Every source must pin its
revision, license, task-pool digest, verifier revision, and enough eligible
prompt groups for its largest candidate prefix. The resulting contract embeds
the exact metadata consumed by the probe-bank aggregator and binds all input
artifacts by digest. The currently released files intentionally fail this gate:
the cited starting-policy record has no portable checkpoint revision, and no
complete source or runtime qualification has been frozen for this study.

## Staged execution

### 1. Reconstruct the public development archive

Extract immutable model, data, recipe, evaluation, outcome, and cost records
from the public Snowball and Mochi campaigns. Preserve one row per trained
intervention. Checkpoint evaluations and repeated serving runs remain nested
under that intervention and never become additional training examples.

Use the d512 Grug swarm as a separate pretraining development corpus. Fit the
complexity ladder on mixture inputs only, keep all runs from one mixture in the
same fold, and hold out complete design families. Score all 162 released
metrics within their two declared families before any aggregate. Report
family-macro ordering and allocation regret alongside
pair-weighted results. Use the d768/d1024/d1536 mixture-swap results only as the
cross-scale stress test; do not use them to select the d512 model.

Use completed Snowball campaigns to test whether pre-training measurements
would have ordered observed interventions or warned about their localized
regressions. Use the Delphi ladder only as a separate method check. Do not use
Mochi outcomes to select the final transfer rule.

The [Micro210 pair audit](SNOWBALL_MICRO210_PAIR_AUDIT.json) identifies five
Snowball SFT-to-RL interventions from Exp2 through Exp6 evaluated under the
same frozen policy. Four improve aggregate pass@1 and one declines; the mean
change is 3.98 percentage points. These are currently outcome pairs rather
than surrogate-training records. Each experiment changes several recipe
properties, only aggregate public values have been reconstructed here, and
five interventions cannot support model fitting. Exact environment records,
starting-policy measurements, native benchmark rows, and runtime differences
must be joined before these pairs can enter the development corpus.

Exp5 is the first pair with enough public detail to close most of that join.
The [normalized intervention record](SNOWBALL_EXP5_INTERVENTION.json) preserves
its exact eleven-source sampling policy, route quotas, input hashes, training
contract, evaluation policy, and all 17 comparable native targets. It
reproduces an average 4.24-point improvement alongside four target
regressions. This is an outcome reconstruction, not a retrospective
prediction: no released starting-policy probe measures the experience that
the Exp5 environment provided before RL, and no matched alternative was
trained under the same contract. The record is therefore excluded from
surrogate fitting while defining the exact input and output fields the
prospective study must produce.

The public SFT seal pins the Exp5 starting-policy recipe revision, completed
update, certified model-manifest digest, and evidence-seal digest. A Hugging
Face repository named for the Round-5 initializer exists at revision
`1da9b345`, but its model card identifies it as an incomplete archive without
weights and points to the post-RL step-22 release. The initializer's identity
is therefore reconstructable, but a future execution contract must still bind
and qualify a loadable SFT527 checkpoint.

The [candidate-panel proposal](CANDIDATE_PANEL_PROPOSAL.json) now uses that
released Exp5 contract as its anchor. It fixes nine source shares and exchanges
only software-repair and instruction-following experience across four
allocations, including the exact Exp5 allocation. This makes the prospective
decision identifiable: candidate ordering, target-level change, regression
warnings, and allocation regret can all be scored under one trainer and
evaluation policy. The panel remains a coordination proposal. It does not
authorize training until its sources, runtime, budget, seeds, probes, and
target weights are frozen.

The pinned AgentTrove measurement also produces a blinded 133-record review
set for the ambiguous loop and wait cases. Source, model, outcome, and current
filter behavior are withheld from reviewers. The
[review protocol](MOCHI_LOOP_REVIEW_PROTOCOL.json) requires two complete
independent reviews and adjudication of disagreements. The
[review scorer](score_public_loop_review.py) verifies the review-set digest,
rejects missing or duplicate labels, and reports exact agreement and Cohen's
kappa. These labels can diagnose the current screen; they do not estimate
full-mixture accuracy or authorize training. The full-mixture source
memberships remain the blocking input.

Each reviewer supplies one JSON file with this shape:

```json
{
  "review_sha256": "<digest printed when the review set is generated>",
  "reviewer_id": "<opaque identifier>",
  "records": [
    {"record_id": "<record digest>", "label": "genuine_stall"}
  ]
}
```

The allowed labels are `genuine_stall`, `legitimate_poll`,
`conversion_artifact`, and `unclear`. Score two sealed reviews with:

```bash
python score_public_loop_review.py \
  --review /path/to/blinded-review.json \
  --labels /path/to/reviewer-a.json \
  --labels /path/to/reviewer-b.json
```

The prospective [release scorer](score_snowball_panel.py) is implemented before
candidate outcomes exist. Once a scoring contract binds the final prediction
receipt and this script, it will reject incomplete candidate or seed matrices
and report target-change RMSE, interval coverage, pairwise ordering, allocation
regret against the option not to train, and regression ROC AUC, average
precision, Brier score, and recall in the highest-risk 20 percent. Its
uncertainty interval resamples whole training seeds jointly across candidates.
Targets and seeds remain nested observations rather than additional training
interventions. Every seed must match the frozen generated-token budget within
its declared tolerance. Measurement, training, and evaluation accelerator
hours are reported separately; the scorer does not invent a utility-to-cost
exchange rate.

The [probe-bank aggregator](aggregate_snowball_probe_bank.py) provides the
prediction-time input path. It validates the exact policy and source
revisions, requires every scheduled sample identity, separates infrastructure
and verifier failures from scientific rewards, computes admitted
leave-one-out advantage mass, and reports source-level signal density,
effective prompt coverage, reward distributions, validity, trace failure, and
token cost. The four candidates must be derived from this same source-stratified
bank using a rule frozen after the bank is collected and before any candidate
training. The aggregator deliberately stops at source evidence; it cannot
quietly choose candidate weights or prompt memberships.

The current probe-bank and candidate-panel files are coordination proposals.
They fix enough structure for review and cost estimation, but they do not
authorize probe collection. Starting-policy and runtime identities, source
revisions, licenses, qualification rules, and the complete attempt budget must
be accepted in a separate immutable freeze first.

### 2. Qualify the Grug ladder and common contract

Check every published narrow Grug rung for a durable final checkpoint,
tokenizer and template compatibility, serving support, and the ability to load
the common SFT and RL runtime. This is a qualification step, not a claim that
pretraining loss predicts RL utility.

Before measurement, freeze:

- one Snowball starting checkpoint
- exact task-pool revisions, licenses, exclusions, and content hashes
- one sampler, optimizer, learning rate, group size, batch size, rollout
  budget, verifier set, and checkpoint-selection rule
- the repaired evaluation policy and exact task identities
- infrastructure-failure and missing-grade handling
- the candidate-construction rule and total compute available to the study

The current Marin records identify unresolved prerequisites. These include the
portable Mochi preset gap, plain-decoding log-probability mismatch, partial
generation runtime certification, known grader defects, and the absence of an
isolated optimizer and learning-rate result. The machine-readable protocol
keeps new execution unauthorized while any required item remains unresolved.

### 3. Measure the candidates

Run repeated attempts from the frozen starting policy on every candidate. At a
minimum, preserve source, task, response tokens, valid reward, verifier status,
admission status, group identity, sample index, policy version, sampling
probability, loss-eligible tokens, generated-token cost, and infrastructure
validity. Compute source-level and candidate-level usable signal density,
effective prompt coverage, reward distributions, validity rates, cost, and
trace diagnostics. Do not treat an unavailable verifier result as reward zero.

Measurements and traces are inputs only if their transformation, availability
time, acquisition cost, and content digest are recorded before training.

### 4. Freeze forecasts

Before any candidate outcome is opened, write forecasts for:

- candidate ordering and expected downstream utility
- change on every predeclared capability target
- probability or warning level for each predeclared regression endpoint
- uncertainty, support, and abstention
- expected measurement, training, and evaluation cost
- the option to retain the starting policy

Compare the frozen domain route, learned history-support gate,
measurement-only predictor, a transparent mixture baseline, Marin's planned
default, and retaining the starting policy. The same prediction-time evidence
and cost accounting apply to every eligible method.

### 5. Execute the scale ladder and Snowball development panel

If the narrow Grug checkpoints pass qualification, select the smallest set of
rungs that spans the available active-parameter range and run the same fixed
candidate contract on each. Qualifying every rung does not require training
every rung: the selection rule must be written before outcomes and must retain
enough distinct scales to test a trend. Report cross-scale transfer until at
least three scales have matched interventions; reserve the term *RL scaling
law* for that stronger design.

Train every candidate needed to score the declared comparison. Use matched
generated tokens and the same training and evaluation contract. Candidate
seeds, checkpoints, benchmark rows, and repeated evaluations remain nested
under their trained intervention.

Primary endpoints are pairwise ordering, normalized allocation regret,
capability-change calibration, regression discrimination and calibration,
selective regret, and utility after total research cost. Report each native
target separately before any aggregate.

### 6. Transfer to Mochi

Mochi becomes a prospective scale-transfer test only after the Snowball
development result fixes the measurement transform, surrogate route,
abstention rule, candidate-construction rule, and scoring contract. No Mochi
outcome may be used to select those choices.

## Current boundary

The checked-in [protocol](PROTOCOL.json) is deliberately incomplete because it
describes a future prospective experiment. Public reconstruction can fill
historical model, data, recipe, evaluation, outcome, and cost fields. It cannot
infer choices that have not yet been made: the final candidates, replicate
seeds, compute budget, target weights, and prediction receipt. Runtime and
grader repairs also need evidence that they pass their published gates. Until
those future choices and gates are fixed, the validator must reject execution
readiness.

Check the current state with:

```bash
python experiments/surrogate-models/prospective-marin-rl-mixture-v1/validate_protocol.py
```
