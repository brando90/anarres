# Customer-support environment utility

**Status:** STATE-Bench source qualification complete; the starting agent,
candidate panel, learning operator, and selection prediction are not yet frozen.

This study asks whether measurements made before an agent-learning run can
predict which customer-support experience will improve held-out task completion
under a common learning and evaluation contract. The first source is the
customer-support domain in [STATE-Bench](https://github.com/microsoft/STATE-Bench), whose
Agent Learning Track provides 100 training trajectories, 50 held-out tasks, a
locked simulator and judge, and five repeated evaluations per task.

The first experiment uses the benchmark's native learning interface. Candidate
environments will be matched subsets of the released training
experience. Each candidate will feed the same learning operator, retrieval
limit, starting agent, and held-out evaluation contract. This tests environment
selection inside a closed learning loop. It does not establish that the same
measurements predict parameter-updating post-training.

## Research decision

The planned decision is:

> Given one starting agent and a fixed candidate size, which distribution of
> customer-support experience produces the greatest held-out task improvement
> without increasing important task-level regressions?

The study will compare a policy-relative selector with simple alternatives at
the same candidate size, with learning and inference costs reported separately.
The source-proportional, static-difficulty, and policy-relative candidates use
the same task-family quotas. A global deterministic-random candidate tests the
effect of leaving those quotas unconstrained. Candidate definitions may change
during development, before the protocol is frozen. Once the freeze occurs,
candidate membership, prediction, and evaluation remain unchanged.

## Evidence layers

The work proceeds through four separate gates:

1. **Source qualification.** Verify the pinned benchmark revision, license,
   task inventory, train/test split, released trajectories, and locked protocol
   files without running a model or reading evaluation outcomes.
2. **Starting-agent measurement.** Run repeated probes on development
   experience and record task completion, valid execution, cost, output tokens,
   tool use, and task-level outcome variation. Infrastructure-invalid attempts
   remain separate from task failures.
3. **Prospective learning test.** Freeze candidate environments and their
   predicted ordering before building any candidate-specific learning artifact.
   Evaluate every candidate on the same 50-task test split with five runs per
   task.
4. **External and post-training tests.** Test the selector on an independently
   constructed source such as
   [tau2-bench](https://github.com/sierra-research/tau2-bench). A separate
   protocol will be required before making claims about gradient-based
   post-training or voice agents.

## Outcomes and boundaries

The primary outcome is held-out task-completion pass@1 relative to the same
agent without the candidate learning artifact. Secondary outcomes are pass^5,
user-experience score, cost per task, pairwise candidate ordering, allocation
regret, and task-level regressions. Allocation regret includes the no-learning
option, so a candidate receives no credit merely for being the least harmful
way to train. The checked-in scoring contract fixes a
descriptive regression threshold and task-stratified bootstrap before any
held-out outcome is observed. The starting agent, learning operator, and
run contract remain unresolved until the prospective freeze.

The benchmark uses synthetic customer-support workflows. A successful result
would support prediction within this source, agent, learning operator, and cost
profile. It would not establish transfer to private workflows, other agent
families, voice interaction, or parameter-updating training.

## Interaction quality

Task completion is necessary, but it does not establish that an interaction was
good for the customer. An agent can reach the required state while forcing the
user to correct its interpretation, acting before approval, or describing the
final outcome inaccurately. The starting-agent measurement therefore retains
STATE-Bench user control, user effort, and response density as separate
dimensions rather than only reporting their weighted average. It also counts
task-complete attempts that remain below the benchmark rubric's boundary for
good experience. A deterministic sequencing diagnostic separately measures
whether confirmed actions follow a matching preview and an intervening user
turn. It does not treat the user turn itself as proof of valid consent.

[`EXPERIENCE_QUALITY_PROTOCOL.json`](EXPERIENCE_QUALITY_PROTOCOL.json) defines
the broader validation path. Deterministic state and tool evidence remain the
first diagnostic layer. Benchmark experience scores provide a separate view,
while blind human preference is required before making a claim about perceived
interaction quality. Completion and experience will be reported as distinct
outcomes so an apparent gain cannot hide a regression in user control, effort,
repair, or trust.

[`PREFERENCE_EVALUATION_PROTOCOL.json`](PREFERENCE_EVALUATION_PROTOCOL.json)
specifies that human endpoint. Reviewers compare two complete interactions for
the same task and starting state without seeing the model, environment, or
benchmark outcome labels. They first record overall customer preference, then
identify whether understanding, resolution, control, effort, repair,
communication, or trust affected the choice. Ties and unresolved comparisons
remain valid outcomes. Automated judges remain locked until they are calibrated
against this panel in both presentation orders.

The development panel can be rendered from repeated training-side trajectories
without opening held-out tasks:

```bash
python scripts/build_preference_panel.py \
  /path/to/training-side-trajectories \
  --measurement-plan /path/to/MEASUREMENT_PLAN.json \
  --panel-output /tmp/customer-support-preference-panel.json \
  --manifest-output /tmp/customer-support-preference-manifest.json
```

The builder selects within-task pairs by content hash, separately for pairs
with the same completion outcome and pairs with different completion outcomes.
Benchmark UX scores do not select the comparisons. By default, a deterministic
10% subset is repeated with left and right reversed and re-interleaved, allowing
the same reviewer's order sensitivity to be measured without exposing which
comparisons repeat. The blinded panel contains the conversation and observed
state changes, while the separate manifest keeps the hashes, repeat mapping,
and completion labels needed for analysis.

Score completed reviews with the analysis frozen before annotation:

```bash
python scripts/score_preference_panel.py \
  --panel /tmp/customer-support-preference-panel.json \
  --manifest /tmp/customer-support-preference-manifest.json \
  --review /path/to/reviewer-one.json \
  --review /path/to/reviewer-two.json \
  --review /path/to/reviewer-three.json \
  --output /tmp/customer-support-preference-results.json
```

The scorer preserves reviewer-level choices and reports pairwise agreement,
nominal Fleiss kappa, order-reversal consistency, completion-control alignment,
length association, and diagnostic-reason frequencies. These checks describe
the frozen human panel; they do not by themselves authorize an automated judge.

## External completed-run risk check

The [tau2-bench hidden-run audit](external-checks/tau2-hidden-run-risk/README.md)
tests a narrower question using released customer-support trajectories. It asks
whether completed model runs identify high-risk tasks in a held-out model
configuration. The frozen telecom target reaches 0.882 failure ROC AUC using a
task-derived score for held-out attempt outcomes, with a 0.37-point aggregate
pass-rate error. This is cross-model inference evidence, not an
environment-selection or post-training result.

## Reproduce source qualification

Validate the public source registry, protocol, and saved qualification record:

```bash
python scripts/audit_sources.py
```

With the pinned STATE-Bench checkout available, reproduce the native source
audit without running a model or opening result directories:

```bash
python scripts/audit_state_bench.py /path/to/STATE-Bench
```

The checkout must be at commit
`5644b1838d96bc4483da29642d058ecaa6f80f7f`. The audit verifies the exact
customer-support inventories, split membership, released training trajectories,
protocol hashes, and MIT license. [`PROTOCOL.json`](PROTOCOL.json) records the
gates that remain before a prospective freeze.

After a starting agent has been chosen and repeated training-side runs are
available, measure them without reading the held-out split:

```bash
python scripts/measure_starting_agent.py \
  /path/to/STATE-Bench \
  /path/to/customer-support-train-runs \
  --num-runs 5 \
  --output starting-agent-measurement.json
```

The measurement keeps missing, malformed, and unscored attempts separate from
scientific task failures. Completion-signal density measures within-task outcome
variation per output token and is reported only when token accounting is
complete. The converter reads final trajectory files;
the frozen runner must separately retain transient retry attempts and their
costs. This training-side probe is an Anarres research extension rather than an
official Agent Learning Track submission. Its records remain development
evidence and cannot contain candidate-specific held-out outcomes.

## Qualify the execution route

The checked-in learning operator is a deterministic episodic-memory baseline.
It compacts each selected training trajectory into the user requests, ordered
domain-tool names, and assistant responses, then retrieves three records with
BM25. It uses only the released training trajectories and does not read held-out
task definitions, environments, or outcomes. [`LEARNING_OPERATOR.json`](LEARNING_OPERATOR.json)
records the exact contract.

First run the model-free operator smoke test against the pinned checkout:

```bash
python scripts/smoke_learning_operator.py \
  --checkout /path/to/STATE-Bench \
  --artifact-output /tmp/customer-support-smoke-learning.json \
  --output /tmp/customer-support-operator-smoke.json
```

[`SMOKE_PLAN.json`](SMOKE_PLAN.json) fixes one training task from each of the
eight customer-support task families. The smoke test verifies source identity,
train-only membership, deterministic artifact construction, and retrieval. It
makes no model calls and produces no scientific outcome.

Install the versioned extension into the qualified STATE-Bench checkout and
check whether the locked evaluator and starting-agent routes are configured:

```bash
python scripts/prepare_state_bench_extension.py \
  --checkout /path/to/STATE-Bench \
  --output /tmp/customer-support-extension.json

python scripts/preflight_execution.py \
  --checkout /path/to/STATE-Bench \
  --output /tmp/customer-support-preflight.json \
  --agent-model-name <reported-model-name> \
  --agent-provider <azure_openai-or-openai>
```

The preflight prints only whether required fields are present; it never prints
credential values. A scientific run remains blocked until the protocol-locked
GPT-5.4 simulator and judge route and one starting-agent route are both ready.

An OpenAI-compatible Chat Completions gateway can provide the agent,
development simulator, and development judge routes while preserving their
separate identities. Keep credentials outside the repository and set the
following variables in the process that launches the run:

```bash
export ANARRES_GATEWAY_BASE_URL=https://gateway.example/v1
export ANARRES_GATEWAY_API_KEY=<secret>
export ANARRES_GATEWAY_AGENT_MODEL=<starting-agent-model>
export ANARRES_GATEWAY_ZERO_COST_MODELS_JSON='["<starting-agent-model>"]'
export ANARRES_GATEWAY_SIMULATOR_MODEL=<qualified-simulator-model>
export ANARRES_GATEWAY_SIMULATOR_GUARDRAILS_FILE=/path/to/frozen-control.md
export ANARRES_GATEWAY_EVALUATOR_MODEL=<qualified-development-judge>
export ANARRES_GATEWAY_JUDGE_REASONING_EFFORT=<low-medium-or-high>
export ANARRES_GATEWAY_INCREMENTAL_COST_CAP_USD=<run-cost-cap>

python scripts/preflight_execution.py \
  --checkout /path/to/STATE-Bench \
  --agent-provider gateway \
  --agent-model-name "$ANARRES_GATEWAY_AGENT_MODEL"
```

This route uses the gateway for the starting agent, a separately qualified
development simulator, and a separately qualified development judge. The
result is not an official STATE-Bench score. The runner records every completed request, its provider-reported token
counts, and any LiteLLM response-cost, key-spend, and key-budget headers in
`REQUEST_USAGE.jsonl`. Set `ANARRES_GATEWAY_SOFT_STOP_USD` to stop later calls
in the process after the gateway reports that threshold. Dollar spend must
still be reconciled against the gateway's own usage report because provider
rates are not interchangeable. The repository does not infer cost from public
list prices. The incremental cap stops later requests after the current process
reaches its declared response-cost limit and fails closed if a completed
response has no cost header. The only exception is an exact model identity
listed in `ANARRES_GATEWAY_ZERO_COST_MODELS_JSON`; that declaration is stored
in the frozen measurement plan. Every request is attributed to its task and run.
A failed job also writes a structured `.failure.json` record, keeping policy
execution limits separate from provider or runtime failures without replacing
the failed run.

Once they are configured, run the eight train-side smoke tasks twice with
`AnarresEpisodicMemoryAgent`, no learning artifact, retrieval top-k 3, and one
retry attempt. This establishes that the model, simulator, judge, tool loop,
scoring, token accounting, and cost accounting work together before the full
100-task repeated measurement begins.

Validate the frozen execution plan without making a model call:

```bash
python scripts/run_model_smoke.py \
  --checkout /path/to/STATE-Bench \
  --output-dir /path/to/smoke-output \
  --agent-model-name <reported-model-name> \
  --agent-provider <azure_openai-or-openai>
```

Add `--execute` only after the preflight reports
`READY_FOR_TRAIN_SIDE_MODEL_SMOKE`. The runner fixes the smoke membership,
repeats, retrieval limit, and retry count. It writes an attempt ledger with
trajectory hashes, inline-scoring completeness, agent-side token and cost
accounting, process logs, and an explicit failure-cost boundary. The gateway
ledger covers completed agent, simulator, and judge responses. Requests that
fail before returning accounting headers require provider reconciliation.

For a gateway route, start with one trajectory rather than the full smoke:

```bash
python scripts/run_model_smoke.py \
  --checkout /path/to/STATE-Bench \
  --output-dir /path/to/canary-output \
  --agent-model-name "$ANARRES_GATEWAY_AGENT_MODEL" \
  --agent-provider gateway \
  --canary
```

Review the printed plan, then add `--execute`. The canary fixes one task, one
run, one worker, and one attempt. Inspect its trajectory, request ledger, and
gateway-reported spend before running the eight-task smoke without `--canary`.

After the repeated smoke is complete, freeze the full train-side measurement
and open it in 25-trajectory batches:

```bash
python scripts/run_starting_agent_measurement.py \
  --checkout /path/to/STATE-Bench \
  --output-dir /path/to/customer-support-starting-measurement \
  --agent-model-name "$ANARRES_GATEWAY_AGENT_MODEL" \
  --batch-index 1 \
  --batch-cost-cap-usd 3
```

The command prints the selected five training tasks without making a model
call. Add `--execute` only after reviewing that plan. Each batch runs those five
tasks five times with one worker, producing 25 trajectories under the same
agent, simulator, judge, and retrieval contract. The first execution writes a
content-addressed 500-trajectory plan. Later batches refuse to run unless every
earlier ledger is complete and bound to that plan.

Every batch keeps raw trajectories, request accounting, process logs, and a
separate ledger. It fails closed on missing response-cost headers, a batch cost
above the declared cap, incomplete scoring, infrastructure errors, or an
internally contradictory task-requirements judgment. The command never repairs
a judge output and never opens a held-out task. Increase `--batch-index` only
after reviewing the preceding ledger.

A fixed-contract policy that reaches its execution-round limit is a terminal
task failure rather than an infrastructure failure. It contributes a zero to
completion but receives no invented state, UX, or judge score. Provider,
environment, and scoring failures remain invalid attempts. The original batch
ledger stays unchanged; a separate sidecar records the reviewed classification:

```bash
python scripts/adjudicate_policy_failures.py \
  --measurement-plan /path/to/MEASUREMENT_PLAN.json \
  --batch-ledger /path/to/batch-01/BATCH_LEDGER.json \
  --trajectories /path/to/trajectories \
  --output /path/to/batch-01/BATCH_ADJUDICATION.json
```

[`POLICY_FAILURE_ADJUDICATION_PROTOCOL.json`](POLICY_FAILURE_ADJUDICATION_PROTOCOL.json)
freezes this rule after the first development batch exposed the failure class
and before the second batch. A later batch opens only when every earlier attempt
has either a complete scored trajectory or a content-addressed accepted policy
failure, request accounting is complete, and no invalid attempt remains.

## Score development traces with a local judge

STATE-Bench requires its locked GPT-5.4 simulator and judge for an official
submission. Train-side development can use a qualified local judge without
changing that contract. Deterministic state and tool checks remain the primary
evidence. The local model evaluates only non-state task requirements, such as
whether the agent communicated required information to the user.

[`DEVELOPMENT_JUDGE_PLAN.json`](DEVELOPMENT_JUDGE_PLAN.json) records the first
candidate model and its qualification boundary. The scorer writes separate,
content-addressed sidecars. It never edits a benchmark trajectory or labels a
local score as official.

One reproducible vLLM route is:

```bash
vllm serve Qwen/Qwen3-32B \
  --revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --max-model-len 32768
```

In the process that runs the scorer, identify the endpoint and exact model
revision without storing credentials in the repository:

```bash
export ANARRES_DEVELOPMENT_JUDGE_BASE_URL=http://127.0.0.1:8000/v1
export ANARRES_DEVELOPMENT_JUDGE_API_KEY=local
export ANARRES_DEVELOPMENT_JUDGE_MODEL=Qwen/Qwen3-32B
export ANARRES_DEVELOPMENT_JUDGE_MODEL_REVISION=9216db5781bf21249d130ec9da846c4624c16137
export ANARRES_DEVELOPMENT_JUDGE_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
```

Before making a local-judge call, freeze the exact train-side trajectories that
already have locked official scores:

```bash
python scripts/freeze_development_judge_calibration.py \
  --checkout /path/to/STATE-Bench \
  --official-results-dir /path/to/officially-scored-train-runs \
  --output development-judge-calibration-panel.json
```

Preview the complete train-side scoring plan before making a model call:

```bash
/path/to/STATE-Bench/.venv/bin/python scripts/score_development_traces.py \
  --checkout /path/to/STATE-Bench \
  --results-dir /path/to/customer-support-train-runs \
  --output-dir /path/to/customer-support-development-scores \
  --num-runs 5 \
  --workers 4
```

Add `--execute` only after the plan reports no missing trajectories. The scorer
rejects held-out task IDs, records local token usage and latency, and binds each
score to the source trajectory, task definition, benchmark prompts, model
revision, seed, and decoding settings. It can safely resume when existing
sidecars are byte-identical and refuses to replace different results.
Before writing a sidecar, it also checks that every requirement decision is a
boolean, the aggregate score agrees with those decisions, and no rationale
explicitly states the opposite of its serialized decision. A contradictory
record fails closed and remains an incomplete score; the scorer never repairs
or silently reinterprets a judge result.
Each request disables Qwen's thinking mode through vLLM's versioned chat-template
arguments, and the setting is included in the recorded judge contract. Other
open models can use an empty JSON object for
`ANARRES_DEVELOPMENT_JUDGE_CHAT_TEMPLATE_KWARGS`. Models with a native
reasoning-effort control can also set
`ANARRES_DEVELOPMENT_JUDGE_REASONING_EFFORT` to `low`, `medium`, or `high`.
Both settings become part of the content-addressed contract.

The local judge remains unqualified until its frozen calibration panel is also
scored by the locked GPT-5.4 judge, disagreements are audited, and an acceptance
or abstention decision is recorded. The prospective held-out evaluation keeps
the official simulator and judge regardless of the development decision.

After local scoring, audit the two score sets and record the reviewed decision:

```bash
python scripts/audit_development_judge.py \
  --panel development-judge-calibration-panel.json \
  --official-results-dir /path/to/officially-scored-train-runs \
  --development-scores-dir /path/to/customer-support-development-scores \
  --output development-judge-calibration-report.json

python scripts/record_development_judge_decision.py \
  --report development-judge-calibration-report.json \
  --decision accept \
  --confirm-reviewed-all-disagreements \
  --output development-judge-decision.json
```

The audit reports agreement, false-pass rate, confusion counts, results by task
type, and the complete disagreement set. Meeting the frozen quantitative gate
still requires a manual review of every disagreement; the command never
qualifies its own judge. If the judge misses the gate or a disagreement remains
unresolved, record `--decision abstain` and retain the locked judge for
development scoring. Starting-agent measurement refuses unaccepted sidecars.

Use accepted sidecars when constructing the train-side measurement:

```bash
python scripts/measure_starting_agent.py \
  /path/to/STATE-Bench \
  /path/to/customer-support-train-runs \
  --development-scores-dir /path/to/customer-support-development-scores \
  --development-judge-decision development-judge-decision.json \
  --num-runs 5 \
  --output starting-agent-measurement.json
```

Build a draft, size-matched candidate panel from a complete development
measurement:

```bash
python scripts/build_candidate_plan.py \
  --measurement starting-agent-measurement.json \
  --protocol PROTOCOL.json \
  --candidate-size 50 \
  --output candidate-plan.json
```

The draft contains four transparent choices:

- source-proportional hash sampling
- global deterministic random sampling
- static difficulty, which prioritizes tasks nearest 50% starting success while
  retaining source-proportional task-family quotas
- policy-relative selection, which prioritizes completion-signal density while
  retaining the same quotas.

The command fails when measurements are incomplete, a task family has no
mixed-outcome task, token accounting is missing, or two construction rules
produce the same membership. It never reads the held-out directory. A draft is
not a prospective freeze; the starting agent, learning operator, candidate
size, and complete run contract must still be fixed first.

## Freeze and score the prospective test

Copy [`RUN_CONTRACT.template.json`](RUN_CONTRACT.template.json), fill in the
starting agent and learning operator, and mark it `READY_TO_FREEZE`. The
contract must also state how retries and failed-attempt costs are recorded.
Then bind it to the candidate memberships and scoring rules:

```bash
python scripts/freeze_candidate_plan.py \
  --draft candidate-plan.json \
  --protocol PROTOCOL.json \
  --scoring-contract SCORING_CONTRACT.json \
  --run-contract run-contract.json \
  --output candidate-freeze.json
```

Before evaluation, retain each materialized learning artifact in its arm result
directory and create an `ARM_MANIFEST.json` beside it. The no-learning arm
omits the artifact:

```bash
python scripts/prepare_arm_manifest.py \
  --candidate-plan candidate-freeze.json \
  --arm policy_relative \
  --learning-artifact /path/to/policy-relative/policy-relative-learning.json \
  --learning-build-cost-usd <cost> \
  --learning-build-wall-time-seconds <seconds> \
  --output /path/to/policy-relative/ARM_MANIFEST.json
```

After all five arms finish the complete 50-task, five-run evaluation, open the
result files only to verify identities, hashes, and completeness. This gate
does not compute scientific aggregates:

```bash
python scripts/gate_candidate_results.py \
  --checkout /path/to/STATE-Bench \
  --candidate-plan candidate-freeze.json \
  --protocol PROTOCOL.json \
  --scoring-contract SCORING_CONTRACT.json \
  --arm no_learning=/path/to/no-learning \
  --arm source_proportional=/path/to/source-proportional \
  --arm deterministic_random=/path/to/random \
  --arm static_difficulty=/path/to/static-difficulty \
  --arm policy_relative=/path/to/policy-relative \
  --output release-gate.json
```

Score only after that gate passes, using the same five `--arm` arguments:

```bash
python scripts/score_candidate_results.py \
  --checkout /path/to/STATE-Bench \
  --candidate-plan candidate-freeze.json \
  --scoring-contract SCORING_CONTRACT.json \
  --release-gate release-gate.json \
  --arm no_learning=/path/to/no-learning \
  --arm source_proportional=/path/to/source-proportional \
  --arm deterministic_random=/path/to/random \
  --arm static_difficulty=/path/to/static-difficulty \
  --arm policy_relative=/path/to/policy-relative \
  --output results.json
```

The scorer reports held-out improvement, candidate ordering, allocation regret,
task and task-family regressions, user experience, cost, tool errors, redundant
calls, and disagreements between state and conversational requirements. Those
trace measurements are diagnostics. The contract does not label them as reward
hacking without a separate causal audit.

