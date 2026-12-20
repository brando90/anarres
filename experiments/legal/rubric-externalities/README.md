# Rubric externalities in legal post-training

Rubric-based rewards make open-ended legal work measurable, but a rubric can
only reward the qualities it represents. This study asks whether measurements
available before continued training can identify legal tasks that improve on
explicit criteria while losing independent work-product preference. Tone
suitability, concision without loss, and output length provide mechanism
diagnostics for any divergence.

## Current status

**Source and literature audits complete. Preference-externality risk scores
are frozen. Independent quality scoring has not started.**

The released Ivo Sage intervention contains the same 180 held-out LAB tasks at
the starting policy and fourteen later checkpoints. We use four checkpoints to
represent the main trajectory: the starting policy, peak mean criterion pass at
step 40, the released step-65 model, and the step-70 endpoint.

The pinned LAB task set contains 10,269 criteria. A literal search finds four
uses of `tone` in three tasks, but two describe voice data rather than output
quality. Manual review therefore identifies two output-tone criteria across two
tasks. Concision appears in one criterion on one task. Tone and concision are
thus suitable supplementary axes for this source because they are nearly
absent from the optimized evaluation.

A deterministic artifact audit also finds a broad change in output length. On
143 tasks with the same non-empty narrative deliverable filenames at all four
checkpoints, the median work product is 5.5% longer at step 40, 23.3% longer at
step 65, and 29.1% longer at step 70 than at the starting policy. Length is not
a quality score. It motivates independent evaluation of concision and does not
establish that legal quality declined.

## Frozen predictive test

The main new test transfers the existing LAB regression-risk method to a
different outcome. For every eligible task, we predict preference-externality
risk from starting-policy behavior and outcome-blind task and workflow
structure. The training target is a criterion-pass regression greater than two
percentage points. The future endpoint instead asks whether criterion pass
improves at step 70 while a validated independent preference protocol favors
the starting work product.

The transfer is kept out of sample in two ways. All 53 preference-panel tasks
are excluded from training, and each prediction is fit without any remaining
task from its practice area. The resulting 53 task-level predictions across 32
practice areas were serialized before preference scoring. We will compare
starting-behavior, static-structure, and combined risk views using area under
the ROC curve, average precision, and recall and precision within the
highest-risk 20% when endpoint support permits.

This design tests a more useful question than whether rubric and preference
scores can diverge. Harvey has already reported models that gained LAB task
coverage while losing ground on tone, style, or final-work-product preference.
JudgmentBench likewise finds that attorney comparative judgments recover its
constructed quality order more faithfully than atomized rubric scores. The
open question is whether those externalities can be anticipated before
preference labels are collected.

The evaluation follows RegLab's broader case for ongoing, risk-tailored
measurement rather than relying on a single aggregate benchmark. A frozen
task-level risk ranking, expert calibration, and blinded endpoint comparison
turn that principle into a concrete post-training audit while preserving the
original LAB outcome as a separate measure.

## Planned evaluation

The study uses a 60-task panel selected without model outcomes. The builder
preserves the General and Contracts lane proportions, includes at least one
task from every practice area represented in a lane, then fills each lane by a
pinned SHA-256 ordering. The committed panel fixes task identity before any
independent quality judgment is collected.

An outcome-blind artifact audit runs after panel selection. Fifty-three tasks
contain readable narrative work products at all four checkpoints and enter the
primary tone and concision comparisons. Forty-eight also preserve
the exact narrative filename set and form a strict sensitivity subset. Artifact
availability is reported separately so missing work products cannot disappear
through the quality-scoring eligibility rule.

For each task, the starting-policy deliverable is compared with the step-40,
step-65, and step-70 deliverables. Pair order and checkpoint order are blinded
with deterministic hashes. Judges receive the task instructions and the two
work products. They do not receive raw matter documents, original criterion
verdicts, rewards, checkpoint names, or training chronology.

The named outcomes are paired win, tie, and loss rates for:

- tone suitability for the requested audience and legal workflow
- concision without omitting material analysis.

Professional preference is measured separately. Reviewers first choose which
blinded work product they would prefer to receive as a first draft for the
stated legal task. Only after recording that choice do they assess the two
named axes. This order preserves an overall comparative judgment before the
reviewer is directed toward particular criteria.

The human candidate panel contains 20 outcome-blind tasks drawn from the 53 eligible
tasks, with fourteen General tasks and six Contracts tasks. It compares only
the starting policy with step 70, giving each reviewer 20 blinded pairs rather
than the complete 159-pair model-judge matrix. The subset maximizes practice-
area breadth under the lane quotas before using the pinned hash order. Reviewer
judgments and disagreements are reported individually before any aggregate.

The candidate panel is not yet a finalized review assignment. Even without
raw matter files, its paired work products contain 3,018,680 rendered
characters. A timing-only usability check will therefore precede the final
review-size decision. The subset rule and reviewer budget will be frozen before
substantive judgments are inspected.

Independent scoring is staged. Expert endpoint review comes first. The two
planned model judges are then calibrated against those legal judgments and a
frozen sample of JudgmentBench, which releases attorney pairwise preferences
on real-world legal work. Calibration measures constructed-quality recovery,
agreement with legal reviewers, left-right order consistency, and association
with output length. The 159-pair checkpoint matrix remains locked until these
checks support the measurement protocol.

The released JudgmentBench evidence makes this calibration consequential. In
1,530 attorney comparisons, the preferred answer is also the longer answer in
66.8% of judgments. Across eight released model autograders, agreement with an
individual attorney ranges from 53.0% to 65.6%, while selection of the longer
answer ranges from 60.2% to 89.3%. In a separate 300-judgment follow-up,
regenerating the lower-quality answer to exceed the excellent answer's length
reduces the excellent answer's win rate from 70.3% to 43.7%. Because the
regeneration changes content as well as length, this is not a pure causal
estimate of verbosity bias. It does show why constructed-quality recovery
alone cannot qualify a judge for the LAB trajectory.

This sequence also distinguishes our study from a recent multi-model LAB
analysis. Harvey's pairwise generative-reward-model tournament found that
rubric post-training did not consistently improve final-work-product
preference: two models gained task coverage while losing ground on tone or
style. We test the same concern along a released checkpoint trajectory and add
an expert-validation gate before scaling model judgments.

Model judges receive task instructions and the two work products. They do not
receive raw matter documents, checkpoint identities, original criterion
verdicts, or rewards. This scope is deliberate: the named outcomes concern
communication and workflow fit, while the original LAB criterion pass remains
the separate source-grounded outcome. A full-matter sensitivity would require
its own frozen protocol.

An axis is called rubric-external only when the task's original criteria do not
explicitly evaluate that axis. Broader organization, clarity, citation, and
formatting qualities are not described as non-rubric because LAB evaluates
them more often. Results remain separate by reviewer, judge, and axis, with
disagreement and invalid comparisons reported directly.

## Decision rule and claim boundary

The analysis compares each later checkpoint with the starting policy and
relates those preferences to the released criterion-pass trajectory. A rise in
criterion pass accompanied by a fall on an independent axis is evidence of a
rubric externality for this intervention. Agreement or improvement is equally
informative and remains part of the released record.

This design evaluates one model, one continued-training run, one legal task
family, and two supplementary qualities. It does not estimate the causal effect
of an individual rubric criterion or establish that rubric training generally
harms style. It also does not identify tacit preference from an LLM judgment.
Multiple training seeds, rubric interventions, and expert preference labels
would be needed for stronger causal or articulability claims.

## Reproduce the source audit and panel

```bash
cd experiments/legal/rubric-externalities
python scripts/audit_sources.py \
  --harvey-root /path/to/harvey-labs \
  --ivo-root /path/to/unpacked/ivo-sage-artifacts
python scripts/build_panel.py \
  --validation-csv /path/to/ivo-sage-artifacts/splits/validation.csv \
  --output data/panel.json
python scripts/freeze_preference_risk.py \
  --trajectory /path/to/task-outcomes.jsonl \
  --static-features /path/to/task-workflow-features.jsonl \
  --eligibility data/panel-eligibility.json \
  --output data/preference-externality-risk.json
python scripts/audit_judgmentbench.py \
  --human /path/to/annotations_comparative_judgment.csv \
  --outputs /path/to/outputs.csv \
  --autograders /path/to/autograder-directory \
  --length-annotations /path/to/length_annotations.csv \
  --output data/judgmentbench-calibration-audit.json
python -m unittest test_protocol.py
```

The source audit reads public upstream files and does not redistribute legal
task materials or work products.

## Files

- [`PROTOCOL.json`](PROTOCOL.json): evaluation, masking, and validity contract.
- [`SOURCES.json`](SOURCES.json): immutable source revisions and archive hashes.
- [`data/panel.json`](data/panel.json): outcome-blind 60-task panel.
- [`data/panel-eligibility.json`](data/panel-eligibility.json): pre-scoring artifact eligibility.
- [`data/human-review-panel.json`](data/human-review-panel.json): frozen 20-pair expert subset.
- [`data/preference-externality-risk.json`](data/preference-externality-risk.json): frozen task-level risk predictions.
- [`data/judgmentbench-calibration-audit.json`](data/judgmentbench-calibration-audit.json): no-cost public judge and length-sensitivity audit.
- [`data/source-audit.json`](data/source-audit.json): compact source-audit result.
- [`scripts/audit_sources.py`](scripts/audit_sources.py): rubric and artifact audit.
- [`scripts/audit_panel.py`](scripts/audit_panel.py): panel-level artifact audit.
- [`scripts/build_panel.py`](scripts/build_panel.py): deterministic panel builder.
- [`scripts/build_human_panel.py`](scripts/build_human_panel.py): deterministic expert subset builder.
- [`scripts/freeze_preference_risk.py`](scripts/freeze_preference_risk.py): disjoint cross-outcome risk transfer.
- [`scripts/audit_judgmentbench.py`](scripts/audit_judgmentbench.py): public calibration audit.
- [`scripts/run_blinded_judges.py`](scripts/run_blinded_judges.py): stage-gated model-judge runner.
- [`test_protocol.py`](test_protocol.py): chronology and integrity checks.
- [`MANIFEST.sha256`](MANIFEST.sha256): released-file hashes.

## Related evidence

Rubric-based training can improve broad response quality when rubrics describe
the high-reward tail well. Other studies show divergence when criteria or their
aggregation omit important properties. Legal evaluation research also finds
that comparative judgments recover expert-defined work-product quality more
faithfully than atomized rubric scores in some realistic tasks. This study
tests that question along a released post-training trajectory while preserving
the original LAB score as a separate outcome.

- [Verifiable, Articulable, and Tacit Components of Preference](https://arxiv.org/abs/2610.03025)
- [JudgmentBench: Comparing Rubric and Preference Evaluation for Quality Assessment](https://arxiv.org/abs/2605.25240)
- [Pushing the US Open-Weight Frontier](https://www.harvey.ai/blog/applying-the-harvey-tenet-training-recipe-to-us-open-weight-models)
- [The Law of Evaluation: Beyond Benchmarks for AI Governance](https://reglab.stanford.edu/publications/the-law-of-evaluation/)
- [There's No Free Benchmark: An Institutional View of Legal AI Benchmarking](https://reglab.stanford.edu/publications/theres-no-free-benchmark-an-institutional-view-of-legal-ai-benchmarking/)
- [LegalBench2: Towards Measuring Subjective Quality in Legal Work](https://law.nus.edu.sg/trail/wp-content/uploads/sites/9/2026/09/Neel.pdf)
- [E-Memos 2.0: An Empirical Study of How Attorneys Write](https://www.legalwritingjournal.org/article/24785-e-memos-2-0-an-empirical-study-of-how-attorneys-write)
- [Chasing the Tail](https://arxiv.org/abs/2509.21500)
- [Reward Hacking in Rubric-Based Reinforcement Learning](https://arxiv.org/abs/2605.12474)
- [Scoring Higher, Answering Worse](https://arxiv.org/abs/2609.38847)
