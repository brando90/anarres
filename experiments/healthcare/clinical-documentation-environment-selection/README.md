# Clinical-documentation environment selection

**Status:** source and evaluation-data qualification, deterministic rendering,
exact-token materialization, starting-model measurement, model qualification,
automatic-evaluator qualification, clinician-agreement scoring, and
prospective scoring paths are implemented. The evaluator and starting-model
runs remain. No candidate training outcomes have been opened.

This study asks whether starting-model measurements can select a
clinical-documentation training environment before matched post-training. It
also asks whether those measurements identify encounter groups or fact types
that will regress after training.

The first panel combines two complementary public sources. MTS-Dialog provides
section-level dialogue-to-note examples. ACI-Bench provides complete synthetic
encounters and visit notes. PriMock57 is reserved as an external mock-primary-
care target. Its 57 notes, 114 speaker transcripts, and 1,425 clinician
post-edit records are qualified for transcript-based external evaluation.
Source records remain outside this repository.

## Outcomes

The study reports four outcome families:

1. **Benchmark performance:** source-native automatic metrics on held-out
   MTS-Dialog and ACI-Bench tasks. Metrics remain separate by source and are
   not collapsed into one cross-source benchmark score.
2. **Overall note quality:** blinded holistic review and an all-pass rate that
   requires factual support, completeness, clinical correctness, and usable
   structure.
3. **Correction burden:** edits needed to reach the reference or an acceptable
   reviewed note. Edit distance is a proxy unless review time is measured.
4. **Regressions:** candidate-minus-starting-model changes by source, note
   section, encounter length, transcript condition, and clinically important
   fact type.

Correction time, critical omissions, critical incorrect statements, and
clinician acceptance remain visible beside benchmark scores. These endpoints
measure whether a candidate reduces review work without hiding clinically
important failures.

No aggregate score can erase a critical-fact regression. Medication, dose,
allergy, diagnosis, and plan failures remain visible even when average quality
improves.

## Study chronology

1. Audit source revisions, licenses, split counts, and cross-split overlap.
2. Freeze the starting model, prompt, tokenizer, evaluator identities, and
   fixed training-token budget.
3. Run repeated starting-model measurements on candidate and development
   examples.
4. Construct the candidate panel without reading candidate-model outcomes.
5. Fit prediction and abstention rules on development interventions only.
6. Freeze aggregate utility and regression predictions for the prospective
   candidates.
7. Train every candidate with the same optimizer, token budget, and seeds.
8. Open outcomes only after the complete run matrix and artifact identities
   pass the release gate.
9. Report ordering, allocation regret, calibration, subgroup regressions, and
   measurement cost.

[`PROTOCOL.json`](PROTOCOL.json) fixes the scientific question and boundaries.
[`SCORING_CONTRACT.json`](SCORING_CONTRACT.json) defines the required outcome
record. [`CANDIDATE_RULES.json`](CANDIDATE_RULES.json) defines the initial
candidate-construction rules. [`MEASUREMENT_CONTRACT.json`](MEASUREMENT_CONTRACT.json)
defines repeated starting-model measurements, while
[`CONTAMINATION_PROTOCOL.json`](CONTAMINATION_PROTOCOL.json) records the limits
of using public benchmarks with modern models.
[`STARTING_MODEL_CONTRACT.json`](STARTING_MODEL_CONTRACT.json) proposes a
frontier-facing 27B starting policy but does not freeze it before feasibility,
non-degeneracy, contamination, and evaluator-validity checks pass. Qwen3-4B is
reserved for engineering smoke tests and cannot carry the scientific claim.
[`EVALUATION_REFERENCES.json`](EVALUATION_REFERENCES.json)
records the public sources behind the evaluation design.
[`HOLISTIC_REVIEW_CONTRACT.json`](HOLISTIC_REVIEW_CONTRACT.json) keeps overall
note quality and correction time separate from benchmark scores. These records
remain draft inputs until the starting model, tokenizer, evaluator calibration,
budget, and seeds are fixed.

## Source audit

Clone each source at the revision recorded in [`SOURCES.json`](SOURCES.json),
then run:

```bash
python scripts/audit_sources.py \
  --mts-dialog /path/to/MTS-Dialog \
  --aci-bench /path/to/aci-bench \
  --output /tmp/clinical-documentation-source-audit.json
```

The audit records identities, counts, required columns, licenses, within-split
duplicates, and exact dialogue-note overlap across splits. Candidate
construction keeps one representative of each exact training duplicate and
removes the two declared MTS-Dialog training records that duplicate held-out
content. Any undeclared overlap blocks qualification. The audit does not copy
source text into Anarres.

## Starting-model inputs

Render candidate or development tasks without changing the upstream text:

```bash
python scripts/render_tasks.py \
  --mts-dialog /path/to/MTS-Dialog \
  --aci-bench /path/to/aci-bench \
  --partition development \
  --output /tmp/clinical-documentation-development.jsonl
```

Each record contains the source identity, prompt messages, reference, and
content digests. The renderer is model-agnostic. Exact token counts must come
from the frozen model tokenizer after its immutable revision is selected.

Count the exact rendered training tokens with that tokenizer:

```bash
uv run --with 'transformers>=4.51,<5' --with 'jinja2>=3.1,<4' \
  python scripts/count_rendered_tokens.py \
  --rendered /tmp/clinical-documentation-candidate.jsonl \
  --tokenizer Qwen/Qwen3.8-27B \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --output /tmp/clinical-documentation-token-counts.jsonl
```

After repeated generations and evaluation, validate the complete attempt
ledger and export one outcome-free measurement per task:

```bash
python scripts/summarize_starting_measurements.py \
  --rendered /tmp/clinical-documentation-development.jsonl \
  --attempts /path/to/starting-attempts.jsonl \
  --minimum-valid-runs 3 \
  --output /tmp/clinical-documentation-starting-measurements.jsonl
```

The summarizer keeps infrastructure and evaluator failures separate. It rejects
mixed model, engine, evaluator, prompt, or generation identities.

Apply the frozen reliability and non-degeneracy gate before candidate training:

```bash
python scripts/qualify_starting_model.py \
  --model-contract STARTING_MODEL_CONTRACT.json \
  --protocol STARTING_MODEL_QUALIFICATION_PROTOCOL.json \
  --measurements /tmp/clinical-documentation-starting-measurements.jsonl \
  --output /tmp/clinical-documentation-starting-model-qualification.json
```

The gate requires the pinned 27B model, reliable execution and evaluation,
negligible truncation, and enough passing and failing development tasks to
measure improvement and regression. A saturated or degenerate model does not
silently fall back to the 4B development model.

Before an automatic fact evaluator can shape candidate construction, compare
it with all 400 released MTS-Dialog human-scored summaries:

```bash
python scripts/calibrate_evaluator.py \
  --manual-scores /path/to/MTS-Dialog/Correlation-Study/MTS-Dialog-Manual-Scores4CorrelationStudy.csv \
  --automatic-scores /path/to/automatic-scores.jsonl \
  --minimum-correlation 0.3 \
  --output /tmp/clinical-documentation-evaluator-calibration.json
```

The threshold is an example, not a frozen study value. It must be registered
before running calibration. The gate uses the lower bootstrap bound for both
hallucination and omission correlation; calibration does not establish
clinical validity.

The evaluator must also pass an omission-specific test. Audit the pinned
OmissionBench release before running its harness:

```bash
python scripts/audit_omission_bench.py \
  --dataset /path/to/OmissionBench/pairs/dataset_v2.json \
  --output /tmp/clinical-documentation-omission-bench-audit.json
```

OmissionBench keeps 293 omission pairs, 202 added-or-altered controls, and 112
clean twins in its evaluation set. Report omission and commission
discrimination separately, and report absolute omission detection beside the
clean-note false-alarm rate. The benchmark is evaluator qualification data; it
must never enter candidate training.

Run one frozen evaluator through an OpenAI-compatible local or remote endpoint.
The prompt should come from the pinned OmissionBench harness and its hash is
recorded in every output row:

```bash
python scripts/run_omission_bench_evaluator.py \
  --dataset /path/to/OmissionBench/pairs/dataset_v2.json \
  --transcripts /path/to/OmissionBench/transcripts \
  --prompt /path/to/omission-bench/gepa/judge_prompt.txt \
  --model /path/or/model-name \
  --model-revision <immutable-revision> \
  --output /tmp/clinical-documentation-evaluator-outputs.jsonl
```

The runner is resumable and records request, response, transcript, prompt,
dataset, model, and decoding identities without copying the source records into
Anarres. It requests strict JSON Schema output by default. Endpoints that do not
support that contract can use `--output-format json-object` or
`--output-format text`; the selected format remains part of evaluator identity.
Use repeated `--pair-id` arguments for an ordered smoke panel. Only the complete
evaluation set can pass the qualification gate. Score that complete ledger with:

```bash
python scripts/score_omission_bench_judge.py \
  --dataset /path/to/OmissionBench/pairs/dataset_v2.json \
  --evaluator-outputs /tmp/clinical-documentation-evaluator-outputs.jsonl \
  --protocol OMISSION_BENCH_SCORING_PROTOCOL.json \
  --output /tmp/clinical-documentation-omission-qualification.json
```

Passing this gate only makes the evaluator eligible for clinician comparison.
It does not make the evaluator a substitute for clinicians.

## External clinician comparison

The pinned PriMock57 release supports an external comparison against clinician
post-edits and correction times. Its audio files use Git LFS, but the qualified
transcript path does not require materialized audio. Reproduce the audit with:

```bash
python scripts/audit_primock57.py \
  --repository /path/to/primock57 \
  --output /tmp/clinical-documentation-primock57-qualification.json
```

After clinician labels are adjudicated and automatic scores are frozen, run:

```bash
python scripts/score_clinician_judge_agreement.py \
  --clinician-consensus /path/to/clinician-consensus.jsonl \
  --automatic-scores /path/to/automatic-scores.jsonl \
  --protocol CLINICIAN_JUDGE_AGREEMENT_PROTOCOL.json \
  --output /tmp/clinical-documentation-clinician-agreement.json
```

The gate tests critical-omission sensitivity, critical-commission sensitivity,
clean-note specificity, and all-pass balanced accuracy. Per-dimension
agreement and the relationship with correction time remain separate
diagnostics. A failed gate blocks the evaluator from candidate selection.

## Candidate construction

After starting-model measurements exist, create a draft membership plan:

```bash
python scripts/build_candidate_panel.py \
  --mts-dialog /path/to/MTS-Dialog \
  --aci-bench /path/to/aci-bench \
  --measurements /path/to/starting-measurements.jsonl \
  --exact-token-counts /tmp/clinical-documentation-token-counts.jsonl \
  --target-tokens 200000 \
  --output /tmp/clinical-documentation-candidates.json
```

The output contains task identities and repetitions, not clinical text. The
approximate token budget is only a design check. A prospective freeze requires
exact counts from the frozen tokenizer and training renderer. With exact
counts, each candidate binds the same packed-token cutoff and separately
reports the complete materialized stream.

After every frozen candidate and seed passes the completeness gate, score the
result matrix with:

```bash
python scripts/score_candidate_results.py \
  --freeze /path/to/EXPERIMENT_FREEZE.json \
  --starting-results /path/to/starting-results.jsonl \
  --candidate-results /path/to/candidate-results.jsonl \
  --output /tmp/clinical-documentation-results.json
```

The scorer refuses incomplete matrices and infrastructure-invalid executions.
It reports all-pass allocation regret, benchmark and holistic quality, edit
burden, task regressions, critical-fact regressions, and cohort changes.

## Evidence boundary

The public datasets make this experiment reproducible, but they are synthetic
or mock encounters and do not establish clinical effectiveness. Automatic
metrics do not replace clinician review. The starting-model measurements are
predictors, not post-training outcomes. Results from development interventions
must not be relabeled as prospective evidence.
