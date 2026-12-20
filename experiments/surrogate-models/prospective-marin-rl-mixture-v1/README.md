# Marin environment-prediction study

**Status:** development evidence released; prospective Mochi execution blocked
pending measurement and contract qualification.

This study asks whether measurements made under a starting policy can predict
which fixed-budget training environment will improve a model while avoiding
capability regressions. Snowball supplies development evidence. Mochi is the
prospective transfer target.

The current public result is an abstention: the retrospective surrogate is
useful within represented environment families, but no candidate-ranking model
has yet qualified for the live Mochi decision.

## Start here

- [Mochi environment-prediction proposal](../../../docs/research/marin-mochi-environment-prediction/) gives the experiment and the inputs needed to run it.
- [Development evidence](DEVELOPMENT_EVIDENCE.md) explains the reconstructed
  Marin studies, retrospective surrogate results, regression audits, and
  transfer limits.
- [Prospective protocol](PROSPECTIVE_PROTOCOL.md) defines the candidate
  environments, starting-policy measurements, forecast freeze, matched training
  contract, and outcome scoring.
- [Machine-readable protocol](PROTOCOL.json) records the governing scientific
  contract.
- [Decision readiness](MOCHI_DECISION_READINESS.json) records which gates pass,
  fail, or remain unresolved.
- [Starting-policy probe plan](MOCHI_STARTING_POLICY_PROBE_PLAN.json) specifies
  the exact generation-only measurement route.

## Proposed Mochi test

The current protocol uses the Mochi V5 SFT step-2100 checkpoint and separates
measurement from training:

1. Run a 64-attempt canary to verify identity, token, verifier, failure, and
   admission telemetry.
2. Measure 26 source pools and seven completed development mixtures without
   optimizer updates.
3. Fit and validate the declared model ladder using only development outcomes.
4. Select four candidates whose outcomes remain unopened at the new freeze
   cutoff, measure them, and freeze predictions before those outcomes are
   inspected.
5. Hold the optimizer, sampler, stopping rules, token and accelerator budget,
   checkpoint selection, loop handling, and evaluation policy fixed across
   candidates.
6. Score capability gains, target-level regressions, looping, uncertainty,
   allocation regret including the option not to train, and total cost.

The probe retains every trajectory and replays Marin's pinned task projection
and admission rules. If the retained records cannot reproduce admission
exactly, the study reports raw reward variation and withholds admitted-signal
and effective-coverage measurements rather than approximating them.

Marin [PR 12463](https://github.com/marin-community/marin/pull/12463)
adds loss-eligibility and baseline-eligibility fields needed by the canary. The
protocol requires that change, or an equivalent merged revision, and trajectory
schema version 8 or later.

## Development result

On Marin's released d512 mixture swarm, the content-aware Hellinger baseline
reaches 78.9% pairwise ordering with 0.059 normalized allocation regret when
held-out mixtures remain within represented construction families. Under a
complete construction-family holdout, ordering falls to 66.7% and regret rises
to 0.154. The corresponding target-level relative-harm audit reaches 0.803
target-macro ROC AUC. These are retrospective development results, not an
independent prospective validation.

The support gate identifies higher-error extrapolations, and the public
Snowball-to-Mochi record contains a direction reversal. Snowball evidence can
therefore inform Mochi forecasts only when the prespecified transfer gate passes;
otherwise the model must rely on direct Mochi measurements or abstain.

## Reproduce

From the repository root:

```bash
make setup
make check
make study-check
```

The study-specific scripts, source records, compact results, and tests remain in
this directory. Full reconstruction instructions are in the
[development-evidence document](DEVELOPMENT_EVIDENCE.md).

This study uses public Marin records and does not imply Marin endorsement or a
commitment of compute.
