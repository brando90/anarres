# RFC 0009: Released surrogate evidence adapter

- Status: proposed
- Date: 2026-12-01
- Pull request: #121

## Context

Anarres has released cross-domain studies that test whether information
available before training can predict later improvement, regressions, and
allocation regret. The evidence remains organized by study because each domain
has its own intervention, measurement, outcome, and cost definitions. Users
currently need to locate study files and run study-specific scripts to inspect
the combined development evidence or verify the released Mochi replay.

The repository needs one installed command for reading this released evidence
without converting the underlying studies into a universal profile or implying
that a retrospective result is a prospective forecast. This is reusable
behavior, so the repository rules require a maintained package and an RFC.

## Decision

### Package and command

A maintained package, `packages/surrogate`, owns the distribution
`anarres-surrogate`, the executable `anarres-surrogate`, and the adapter name
`surrogate`. The core CLI dispatches its commands through the adapter protocol
defined by RFC 0003.

The first release provides three read-only commands:

- `anarres surrogate status` summarizes released development evidence and the
  current prospective support gate.
- `anarres surrogate mochi-replay` displays the released retrospective Mochi
  decision record.
- `anarres surrogate verify` rebuilds the replay and verifies the compact
  artifacts used by these commands.

The adapter reports the measurement contract
`anarres.domain-aware-surrogate.v1`. It does not accept a raw environment,
collect new measurements, fit a model, authorize training, or open protected
outcomes. Those capabilities require separate interfaces and evidence.

### Evidence preservation

The adapter reads compact released records. Domain-native task identities,
measurements, outcomes, costs, and uncertainty remain in their originating
studies. A study enters the combined development summary only through its
released condition and grouping rules; the adapter does not reinterpret its
scientific unit.

Development and prospective evidence remain distinct. Missing support or
required inputs produces an explicit abstention or not-ready state. Missing,
invalid, or infrastructure-failed records never become scientific failures.
Protected labels are not adapter inputs.

The initial Mochi command is a retrospective replay. It demonstrates that the
fixed policy abstains when its support gate fails; it is not an independent
prospective validation of cross-domain or cross-scale transfer.

### Compatibility and ownership

The package owns its descriptor, human-readable output, JSON output, and
verification behavior. Output records include schema-version identifiers.
Breaking command or record changes require a revision of this RFC and the
normal compatibility process.

Study scripts continue to own reconstruction, fitting, and scoring. The
adapter may call a released deterministic builder for verification, but it
must not copy study implementations or silently replace released records.

### Performance

Status, replay, descriptor, and verification commands operate on compact local
artifacts. They must remain within the repository's adapter startup budget.
Large model inference, training, and artifact downloads are outside this
package.

## Acceptance

The first stage is accepted when:

1. A clean installation discovers the adapter outside the repository checkout.
2. the status command reports released development evidence and the current
   prospective gate without opening protected outcomes.
3. Replay and verification reproduce the released Mochi abstention record.
4. JSON and human-readable outputs have tests.
5. Adapter smoke tests, study reproduction checks, repository hygiene, prose,
   and performance checks pass.

## Alternatives considered

- **Keep the commands in one experiment.** This would make installed access
  depend on a study directory even though the summary spans studies.
- **Add the commands to the Rust core.** The work is compact record loading and
  study verification, not a performance-sensitive shared primitive. Moving it
  into the core would couple releases to evolving research records.
- **Normalize every study into one predictive schema.** The released evidence
  does not justify erasing domain-specific intervention and outcome contracts.

## Consequences

Users gain one installed, verifiable view of the released surrogate evidence
and its support boundaries. The command remains intentionally narrower than a
general environment predictor. Future raw-source prediction, model fitting, or
prospective decision records require their own evidence, tests, and RFC review.
