# RFC 0007: Portable robotics adapter

- Status: proposed
- Date: 2026-11-20
- Revised: 2026-11-30, planning-only first stage after review
- Issue: #64

## Context

The installed robotics adapter reproduces the released RoboMimic Can v1.4.1,
PushT, and Square studies. Its package lives with one study in
`experiments/robotics/environment-selection/prospective-cupid-can-v141`, and its
descriptor accepts one native format, `robomimic-can-v141-hdf5`. A robotics team
with its own candidate datasets, starting policy, and evaluation contract cannot
follow the shared `init`, `inspect`, `qualify`, `probe`, and `measure` path
without editing Anarres code.

Robotics sources differ in observation and action spaces, demonstration units,
reset semantics, success definitions, and cost units. RoboMimic, LIBERO, and
MetaWorld store these in different native formats and use different simulators.
Policies come from different frameworks and checkpoints. A single robotics
parser or an embedded policy runtime would erase those distinctions and couple
Anarres releases to simulator releases.

RFC 0003 defines the adapter executable boundary. RFC 0005 separates
environment execution from attempt aggregation. RFC 0006 defines the source
manifest and the `qualify-source` and `probe-source` dispatch. This RFC applies
those contracts to robotics and adds the two interfaces they leave open: source
drivers and an external policy runner.

## Decision

### Package and name

A new maintained package, `packages/robotics`, provides the study-independent
adapter. It owns the distribution name `anarres-robotics`, the executable
`anarres-robotics`, and the descriptor name `robotics`. Its descriptor names no
study. It reports the native formats of the installed source drivers, the
installed study commands, and their measurement contracts. It reads only
entry-point names to do so and imports no driver or study module.

The Can study package is renamed `anarres-robotics-cupid-can-v141` and stops
installing an `anarres-robotics` executable. It provides the Can source driver
and registers its study commands with the portable adapter. Existing commands
such as `anarres robotics can-results` keep their names, arguments, and output
bytes. Their installation command changes, which is the breaking part of this
proposal.

The study package declares three entry-point groups:
`anarres.robotics.source_drivers` for its driver,
`anarres.robotics.study_commands` for its command names, and
`anarres.robotics.measurement_contracts` for its contract identifiers. The
adapter reads only the entry-point names when it builds its descriptor. It
imports a study module only when that study's command runs, and it passes the
arguments through unchanged. A study command cannot shadow an adapter command.

The Can workflow plan names its producer. That producer becomes
`anarres-robotics-cupid-can-v141` at the study package version, so the plan
digest changes while its tasks, inputs, and release gate stay identical. The
released reports and exported profiles are byte-identical. The Can driver
qualifies the released dataset. It refuses to list probe tasks, because the Can
probe contract records that its execution is not released.

### Source drivers

A source driver translates one native format into the robotics input contract
without rewriting the native files. Drivers are separately versioned Python
distributions registered under the entry-point group
`anarres.robotics.source_drivers`. The adapter imports a driver only when a
source declares its format, so the descriptor command stays side-effect free.

A driver declares its `native_format`, version, and accepted manifest fields.
For each source it must report:

- candidate and dataset identity, revision, license, and content digest
- the episode or demonstration unit and its grouping key
- observation, action, and optional language-instruction fields
- task, scene, or initial-state identity when the source provides it
- duration and other collected or generated cost fields, with native units
- success, termination, truncation, and infrastructure outcomes
- reset and evaluation semantics

A missing required field fails qualification. A field the source does not
provide is reported as missing and never filled with a default.

### Probe planning

Anarres invokes a starting policy through an external runner executable and
never imports a policy framework. The first stage implements only the planning
side of that boundary. `probe-source` writes two records and launches nothing,
so planning requires no accelerator and no runner.

`request.json` follows `anarres.robotics-policy-runner-request.v1`. It binds the
starting-policy identity and revision, the source identity and digest, the
driver name and version, the evaluation-contract digest, the ordered list of
tasks with their initial-state identities and seeds, and the step and
wall-clock limits. The step limit comes from the driver's evaluation contract.
Credentials, endpoints, and private runtime state never enter the request.

`plan.json` follows `anarres.robotics-probe-plan.v1`. It lists every planned
attempt with its full identity: task, initial state, sample index, and seed. It
also records the request digest and its own digest. A driver that lists the
same task and initial state twice is rejected.

The adapter validates both records against their JSON schemas before writing
them. The schemas ship inside the package so that validation also works
outside a repository checkout. A planning output directory is accepted only
when it is new or holds exactly the same plan. Any other file, including an
attempt record from an earlier run, fails planning.

### Policy-runner execution

Execution is the second implementation stage and receives its own review. It
adds `anarres.robotics-probe-attempt.v1` for attempt rows and
`anarres.robotics-policy-runner-result.v1` for the runner's result. Each
attempt row records the full planned identity, closed-loop success,
termination or truncation, control steps, simulated and wall-clock duration,
and a separate infrastructure status. Reset, simulator, checkpoint, runtime,
and timeout failures are infrastructure statuses and never become scientific
failure.

Because the adapter accepts output produced by another program, execution must
verify that output completely before accepting a probe. The second stage must:

- validate every request, result, and attempt record against its schema at
  runtime
- bind every attempt to its planned task, initial state, sample index, and
  seed, and reject duplicates and attempts outside the plan
- reject attempts whose control steps exceed `max_steps`, and require every
  declared cost field with its declared type
- confine artifact paths to the run directory, reject duplicate and escaping
  paths, recompute every declared digest, require the attempt artifact, and
  bind the result to the plan digest
- begin each execution in a fresh run directory named by the plan digest
- bound captured runner logs and terminate the complete process tree on timeout
- include adversarial tests for each of these cases

The adapter declares the `policy-probe` capability only after a real native
source and policy runner pass these conformance tests, as RFC 0006 requires.
Until then the shared `anarres probe` command reports that probing is
unavailable.

### Measurement and comparison

Robotics attempts keep native costs such as control steps and simulated
seconds. The adapter converts qualified attempts to the existing
`anarres.environment-profile-input.v1` record, as RFC 0006 permits for
domain-native measurements. The Rust core then validates, hashes, and compares
profiles as it does today. Robotics attempts do not populate the
`generated_action_tokens` field of `anarres.probe-attempt.v1`, because control
steps and generated tokens are different units.

Candidates are comparable only when the starting policy, target, episode unit,
and measurement contract match. The core already rejects mismatched contracts.
The robotics adapter adds checks for the episode unit and evaluation contract
before export.

### Decision and freeze

The robotics decision command compares the frozen selection rule with random
and source-native cost or length baselines. It returns `abstain` when the rule
is unsupported for the panel, predicted margins are unresolved, or required
measurements are missing. The freeze record binds candidate membership, the
starting policy, measurements, baselines, the decision or abstention, the
target, the training budget, the evaluation contract, and artifact digests
before downstream outcomes are opened. These records build on proposed RFC 0004
(predictive decision records), and their schemas will be added in a revision of
this RFC after the first implementation stage.

### Command path

| Step | Command | Owner |
| --- | --- | --- |
| init | `anarres init <source> --adapter robotics ...` | core |
| inspect | `anarres inspect <source>` | core, adapter descriptor |
| qualify | `anarres qualify <source>` | adapter and source driver |
| probe | `anarres robotics probe-source ...` (planning only in stage 1) | adapter, then policy runner in stage 2 |
| measure | `anarres measure <probe-run>` | core, after adapter export |
| design | `anarres design <record> <record>` | core |
| freeze | `anarres robotics freeze ...` | adapter |

## Acceptance

The design is accepted for portability only when two source paths complete it:

1. The released Can source runs through the Can driver and reproduces the
   released claim-bearing compact results byte for byte.
2. One independently qualified source with a distinct native format and policy
   runner reaches a frozen pre-outcome decision or a justified abstention. Issue
   #62 selects this source.

## Implementation stages

1. Add the package, descriptor, driver discovery, one deterministic fixture
   driver, and plan-only probing with the request and plan schemas. Route the
   Can source through the driver interface, and keep a committed regression
   test that compares the released Can outputs byte for byte. Demonstrate
   `init -> inspect -> qualify -> probe-source` from outside the repository.
2. Add policy-runner execution with the integrity requirements above, the
   attempt and runner-result schemas, and a deterministic fixture runner.
3. Add profile export and comparability checks.
4. Add the decision and freeze records.
5. Add the independent source driver after #62.

## Alternatives considered

- **Generalize the Can package in place.** This keeps one package but leaves
  shared robotics behavior under one study's directory, against the repository
  layout rules.
- **One universal robotics parser.** This would flatten native observations,
  actions, and success definitions into one table.
- **Embedded policy frameworks.** This would add large, fast-changing
  dependencies to the adapter and tie releases to model frameworks.
- **Reuse `anarres.probe-attempt.v1` unchanged.** This would require storing
  control steps as generated tokens.

## Consequences

New robotics sources need a driver and a runner, and no change to Anarres code.
The descriptor reports what each installation can do. Users of the released
studies change one installation command. The first stage adds one maintained
package and two shared schemas, for the runner request and the probe plan. The
second stage adds the attempt and runner-result schemas.

## Open questions

- Should study commands keep their current names through delegation, as the
  first implementation does, or move under
  `anarres robotics study <study> <command>`?
- Should drivers be discovered only through entry points, or also from a path
  declared in `anarres.toml`?
- Should the Rust core later accept a declared cost unit so robotics attempts
  can use native aggregation directly?
- How should a candidate declare its membership when it is a subset of one
  native file? Each Can candidate is the released HDF5 dataset plus a list of
  demonstrations. The source description has no membership field yet, so the
  Can driver describes the whole dataset as one source.
- Does a fixture driver and runner count as conformance for the
  `policy-probe` capability, or must the adapter wait for the independent source
  from #62? The first stage waits.
- Should the adapter descriptor report capabilities that are known but
  unavailable? The current descriptor schema does not allow that field.
