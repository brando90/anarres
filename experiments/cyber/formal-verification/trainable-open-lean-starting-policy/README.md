# Trainable open Lean starting-policy qualification

**Status:** draft. This record does not freeze a policy, authorize model
execution, rank environments, or open qualification or prospective
repositories.

GPT-5.6 Sol completed a ready repeated measurement on four Vero development
repositories. That policy is hosted, so this project cannot train it. The
[continuation guide](../CONTINUATION.md) names the next collaborator
deliverable: qualify a trainable starting policy under the same task-only
workspace, fresh grader, strict reward, and repeated-measurement contract. A
frozen panel of three to six candidate environments follows only after that
policy produces nondegenerate support.

This directory holds the draft protocol, a machine-readable contract template,
and a CPU-only validator. Released Leanstral and GPT-5.6 Sol evidence stays
unchanged.

## What the protocol measures

The question is whether one trainable open-weight Lean policy produces
measurable, non-saturated strict support on the frozen Vero development panel.
The measurement uses the GPT-5.6 Sol interaction budget, tool boundary, and
verifier gates so later candidate comparison starts from a matched contract.

| Contract field | Frozen GPT-5.6 Sol value | This draft |
| --- | --- | --- |
| Development panel | four repositories, proof and codeproof | same panel |
| Attempts | 4 per repository and mode, 32 total | same |
| Wall clock | 5,400 seconds | same |
| Agent turns | 100 | same |
| Per-call output | 16,384 tokens | same |
| Output-token stop | 200,000 cumulative output tokens | same |
| Model-facing tools | `sandbox_execute`, `sandbox_read_file` | same |
| Lean LSP or MCP tools | MCP servers disabled | same |
| Strict reward | confirmed pass after fresh grading and axiom recheck | same |
| Support and readiness gates | Sol analysis contract | same |

The Leanstral v5 measurement used a 50-turn, 50,000 exported-token contract
with MCP disabled. That negative result remains evidence for that contract. It
does not decide support under the Sol-matched budget recorded here.

## Policy nomination

The starting policy must be trainable and open-weight. Hosted models, including
GPT-5.6 Sol, cannot fill this role. Nomination uses released evidence,
executable routes, cost, and reproducibility. The draft leaves the model
identity, revision, license, artifact digest, harness, decoding, and serving
receipt empty. Those fields freeze only after nomination and before any
claim-bearing attempt.

A later freeze must also:

1. pin the harness and prompt hashes
2. record a local inference receipt
3. requalify the 17 task-only containment controls on the new route and image
4. materialize each development task twice and freeze the task digests
5. commit a separate execution authorization record

The Sol task-boundary receipt qualifies only the Sol route. A new harness or
image needs its own receipt.

## Tool boundary

The matched route exposes two model-facing tools: shell execution and file
reads inside one freshly materialized task. The policy reaches Lean through
`lake` and `lean` on that shell. Compiler output returns as command text. MCP
servers, Lean language-server tools, hooks, and project plugins stay disabled.
Controller authentication stays outside the task workspace. The sandbox has no
external network egress.

Enabling Lean language-server or MCP tools would change the interaction
contract. That change requires a new protocol version frozen before any
attempt.

## Verifier gates

Fresh grading rerenders only the editable slots and rebuilds the task. Every
specification that Vero reports as passed is confirmed by the trusted axiom
check. Strict reward is one only for a confirmed pass. The following statuses
earn strict reward zero: unfilled, overfilled, `sorry` leakage, unapproved
axioms, tainted slot bodies, build errors, unpaired `sat` claims, unsafe
keywords, implementation oracles, failed axiom rechecks, incomplete trusted
checks, and unverified codeproof `sat` claims.

A policy-caused integrity failure scores every specification as zero.
An infrastructure failure stays unscored. Unknown statuses fail the aggregate
closed. Sensitivity scoring that counts unconfirmed passes remains an upper
bound beside the primary estimate.

Measurement is computed only after every queue entry has a scored or
integrity-failure receipt. If any queue entry lacks that receipt, the release
records an abstention and computes no measurement.

Support requires nonzero strict coverage in at least two development
repositories, at least eight mixed specification groups, and pooled strict
success between 0.01 and 0.8. Readiness further requires mixed groups in at
least two repositories in each mode, and at least eight mixed groups after
leaving out any one repository.

## After qualification

A policy that passes support and readiness may seed a candidate panel of three
to six training environments. Memberships, costs, and predictions freeze before
matched training outcomes are opened. Qualification and prospective
repositories stay protected until a later protocol explicitly opens them.
Starting-policy measurement cannot establish training utility.

## Validate the draft

From the repository root:

```bash
python experiments/cyber/formal-verification/trainable-open-lean-starting-policy/scripts/validate_protocol.py --checklist
python -m unittest discover -s experiments/cyber/formal-verification/trainable-open-lean-starting-policy -p 'test_*.py'
```

The validator checks the JSON and YAML templates, recomputes hashes of the
cited frozen inputs, and confirms that the budget, tool boundary, and verifier
gates still match the GPT-5.6 Sol records. It does not run Lean, Docker, or a
model.

## Machine-readable contract

- [`protocol.template.json`](protocol.template.json)
- [`protocol.template.yaml`](protocol.template.yaml)

Both files record `execution_authorized: false` and leave policy identity
unfilled.

## Claim boundary

This draft does not:

- select or measure a trainable policy
- revise the Leanstral or GPT-5.6 Sol releases
- treat hosted Sol scores as trainable-policy support
- rank training environments
- authorize reinforcement learning or downstream training
