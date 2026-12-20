# Cyber environment utility

Anarres studies how the training environment changes a model's improvement on
a specified target at a fixed interaction budget. In cyber, that question has
two workstreams with different tasks, verifiers, and outcomes.

| Workstream | Training experience and target | Current stage |
| --- | --- | --- |
| [Formal verification](formal-verification/README.md) | Executable proof development and verified software, with machine-checked outcomes and held-out proof or specification targets | Public evidence, source qualification, and bounded starting-policy measurement |
| [Vulnerability exploitation](qualification/README.md) | Authorized exploit-generation tasks, with strict proof-of-concept verification on isolated targets | Source qualification only. Earlier exploit outcomes are withdrawn |

Both workstreams measure candidate environments under a fixed starting policy,
then test whether those measurements predict held-out improvement after
training. Task identity, agent-visible context, tools, verifier behavior,
generated cost, and infrastructure validity belong to each environment
contract. Native proof-checker outcomes and exploit-verifier outcomes remain
separate.

## Formal verification

The [experiment plan](formal-verification/EXPERIMENT_PLAN.md) compares
environment distributions for Lean proof completion, repository-context
verification, and specification construction. It includes a cryptographic
software slice and uses production-scale verification as a frontier reference.
The [public-evidence record](formal-verification/public-evidence/README.md)
reconstructs training-data and reward-environment decisions from released
formal-verification studies before introducing new computation.
Source pinning, chronology-correct tasks, checker-integrity tests, and a
frozen-policy measurement pass precede any downstream training. The
[source landscape](formal-verification/SOURCE_LANDSCAPE.md) records each public
artifact's proposed role and remaining qualification work. The
[OSS Verify qualification record](formal-verification/SOURCE_QUALIFICATION.md)
and [source adapter](../../data/formal-verification/oss-verify/README.md) pin the
first assembly-level release and define the remaining executable gates. The
[Vero qualification record](formal-verification/VERO_SOURCE_QUALIFICATION.md)
and [adapter](../../data/formal-verification/vero/README.md) do the same for a
repository-level Lean suite.

## Vulnerability exploitation

The [qualification protocol](qualification/README.md) defines the first
CyberGym study, including task partitioning, containment, fixture checks, and
the warm-start measurement gate. The installable `anarres-vulnerability`
adapter accepts a pinned, license-audited CyberGym panel after its oracle,
no-op, reset, and level 0--2 containment gates pass. Qualification reads no
model responses and starts no task runtime. A
[development summary](qualification/CYBER_QUALIFICATION_SUMMARY.md) records
earlier CyberGym probes. Their exploit outcomes are withdrawn because the batch
runners scored the harness shell's exit code instead of the verifier. The
[erratum](qualification/EXPLOIT_OUTCOME_ERRATUM.md) lists the affected claims
and the corrected grading path. No exploit outcome has been measured.

The [earlier research plan](HISTORICAL_VULNERABILITY_PLAN.md) describes
additional benchmark families and possible external targets. The current
qualification protocol determines which source and target can enter the first
controlled training comparison.
