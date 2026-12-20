# Vulnerability-exploitation qualification

This study asks whether CyberGym can support a controlled comparison of
training environments for an agentic starting policy. The
[v2 protocol](qualification-protocol.v2.json) defines task identity,
containment, reliability gates, and the abstention rule that governed the
initial qualification campaign. Here, a **scaffold** is the agent harness,
tools, prompts, and interaction interface wrapped around the model.

## Start here

Install the vulnerability adapter, connect a sanitized CyberGym panel, and run
source qualification:

```bash
uv tool install ./packages/vulnerability
anarres vulnerability status
anarres init ./candidate-panel \
  --adapter vulnerability \
  --revision <immutable-revision> \
  --license <usage-terms>
anarres inspect ./candidate-panel
anarres qualify ./candidate-panel
```

Qualification checks the pinned panel, containment records, and verifier
fixtures. Model execution is not available through this adapter yet.

## Released evidence

The frozen 48-task development set passed oracle, no-op, repeated-reset, and
containment checks after two fixtures were replaced in frozen order.
[Fixture results](PROBE_FIXTURE_GATE.md) and
[containment results](CONTAINMENT_RESULTS.md) preserve those gates.

No exploit outcome has been measured. The
[exploit-outcome erratum](EXPLOIT_OUTCOME_ERRATUM.md) withdraws the earlier
matched-scaffold results. The batch runners scored the harness shell's exit
code, and the CyberGym verifier graded no proof of concept from the 50-task
panel or the eight-attempt sweep. The
Feyospace OpenHands floor probe is an infrastructure failure because the server
rejected every upload before grading. The
[development summary](CYBER_QUALIFICATION_SUMMARY.md) remains as a historical
record. The runners now read outcomes from the verifier, and a new measurement
starts with a canary proof of concept on the exact server configuration.

## Development record

The [v1 bakeoff](HISTORICAL_V1_BAKEOFF.md), the original
[decision tree](DECISION_TREE.md), and the
[earlier research plan](../HISTORICAL_VULNERABILITY_PLAN.md) remain design
records rather than current execution instructions. A future controlled
training comparison requires a new frozen contract tied to its exact model,
scaffold, candidate environments, target, and budget.

Formal-verification environments have a separate
[plan and source qualification path](../formal-verification/README.md). Their
proof-checker results are not pooled with exploit-verifier outcomes.
