# Install and use domain adapters

The `anarres` CLI validates and compares environment records. Domain adapters
connect the CLI to legal tasks, robot datasets, scientific data, agent
benchmarks, and other specialized formats.

Homebrew and the standalone installer provide the core CLI. Install only the
adapters needed for the data or released studies you want to use.

## Install an adapter

Install only the adapter for the domain you need. Each released adapter can be
installed directly from tagged Anarres source with
[`uv tool install`](https://docs.astral.sh/uv/guides/tools/). Cloning the
repository is not required. Install `uv` first using its
[official installation guide](https://docs.astral.sh/uv/getting-started/installation/)
if `uv --version` is unavailable.

```bash
# Example: install the legal adapter from the current CLI release.
uv tool install \
  'git+https://github.com/anarres-organization/anarres.git@anarres-cli-v0.4.1#subdirectory=packages/legal'

anarres adapter list
anarres adapter doctor legal
```

The install source for each maintained adapter is:

| Adapter | Tagged source subdirectory |
| --- | --- |
| `formal` | `data/formal-verification/vero` |
| `robotics` | `packages/robotics`, plus `experiments/robotics/environment-selection/prospective-cupid-can-v141` for the released studies |
| `legal` | `packages/legal` |
| `materials` | `experiments/ai-for-science/materials-science/mlip-phonon-environment-selection/adapter` |
| `molecular` | `experiments/ai-for-science/molecular-design/reaction-environment-selection` |
| `finance` | `packages/finance` |
| `coding` | `experiments/agentic/coding-environment-selection` |
| `surrogate` | `packages/surrogate` |
| `vulnerability` | `packages/vulnerability` |

Replace `packages/legal` in the example with the required subdirectory. The robotics
adapter loads the released Can, PushT, and Square study commands from a separate
study package. Add it with a second `--with` source, for example
`--with 'git+https://github.com/anarres-organization/anarres.git@<tag>#subdirectory=experiments/robotics/environment-selection/prospective-cupid-can-v141'`. Keep
the release tag in the URL so the adapter source remains reproducible. Run
`uv tool update-shell` and restart the shell if `uv` reports that its executable
directory is not on `PATH`.

To reproduce released studies as well as use their adapter, clone the same tag
and install from the checkout:

```bash
git clone --branch anarres-cli-v0.4.1 --depth 1 \
  https://github.com/anarres-organization/anarres.git
cd anarres
uv tool install ./packages/legal
```

Confirm what the native CLI can discover:

```bash
anarres adapter list
anarres adapter doctor legal
anarres legal status --repository .
```

The explicit `--repository` argument points the adapter to released evidence in
the checkout. Anarres does not search a checkout or download scientific data
without being asked.

## What each adapter can do

Installing an adapter makes a domain command available. The final column states
what has actually been released and tested.

| Adapter | Start here | Then inspect | Available now |
| --- | --- | --- | --- |
| Formal verification | `anarres formal status --repository .` | `anarres formal evidence --repository .`<br>`anarres formal qualification --repository .`<br>`anarres formal qualify-runtime --help` | Data and runtime checks plus released public evidence. Starting-model execution and RL are not yet released. |
| Robotics | `anarres robotics status --repository .` | `anarres robotics can-results --repository .`<br>`anarres robotics square-results --repository .` | Can v1.4.1 candidate measurements and the released Can and Square prospective results |
| Legal reasoning | `anarres legal status --repository .` | `anarres legal regressions --repository .` | SylloGym environment measurements and a separate LAB regression report |
| Materials science | `anarres materials status --repository .` | `anarres materials results --repository .` | Native OMat24 bank qualification, MLIP candidate measurements, and the scored prospective result |
| Molecular design | `anarres molecular status --repository .` | `anarres molecular acquisition-results --repository .` | Qualified Q07820 reaction-bank measurements and separate released acquisition-panel results |
| Agentic finance | `anarres finance status --repository .` | `anarres finance decide <panel.json>` | Starting-model checks and released retrospective tests |
| Agentic coding | `anarres coding status --repository .` | `anarres coding regressions --repository .`<br>`anarres coding profile --repository . --output <directory>` | Released environment-selection evidence, task-level regression risk, and a Marin validation audit |
| Cross-domain predictor | `anarres surrogate status --repository .` | `anarres surrogate mochi-replay --repository .` | Released development accuracy, limits, and the retrospective Mochi abstention test |
| Vulnerability exploitation | `anarres vulnerability status` | [`anarres qualify <source>`](https://github.com/anarres-organization/anarres/tree/main/packages/vulnerability) | Sanitized CyberGym source qualification. Task execution and policy probing remain gated. |

For adapters that accept task or environment data, run
`anarres adapter doctor <name>` to inspect the accepted format. Then use
`anarres init`, `anarres inspect`, and `anarres qualify`. Some adapters only
reproduce released evidence and do not execute a new environment.

For example, qualify an unchanged Harvey LAB checkout with the legal adapter:

```bash
git clone https://github.com/harveyai/harvey-labs.git /path/to/harvey-labs
anarres init /path/to/harvey-labs \
  --adapter legal \
  --revision git:<full-commit> \
  --license MIT
anarres inspect /path/to/harvey-labs
anarres qualify /path/to/harvey-labs
```

`inspect` confirms that the source is connected to an installed adapter. The
native layout is checked by `qualify`, which reports all invalid LAB task
specifications together rather than stopping at the first task.

Only the molecular adapter currently supports the shared starting-model probe,
and it remains a dry run unless execution is requested explicitly. Other
adapters stop after data or runtime checks in the shared workflow.

The bundled `anarres demo` is the zero-setup end-to-end path. The checked-in
[source example](https://github.com/anarres-organization/anarres/tree/main/examples/environment-source)
shows how adapter qualification works with real files.

Use `status` to inspect the released stage, `profile` to export supported
candidate records, and `verify` to regenerate the adapter's maintained output.
Some adapters expose additional study-specific reports. Run
`anarres <adapter> --help` for their exact commands.

Building an adapter for another domain? Start with the
[adapter authoring guide](architecture/adapter-authoring.md).
