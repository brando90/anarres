# Get started

Anarres helps you check task data, measure the experience it produces with a
starting model, and compare candidate environments before committing the full
training budget.

## Install the CLI

=== "Homebrew"

    ```bash
    brew tap \
      anarres-organization/tap
    brew install anarres
    anarres --version
    ```

=== "Standalone installer"

    ```bash
    curl --proto '=https' --tlsv1.2 -LsSf \
      https://github.com/anarres-organization/anarres/releases/latest/download/anarres-cli-installer.sh | sh
    ```

The [release guide](releases.md) covers Windows, pinned versions, checksums,
archives, source installation, and `PATH` troubleshooting.

## See the workflow

Run the bundled CPU-only example:

```bash
anarres demo
```

The demo checks two environments, measures both with the same synthetic
starting model, confirms that they can be compared, and writes the records to
`.anarres/demo/`.
It also writes `.anarres/.gitignore`, keeping generated records out of a fresh
project's Git status.

```text
  ✓ Qualified    math-reference-demo-v1
  ✓ Measured     math-reference-demo-v1
  ✓ Compatible   candidate panel

ENVIRONMENT               SIGNAL / 1M   COVERAGE  ADMITTED   REPAIR
math-alternative-demo-v1     214.2857     0.4154         2        1
math-reference-demo-v1       833.3333     0.6533         2        1
```

## Connect your data

Homebrew and the standalone installer provide the core CLI. Install the adapter
for your domain before connecting your data:

```bash
uv tool install \
  'git+https://github.com/anarres-organization/anarres.git@anarres-cli-v0.4.1#subdirectory=packages/legal'
anarres adapter list
anarres adapter doctor legal
```

The [adapter guide](adapters.md) lists every adapter and its installation path.
Keep your data in its existing format, then connect it to the adapter:

```bash
anarres init ./candidate-a \
  --adapter <adapter> \
  --revision git:<full-commit> \
  --license <SPDX-identifier>

anarres inspect ./candidate-a
anarres qualify ./candidate-a
```

Use a full commit, content digest, or immutable release identifier for the
revision. `inspect` checks the connection and reports what the adapter can do.
`qualify` validates the data. If the adapter can run a starting model, continue
with `probe` and `measure`:

```bash
anarres probe ./candidate-a \
  --policy <policy> \
  --policy-revision <revision> \
  --output .anarres/probes/candidate-a

anarres measure .anarres/probes/candidate-a \
  --output .anarres/environments/candidate-a.json
```

Start with [domain support](domain-support.md) to see whether an adapter can
validate data, run a starting model, or reproduce a released result. The
[CLI reference](cli.md) covers records, JSON output, shell completion, and every
command.

!!! note "Current execution support"

    Most adapters can validate source data but do not yet run a starting model
    through the shared `probe` command. Use `anarres demo` for a zero-setup run
    through validation, measurement, and comparison.
