# Agent instructions

## Goal of this fork (Brando, 12-17-2026; read before running any experiment)

Anarres is Brando's priority project. The goal: measure and compare training environments before committing the full training budget, so the choice is predicted, not guessed. The current gate is **D12**: does the Qwen3-4B reinforcement learning (RL) pipeline reproduce the paper? It runs on included compute only (free queues and subscription plans), with no paid or non-included compute, and the label "does not reproduce" is locked before any data. Keep it moving; use another included GPU source rather than stalling. `README.md` and `AGENTS.md` keep this block in sync.

These instructions apply to the entire Anarres repository. A nested `AGENTS.md` may add stricter local rules for code in its directory.

## Purpose

Anarres supports research on predictable post-training. Preserve the distinction between reusable implementation, data systems, and domain-organized experiments.

## Required behavior

- Never fabricate measurements, citations, manifests, hashes, or artifact locations.
- Never convert an infrastructure failure into scientific reward zero.
- Never inspect prospective outcomes before the governing protocol permits it.
- Never change a frozen protocol, panel, forecast, or evaluation contract in place.
- Preserve source revisions, task identities, licenses, and content hashes.
- Add or update tests whenever behavior changes.
- Keep secrets, machine-specific credentials, large artifacts, checkpoints, and generated outputs out of Git.
- Do not commit credentials, machine-specific paths, transient logs, or cluster-specific operations.
- Prefer released configurations, compact results, and reproducible analyses over raw execution state.
- Put reusable behavior in a package. Put source processing in `data/`. Put study-specific work in the relevant domain under `experiments/`.
- Do not copy an implementation between experiments when it can be shared through a maintained interface.
- Prefer clear medium-length prose. Avoid inflated claims and unexplained internal terminology.
- Follow `docs/standards/writing.md` for public prose. Use one defined term per concept and preserve standard terminology within each research field.

## Change discipline

An RFC is required for a breaking public API change, a shared-schema change, a new maintained package, or a change to an organization-wide scientific invariant. Ordinary bug fixes, documentation, tests, and experiment-local analyses do not require an RFC.

Before finishing a change, run:

```bash
make check
```

If the relevant integration environment is unavailable, state exactly which check was not run and why.

### Lint before every push

Quality fails on any Python file that `ruff format --check` or `ruff check` flags, and on any em dash or contrast framing in .md, .rst or .txt files (prose style check). It has gone red repeatedly after experiment commits (3a43549, 77a5bf9, 65f6b58). On a fresh clone run `make install-hooks` once (`make setup` does it): a pre-push hook then runs `make prepush` (lint, hygiene, prose) and blocks a push that would fail. Before committing Python, run `make format`, then `make prepush`. Never push with `--no-verify` to get around a failing lint.

## Scientific integrity

- Development and prospective partitions must be explicit.
- Candidate construction must not read claim-bearing outcomes.
- Scientific failures and infrastructure failures must be reported separately.
- Figures and tables must be regenerable from identified inputs.
- Exploratory results must not be relabeled as prospective.
- Failed experiments may be preserved as evidence, but transient logs do not belong in the source repository.

## External artifacts

Use an artifact reference containing a URI, SHA-256 digest, media type, size, license, and producing run. Mutable aliases such as `latest` must not be inputs to claim-bearing work.
