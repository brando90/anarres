# Claude Code instructions

Follow `AGENTS.md`; it applies to the whole repository.

- Before committing Python, run `make format`, then `make prepush` (ruff format and check, repo hygiene, prose style). Quality fails on any of them; the prose check rejects em dashes and contrast framing in .md, .rst and .txt files.
- On a fresh clone run `make install-hooks` once (`make setup` does it). The pre-push hook runs `make prepush` and blocks a failing push. Never bypass it with `--no-verify`.
- Before finishing a change, run `make check`.
