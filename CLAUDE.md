# Claude Code instructions

Follow `AGENTS.md`; it applies to the whole repository.

- Before committing Python, run `make format`, then `make lint`. Quality fails on any ruff format or ruff check error.
- On a fresh clone run `make install-hooks` once (`make setup` does it). The pre-push hook runs `make lint` and blocks a failing push. Never bypass it with `--no-verify`.
- Before finishing a change, run `make check`.
