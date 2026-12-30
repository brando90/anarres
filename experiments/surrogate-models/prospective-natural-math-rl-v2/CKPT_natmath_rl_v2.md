# Checkpoint: `prospective-natural-math-rl-v2` (`12-29-2026`)

**Status:** DONE `12-30-2026` (`144/144` arms harvested to `results/rl_arms/`, scored, GPUs `2,3,8,9` free; run directory `anarres_wave1229/` under the mercury2 scratch volume retained)
**Canonical repo (untouched):** the user's `anarres` checkout on `chemistry-retroenv-subproject`, with its pre-existing dirty files preserved.
**Temporary worktree:** `icml2027-wave-1229` (removed after the verified push to `fork/main`).
**Pre-RL Freeze Commit (`fork/main`):** `7ec1ecfb1d87d3e4ccd8bddd1b6baacff682e729` (`PREREG.md` + `FROZEN_NATURAL_MATH_FORECAST.json` SHA-256 `ca3ada67...`, `content_sha256: 331e0ac0...`)
**Notifier:** Antigravity (`[RUN START]` sent to `brando.science@gmail.com` only, no Cc/Bcc; owns `[RUN DONE]` on completion)

## Resume / Harvest Commands

```bash
# Check progress on remote GPU host ($ANARRES_RUN_DIR)
ssh mercury2 'ls -1 "$ANARRES_RUN_DIR/out/rl_arms/"*.json | wc -l; tmux ls'

# After 144/144 arms finish, copy arms and score locally in isolated process
scp -q "mercury2:$ANARRES_RUN_DIR/out/rl_arms/arm_*.json" \
  experiments/surrogate-models/prospective-natural-math-rl-v2/results/rl_arms/
uv run python experiments/surrogate-models/prospective-natural-math-rl-v2/run_natural_math_prospective_rl.py score \
  --output-dir experiments/surrogate-models/prospective-natural-math-rl-v2/results \
  --arms-dir experiments/surrogate-models/prospective-natural-math-rl-v2/results/rl_arms
```
