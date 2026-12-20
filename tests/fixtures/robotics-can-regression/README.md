# Can regression outputs

These files are the outputs of the released Can study commands before the
portable robotics adapter existed. They were produced by the Can study package
at commit `0b7e69748019791952fc9f5a93178ab3d1b52b37` of `main`, running
`python -m anarres_robotics_adapter.cli <command> --repository <checkout> --json`
for `verify`, `results`, `can-results`, `square-results`, and `status`,
`profile --output-dir` for `profiles/`, and `plan --output` for
`workflow-plan.json`.

`tests/integration/test_robotics_can_regression.py` runs the same commands
through the portable `anarres-robotics` adapter and requires byte-identical
output. The workflow plan is the one intended exception: its `producer` names
the renamed study package, so `producer` and `plan_digest` are checked
separately and every other field must match.

Regenerate these files only from a released commit, never from the branch
under test.
