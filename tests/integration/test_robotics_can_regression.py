"""Released Can outputs must be byte-identical through the portable adapter."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/fixtures/robotics-can-regression"
HANDSHAKE = ["--anarres-adapter-protocol", "2", "--anarres-adapter-name", "robotics"]
REPORT_COMMANDS = ("verify", "results", "can-results", "square-results", "status")


def run_adapter(arguments: list[str], cwd: Path) -> str:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / path)
        for path in (
            "packages/core/src",
            "packages/environments/src",
            "packages/robotics/src",
            "experiments/robotics/environment-selection/prospective-cupid-can-v141/src",
        )
    )
    result = subprocess.run(
        [sys.executable, "-m", "anarres.robotics.cli", *HANDSHAKE, *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"{arguments[0]} failed: {result.stderr}")
    return result.stdout


class CanRegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.outside = Path(self.directory.name)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_released_reports_are_byte_identical(self) -> None:
        for command in REPORT_COMMANDS:
            with self.subTest(command=command):
                output = run_adapter([command, "--repository", str(ROOT), "--json"], self.outside)
                self.assertEqual(output, (GOLDEN / f"{command}.json").read_text(encoding="utf-8"))

    def test_exported_profiles_are_byte_identical(self) -> None:
        output = self.outside / "profiles"
        run_adapter(
            ["profile", "--repository", str(ROOT), "--output-dir", str(output), "--json"],
            self.outside,
        )
        expected = sorted(path.name for path in (GOLDEN / "profiles").iterdir())
        self.assertEqual(sorted(path.name for path in output.iterdir()), expected)
        for name in expected:
            with self.subTest(profile=name):
                self.assertEqual(
                    (output / name).read_bytes(), (GOLDEN / "profiles" / name).read_bytes()
                )

    def test_workflow_plan_changes_only_its_producer(self) -> None:
        path = self.outside / "plan.json"
        run_adapter(
            ["plan", "--repository", str(ROOT), "--output", str(path), "--json"], self.outside
        )
        plan = json.loads(path.read_text(encoding="utf-8"))
        released = json.loads((GOLDEN / "workflow-plan.json").read_text(encoding="utf-8"))
        self.assertEqual(
            plan["producer"],
            {
                "id": "anarres-robotics-cupid-can-v141",
                "kind": "domain-adapter",
                "revision": "0.6.0",
            },
        )
        self.assertEqual(released["producer"]["id"], "anarres-robotics")
        for record in (plan, released):
            record.pop("producer")
            record.pop("plan_digest")
        self.assertEqual(plan, released)


if __name__ == "__main__":
    unittest.main()
