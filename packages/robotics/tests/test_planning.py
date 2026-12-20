import json
import shutil
import tempfile
import unittest
from pathlib import Path

from anarres.robotics import planning
from anarres.robotics.contract import RoboticsContractError
from anarres.robotics.drivers.base import load_driver
from jsonschema import Draft202012Validator
from test_fixture_driver import FIXTURE, load_fixture

ROOT = Path(__file__).resolve().parents[3]
PACKAGED_SCHEMAS = ROOT / "packages/robotics/src/anarres/robotics/schemas"


def schema(name: str) -> Draft202012Validator:
    path = ROOT / "schemas" / "robotics" / name
    return Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))


class StubDriver:
    """A driver whose task list a test controls."""

    native_format = "robotics-fixture-v1"
    version = "1.0.0"

    def __init__(self, tasks: list[dict]) -> None:
        self._tasks = tasks

    def tasks(self, source) -> list[dict]:
        return self._tasks


class PlanningTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        root = self.directory / "source"
        shutil.copytree(FIXTURE, root)
        self.source = load_fixture(root)
        self.driver = load_driver("robotics-fixture-v1")
        self.description = self.driver.describe(self.source)
        self.output = self.directory / "probe"

    def tearDown(self) -> None:
        shutil.rmtree(self.directory)

    def request(self, driver=None, wall_clock_seconds: int = 60) -> dict:
        return planning.build_request(
            self.source,
            self.description,
            driver or self.driver,
            policy="fixture-policy",
            policy_revision="sha256:" + "a" * 64,
            wall_clock_seconds=wall_clock_seconds,
        )

    def test_packaged_schemas_match_repository_schemas(self) -> None:
        for packaged in sorted(PACKAGED_SCHEMAS.glob("*.schema.json")):
            with self.subTest(schema=packaged.name):
                repository = ROOT / "schemas/robotics" / packaged.name
                self.assertEqual(packaged.read_bytes(), repository.read_bytes())
        self.assertEqual(
            sorted(path.name for path in PACKAGED_SCHEMAS.glob("*.schema.json")),
            sorted(path.name for path in (ROOT / "schemas/robotics").glob("*.schema.json")),
        )

    def test_written_records_match_their_schemas(self) -> None:
        planning.write_plan(self.request(), self.output)
        request = json.loads((self.output / "request.json").read_text(encoding="utf-8"))
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        schema("policy-runner-request.v1.schema.json").validate(request)
        schema("probe-plan.v1.schema.json").validate(plan)

    def test_planning_writes_only_the_request_and_plan(self) -> None:
        result = planning.write_plan(self.request(), self.output)
        self.assertEqual(result["status"], "planned")
        self.assertFalse(result["runner_launched"])
        self.assertEqual(
            sorted(path.name for path in self.output.iterdir()), ["plan.json", "request.json"]
        )

    def test_every_attempt_carries_its_full_identity(self) -> None:
        plan = planning.build_plan(self.request())
        self.assertEqual(len(plan["attempts"]), 6)
        for attempt in plan["attempts"]:
            self.assertEqual(set(attempt), {"task_id", "initial_state_id", "sample_index", "seed"})

    def test_initial_states_of_one_task_stay_distinct(self) -> None:
        driver = StubDriver(
            [
                {"task_id": "pick-can", "initial_state_id": "left", "seeds": [0]},
                {"task_id": "pick-can", "initial_state_id": "right", "seeds": [0]},
            ]
        )
        attempts = planning.build_plan(self.request(driver))["attempts"]
        self.assertEqual([attempt["initial_state_id"] for attempt in attempts], ["left", "right"])
        self.assertEqual(len({json.dumps(attempt, sort_keys=True) for attempt in attempts}), 2)

    def test_duplicate_task_and_initial_state_is_rejected(self) -> None:
        driver = StubDriver(
            [
                {"task_id": "pick-can", "initial_state_id": "left", "seeds": [0]},
                {"task_id": "pick-can", "initial_state_id": "left", "seeds": [1]},
            ]
        )
        with self.assertRaisesRegex(RoboticsContractError, "more than once"):
            self.request(driver)

    def test_malformed_driver_tasks_fail_schema_validation(self) -> None:
        cases = {
            "string seed": [{"task_id": "a", "initial_state_id": "s", "seeds": ["0"]}],
            "repeated seed": [{"task_id": "a", "initial_state_id": "s", "seeds": [0, 0]}],
            "missing state": [{"task_id": "a", "seeds": [0]}],
            "extra field": [{"task_id": "a", "initial_state_id": "s", "seeds": [0], "reward": 1}],
        }
        for name, tasks in cases.items():
            with self.subTest(case=name), self.assertRaises(RoboticsContractError):
                self.request(StubDriver(tasks))

    def test_non_positive_wall_clock_limit_is_rejected(self) -> None:
        with self.assertRaisesRegex(RoboticsContractError, "wall_clock_seconds"):
            self.request(wall_clock_seconds=0)

    def test_replanning_the_same_request_is_idempotent(self) -> None:
        first = planning.write_plan(self.request(), self.output)
        self.assertEqual(planning.write_plan(self.request(), self.output), first)

    def test_a_different_plan_is_not_written_over_an_existing_one(self) -> None:
        planning.write_plan(self.request(), self.output)
        with self.assertRaisesRegex(RoboticsContractError, "different plan"):
            planning.write_plan(self.request(wall_clock_seconds=120), self.output)

    def test_output_with_files_from_another_run_is_rejected(self) -> None:
        self.output.mkdir()
        (self.output / "attempts.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(RoboticsContractError, "another run: attempts.jsonl"):
            planning.write_plan(self.request(), self.output)
        self.assertFalse((self.output / "plan.json").exists())


if __name__ == "__main__":
    unittest.main()
