import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
SCRIPT = ROOT / "scripts" / "adjudicate_policy_failures.py"
SPEC = importlib.util.spec_from_file_location("adjudicate_policy_failures", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class PolicyFailureAdjudicationTest(unittest.TestCase):
    def fixtures(self, root: Path, failure_kind: str = "policy_execution_limit"):
        plan_path = root / "MEASUREMENT_PLAN.json"
        plan = {
            "status": "STARTING_AGENT_MEASUREMENT_FROZEN__TRAIN_SIDE_ONLY",
            "plan_sha256": "a" * 64,
            "execution_contract": {"runs_per_task": 2},
        }
        write_json(plan_path, plan)
        trajectories = root / "trajectories"
        failure_path = trajectories / "run2/task-a.failure.json"
        failure = {
            "status": "FAILED_TRAJECTORY",
            "failure_kind": failure_kind,
            "task_id": "task-a",
            "run_index": 2,
            "attempts": 1,
        }
        write_json(failure_path, failure)
        accounting = {
            "requests": 2,
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "response_cost_usd": 0.1,
        }
        ledger_path = root / "BATCH_LEDGER.json"
        ledger = {
            "status": "STARTING_AGENT_MEASUREMENT_BATCH_INCOMPLETE",
            "measurement_plan_sha256": "a" * 64,
            "held_out_tasks_accessed": 0,
            "response_cost_within_cap": True,
            "request_accounting": {"status": "complete"},
            "batch": {
                "batch_index": 1,
                "task_ids": ["task-a"],
                "expected_trajectories": 2,
            },
            "records": [
                {
                    "run": 1,
                    "task_id": "task-a",
                    "present": True,
                    "runtime_error": False,
                    "task_identity_match": True,
                    "scoring_complete": True,
                    "token_accounting_complete": True,
                    "judge_consistency": {"status": "passed"},
                    "request_accounting": accounting,
                },
                {
                    "run": 2,
                    "task_id": "task-a",
                    "present": False,
                    "failure_kind": failure_kind,
                    "failure_record": "run2/task-a.failure.json",
                    "failure_record_sha256": MODULE.sha256(failure_path),
                    "request_accounting": accounting,
                },
            ],
        }
        write_json(ledger_path, ledger)
        return plan_path, ledger_path, trajectories

    def test_policy_limit_is_terminal_failure_without_imputed_ux(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, ledger, trajectories = self.fixtures(root)
            result = MODULE.adjudicate(plan, ledger, trajectories)
        self.assertEqual(result["scored_attempts"], 1)
        self.assertEqual(result["terminal_policy_failures"], 1)
        self.assertTrue(result["completion_accounting_complete"])
        self.assertFalse(result["experience_accounting_complete"])
        self.assertEqual(result["accepted_failures"][0]["completion_outcome"], 0)
        self.assertIsNone(result["accepted_failures"][0]["ux_outcome"])
        self.assertFalse(result["rules"]["replacement_allowed"])

    def test_provider_failure_is_not_admissible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, ledger, trajectories = self.fixtures(root, "provider_error")
            with self.assertRaisesRegex(ValueError, "not an accepted policy failure"):
                MODULE.adjudicate(plan, ledger, trajectories)

    def test_existing_adjudication_is_bound_to_immutable_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, ledger, trajectories = self.fixtures(root)
            result = MODULE.adjudicate(plan, ledger, trajectories)
            adjudication = root / "BATCH_ADJUDICATION.json"
            write_json(adjudication, result)
            validated = MODULE.validate_existing_adjudication(adjudication, ledger, "a" * 64)
            self.assertEqual(validated["status"], MODULE.ADJUDICATED_STATUS)
            ledger.write_text(ledger.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound"):
                MODULE.validate_existing_adjudication(adjudication, ledger, "a" * 64)


if __name__ == "__main__":
    unittest.main()
