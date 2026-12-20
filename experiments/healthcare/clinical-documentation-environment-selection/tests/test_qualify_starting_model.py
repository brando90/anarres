import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "qualify_starting_model.py"
SPEC = importlib.util.spec_from_file_location("qualify_starting_model", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


MODEL = {
    "claim_bearing_model": {
        "repository": "Qwen/Qwen3.8-27B",
        "revision": "revision",
    }
}
PROTOCOL = {
    "study_id": "clinical_documentation_environment_selection_v1",
    "partition": "development",
    "minimum_valid_runs_per_task": 3,
    "gates": {
        "minimum_infrastructure_valid_rate": 0.98,
        "minimum_evaluator_valid_rate": 0.98,
        "maximum_truncation_rate": 0.01,
        "minimum_overall_all_pass_rate": 0.05,
        "maximum_overall_all_pass_rate": 0.95,
        "minimum_passing_task_fraction": 0.05,
        "minimum_failing_task_fraction": 0.05,
    },
}


def measurement(index: int, probability: float) -> dict:
    return {
        "task_id": f"task:{index}",
        "partition": "development",
        "candidate_outcomes_opened": False,
        "model_identity": {
            "repository": "Qwen/Qwen3.8-27B",
            "revision": "revision",
        },
        "valid_runs": 3,
        "invalid_infrastructure_attempts": 0,
        "invalid_evaluator_attempts": 0,
        "truncated_attempts": 0,
        "all_pass_probability": probability,
    }


class QualifyStartingModelTest(unittest.TestCase):
    def test_balanced_reliable_panel_qualifies(self):
        rows = [measurement(index, 1.0 if index < 10 else 0.0) for index in range(20)]
        result = MODULE.qualify(MODEL, PROTOCOL, rows)
        self.assertEqual(result["status"], "QUALIFIED")
        self.assertTrue(result["candidate_training_may_start"])
        self.assertFalse(result["candidate_training_outcomes_opened"])

    def test_saturated_panel_does_not_qualify(self):
        rows = [measurement(index, 1.0) for index in range(20)]
        result = MODULE.qualify(MODEL, PROTOCOL, rows)
        self.assertEqual(result["status"], "NOT_QUALIFIED")
        self.assertFalse(result["checks"]["all_pass_below_ceiling"])
        self.assertFalse(result["checks"]["enough_failing_tasks"])

    def test_wrong_model_identity_is_rejected(self):
        rows = [measurement(index, 0.5) for index in range(20)]
        rows[0]["model_identity"]["revision"] = "wrong"
        with self.assertRaisesRegex(ValueError, "revision"):
            MODULE.qualify(MODEL, PROTOCOL, rows)
