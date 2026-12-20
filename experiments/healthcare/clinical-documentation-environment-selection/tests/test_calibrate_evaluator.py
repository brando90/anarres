import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "calibrate_evaluator.py"
SPEC = importlib.util.spec_from_file_location("calibrate_evaluator", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def rows(count=40):
    return [
        {endpoint: ((index * 7) % count) / count for endpoint in MODULE.ENDPOINTS}
        for index in range(count)
    ]


class CalibrateEvaluatorTest(unittest.TestCase):
    def test_perfect_evaluator_passes_preregistered_gate(self):
        human = rows()
        automatic = [{**row, "row_index": index} for index, row in enumerate(human)]
        result = MODULE.calibrate(human, automatic, {"name": "test", "revision": "1"}, 0.9, 100)
        self.assertEqual(result["status"], "CALIBRATION_PASSED")
        self.assertTrue(result["eligible_for_candidate_selection"])

    def test_inverted_safety_scores_fail_gate(self):
        human = rows()
        automatic = []
        for index, row in enumerate(human):
            scored = {**row, "row_index": index}
            scored["hallucination_rate"] = 1 - row["hallucination_rate"]
            scored["omission_rate"] = 1 - row["omission_rate"]
            automatic.append(scored)
        result = MODULE.calibrate(human, automatic, {"name": "test", "revision": "1"}, 0.0, 100)
        self.assertEqual(result["status"], "CALIBRATION_FAILED")
        self.assertFalse(result["eligible_for_candidate_selection"])
