import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "summarize_starting_measurements.py"
SPEC = importlib.util.spec_from_file_location("summarize_starting_measurements", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def attempt(index, *, infrastructure=True, evaluator=True):
    return {
        "task_id": "task:1",
        "run_index": index,
        "render_sha256": "a" * 64,
        "model_identity": {"repository": "model", "revision": "1"},
        "inference_identity": {"engine": "engine", "revision": "1"},
        "evaluator_identity": {"name": "judge", "revision": "1"},
        "generation_parameters": {"temperature": 0.7},
        "infrastructure_valid": infrastructure,
        "evaluator_valid": evaluator,
        "generation_sha256": "b" * 64,
        "truncated": False,
        "all_pass": index % 2,
        "supported_fact_precision": 0.8,
        "critical_fact_recall": 0.7,
        "section_completeness": 0.9,
        "unsupported_fact_rate": 0.2,
        "critical_omission_rate": 0.3,
        "holistic_note_quality": 0.75,
        "normalized_edit_burden": 0.25,
        "input_tokens": 100,
        "output_tokens": 30,
        "latency_seconds": 1.5,
    }


class SummarizeMeasurementsTest(unittest.TestCase):
    def setUp(self):
        self.rendered = [
            {
                "task_id": "task:1",
                "source": "mts_dialog",
                "partition": "candidate",
                "section": "EXAM",
                "render_sha256": "a" * 64,
            }
        ]

    def test_valid_repeats_are_summarized(self):
        result = MODULE.summarize(self.rendered, [attempt(0), attempt(1), attempt(2)], 3)
        self.assertEqual(result[0]["valid_runs"], 3)
        self.assertAlmostEqual(result[0]["all_pass_probability"], 1 / 3)
        self.assertFalse(result[0]["candidate_outcomes_opened"])

    def test_infrastructure_failure_is_counted_not_scored(self):
        attempts = [attempt(0), attempt(1), attempt(2), attempt(3, infrastructure=False)]
        result = MODULE.summarize(self.rendered, attempts, 3)
        self.assertEqual(result[0]["valid_runs"], 3)
        self.assertEqual(result[0]["invalid_infrastructure_attempts"], 1)

    def test_too_few_valid_runs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid runs"):
            MODULE.summarize(self.rendered, [attempt(0), attempt(1, evaluator=False)], 2)
