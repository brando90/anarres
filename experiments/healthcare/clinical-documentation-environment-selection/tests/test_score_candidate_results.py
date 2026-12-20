from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_candidate_results.py"
SPEC = importlib.util.spec_from_file_location("score_candidate_results", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def result(
    task_id: str, all_pass: int, candidate_id: str | None = None, seed: int | None = None
) -> dict:
    record = {
        "task_id": task_id,
        "infrastructure_valid": True,
        "all_pass": all_pass,
        "benchmark_metrics": {"rouge_l": 0.7},
        "supported_fact_precision": 0.9,
        "critical_fact_recall": 0.8,
        "unsupported_fact_rate": 0.05,
        "critical_omission_rate": 0.1,
        "holistic_note_quality": 4.0,
        "normalized_edit_burden": 0.2,
        "cohorts": {"source": "fixture", "note_section": "full"},
    }
    if candidate_id is not None:
        record["candidate_id"] = candidate_id
        record["seed"] = seed
    return record


class ScoreCandidateResultsTest(unittest.TestCase):
    def test_scores_complete_matrix_and_regret(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze = root / "freeze.json"
            freeze.write_text(
                json.dumps(
                    {
                        "study_id": "clinical_documentation_environment_selection_v1",
                        "status": "PREDICTIONS_AND_EXECUTION_FROZEN__OUTCOMES_UNOPENED",
                        "selected_candidate": "a",
                        "candidate_membership_sha256": {"a": "a" * 64, "b": "b" * 64},
                        "training_seeds": [1, 2],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            starting = root / "starting.jsonl"
            starting.write_text(
                json.dumps(result("t1", 1)) + "\n" + json.dumps(result("t2", 0)) + "\n",
                encoding="utf-8",
            )
            candidates = root / "candidates.jsonl"
            records = []
            for candidate_id, values in {"a": (1, 0), "b": (1, 1)}.items():
                for seed in (1, 2):
                    for task_id, value in zip(("t1", "t2"), values, strict=True):
                        records.append(result(task_id, value, candidate_id, seed))
            candidates.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
            report = MODULE.score(freeze, starting, candidates)
            self.assertEqual(report["observed_best_candidate"], "b")
            self.assertEqual(report["allocation_regret_all_pass"], 0.5)
            self.assertEqual(report["candidates"]["a"]["task_regression_rate"], 0.0)

    def test_infrastructure_failure_blocks_scoring(self) -> None:
        record_value = result("t1", 0, "a", 1)
        record_value["infrastructure_valid"] = False
        with self.assertRaisesRegex(ValueError, "infrastructure failure"):
            MODULE.validate_metrics(record_value, "fixture")


if __name__ == "__main__":
    unittest.main()
