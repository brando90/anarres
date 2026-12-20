from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "freeze_predictions.py"
SPEC = importlib.util.spec_from_file_location("freeze_predictions", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class FreezePredictionsTest(unittest.TestCase):
    def write(self, root: Path, name: str, value: dict) -> Path:
        path = root / name
        path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_freeze_binds_complete_unopened_panel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            study = "clinical_documentation_environment_selection_v1"
            candidates = self.write(
                root,
                "candidates.json",
                {
                    "study_id": study,
                    "status": "CANDIDATES_FROZEN__OUTCOMES_UNOPENED",
                    "candidate_outcomes_opened": False,
                    "candidates": {
                        "a": {"exact_training_tokens": 100, "membership_sha256": "a" * 64},
                        "b": {"exact_training_tokens": 100, "membership_sha256": "b" * 64},
                    },
                },
            )
            run = self.write(
                root,
                "run.json",
                {
                    "study_id": study,
                    "starting_model": "model@revision",
                    "tokenizer": "tokenizer@revision",
                    "training_algorithm": "sft@revision",
                    "training_tokens": 100,
                    "training_seeds": [1, 2, 3],
                },
            )
            predictions = self.write(
                root,
                "predictions.json",
                {
                    "study_id": study,
                    "candidate_outcomes_opened": False,
                    "selected_candidate": "a",
                    "aggregate_utility": {"a": {"mean": 0.2}, "b": {"mean": 0.1}},
                    "regression_risk": {"a": {"overall": 0.1}, "b": {"overall": 0.2}},
                },
            )
            frozen = MODULE.freeze(candidates, run, predictions)
            self.assertEqual(frozen["selected_candidate"], "a")
            self.assertFalse(frozen["candidate_outcomes_opened"])


if __name__ == "__main__":
    unittest.main()
