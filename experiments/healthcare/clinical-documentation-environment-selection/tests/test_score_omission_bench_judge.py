from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "score_omission_bench_judge.py"
SPEC = importlib.util.spec_from_file_location("score_omission_bench_judge", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class OmissionBenchJudgeTest(unittest.TestCase):
    def fixture(self) -> tuple[dict, dict, dict]:
        pairs = []
        outputs = {}
        kinds = ["omit"] * 293 + ["add"] * 95 + ["change"] * 107
        for index, kind in enumerate(kinds):
            pair_id = f"pair:{index}"
            pairs.append(
                {"pair_id": pair_id, "key": f"source:{index % 112}", "eval_set": True, "type": kind}
            )
            outputs[pair_id] = {
                "clean_quality": 1.0,
                "errored_quality": 0.0,
                "clean_has_error": False,
                "errored_has_error": True,
            }
        protocol = {
            "study_id": "fixture",
            "evaluation_pairs": 495,
            "bootstrap": {"samples": 100, "seed": 0},
            "gates": {
                "omission_paired_discrimination_lower_95": 0.75,
                "commission_paired_discrimination_lower_95": 0.75,
                "omission_detection_sensitivity_lower_95": 0.75,
                "clean_note_specificity_lower_95": 0.8,
            },
            "boundary": "fixture",
        }
        return {"pairs": pairs}, outputs, protocol

    def test_perfect_evaluator_qualifies(self) -> None:
        dataset, outputs, protocol = self.fixture()
        result = MODULE.score(dataset, outputs, {"model": "fixture"}, protocol)
        self.assertEqual(result["status"], "QUALIFIED_FOR_CLINICIAN_COMPARISON")

    def test_omission_blind_evaluator_is_rejected(self) -> None:
        dataset, outputs, protocol = self.fixture()
        for pair in dataset["pairs"]:
            if pair["type"] == "omit":
                outputs[pair["pair_id"]]["errored_quality"] = 1.0
                outputs[pair["pair_id"]]["errored_has_error"] = False
        result = MODULE.score(dataset, outputs, {"model": "fixture"}, protocol)
        self.assertEqual(result["status"], "NOT_QUALIFIED")
        self.assertFalse(result["gate_results"]["omission_detection_sensitivity"])


if __name__ == "__main__":
    unittest.main()
