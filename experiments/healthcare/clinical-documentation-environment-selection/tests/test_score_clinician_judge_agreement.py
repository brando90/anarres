from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "score_clinician_judge_agreement.py"
SPEC = importlib.util.spec_from_file_location("score_clinician_judge_agreement", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ClinicianJudgeAgreementTest(unittest.TestCase):
    def protocol(self) -> dict:
        return {
            "study_id": "fixture",
            "bootstrap": {"samples": 100, "seed": 0},
            "gates": {
                "critical_omission_sensitivity_lower_95": 0.8,
                "critical_commission_sensitivity_lower_95": 0.8,
                "clean_note_specificity_lower_95": 0.8,
                "all_pass_balanced_accuracy_lower_95": 0.75,
            },
        }

    def records(self) -> tuple[dict, dict]:
        clinician, automatic = {}, {}
        for index in range(100):
            truth = {
                "record_id": f"record:{index}",
                "encounter_id": f"encounter:{index}",
                "all_pass": index % 2 == 0,
                "critical_omission": index % 4 == 0,
                "critical_commission": index % 5 == 0,
                "dimensions": {name: index % 5 + 1 for name in MODULE.DIMENSIONS},
                "correction_seconds": float(index + 1),
            }
            clinician[truth["record_id"]] = truth
            prediction = dict(truth)
            prediction["evaluator_identity"] = {"model": "fixture", "revision": "abc"}
            prediction["correction_burden"] = float(index + 1)
            automatic[truth["record_id"]] = prediction
        return clinician, automatic

    def test_perfect_agreement_qualifies(self) -> None:
        clinician, automatic = self.records()
        result = MODULE.score(clinician, automatic, {"model": "fixture"}, self.protocol())
        self.assertEqual(result["status"], "QUALIFIED")
        self.assertTrue(all(result["gate_results"].values()))

    def test_omission_blind_evaluator_is_rejected(self) -> None:
        clinician, automatic = self.records()
        for row in automatic.values():
            row["critical_omission"] = False
        result = MODULE.score(clinician, automatic, {"model": "fixture"}, self.protocol())
        self.assertEqual(result["status"], "NOT_QUALIFIED")
        self.assertFalse(result["gate_results"]["critical_omission_sensitivity"])


if __name__ == "__main__":
    unittest.main()
