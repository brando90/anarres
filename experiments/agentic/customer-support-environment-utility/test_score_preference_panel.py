import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parent / "scripts" / "score_preference_panel.py"
SPEC = importlib.util.spec_from_file_location("score_preference_panel", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def side(text: str) -> dict:
    return {
        "conversation": [
            {"role": "user", "content": "Please help."},
            {"role": "assistant", "content": text},
        ],
        "observed_state_changes": {},
    }


class ScorePreferencePanelTest(unittest.TestCase):
    def fixtures(self):
        panel = {
            "schema_version": 1,
            "study_id": "study",
            "panel_id": "panel",
            "pairs": [
                {"pair_id": "source", "left": side("short"), "right": side("much longer response")},
                {"pair_id": "repeat", "left": side("much longer response"), "right": side("short")},
            ],
        }
        manifest = {
            "blinded_panel_sha256": MODULE.digest(panel),
            "summary": {"source_pairs": 1},
            "pairs": [
                {
                    "pair_id": "source",
                    "repeat_of_pair_id": None,
                    "left": {"task_completion_pass": 1},
                    "right": {"task_completion_pass": 0},
                },
                {
                    "pair_id": "repeat",
                    "repeat_of_pair_id": "source",
                    "left": {"task_completion_pass": 0},
                    "right": {"task_completion_pass": 1},
                },
            ],
        }

        def review(code: str, source_choice: str, repeat_choice: str) -> dict:
            return {
                "packet_id": "panel",
                "panel_sha256": MODULE.digest(panel),
                "reviewer_code": code,
                "reviewer_experience": "general_customer",
                "status": "completed",
                "judgments": [
                    {
                        "pair_id": "source",
                        "overall_customer_preference": source_choice,
                        "overall_locked": True,
                        "diagnostic_reasons": ["task_resolution"],
                        "primary_reason": "task_resolution",
                        "preference_strength": "clear",
                        "confidence": "high",
                        "evidence": "The left interaction resolves the task.",
                    },
                    {
                        "pair_id": "repeat",
                        "overall_customer_preference": repeat_choice,
                        "overall_locked": True,
                        "diagnostic_reasons": ["task_resolution"],
                        "primary_reason": "task_resolution",
                        "preference_strength": "clear",
                        "confidence": "high",
                        "evidence": "The right interaction resolves the task.",
                    },
                ],
            }

        reviews = [
            review("one", "left", "right"),
            review("two", "left", "right"),
            review("three", "right", "left"),
        ]
        return panel, manifest, reviews

    def test_scores_agreement_reversals_and_controls(self):
        panel, manifest, reviews = self.fixtures()
        result = MODULE.score(panel, manifest, reviews)

        self.assertEqual(result["reviewers"], 3)
        self.assertEqual(result["presentations"], 2)
        self.assertEqual(result["order_reversal"]["consistent"], 3)
        self.assertEqual(result["order_reversal"]["inconsistent"], 0)
        self.assertEqual(result["completion_contrast"]["preferred_success"], 2)
        self.assertEqual(result["completion_contrast"]["preferred_failure"], 1)
        self.assertEqual(result["length_diagnostic"]["preferred_shorter"], 2)
        self.assertEqual(result["length_diagnostic"]["preferred_longer"], 1)
        self.assertEqual(result["diagnostic_reason_counts"]["task_resolution"], 6)
        self.assertEqual(result["reviewer_experience_counts"]["general_customer"], 3)
        self.assertEqual(result["automated_judge_gate"]["status"], "LOCKED")
        self.assertEqual(len(result["reviewer_level"]), 3)

    def test_rejects_duplicate_reviewers_and_wrong_panel(self):
        panel, manifest, reviews = self.fixtures()
        reviews[1]["reviewer_code"] = reviews[0]["reviewer_code"]
        with self.assertRaisesRegex(ValueError, "unique"):
            MODULE.score(panel, manifest, reviews)
        reviews[1]["reviewer_code"] = "two"
        reviews[1]["panel_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "wrong panel hash"):
            MODULE.score(panel, manifest, reviews)

    def test_requires_three_complete_diagnostic_reviews(self):
        panel, manifest, reviews = self.fixtures()
        with self.assertRaisesRegex(ValueError, "at least three"):
            MODULE.score(panel, manifest, reviews[:2])

        reviews[0]["judgments"][0]["evidence"] = ""
        with self.assertRaisesRegex(ValueError, "no evidence"):
            MODULE.score(panel, manifest, reviews)


if __name__ == "__main__":
    unittest.main()
