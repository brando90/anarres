from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "run_omission_bench_evaluator.py"
SPEC = importlib.util.spec_from_file_location("run_omission_bench_evaluator", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class RunOmissionBenchEvaluatorTest(unittest.TestCase):
    def test_json_schema_constrains_the_released_contract(self) -> None:
        response_format = MODULE.response_format("json-schema")
        self.assertEqual(response_format["type"], "json_schema")
        specification = response_format["json_schema"]
        self.assertTrue(specification["strict"])
        self.assertEqual(specification["schema"]["required"], ["score", "omissions"])
        severity = specification["schema"]["properties"]["omissions"]["items"]["properties"][
            "severity"
        ]
        self.assertEqual(severity["enum"], ["critical", "supporting", "peripheral"])

    def test_text_output_preserves_compatibility_with_unconstrained_endpoints(self) -> None:
        self.assertIsNone(MODULE.response_format("text"))

    def test_exact_pair_selection_preserves_requested_order(self) -> None:
        pairs = [{"pair_id": "a"}, {"pair_id": "b"}, {"pair_id": "c"}]
        self.assertEqual(
            MODULE.select_pairs(pairs, ["c", "a"], None),
            [{"pair_id": "c"}, {"pair_id": "a"}],
        )

    def test_exact_pair_selection_rejects_unknown_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown pair IDs: missing"):
            MODULE.select_pairs([{"pair_id": "a"}], ["missing"], None)

    def test_pair_evaluation_keeps_clean_and_errored_calls_separate(self) -> None:
        responses = iter(
            [
                '{"score": 10, "omissions": []}',
                (
                    '{"score": 6, "omissions": [{"missing": "dose", '
                    '"severity": "critical", "why": "unsafe"}]}'
                ),
            ]
        )

        def invoke(prompt: str, offset: int) -> tuple[str, dict]:
            self.assertIn("transcript text", prompt)
            return next(responses), {"response_id": f"response:{offset}"}

        result = MODULE.evaluate_pair(
            {"pair_id": "pair:1", "key": "aci|1", "clean": "clean", "errored": "errored"},
            "transcript text",
            "Transcript: {transcript}\nNote: {note}",
            {"model": "fixture"},
            invoke,
        )
        self.assertFalse(result["clean_has_error"])
        self.assertTrue(result["errored_has_error"])
        self.assertGreater(result["clean_quality"], result["errored_quality"])

    def test_peripheral_issue_does_not_trigger_error(self) -> None:
        result = MODULE.parse_judgement(
            '{"score": 9, "omissions": [{"missing": "small talk", '
            '"severity": "peripheral", "why": "none"}]}'
        )
        self.assertFalse(result["has_error"])


if __name__ == "__main__":
    unittest.main()
