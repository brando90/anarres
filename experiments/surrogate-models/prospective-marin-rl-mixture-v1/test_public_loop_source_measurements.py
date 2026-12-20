#!/usr/bin/env python3
"""Checks the independently reproduced public Marin loop measurements."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_reproducer():
    spec = importlib.util.spec_from_file_location(
        "measure_public_loop_sources", HERE / "measure_public_loop_sources.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load public loop reproducer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublicLoopSourceMeasurementsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.measurement = json.loads(
            (HERE / "MOCHI_PUBLIC_LOOP_SOURCE_MEASUREMENTS.json").read_text(encoding="utf-8")
        )
        cls.readiness = json.loads(
            (HERE / "MOCHI_LOOP_CANDIDATE_READINESS.json").read_text(encoding="utf-8")
        )
        cls.audit_receipt = json.loads(
            (HERE / "MOCHI_PUBLIC_LOOP_AUDIT_BANK_RECEIPT.json").read_text(encoding="utf-8")
        )
        cls.cross_source = json.loads(
            (HERE / "MOCHI_PUBLISHED_CROSS_SOURCE_LOOP_AUDIT.json").read_text(encoding="utf-8")
        )
        cls.independent_cross_source = json.loads(
            (HERE / "MOCHI_PUBLIC_CROSS_SOURCE_LOOP_MEASUREMENTS.json").read_text(encoding="utf-8")
        )
        cls.reproducer = load_reproducer()

    def test_reproduced_totals_match_the_pinned_public_audit(self) -> None:
        self.assertEqual(
            self.measurement["totals"],
            {
                "explicit_wait_after_unchanged": 108,
                "kept": 10398,
                "noop_after_unchanged": 1690,
                "noop_run_8": 122,
                "noop_run_8_flagged": 30,
                "wait_run_8": 11,
            },
        )
        self.assertEqual(len(self.measurement["source"]["row_groups"]), 15)
        self.assertEqual(len(self.measurement["source"]["revision"]), 40)

    def test_empty_noop_and_explicit_wait_are_not_collapsed(self) -> None:
        empty = {
            "role": "assistant",
            "content": json.dumps({"commands": [], "task_complete": False}),
        }
        wait = {
            "role": "assistant",
            "content": json.dumps({"commands": [{"keystrokes": ""}], "task_complete": False}),
        }
        empty_turn, wait_turn = self.reproducer._turns([empty, wait])
        self.assertTrue(empty_turn["empty"])
        self.assertFalse(empty_turn["explicit_wait"])
        self.assertFalse(wait_turn["empty"])
        self.assertTrue(wait_turn["explicit_wait"])

    def test_strict_terminus_conversion_matches_the_source_boundary(self) -> None:
        wrapped = [
            {
                "role": "assistant",
                "content": '<think>{"commands": [], "task_complete": true}</think>',
            }
        ]
        self.assertIsNotNone(self.reproducer._convert(wrapped))
        malformed_reasoning = [
            {
                "role": "assistant",
                "content": '<think>unfinished {"commands": [], "task_complete": true}',
            }
        ]
        self.assertIsNone(self.reproducer._convert(malformed_reasoning))

    def test_candidate_panel_remains_blocked(self) -> None:
        self.assertFalse(self.readiness["candidate_panel_ready"])
        self.assertFalse(self.readiness["execution_authorized"])
        self.assertIn("do not freeze", self.readiness["decision"])
        self.assertIn("false positives", " ".join(self.readiness["next_measurements"]))
        cross_source = self.readiness["published_cross_source_audit"]
        self.assertEqual(cross_source["independently_reproduced_sources"], 3)
        self.assertFalse(cross_source["independent_nemotron_memberships_match_published_sample"])

    def test_derived_rates_do_not_claim_unmeasured_recall(self) -> None:
        measurement = self.readiness["independent_measurement"]
        derived = measurement["derived_observations"]
        self.assertAlmostEqual(derived["noop_run_8_fraction"], 122 / 10398, places=10)
        self.assertAlmostEqual(
            derived["detector_fire_fraction_within_noop_run_8_set"], 30 / 122, places=10
        )
        self.assertIn("not detector recall", measurement["interpretation"])

    def test_audit_bank_separates_noops_from_explicit_waits(self) -> None:
        self.assertEqual(
            self.audit_receipt["counts"],
            {"both": 0, "noop_run_8": 122, "records": 133, "wait_run_8": 11},
        )
        self.assertEqual(self.audit_receipt["current_filter_fired"], {"false": 103, "true": 30})
        self.assertFalse(self.audit_receipt["contains_raw_conversations"])
        self.assertFalse(self.audit_receipt["contains_manual_labels"])

    def test_audit_record_identity_and_span_features_are_deterministic(self) -> None:
        row = {
            "conversations": [{"role": "assistant", "content": "raw trace text"}],
            "original_source": "source",
            "original_teacher": "teacher",
            "model": "model",
            "model_provider": "provider",
            "task": "task-1",
            "episode": "episode-1",
            "run_id": "run-1",
            "trial_name": "trial-1",
            "path": "",
            "result": "pass",
            "__index_level_0__": 7,
        }
        messages = [
            {
                "role": "assistant",
                "content": json.dumps({"commands": [], "task_complete": False}),
            }
            for _ in range(8)
        ]
        result = self.reproducer._measure(messages)
        first = self.reproducer._audit_record(
            row, messages, result, shard=1, row_group=2, row_offset=3
        )
        second = self.reproducer._audit_record(
            row, messages, result, shard=1, row_group=2, row_offset=3
        )
        self.assertEqual(first, second)
        self.assertEqual(first["noop_run"]["length"], 8)
        self.assertNotIn("conversations", first)
        self.assertNotIn("raw trace text", json.dumps(first))

    def test_review_record_is_blinded_and_bounded(self) -> None:
        messages = []
        for index in range(8):
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "analysis": "x" * 3000,
                                "commands": [],
                                "task_complete": False,
                            }
                        ),
                    },
                    {"role": "user", "content": f"observation {index}"},
                ]
            )
        messages.pop()
        review = self.reproducer._review_record("a" * 64, messages)
        self.assertEqual(review["selection"], "empty_command_run")
        self.assertEqual(review["selected_run_length"], 8)
        self.assertNotIn("source", review)
        self.assertNotIn("teacher", review)
        self.assertNotIn("model", review)
        self.assertNotIn("outcome", review)
        self.assertNotIn("filter", review)
        self.assertTrue(
            all("[bounded excerpt]" in turn["assistant_payload"] for turn in review["window"])
        )

    def test_published_cross_source_results_preserve_reproduction_boundary(self) -> None:
        results = self.cross_source["results"]
        self.assertEqual(sum(result["sample_records"] for result in results), 17396)
        self.assertEqual(
            sum(result["independently_reproduced_scope"] is not None for result in results), 3
        )
        sweagent = next(
            result for result in results if result.get("partition", "").startswith("sweagent")
        )
        self.assertEqual(sweagent["current_port_fires"], 1)
        self.assertEqual(sweagent["false_positive_fires"], 1)
        self.assertIn("did not publish the memberships", self.cross_source["claim_boundary"])

    def test_independent_cross_source_audit_matches_published_open_swe_counts(self) -> None:
        results = self.independent_cross_source["results"]
        self.assertEqual(
            results["openhands"]["fires"],
            {"frequent": 0, "run8": 0, "terminus8": 0},
        )
        self.assertEqual(
            results["sweagent"]["fires"],
            {"frequent": 0, "run8": 0, "terminus8": 1},
        )
        fired = results["sweagent"]["fired_records"]
        self.assertEqual(len(fired), 1)
        self.assertGreater(fired[0]["distinct_actions"], 100)

    def test_nemotron_audit_does_not_overstate_membership_reproduction(self) -> None:
        measurement = self.independent_cross_source
        self.assertEqual(measurement["results"]["nemotron"]["sample_records"], 1998)
        self.assertEqual(
            measurement["results"]["nemotron"]["fires"],
            {"frequent": 0, "run8": 0, "terminus8": 0},
        )
        self.assertIn("not claimed to reproduce", measurement["claim_boundary"])


if __name__ == "__main__":
    unittest.main()
