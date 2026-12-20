from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "trace_study.py"
SPEC = importlib.util.spec_from_file_location("trace_study", SCRIPT)
assert SPEC and SPEC.loader
trace_study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trace_study)


class TraceStudyTests(unittest.TestCase):
    def test_canonical_action_discards_arguments(self) -> None:
        self.assertEqual(
            trace_study.canonical_action("sudo env X=1 /usr/bin/python3 run.py"), "python3"
        )
        self.assertEqual(trace_study.canonical_action("rg --files /private/path"), "rg")

    def test_semantic_activity_uses_fixed_alphabet(self) -> None:
        self.assertEqual(trace_study.semantic_activity("rg"), "search")
        self.assertEqual(trace_study.semantic_activity("apply_patch"), "edit")
        self.assertEqual(trace_study.semantic_activity("pytest"), "test")
        self.assertEqual(trace_study.semantic_activity("unknown_tool"), "other")

    def test_prefix_record_excludes_identity_from_features(self) -> None:
        run = {
            "run_id": "task__harness__model",
            "task_id": "task",
            "scaffold": "harness",
            "model": "model",
            "outcome": True,
            "steps": [
                {
                    "step_index": 1,
                    "command": "rg TODO .",
                    "analysis": "Inspect first",
                    "observation": "a.py:1:TODO",
                },
                {
                    "step_index": 2,
                    "command": "sed -i s/TODO/done/ a.py",
                    "analysis": "Edit the file",
                    "observation": "",
                },
                {
                    "step_index": 3,
                    "command": "pytest -q",
                    "analysis": "Verify the change passed",
                    "observation": "1 passed",
                },
            ],
        }
        record = trace_study.prefix_record(run, 1.0)
        self.assertEqual(record["prefix_step_count"], 3)
        self.assertEqual(record["features"]["verification_after_edit"], 1.0)
        self.assertGreater(record["features"]["outcome_marker_rate"], 0)
        self.assertNotIn("model", record["features"])
        self.assertNotIn("scaffold", record["features"])
        self.assertNotIn("outcome", record["features"])

    def test_load_run_sorts_steps_and_reads_outcome_separately(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "task" / "harness" / "model"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.md").write_text("**is_resolved:** False\n", encoding="utf-8")
            for index in (2, 1):
                payload = {
                    "step_index": index,
                    "command": f"cmd{index}",
                    "agent_analysis": "analysis",
                    "terminal_result": "output",
                }
                (run_dir / f"step_{index}.jsonl").write_text(
                    json.dumps(payload) + "\n", encoding="utf-8"
                )
            run = trace_study.load_run(run_dir)
            self.assertFalse(run["outcome"])
            self.assertEqual([step["step_index"] for step in run["steps"]], [1, 2])

    def test_annotation_resolves_missing_native_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "task" / "harness" / "model"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.md").write_text("**is_resolved:** None\n", encoding="utf-8")
            (run_dir / "step_1.jsonl").write_text(
                json.dumps(
                    {
                        "step_index": 1,
                        "command": "ls",
                        "agent_analysis": "inspect",
                        "terminal_result": "file",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            run = trace_study.load_run(run_dir, {"task__harness__model": False})
            self.assertFalse(run["outcome"])

    def test_sanitized_digest_does_not_change_with_outcome_word_case(self) -> None:
        base = {
            "run_id": "task__harness__model",
            "task_id": "task",
            "scaffold": "harness",
            "model": "model",
            "outcome": True,
            "steps": [
                {
                    "step_index": 1,
                    "command": "echo result",
                    "analysis": "The test PASSED",
                    "observation": "success",
                }
            ],
        }
        changed = json.loads(json.dumps(base))
        changed["steps"][0]["analysis"] = "The test failed"
        changed["steps"][0]["observation"] = "failure"
        first = trace_study.prefix_record(base, 1.0)
        second = trace_study.prefix_record(changed, 1.0)
        self.assertEqual(first["sanitized_prefix_digest"], second["sanitized_prefix_digest"])

    def test_landmark_prefix_uses_only_observed_steps(self) -> None:
        run = {
            "run_id": "task__harness__model",
            "task_id": "task",
            "scaffold": "harness",
            "model": "model",
            "outcome": False,
            "steps": [
                {
                    "step_index": index,
                    "command": f"cmd{index}",
                    "analysis": "work",
                    "observation": "output",
                }
                for index in range(1, 6)
            ],
        }
        record = trace_study.landmark_record(run, 3)
        assert record is not None
        self.assertEqual(record["prefix_step_count"], 3)
        self.assertEqual(record["landmark_step"], 3)
        self.assertEqual(record["sampling_rule"], "fixed_observed_step")
        self.assertNotIn("prefix_fraction", record["features"])
        self.assertNotIn("step_count", record["features"])

    def test_landmark_excludes_runs_that_already_ended(self) -> None:
        run = {
            "run_id": "task__harness__model",
            "task_id": "task",
            "scaffold": "harness",
            "model": "model",
            "outcome": True,
            "steps": [
                {
                    "step_index": 1,
                    "command": "ls",
                    "analysis": "inspect",
                    "observation": "file",
                }
            ],
        }
        self.assertIsNone(trace_study.landmark_record(run, 2))


if __name__ == "__main__":
    unittest.main()
