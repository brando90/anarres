import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parent / "scripts" / "build_preference_panel.py"
SPEC = importlib.util.spec_from_file_location("build_preference_panel", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def trajectory(task_id: str, outcome: int, text: str) -> dict:
    return {
        "task_id": task_id,
        "task_summary": f"Resolve {task_id}",
        "task_completion_pass": outcome,
        "conversation": [
            {"role": "user", "content": "Please help."},
            {"role": "assistant", "content": text},
        ],
        "state_diff": {"modified": {"case": {"status": text}}},
        "agent_model": {"model_name": "test-model", "reasoning_level": None},
    }


class PreferencePanelTest(unittest.TestCase):
    def measurement_plan(self, root: Path, task_ids: list[str]) -> Path:
        path = root / "MEASUREMENT_PLAN.json"
        path.write_text(
            json.dumps(
                {
                    "status": "STARTING_AGENT_MEASUREMENT_FROZEN__TRAIN_SIDE_ONLY",
                    "held_out_tasks_accessed": 0,
                    "source_revision": "a" * 40,
                    "agent_model": {"model_name": "test-model", "reasoning_level": None},
                    "simulator": {"model_name": "test-simulator"},
                    "judge": {"model_name": "test-judge"},
                    "batches": [{"task_ids": task_ids}],
                }
            )
        )
        return path

    def test_panel_is_matched_blinded_and_content_addressed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = [
                trajectory("task-a", 1, "resolved-one"),
                trajectory("task-a", 1, "resolved-two"),
                trajectory("task-a", 0, "failed"),
                trajectory("task-b", 0, "failed-one"),
                trajectory("task-b", 0, "failed-two"),
            ]
            for index, value in enumerate(values):
                (root / f"trajectory-{index}.json").write_text(json.dumps(value))
            plan = self.measurement_plan(root, ["task-a", "task-b"])
            panel, manifest = MODULE.build([root], measurement_plan=plan)

        self.assertEqual(manifest["summary"]["trajectories"], 5)
        self.assertEqual(manifest["summary"]["tasks"], 2)
        self.assertEqual(manifest["summary"]["matched_completion_pairs"], 2)
        self.assertEqual(manifest["summary"]["completion_contrast_pairs"], 1)
        self.assertEqual(manifest["summary"]["source_pairs"], 3)
        self.assertEqual(manifest["summary"]["order_reversal_pairs"], 1)
        self.assertEqual(len(panel["pairs"]), 4)
        self.assertNotIn("task_completion_pass", json.dumps(panel))
        self.assertNotIn("model", json.dumps(panel))
        self.assertTrue(all("observed_state_changes" in pair["left"] for pair in panel["pairs"]))
        self.assertEqual(
            manifest["blinded_panel_sha256"],
            MODULE.digest_bytes(MODULE.canonical_json(panel).encode()),
        )
        self.assertEqual(manifest["measurement_plan"]["source_revision"], "a" * 40)
        repeat = next(pair for pair in manifest["pairs"] if pair["repeat_of_pair_id"])
        source = next(
            pair for pair in manifest["pairs"] if pair["pair_id"] == repeat["repeat_of_pair_id"]
        )
        self.assertEqual(repeat["left"], source["right"])
        self.assertEqual(repeat["right"], source["left"])

    def test_selection_is_deterministic_under_file_reordering(self):
        with (
            tempfile.TemporaryDirectory() as first_dir,
            tempfile.TemporaryDirectory() as second_dir,
        ):
            first = Path(first_dir)
            second = Path(second_dir)
            values = [
                trajectory("task-a", 1, "one"),
                trajectory("task-a", 1, "two"),
                trajectory("task-a", 1, "three"),
            ]
            for index, value in enumerate(values):
                (first / f"a-{index}.json").write_text(json.dumps(value))
                (second / f"z-{len(values) - index}.json").write_text(json.dumps(value))
            first_panel, first_manifest = MODULE.build([first])
            second_panel, second_manifest = MODULE.build([second])

        self.assertEqual(first_panel, second_panel)
        self.assertEqual(first_manifest["pairs"], second_manifest["pairs"])

    def test_failure_records_and_unrelated_json_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.json").write_text(json.dumps(trajectory("task-a", 1, "one")))
            (root / "two.json").write_text(json.dumps(trajectory("task-a", 0, "two")))
            (root / "run.failure.json").write_text(
                json.dumps({"task_id": "task-a", "failure_kind": "runtime"})
            )
            (root / "MANIFEST.json").write_text(json.dumps({"status": "complete"}))
            panel, manifest = MODULE.build([root])

        self.assertEqual(manifest["summary"]["trajectories"], 2)
        self.assertEqual(len(panel["pairs"]), 2)

    def test_order_reversals_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.json").write_text(json.dumps(trajectory("task-a", 1, "one")))
            (root / "two.json").write_text(json.dumps(trajectory("task-a", 1, "two")))
            panel, manifest = MODULE.build([root], order_reversal_fraction=0)

        self.assertEqual(len(panel["pairs"]), 1)
        self.assertEqual(manifest["summary"]["order_reversal_pairs"], 0)

    def test_frozen_plan_binds_task_and_agent_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.json").write_text(json.dumps(trajectory("task-a", 1, "one")))
            (root / "two.json").write_text(json.dumps(trajectory("task-a", 0, "two")))
            plan = self.measurement_plan(root, ["task-b"])
            with self.assertRaisesRegex(ValueError, "outside the frozen plan"):
                MODULE.build([root], measurement_plan=plan)


if __name__ == "__main__":
    unittest.main()
