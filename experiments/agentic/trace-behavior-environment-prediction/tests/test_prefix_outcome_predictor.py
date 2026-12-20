from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location(
    "prefix_outcome_predictor", SCRIPT_DIR / "prefix_outcome_predictor.py"
)
assert SPEC and SPEC.loader
predictor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predictor)


def _run() -> dict:
    return {
        "run_id": "task__scaffold__model",
        "task_id": "task",
        "scaffold": "scaffold",
        "model": "model",
        "outcome": False,
        "steps": [
            {
                "step_index": 1,
                "command": "rg TODO .",
                "analysis": "inspect",
                "observation": "a.py:1:TODO",
            },
            {
                "step_index": 2,
                "command": "pytest -q",
                "analysis": "test",
                "observation": "1 failed",
            },
            {
                "step_index": 3,
                "command": "apply_patch",
                "analysis": "repair",
                "observation": "Done",
            },
        ],
    }


def test_prefix_row_does_not_use_future_content() -> None:
    first_run = _run()
    second_run = _run()
    second_run["steps"][2]["command"] = "curl private.example"
    second_run["steps"][2]["observation"] = "future outcome changed"
    first = predictor.build_prefix_row(first_run, "repair a file", 2)
    second = predictor.build_prefix_row(second_run, "repair a file", 2)
    for key in predictor.TEXT_FIELDS:
        assert first[key] == second[key]
    assert first["numeric"] == second["numeric"]


def test_prefix_row_records_event_timing_and_error_state() -> None:
    row = predictor.build_prefix_row(_run(), "repair a file", 2)
    assert row["numeric"]["first_test_step"] == 2
    assert row["numeric"]["first_error_step"] == 2
    assert row["numeric"]["steps_since_test"] == 0
    assert row["numeric"]["last_step_test_failure"] == 1
    assert row["numeric"]["repeated_last_action"] == 0


def test_incremental_builder_matches_single_prefix_builder() -> None:
    run = _run()
    incremental = predictor.build_run_rows(run, "repair a file")
    for step_count, row in enumerate(incremental, start=1):
        direct = predictor.build_prefix_row(run, "repair a file", step_count)
        for feature in ("command_chars", "feedback_chars", "first_test_step"):
            assert row["numeric"][feature] == direct["numeric"][feature]
        for field in predictor.TEXT_FIELDS:
            assert row[field] == direct[field]


def test_incremental_builder_does_not_use_future_content() -> None:
    first_run = _run()
    second_run = _run()
    second_run["steps"][2]["command"] = "curl future.example"
    second_run["steps"][2]["analysis"] = "future analysis"
    second_run["steps"][2]["observation"] = "future outcome changed"
    first = predictor.build_run_rows(first_run, "repair a file")[1]
    second = predictor.build_run_rows(second_run, "repair a file")[1]
    for field in predictor.TEXT_FIELDS:
        assert first[field] == second[field]
    assert first["numeric"] == second["numeric"]


def test_task_text_uses_only_declared_task_fields(tmp_path: Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        '[{"task_id":"t","category":"systems","task_type":"repair",'
        '"core_requirements_summary":["fix permissions"],"solution_ref":"secret"}]',
        encoding="utf-8",
    )
    text = predictor._read_tasks(path)["t"]
    assert text == "systems repair fix permissions"
    assert "secret" not in text
