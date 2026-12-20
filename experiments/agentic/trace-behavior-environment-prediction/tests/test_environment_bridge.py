import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_environment_bridge.py"
SPEC = importlib.util.spec_from_file_location("audit_environment_bridge", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def candidate_rows(cap_tokens: int, loops: list[int]) -> list[dict[str, str]]:
    rows = []
    for index, loop_count in enumerate(loops):
        rows.append(
            {
                "cap_tokens": str(cap_tokens),
                "optimizer_step": "0",
                "prompt_sha256": f"prompt-{index}",
                "agent": "agent",
                "record_id": f"{cap_tokens}-{index}",
                "stop_reason": "length" if index == 0 else "stop",
                "output_tokens": str(10 + index),
                "verifier_status": "verified",
                "verifier_passed": "True" if index else "False",
                "outcome_reward": "1" if index else "0",
                "loop_span_count": str(loop_count),
            }
        )
    return rows


def test_step_zero_aggregation_keeps_existing_and_additional_fields_separate():
    rows = []
    rows += candidate_rows(16, [0, 0])
    rows += candidate_rows(32, [0, 1])
    rows += candidate_rows(48, [0, 0])
    rows += [{**rows[0], "optimizer_step": "2", "record_id": "final"}]

    result = MODULE.aggregate_step_zero(rows)

    assert len(result) == 3
    assert result[0]["records"] == 2
    assert result[0]["existing_measurements"]["length_stop_fraction"] == 0.5
    assert result[1]["additional_public_trace_measurements"]["loop_span_positive_fraction"] == 0.5


def test_reader_rejects_missing_required_fields(tmp_path):
    path = tmp_path / "records.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cap_tokens"])
        writer.writeheader()
        writer.writerow({"cap_tokens": 16})

    try:
        MODULE.read_rows(path)
    except ValueError as error:
        assert "missing fields" in str(error)
    else:
        raise AssertionError("missing fields were accepted")


def test_audit_fails_closed_on_source_digest(monkeypatch, tmp_path):
    eval_path = tmp_path / "records.csv"
    eval_path.write_text("not-the-pinned-source\n", encoding="utf-8")
    selector_path = tmp_path / "selector.json"
    selector_path.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(MODULE, "EXPECTED_EVAL_SHA256", "expected")

    try:
        MODULE.audit(eval_path, selector_path)
    except ValueError as error:
        assert "digest mismatch" in str(error)
    else:
        raise AssertionError("source digest mismatch was accepted")
