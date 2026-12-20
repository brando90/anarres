import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "qualify_wild_trajectory.py"
SPEC = importlib.util.spec_from_file_location("qualify_wild_trajectory", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def row(*, score=1.0, license_name="MIT", fidelity="full", trajectory_id="run-1"):
    import json

    return {
        "schema_version": "ATIF-v1.8",
        "trajectory_id": trajectory_id,
        "agent": {"name": "harness", "model_name": "model"},
        "steps": json.dumps(
            [{"source": "agent", "extra": {"wild": {"kind": "agent"}}} for _ in range(5)]
        ),
        "final_metrics": "{}",
        "extra": json.dumps(
            {
                "wild": {
                    "source": {
                        "slug": "source",
                        "license": license_name,
                        "fidelity": {"level": fidelity},
                    },
                    "task": {"task_type": "terminal"},
                    "outcome": {"score_norm": score, "exit_status": "completed"},
                }
            }
        ),
    }


def test_admits_full_outcome_bearing_public_trace():
    result = MODULE.inspect_row(row(), set())
    assert result["exclusion_reason"] is None
    assert result["score_kind"] == "binary"


def test_excludes_missing_outcome_before_analysis():
    result = MODULE.inspect_row(row(score=None), set())
    assert result["exclusion_reason"] == "missing_or_invalid_outcome"


def test_excludes_lossy_trace_and_unapproved_license():
    assert MODULE.inspect_row(row(fidelity="lossy_export"), set())["exclusion_reason"] == (
        "lossy_trace"
    )
    assert MODULE.inspect_row(row(license_name="undeclared"), set())["exclusion_reason"] == (
        "license_not_admitted"
    )


def test_excludes_duplicate_identifier():
    seen = set()
    assert MODULE.inspect_row(row(), seen)["exclusion_reason"] is None
    assert MODULE.inspect_row(row(), seen)["exclusion_reason"] == (
        "duplicate_or_missing_trajectory_id"
    )


def test_qualification_separates_admitted_score_kinds(monkeypatch, tmp_path):
    rows = [
        row(score=1.0, trajectory_id="binary"),
        row(score=0.25, trajectory_id="continuous"),
        row(score=None, trajectory_id="missing"),
    ]
    monkeypatch.setattr(MODULE, "iter_parquet_rows", lambda _paths: iter(rows))
    source_file = tmp_path / "source.parquet"
    source_file.write_bytes(b"fixture")

    result = MODULE.qualify([source_file], "revision")

    assert result["admitted_count"] == 2
    assert result["admitted_summary"]["score_kinds"] == {"binary": 1, "continuous": 1}
    assert result["sources"]["source"]["admitted_score_binary"] == 1
    assert result["sources"]["source"]["admitted_score_continuous"] == 1
    assert result["sources"]["source"]["excluded_missing_or_invalid_outcome"] == 1
