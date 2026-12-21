"""Unit tests for the isolated (rho, H) stress test."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

STRESS_ROOT = Path(__file__).resolve().parents[1]
if str(STRESS_ROOT) not in sys.path:
    sys.path.insert(0, str(STRESS_ROOT))

from law import fit_law, score_predictions  # noqa: E402
from run_stress_test import RESULTS, reproduce_released_baseline, run  # noqa: E402

from data import (  # noqa: E402
    CELLS,
    FIT_SCALES_THROUGH_8B,
    SHORT_LADDER_FIT_SCALES,
    LeakageError,
    assert_fit_partition,
    load_through_8b_score,
)

README_LOQO_LABELS = {
    "HH": "HH",
    "HL": "HL",
    "LH": "LH",
    "LL": "LL",
}
README_LADDER_MODELS = {
    "(rho, H)": "rho_H",
    "rho only": "rho_only",
    "H only": "H_only",
    "Scale-only mean": "scale_only_mean",
    "Starting-policy zero utility": "starting_policy_zero_utility",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_markdown_tables(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and set(cells[0]) <= {"-"}:
                continue
            current.append(cells)
            continue
        if current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def test_released_baseline_is_reproduced_exactly() -> None:
    baseline = reproduce_released_baseline()
    released = load_through_8b_score()["selected_predictor_score"]
    assert baseline["reproduced_curve_rmse_pp"] == pytest.approx(
        released["absolute_utility_curve_rmse_pp"], abs=1e-12
    )
    assert baseline["reproduced_curve_rmse_pp"] == pytest.approx(2.291916141277437, abs=1e-12)
    assert round(baseline["reproduced_curve_rmse_pp"], 2) == 2.29
    assert baseline["max_prediction_delta_pp"] < 1e-12
    assert baseline["reproduced_best_wins"] == 2
    assert baseline["reproduced_pairwise_rank_accuracy"] == pytest.approx(
        released["pairwise_rank_accuracy"], abs=1e-12
    )


def test_fit_partitions_reject_held_out_scales_and_quadrants() -> None:
    with pytest.raises(LeakageError):
        assert_fit_partition(
            ("1p7", "4b", "8b", "14b"),
            CELLS,
            allowed_scales=FIT_SCALES_THROUGH_8B,
            forbidden_scales=("14b",),
        )
    with pytest.raises(LeakageError):
        fit_law(
            ("1p7", "4b", "14b"),
            CELLS,
            allowed_scales=SHORT_LADDER_FIT_SCALES,
            forbidden_scales=("8b", "14b"),
        )
    law = fit_law(
        FIT_SCALES_THROUGH_8B,
        ("HH", "HL", "LH"),
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )
    assert law["fit_cells"] == ["HH", "HL", "LH"]
    assert "LL" not in law["fit_cells"]
    assert law["uses_14b_rl_outcomes"] is False
    assert law["n_fit_points"] == 27


def test_every_split_declares_zero_14b_fit_leakage(tmp_path: Path) -> None:
    summary = run(tmp_path)
    compact = json.loads((tmp_path / "compact_refit.json").read_text())
    loqo = json.loads((tmp_path / "loqo.json").read_text())
    ladder = json.loads((tmp_path / "scale_ladder.json").read_text())
    assert compact["law"]["fit_scales"] == ["1p7", "4b", "8b"]
    assert compact["law"]["uses_14b_rl_outcomes"] is False
    assert loqo["fit_scales"] == ["1p7", "4b", "8b"]
    for fold in loqo["folds"]:
        assert fold["held_out_quadrant"] not in fold["fit_cells"]
        assert len(fold["fit_cells"]) == 3
    assert ladder["panels"]["short_ladder_to_8b"]["fit_scales"] == ["1p7", "4b"]
    assert ladder["panels"]["short_ladder_to_14b"]["fit_scales"] == ["1p7", "4b"]
    assert ladder["panels"]["through_8b_to_14b"]["fit_scales"] == ["1p7", "4b", "8b"]
    assert ladder["laws"]["short_ladder_rho_H"]["uses_14b_rl_outcomes"] is False
    assert "8b" not in ladder["laws"]["short_ladder_rho_H"]["fit_scales"]
    assert summary["released_frozen_14b_rmse_pp"] == pytest.approx(2.291916141277437, abs=1e-12)


def test_run_is_deterministic_and_does_not_mutate_tracked_results(tmp_path: Path) -> None:
    tracked_before = {path.name: path.read_bytes() for path in RESULTS.glob("*") if path.is_file()}
    first = run(tmp_path / "first")
    second = run(tmp_path / "second")
    assert first == second
    assert (tmp_path / "first" / "stress_summary.json").read_bytes() == (
        tmp_path / "second" / "stress_summary.json"
    ).read_bytes()
    assert (tmp_path / "first" / "loqo_scores.csv").read_bytes() == (
        tmp_path / "second" / "loqo_scores.csv"
    ).read_bytes()
    tracked_after = {path.name: path.read_bytes() for path in RESULTS.glob("*") if path.is_file()}
    assert tracked_before == tracked_after


def test_constant_baselines_do_not_invent_a_ranking() -> None:
    predictions = {
        (cell, budget): 0.0 for cell in CELLS for budget in (8_000_000, 16_000_000, 24_000_000)
    }
    scored = score_predictions("14b", CELLS, predictions)
    assert scored["mean_allocation_regret_pp"] is None
    assert scored["top1_accuracy"] is None


def test_readme_tables_match_csv() -> None:
    readme = (STRESS_ROOT / "README.md").read_text()
    tables = _parse_markdown_tables(readme)
    loqo_rows = _read_csv(RESULTS / "loqo_scores.csv")
    ladder_rows = _read_csv(RESULTS / "scale_ladder.csv")
    probe_rows = _read_csv(RESULTS / "probe_noise.csv")
    perm_rows = _read_csv(RESULTS / "permutation_summary.csv")

    loqo_table = next(table for table in tables if table[0][0] == "Held-out quadrant")
    for row in loqo_table[1:]:
        quadrant = README_LOQO_LABELS[row[0]]
        ood = next(
            item
            for item in loqo_rows
            if item["held_out_quadrant"] == quadrant
            and item["comparison"] == "ood_quadrant_extrapolation"
        )
        inside = next(
            item
            for item in loqo_rows
            if item["held_out_quadrant"] == quadrant
            and item["comparison"] == "in_quadrant_scale_extrapolation"
        )
        assert float(row[1]) == pytest.approx(round(float(ood["curve_rmse_pp"]), 2), abs=1e-9)
        assert float(row[2]) == pytest.approx(round(float(inside["curve_rmse_pp"]), 2), abs=1e-9)

    ladder_table = next(table for table in tables if table[0][:2] == ["Panel", "Model"])
    panel_ids = {
        "1.7B+4B to 8B": "short_ladder_to_8b",
        "1.7B+4B to 14B": "short_ladder_to_14b",
        "Through-8B to 14B": "through_8b_to_14b",
    }
    for row in ladder_table[1:]:
        match = next(
            item
            for item in ladder_rows
            if item["test"] == panel_ids[row[0]] and item["model"] == README_LADDER_MODELS[row[1]]
        )
        assert float(row[2]) == pytest.approx(round(float(match["curve_rmse_pp"]), 2), abs=1e-9)

    probe_table = next(table for table in tables if table[0][0] == "Groups per cell")
    for row in probe_table[1:]:
        match = next(item for item in probe_rows if int(item["groups_per_cell"]) == int(row[0]))
        assert float(row[1]) == pytest.approx(
            round(float(match["subsample_mean_rmse_pp"]), 2), abs=1e-9
        )
        assert float(row[2]) == pytest.approx(
            round(float(match["gaussian_mean_rmse_pp"]), 2), abs=1e-9
        )

    perm_table = next(table for table in tables if table[0][0] == "Null panel")
    panel_ids_perm = {"Frozen law": "frozen_law", "Compact refit": "compact_refit"}
    for row in perm_table[1:]:
        match = next(item for item in perm_rows if item["panel"] == panel_ids_perm[row[0]])
        assert float(row[1]) == pytest.approx(round(float(match["observed_rmse_pp"]), 2), abs=1e-9)
        assert float(row[3]) == pytest.approx(round(float(match["rmse_empirical_p"]), 3), abs=1e-9)
