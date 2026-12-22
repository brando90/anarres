"""Unit tests for the frozen prospective multi-mixture panel."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

PANEL_ROOT = Path(__file__).resolve().parents[1]
if str(PANEL_ROOT) not in sys.path:
    sys.path.insert(0, str(PANEL_ROOT))

from prospective_panel_data import (  # noqa: E402
    RELEASED_UNIFORM_H,
    RELEASED_UNIFORM_RHO,
    LeakageError,
    fourteen_b_seed_spread,
    load_json,
    reconstruct_uniform_coordinates,
)
from prospective_panel_power import permutation_floors  # noqa: E402
from prospective_panel_predictors import CURVE_PREDICTOR_IDS  # noqa: E402
from prospective_panel_score import (  # noqa: E402
    planted_receipts,
    run_scorer_dry_run,
    score_receipts,
)
from run_prospective_panel import (  # noqa: E402
    PRIMARY_IDS,
    RESULTS,
    forecasts_for,
    freeze_design,
    ranking_score_maps,
    run,
)

README_POWER_HEADER = [
    "K",
    "S",
    "RMSE MDE",
    "RMSE power",
    "RMSE MC SE",
    "Top-1 regret MDE",
    "Top-1 power",
    "Top-1 MC SE",
    "RMSE floor",
    "Regret floor",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_markdown_tables(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and set(cells[0].replace(":", "")) <= {"-"}:
                continue
            current.append(cells)
            continue
        if current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def _assert_close(left, right) -> None:
    if isinstance(left, float) or isinstance(right, float):
        assert float(left) == pytest.approx(float(right), abs=1e-12, rel=0)
        return
    if isinstance(left, dict) and isinstance(right, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_close(left[key], right[key])
        return
    if isinstance(left, list) and isinstance(right, list):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_close(left_item, right_item)
        return
    assert left == right


def _csv_value(value: str):
    if value == "":
        return ""
    if value in {"True", "False"}:
        return value == "True"
    try:
        return float(value)
    except ValueError:
        return value


def test_uniform_reconstruction_matches_released_coordinates() -> None:
    reconstructed = reconstruct_uniform_coordinates()
    assert reconstructed["rho"] == pytest.approx(RELEASED_UNIFORM_RHO, abs=1e-12)
    assert reconstructed["H"] == pytest.approx(RELEASED_UNIFORM_H, abs=1e-12)
    tracked = json.loads((RESULTS / "uniform_reconstruction_sanity.json").read_text())
    assert tracked["rho_match"] is True
    assert tracked["H_match"] is True
    assert tracked["uses_uniform_mixture_outcomes"] is False


def test_seed_spread_matches_released_14b_two_seed_record() -> None:
    spread = fourteen_b_seed_spread()
    assert spread["n_points"] == 12
    assert spread["mean_abs_seed_difference_pp"] == pytest.approx(2.3900415335561926, abs=1e-12)
    assert spread["max_abs_seed_difference_pp"] == pytest.approx(5.2399999852035934, abs=1e-12)
    assert spread["uses_uniform_mixture_outcomes"] is False


def test_forbidden_uniform_outcome_files_are_rejected() -> None:
    study_root = PANEL_ROOT.parent
    with pytest.raises(LeakageError):
        load_json(study_root / "results/independent_candidate/audit.json")


def test_zero_leakage_scrambling_14b_outcomes_leaves_forecasts_identical(monkeypatch) -> None:
    reference, _ = freeze_design()

    def boom(*_args, **_kwargs):
        raise AssertionError("freeze path read a 14B outcome artifact")

    monkeypatch.setattr("prospective_panel_data.fourteen_b_seed_spread", boom)
    monkeypatch.setattr("run_prospective_panel.fourteen_b_seed_spread", boom)

    original_load = load_json

    def guarded_load(path: Path):
        text = str(path)
        if "14b_final_frozen_forecast_score.json" in text:
            raise AssertionError("freeze path read 14B single-cell outcomes")
        if "independent_candidate" in text and "uniform_prerl_measurement.json" not in text:
            raise AssertionError(f"freeze path read opened mixture artifact {path}")
        return original_load(path)

    monkeypatch.setattr("prospective_panel_data.load_json", guarded_load)
    scrambled, _ = freeze_design()
    assert [row["mixture_id"] for row in scrambled] == [row["mixture_id"] for row in reference]
    for left, right in zip(reference, scrambled, strict=True):
        assert left["rho_mix"] == right["rho_mix"]
        assert left["H_mix"] == right["H_mix"]
        for predictor in CURVE_PREDICTOR_IDS:
            assert left[predictor] == right[predictor]


def test_primary_panel_excludes_uniform_and_pure_cells() -> None:
    rows = _read_csv(RESULTS / "panel_design.csv")
    primary = [row for row in rows if row["panel_role"] == "primary"]
    assert len(primary) == 6
    for row in rows:
        weights = tuple(float(row[f"w_{cell}"]) for cell in ("HL", "HH", "LH", "LL"))
        assert weights != (0.25, 0.25, 0.25, 0.25)
        assert sum(weight > 0 for weight in weights) >= 2
        assert abs(sum(weights) - 1.0) < 1e-12


def test_permutation_floors_are_not_conflated() -> None:
    for panel_size, rmse_floor, regret_floor in (
        (4, 1 / 24, 0.25),
        (6, 1 / 720, 1 / 6),
        (8, 1 / 40320, 1 / 8),
        (12, 1 / 479001600, 1 / 12),
    ):
        floors = permutation_floors(panel_size)
        assert floors["rmse_permutation_floor"] == pytest.approx(rmse_floor, abs=1e-18)
        assert floors["top1_regret_permutation_floor"] == pytest.approx(regret_floor, abs=1e-15)
        assert floors["rmse_permutation_floor"] != floors["top1_regret_permutation_floor"]
    tracked = _read_csv(RESULTS / "permutation_floors.csv")
    assert tracked[0]["rmse_floor_formula"] == "1/K!"
    assert tracked[0]["regret_floor_formula"] == "(K-1)!/K! = 1/K"


def test_fresh_run_matches_tracked_results(tmp_path: Path) -> None:
    tracked_before = {path.name: path.read_bytes() for path in RESULTS.glob("*") if path.is_file()}
    run(tmp_path)
    tracked_names = {path.name for path in RESULTS.glob("*") if path.is_file()}
    fresh_names = {path.name for path in tmp_path.glob("*") if path.is_file()}
    assert fresh_names == tracked_names
    for name in sorted(tracked_names):
        tracked_path = RESULTS / name
        fresh_path = tmp_path / name
        if name.endswith(".json"):
            _assert_close(json.loads(fresh_path.read_text()), json.loads(tracked_path.read_text()))
            continue
        if name.endswith(".csv"):
            fresh_rows = _read_csv(fresh_path)
            tracked_rows = _read_csv(tracked_path)
            assert len(fresh_rows) == len(tracked_rows)
            for fresh_row, tracked_row in zip(fresh_rows, tracked_rows, strict=True):
                assert set(fresh_row) == set(tracked_row)
                for key in tracked_row:
                    _assert_close(_csv_value(fresh_row[key]), _csv_value(tracked_row[key]))
            continue
        assert fresh_path.read_bytes() == tracked_path.read_bytes()
    tracked_after = {path.name: path.read_bytes() for path in RESULTS.glob("*") if path.is_file()}
    assert tracked_before == tracked_after


def test_scorer_recovers_planted_winners_and_kill_gates() -> None:
    mixtures, _ = freeze_design()
    forecasts, selected = forecasts_for(mixtures, PRIMARY_IDS)
    ranking = ranking_score_maps(PRIMARY_IDS, forecasts, selected)
    dry = run_scorer_dry_run(PRIMARY_IDS, forecasts, ranking)
    assert dry["all_primary_winners_recovered"] is True
    assert dry["starting_policy_plant_kill"] is True
    assert dry["uses_uniform_mixture_outcomes"] is False
    for predictor in (
        "plugin_rho_h",
        "component_weighted_outcome",
        "component_weighted_coordinates",
    ):
        receipts = planted_receipts(PRIMARY_IDS, forecasts[predictor])
        scored = score_receipts(receipts, forecasts, PRIMARY_IDS, ranking)
        assert scored["primary_winner"] == predictor
        assert scored["predictor_scores"][predictor]["curve_rmse_pp"] == pytest.approx(
            0.0, abs=1e-12
        )
        assert scored["kill_composition_transfer_claim"] is False
    zero = [[0.0, 0.0, 0.0] for _ in PRIMARY_IDS]
    killed = score_receipts(planted_receipts(PRIMARY_IDS, zero), forecasts, PRIMARY_IDS, ranking)
    assert killed["kill_composition_transfer_claim"] is True
    assert killed["predictor_scores"]["starting_policy"]["curve_rmse_pp"] == pytest.approx(0.0)


def test_readme_tables_match_results() -> None:
    readme = (PANEL_ROOT / "README.md").read_text()
    tables = _parse_markdown_tables(readme)
    design = [
        row for row in _read_csv(RESULTS / "panel_design.csv") if row["panel_role"] == "primary"
    ]
    panel_table = next(table for table in tables if table[0][0] == "Mixture")
    for readme_row, csv_row in zip(panel_table[1:], design, strict=True):
        assert readme_row[0] == csv_row["mixture_id"][:3]
        assert float(readme_row[2]) == pytest.approx(float(csv_row["w_HL"]), abs=1e-9)
        assert float(readme_row[3]) == pytest.approx(float(csv_row["w_HH"]), abs=1e-9)
        assert float(readme_row[4]) == pytest.approx(float(csv_row["w_LH"]), abs=1e-9)
        assert float(readme_row[5]) == pytest.approx(float(csv_row["w_LL"]), abs=1e-9)
        assert float(readme_row[6]) == pytest.approx(float(csv_row["rho_mix"]), abs=0.006)
        assert float(readme_row[7]) == pytest.approx(float(csv_row["H_mix"]), abs=0.0006)
        assert float(readme_row[8]) == pytest.approx(
            float(csv_row["plugin_rho_h_24000000"]), abs=0.006
        )
        assert float(readme_row[9]) == pytest.approx(
            float(csv_row["component_weighted_outcome_24000000"]), abs=0.006
        )
        assert float(readme_row[10]) == pytest.approx(
            float(csv_row["component_weighted_coordinates_24000000"]), abs=0.006
        )
        assert float(readme_row[11]) == pytest.approx(
            float(csv_row["h_only_ranking_24000000"]), abs=0.006
        )

    floor_table = next(table for table in tables if table[0][0] == "K" and "Labelings" in table[0])
    floors = _read_csv(RESULTS / "permutation_floors.csv")
    for readme_row, csv_row in zip(floor_table[1:], floors, strict=True):
        assert int(readme_row[0]) == int(csv_row["panel_size"])
        assert int(readme_row[1]) == int(csv_row["n_labelings"])

    power_table = next(table for table in tables if table[0] == README_POWER_HEADER)
    power_rows = _read_csv(RESULTS / "power_mde.csv")
    for readme_row, csv_row in zip(power_table[1:], power_rows, strict=True):
        assert int(readme_row[0]) == int(csv_row["panel_size"])
        assert int(readme_row[1]) == int(csv_row["n_seeds"])
        assert float(readme_row[2]) == pytest.approx(float(csv_row["rmse_mde_pp"]), abs=1e-9)
        assert float(readme_row[3]) == pytest.approx(
            float(csv_row["rmse_power_at_mde"]), abs=0.0006
        )
        assert float(readme_row[4]) == pytest.approx(float(csv_row["rmse_power_mc_se"]), abs=0.0006)
        assert float(readme_row[5]) == pytest.approx(float(csv_row["top1_regret_mde_pp"]), abs=1e-9)
        assert float(readme_row[6]) == pytest.approx(
            float(csv_row["top1_power_at_mde"]), abs=0.0006
        )
        assert float(readme_row[7]) == pytest.approx(float(csv_row["top1_power_mc_se"]), abs=0.0006)

    summary = json.loads((RESULTS / "panel_summary.json").read_text())
    decision = json.loads((RESULTS / "go_no_go.json").read_text())
    assert "1.65-point predicted curve RMSE" in readme
    assert "2.00 points" in readme
    assert "1.50 points" in readme
    assert summary["plugin_vs_outcome_rmse_pp"] == pytest.approx(1.649585193295995, abs=1e-12)
    assert decision["recommended_seeds_per_mixture"] == 3
    assert decision["recommended_rl_runs"] == 18
    assert "18 RL runs" in readme
    protocol = json.loads((PANEL_ROOT / "protocol.json").read_text())
    assert protocol["status"] == "declared before prospective RL runs exist"
