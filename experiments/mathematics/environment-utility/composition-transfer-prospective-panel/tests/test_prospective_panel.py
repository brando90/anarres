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
    FORBIDDEN_OUTCOME_PATHS,
    RELEASED_UNIFORM_H,
    RELEASED_UNIFORM_RHO,
    SEED_CALIBRATION_PATH,
    LeakageError,
    fourteen_b_seed_spread,
    load_json,
    read_csv,
    reconstruct_uniform_coordinates,
)
from prospective_panel_power import (  # noqa: E402
    permutation_floors,
    student_t_critical_two_sided,
)
from prospective_panel_predictors import CURVE_PREDICTOR_IDS  # noqa: E402
from prospective_panel_score import (  # noqa: E402
    KILL_GATES,
    planted_receipts,
    run_scorer_dry_run,
    score_receipts,
)
from run_prospective_panel import (  # noqa: E402
    LIBRARY_IDS,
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
    "Type I",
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


def _is_outcome_path(path: Path) -> bool:
    resolved = path.resolve()
    return any(resolved == forbidden.resolve() for forbidden in FORBIDDEN_OUTCOME_PATHS)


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
    assert spread["role"] == "noise_calibration_only"
    assert spread["empirical_checkpoint_correlation"] == pytest.approx(
        0.032228799762837324, abs=1e-12
    )


def test_forbidden_outcome_files_are_rejected() -> None:
    study_root = PANEL_ROOT.parent
    with pytest.raises(LeakageError):
        load_json(study_root / "results/independent_candidate/audit.json")
    with pytest.raises(LeakageError):
        load_json(SEED_CALIBRATION_PATH)
    with pytest.raises(LeakageError):
        read_csv(study_root / "results/g1/14b_curves.csv")
    with pytest.raises(LeakageError):
        read_csv(study_root / "results/independent_candidate/14b_uniform_candidate_stress_test.csv")


def test_zero_leakage_scrambling_and_removing_14b_outcomes(monkeypatch) -> None:
    reference_rows, reference_meta = freeze_design()
    original_read_text = Path.read_text
    original_open = Path.open

    def scramble_payload(path: Path, text: str) -> str:
        if path.suffix == ".json":
            payload = json.loads(text)
            if isinstance(payload, dict):
                payload["scrambled_14b_outcomes"] = True
                if "observed_seed_trajectories" in payload:
                    for row in payload["observed_seed_trajectories"]:
                        row["observed_utility_fraction"] = 9.99
                if "observed_utility_pp" in payload:
                    payload["observed_utility_pp"] = []
            return json.dumps(payload)
        return "scrambled,14b,outcome\n1,2,3\n"

    def scrambled_read_text(self: Path, *args, **kwargs):
        if _is_outcome_path(self):
            return scramble_payload(self, original_read_text(self, *args, **kwargs))
        return original_read_text(self, *args, **kwargs)

    def scrambled_open(self: Path, *args, **kwargs):
        if _is_outcome_path(self):
            raise AssertionError(f"freeze path opened scrambled outcome file {self}")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", scrambled_read_text)
    monkeypatch.setattr(Path, "open", scrambled_open)
    scrambled_rows, scrambled_meta = freeze_design()
    _assert_forecasts_identical(reference_rows, reference_meta, scrambled_rows, scrambled_meta)

    def missing_read_text(self: Path, *args, **kwargs):
        if _is_outcome_path(self):
            raise FileNotFoundError(self)
        return original_read_text(self, *args, **kwargs)

    def missing_open(self: Path, *args, **kwargs):
        if _is_outcome_path(self):
            raise FileNotFoundError(self)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", missing_read_text)
    monkeypatch.setattr(Path, "open", missing_open)
    removed_rows, removed_meta = freeze_design()
    _assert_forecasts_identical(reference_rows, reference_meta, removed_rows, removed_meta)


def _assert_forecasts_identical(reference_rows, reference_meta, other_rows, other_meta) -> None:
    assert [row["mixture_id"] for row in other_rows] == [
        row["mixture_id"] for row in reference_rows
    ]
    assert (
        other_meta["laws"]["joint"]["coefficients"]
        == reference_meta["laws"]["joint"]["coefficients"]
    )
    assert (
        other_meta["laws"]["joint"]["standardizers"]
        == reference_meta["laws"]["joint"]["standardizers"]
    )
    assert (
        other_meta["laws"]["h_only"]["coefficients"]
        == reference_meta["laws"]["h_only"]["coefficients"]
    )
    assert (
        other_meta["laws"]["h_only"]["standardizers"]
        == reference_meta["laws"]["h_only"]["standardizers"]
    )
    for left, right in zip(reference_rows, other_rows, strict=True):
        assert left["rho_mix"] == right["rho_mix"]
        assert left["H_mix"] == right["H_mix"]
        for predictor in CURVE_PREDICTOR_IDS:
            assert left[predictor] == right[predictor]


def test_library_contains_documented_sensitivity_mixtures() -> None:
    rows = _read_csv(RESULTS / "panel_design.csv")
    assert [row["mixture_id"] for row in rows] == list(LIBRARY_IDS)
    subset = [row for row in rows if row["panel_role"] == "underpowered_subset"]
    library = [row for row in rows if row["panel_role"] == "powered_library"]
    assert len(subset) == 6
    assert len(library) == 6
    for row in rows:
        weights = tuple(float(row[f"w_{cell}"]) for cell in ("HL", "HH", "LH", "LL"))
        counts = tuple(int(row[f"n_{cell}"]) for cell in ("HL", "HH", "LH", "LL"))
        assert weights != (0.25, 0.25, 0.25, 0.25)
        assert sum(weight > 0 for weight in weights) >= 2
        assert abs(sum(weights) - 1.0) < 1e-12
        if row["mixture_id"] <= "M08_high_adm_pair":
            assert all(count % 32 == 0 for count in counts)
        else:
            assert all(count % 16 == 0 for count in counts)


def test_permutation_floors_and_t_critical_values() -> None:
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
    assert student_t_critical_two_sided(0.05, 5) == pytest.approx(2.57058183661, abs=1e-8)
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
    assert dry["plugin_pass_scenario"]["plugin_killed"] is False
    assert dry["plugin_fail_scenario"]["plugin_killed"] is True
    assert dry["plugin_fail_scenario"]["another_candidate_beats_plugin"] is True
    assert dry["plugin_fail_scenario"]["primary_winner"] == "component_weighted_outcome"
    assert "kill_plugin_path_exercised" not in dry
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
        assert scored["predictor_scores"][predictor][
            "signed_bias_pred_minus_obs_pp"
        ] == pytest.approx(0.0, abs=1e-12)
        for budget in ("8000000", "16000000", "24000000"):
            assert scored["secondary_endpoints"]["per_budget_mean_error_pred_minus_obs_pp"][
                predictor
            ][budget] == pytest.approx(0.0, abs=1e-12)
        assert scored["secondary_endpoints"]["signed_bias_pred_minus_obs_pp"][
            predictor
        ] == pytest.approx(0.0)
        assert scored["kill_composition_transfer_claim"] is False
        dm = scored["clustered_dm"]["plugin_rho_h_vs_component_weighted_outcome"]
        assert dm["df"] == 11
        assert dm["n_mixtures"] == 12
        assert "t_statistic" in dm
        assert "p_value_two_sided" in dm
    zero = [[0.0, 0.0, 0.0] for _ in PRIMARY_IDS]
    killed = score_receipts(planted_receipts(PRIMARY_IDS, zero), forecasts, PRIMARY_IDS, ranking)
    assert killed["kill_composition_transfer_claim"] is True
    assert killed["predictor_scores"]["starting_policy"]["curve_rmse_pp"] == pytest.approx(0.0)
    plugin_score = score_receipts(
        planted_receipts(PRIMARY_IDS, forecasts["plugin_rho_h"]),
        forecasts,
        PRIMARY_IDS,
        ranking,
    )
    assert plugin_score["plugin_killed"] is False
    outcome_score = score_receipts(
        planted_receipts(PRIMARY_IDS, forecasts["component_weighted_outcome"]),
        forecasts,
        PRIMARY_IDS,
        ranking,
    )
    assert outcome_score["plugin_killed"] is True
    assert outcome_score["primary_winner"] == "component_weighted_outcome"
    offset = score_receipts(
        planted_receipts(PRIMARY_IDS, forecasts["plugin_rho_h"], seed_offset=1.0),
        forecasts,
        PRIMARY_IDS,
        ranking,
    )
    assert offset["predictor_scores"]["plugin_rho_h"][
        "signed_bias_pred_minus_obs_pp"
    ] == pytest.approx(-1.0, abs=1e-12)
    for budget in ("8000000", "16000000", "24000000"):
        assert offset["predictor_scores"]["plugin_rho_h"][
            "per_budget_mean_error_pred_minus_obs_pp"
        ][budget] == pytest.approx(-1.0, abs=1e-12)
    assert dry["nonzero_offset_scenario"]["plugin_signed_bias_pred_minus_obs_pp"] == pytest.approx(
        -1.0, abs=1e-12
    )
    assert (
        dry["plugin_pass_scenario"]["clustered_dm"]["plugin_rho_h_vs_starting_policy"]["df"] == 11
    )


def test_clustered_type_i_is_near_alpha() -> None:
    rows = [
        row
        for row in _read_csv(RESULTS / "power_mde.csv")
        if row["panel_size"] == "6" and row["n_seeds"] == "2" and row["rho_checkpoint"] == "0.0"
    ]
    assert len(rows) == 1
    type_i = float(rows[0]["rmse_type_i_error"])
    assert type_i > 0.0
    assert type_i == pytest.approx(0.05, abs=0.03)
    assert int(float(rows[0]["t_df"])) == 5


def test_readme_tables_match_results() -> None:
    readme = (PANEL_ROOT / "README.md").read_text()
    tables = _parse_markdown_tables(readme)
    design = [
        row
        for row in _read_csv(RESULTS / "panel_design.csv")
        if row["panel_role"] == "underpowered_subset"
    ]
    panel_table = next(table for table in tables if table[0][0] == "Mixture")
    for readme_row, csv_row in zip(panel_table[1:], design, strict=True):
        assert readme_row[0] == csv_row["mixture_id"][:3]
        assert float(readme_row[2]) == pytest.approx(float(csv_row["w_HL"]), abs=1e-9)
        assert float(readme_row[6]) == pytest.approx(float(csv_row["rho_mix"]), abs=0.006)
        assert float(readme_row[7]) == pytest.approx(float(csv_row["H_mix"]), abs=0.0006)
        assert float(readme_row[8]) == pytest.approx(
            float(csv_row["plugin_rho_h_24000000"]), abs=0.006
        )

    library_table = next(table for table in tables if table[0][:2] == ["Mixture", "Role"])
    all_rows = _read_csv(RESULTS / "panel_design.csv")
    for readme_row, csv_row in zip(library_table[1:], all_rows, strict=True):
        assert readme_row[0] == csv_row["mixture_id"][:3]
        assert readme_row[1] == csv_row["panel_role"]
        assert int(readme_row[3]) == int(csv_row["n_HL"])

    floor_table = next(table for table in tables if table[0][0] == "K" and "Labelings" in table[0])
    floors = _read_csv(RESULTS / "permutation_floors.csv")
    for readme_row, csv_row in zip(floor_table[1:], floors, strict=True):
        assert int(readme_row[0]) == int(csv_row["panel_size"])
        assert int(readme_row[1]) == int(csv_row["n_labelings"])

    power_table = next(table for table in tables if table[0] == README_POWER_HEADER)
    power_rows = [
        row for row in _read_csv(RESULTS / "power_mde.csv") if row["rho_checkpoint"] == "0.0"
    ]
    for readme_row, csv_row in zip(power_table[1:], power_rows, strict=True):
        assert int(readme_row[0]) == int(csv_row["panel_size"])
        assert int(readme_row[1]) == int(csv_row["n_seeds"])
        assert float(readme_row[2]) == pytest.approx(float(csv_row["rmse_mde_pp"]), abs=1e-9)
        assert float(readme_row[3]) == pytest.approx(
            float(csv_row["rmse_power_at_mde"]), abs=0.0006
        )
        assert float(readme_row[5]) == pytest.approx(
            float(csv_row["rmse_type_i_error"]), abs=0.0006
        )

    summary = json.loads((RESULTS / "panel_summary.json").read_text())
    decision = json.loads((RESULTS / "go_no_go.json").read_text())
    assert "1.76 points" in readme
    assert summary["plugin_vs_outcome_rmse_pp"] == pytest.approx(1.7633631325990584, abs=1e-12)
    assert decision["pair_power_k6_s3_rho0"] == pytest.approx(0.4995, abs=1e-12)
    assert decision["recommended_panel_size"] == 12
    assert decision["recommended_seeds_per_mixture"] == 4
    assert decision["recommended_rl_runs"] == 48
    assert decision["primary_panel_size"] == 12
    assert "48 RL runs" in readme
    assert "M07" in readme and "M12" in readme
    assert "multiples of 32" in readme
    assert "multiples of 16" in readme
    assert "v1.1-pre-rl" in readme
    assert "noise_calibration_only_reads" not in readme
    assert "calibrate `sigma_seed`" in readme
    protocol = json.loads((PANEL_ROOT / "protocol.json").read_text())
    assert protocol["status"] == "declared before prospective RL runs exist"
    assert protocol["protocol_version"] == "v1.1-pre-rl"
    assert protocol["panel_size_primary"] == 12
    assert len(protocol["library"]) == 12
    assert (
        "results/prospective/14b_final_frozen_forecast_score.json"
        not in protocol["opened_exclusions"]["forbidden_reads"]
    )
    assert protocol["opened_exclusions"]["noise_calibration_only_reads"] == [
        "results/prospective/14b_final_frozen_forecast_score.json"
    ]
    assert protocol["kill_gates"] == list(KILL_GATES)
    rationale = (PANEL_ROOT / "DECISION_RATIONALE.md").read_text()
    for gate in KILL_GATES:
        assert gate in readme
        assert gate in rationale
    assert int(_read_csv(RESULTS / "power_mde.csv")[0]["n_monte_carlo"]) == 4000
