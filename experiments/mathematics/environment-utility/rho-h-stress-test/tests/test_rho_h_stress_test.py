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

from run_stress_test import RESULTS, reproduce_released_baseline, run  # noqa: E402
from stress_data import (  # noqa: E402
    BUDGET_REFERENCE_TOKENS,
    CELLS,
    FIT_SCALES_THROUGH_8B,
    SCALES,
    SHORT_LADDER_FIT_SCALES,
    LeakageError,
    all_coordinates,
    assert_fit_partition,
    interpolation_clamp_audit,
    load_summary_scores,
    load_through_8b_forecast,
    load_through_8b_score,
    observed_two_seed_means,
    starting_policy_pass_at_1,
)
from stress_law import fit_law, score_predictions  # noqa: E402

README_LOQO_LABELS = {"HH": "HH", "HL": "HL", "LH": "LH", "LL": "LL"}
README_LADDER_MODELS = {
    "(rho, H)": "rho_H",
    "rho only": "rho_only",
    "H only": "H_only",
    "Scale-only mean": "scale_only_mean",
    "Starting-policy zero utility": "starting_policy_zero_utility",
    "Always HL": "always_hl",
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


def _optional_float(value: str) -> float | None:
    return None if value == "" else float(value)


def _scramble_held_out(
    coordinates: dict,
    outcomes: dict,
    fit_scales: tuple[str, ...],
    fit_cells: tuple[str, ...],
) -> tuple[dict, dict]:
    scrambled_coords = {key: dict(value) for key, value in coordinates.items()}
    scrambled_outcomes = dict(outcomes)
    for scale, cell in list(scrambled_coords):
        if scale not in fit_scales or cell not in fit_cells:
            scrambled_coords[(scale, cell)] = {
                "rho": 999.0,
                "H": 0.01,
                "baseline_success": 0.0,
            }
    for scale, cell, budget in list(scrambled_outcomes):
        if scale not in fit_scales or cell not in fit_cells:
            scrambled_outcomes[(scale, cell, budget)] = 1234.0
    return scrambled_coords, scrambled_outcomes


def _drop_held_out(
    coordinates: dict,
    outcomes: dict,
    fit_scales: tuple[str, ...],
    fit_cells: tuple[str, ...],
) -> tuple[dict, dict]:
    kept_coords = {
        key: dict(value)
        for key, value in coordinates.items()
        if key[0] in fit_scales and key[1] in fit_cells
    }
    kept_outcomes = {
        key: value
        for key, value in outcomes.items()
        if key[0] in fit_scales and key[1] in fit_cells
    }
    return kept_coords, kept_outcomes


def _assert_same_fit(left: dict, right: dict) -> None:
    assert left["coefficients"] == right["coefficients"]
    assert left["standardizers"] == right["standardizers"]
    assert left["fit_scales"] == right["fit_scales"]
    assert left["fit_cells"] == right["fit_cells"]


def test_released_baseline_is_reproduced_exactly() -> None:
    baseline = reproduce_released_baseline()
    released = load_through_8b_score()["selected_predictor_score"]
    summary_rmse = load_summary_scores()["fourteen_b"]["curve_rmse"]
    assert baseline["reproduced_curve_rmse_pp"] == pytest.approx(
        released["absolute_utility_curve_rmse_pp"], abs=1e-12
    )
    assert round(baseline["reproduced_curve_rmse_pp"], 2) == summary_rmse
    assert baseline["released_curve_rmse_pp_rounded"] == summary_rmse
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


def test_scrambled_or_removed_held_out_entries_do_not_change_fits() -> None:
    coordinates = all_coordinates()
    outcomes = observed_two_seed_means()
    splits = [
        (FIT_SCALES_THROUGH_8B, CELLS, FIT_SCALES_THROUGH_8B, ("14b",)),
        (SHORT_LADDER_FIT_SCALES, CELLS, SHORT_LADDER_FIT_SCALES, ("8b", "14b")),
    ]
    for held_out in CELLS:
        fit_cells = tuple(cell for cell in CELLS if cell != held_out)
        splits.append((FIT_SCALES_THROUGH_8B, fit_cells, FIT_SCALES_THROUGH_8B, ("14b",)))
    for fit_scales, fit_cells, allowed, forbidden in splits:
        reference = fit_law(
            fit_scales,
            fit_cells,
            allowed_scales=allowed,
            forbidden_scales=forbidden,
            coordinates=coordinates,
            outcomes=outcomes,
        )
        scrambled_coords, scrambled_outcomes = _scramble_held_out(
            coordinates, outcomes, fit_scales, fit_cells
        )
        scrambled = fit_law(
            fit_scales,
            fit_cells,
            allowed_scales=allowed,
            forbidden_scales=forbidden,
            coordinates=scrambled_coords,
            outcomes=scrambled_outcomes,
        )
        dropped_coords, dropped_outcomes = _drop_held_out(
            coordinates, outcomes, fit_scales, fit_cells
        )
        dropped = fit_law(
            fit_scales,
            fit_cells,
            allowed_scales=allowed,
            forbidden_scales=forbidden,
            coordinates=dropped_coords,
            outcomes=dropped_outcomes,
        )
        _assert_same_fit(reference, scrambled)
        _assert_same_fit(reference, dropped)


def test_data_prep_invariants() -> None:
    for scale in SCALES:
        assert starting_policy_pass_at_1(scale) > 0
    forecast = load_through_8b_forecast()
    assert float(forecast["budget_reference_tokens"]) == BUDGET_REFERENCE_TOKENS
    clamp = interpolation_clamp_audit()
    assert clamp["n_clamp_events"] == 2
    assert {event["scale"] for event in clamp["events"]} == {"1p7"}
    law = fit_law(
        FIT_SCALES_THROUGH_8B,
        CELLS,
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )
    for key in ("log_joint_signal_density", "signal_coverage"):
        for field in ("mean", "sd"):
            assert law["standardizers"][key][field] == pytest.approx(
                float(forecast["standardizers"][key][field]), abs=1e-12
            )
    gap = max(
        abs(left - right)
        for left, right in zip(law["coefficients"], forecast["coefficients"], strict=True)
    )
    tracked = json.loads((RESULTS / "compact_refit.json").read_text())
    assert gap == pytest.approx(tracked["coefficient_linf_gap_vs_frozen"], abs=1e-15)
    assert round(gap, 4) == 0.0074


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
    try:
        return float(value)
    except ValueError:
        return value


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
            _assert_close(
                json.loads(fresh_path.read_text()),
                json.loads(tracked_path.read_text()),
            )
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


def test_run_is_deterministic(tmp_path: Path) -> None:
    first = run(tmp_path / "first")
    second = run(tmp_path / "second")
    assert first == second
    assert (tmp_path / "first" / "stress_summary.json").read_bytes() == (
        tmp_path / "second" / "stress_summary.json"
    ).read_bytes()


def test_constant_baselines_do_not_invent_a_ranking() -> None:
    predictions = {
        (cell, budget): 0.0 for cell in CELLS for budget in (8_000_000, 16_000_000, 24_000_000)
    }
    scored = score_predictions("14b", CELLS, predictions)
    assert scored["mean_allocation_regret_pp"] is None
    assert scored["top1_accuracy"] is None


def test_always_hl_matches_law_regret_on_tracked_ladder() -> None:
    rows = _read_csv(RESULTS / "scale_ladder.csv")
    for panel in ("short_ladder_to_14b", "through_8b_to_14b", "short_ladder_to_8b"):
        law = next(row for row in rows if row["test"] == panel and row["model"] == "rho_H")
        always = next(row for row in rows if row["test"] == panel and row["model"] == "always_hl")
        assert float(always["mean_allocation_regret_pp"]) == pytest.approx(
            float(law["mean_allocation_regret_pp"]), abs=1e-12
        )


def test_exact_frozen_permutation_enumerates_24_labelings() -> None:
    payload = json.loads((RESULTS / "permutation_null.json").read_text())
    assert payload["frozen_law"]["n_permutations"] == 24
    assert payload["frozen_law"]["minimum_attainable_rmse_p"] == pytest.approx(1 / 24, abs=1e-15)
    assert payload["frozen_law"]["minimum_attainable_regret_p"] == pytest.approx(0.25, abs=1e-15)
    assert payload["frozen_law"]["n_distinct_regret_values"] == 4
    assert payload["frozen_law"]["regret_exact_p"] == pytest.approx(0.25, abs=1e-15)
    assert payload["frozen_law"]["rmse_exact_p"] * 24 == pytest.approx(
        payload["frozen_law"]["n_null_rmse_le_observed"], abs=1e-12
    )


def test_readme_tables_match_csv() -> None:
    readme = (STRESS_ROOT / "README.md").read_text()
    tables = _parse_markdown_tables(readme)
    loqo_rows = _read_csv(RESULTS / "loqo_scores.csv")
    ladder_rows = _read_csv(RESULTS / "scale_ladder.csv")
    probe_rows = _read_csv(RESULTS / "probe_noise.csv")
    perm_rows = _read_csv(RESULTS / "permutation_summary.csv")
    assert "minimum_attainable_rmse_p" in perm_rows[0]
    assert "minimum_attainable_regret_p" in perm_rows[0]
    assert "minimum_attainable_p" not in perm_rows[0]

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
        expected_regret = _optional_float(match["mean_allocation_regret_pp"])
        expected_top1 = _optional_float(match["top1_accuracy"])
        if expected_regret is None:
            assert row[3] == ""
            assert row[4] == ""
        else:
            assert float(row[3]) == pytest.approx(round(expected_regret, 2), abs=1e-9)
            assert float(row[4]) == pytest.approx(round(expected_top1, 2), abs=1e-9)

    probe_table = next(table for table in tables if table[0][0] == "Groups per cell")
    for row in probe_table[1:]:
        match = next(item for item in probe_rows if int(item["groups_per_cell"]) == int(row[0]))
        assert float(row[1]) == pytest.approx(
            round(float(match["subsample_mean_rmse_pp"]), 2), abs=1e-9
        )
        assert float(row[2]) == pytest.approx(
            round(float(match["subsample_rmse_mc_se_pp"]), 2), abs=1e-9
        )
        assert float(row[3]) == pytest.approx(
            round(float(match["bootstrap_mean_rmse_pp"]), 2), abs=1e-9
        )
        assert float(row[4]) == pytest.approx(
            round(float(match["gaussian_mean_rmse_pp"]), 2), abs=1e-9
        )
        assert float(row[5]) == pytest.approx(
            round(float(match["subsample_mean_top1_accuracy"]), 2), abs=1e-9
        )
        assert int(match["subsample_rejection_count"]) >= 0
        assert int(match["bootstrap_rejection_count"]) >= 0

    perm_table = next(table for table in tables if table[0][0] == "Null panel")
    panel_ids_perm = {"Frozen law": "frozen_law", "Compact refit": "compact_refit"}
    for row in perm_table[1:]:
        match = next(item for item in perm_rows if item["panel"] == panel_ids_perm[row[0]])
        assert float(row[1]) == pytest.approx(round(float(match["observed_rmse_pp"]), 2), abs=1e-9)
        assert float(row[2]) == pytest.approx(round(float(match["null_rmse_mean_pp"]), 2), abs=1e-9)
        assert float(row[3]) == pytest.approx(round(float(match["rmse_p"]), 3), abs=1e-9)
        assert float(row[4]) == pytest.approx(
            round(float(match["observed_mean_regret_pp"]), 2), abs=1e-9
        )
        assert float(row[5]) == pytest.approx(
            round(float(match["null_regret_mean_pp"]), 2), abs=1e-9
        )
        assert float(row[6]) == pytest.approx(round(float(match["regret_p"]), 3), abs=1e-9)
