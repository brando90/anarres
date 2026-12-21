"""Load released mathematics artifacts for the composition-transfer diagnostic."""

from __future__ import annotations

import csv
import json
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_ROOT = Path(__file__).resolve().parent

FIT_SCALES = ("1p7", "4b", "8b")
ALL_SCALES = ("1p7", "4b", "8b", "14b")
CELLS = ("HH", "HL", "LH", "LL")
SEEDS = (9001, 9002)
BUDGETS = (8_000_000, 16_000_000, 24_000_000)
PI0_14B = 0.577

CURVE_FILES = {
    "1p7": "results/g1/1p7b_4b_curves.csv",
    "4b": "results/g1/1p7b_4b_curves.csv",
    "8b": "results/g1/8b_curves.csv",
    "14b": "results/g1/14b_curves.csv",
}
POLICY_FILES = {
    "1p7": "results/g1/1p7b_4b_policy_summary.csv",
    "4b": "results/g1/1p7b_4b_policy_summary.csv",
    "8b": "results/g1/8b_policy_summary.csv",
    "14b": "results/g1/14b_policy_summary.csv",
}


class LeakageError(RuntimeError):
    """Raised when fitting code reads a forbidden outcome partition."""


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_protocol() -> dict:
    return load_json(DIAGNOSTIC_ROOT / "protocol.json")


def load_released_uniform_forecast() -> dict:
    return load_json(STUDY_ROOT / "results/independent_candidate/uniform_14b_forecast.json")


def load_through_8b_forecast() -> dict:
    return load_json(STUDY_ROOT / "results/prospective/14b_final_frozen_forecast.json")


def load_uniform_measurement() -> dict:
    return load_json(STUDY_ROOT / "results/independent_candidate/uniform_prerl_measurement.json")


def load_uniform_stress_test() -> list[dict[str, str]]:
    return read_csv(STUDY_ROOT / "results/independent_candidate/14b_uniform_candidate_stress_test.csv")


def load_uniform_audit() -> dict:
    return load_json(STUDY_ROOT / "results/independent_candidate/audit.json")


def load_coordinate_table() -> list[dict[str, str]]:
    return read_csv(STUDY_ROOT / "results/sensitivity/prerl_coordinate_table.csv")


def load_8b_observed_cell_means() -> list[dict]:
    payload = load_json(STUDY_ROOT / "results/prospective/8b_frozen_forecast_score.json")
    return list(payload["observed_cell_means"])


def load_14b_seed_trajectories() -> list[dict]:
    payload = load_json(STUDY_ROOT / "results/prospective/14b_final_frozen_forecast_score.json")
    return list(payload["observed_seed_trajectories"])


def coordinates_for_scale(scale: str) -> dict[str, dict[str, float]]:
    rows = [row for row in load_coordinate_table() if row["scale"] == scale]
    coordinates = {
        row["cell"]: {"rho": float(row["rho"]), "H": float(row["H"])} for row in rows
    }
    if set(coordinates) != set(CELLS):
        raise ValueError(f"expected four cells at scale {scale}")
    return coordinates


def fit_scale_coordinates() -> list[dict[str, float | str]]:
    records = []
    for row in load_coordinate_table():
        if row["scale"] not in FIT_SCALES:
            continue
        records.append(
            {
                "scale": row["scale"],
                "cell": row["cell"],
                "rho": float(row["rho"]),
                "H": float(row["H"]),
            }
        )
    assert_fit_coordinates(records)
    return records


def assert_fit_coordinates(records: list[dict[str, float | str]]) -> None:
    scales = {str(row["scale"]) for row in records}
    leaked = scales - set(FIT_SCALES)
    if leaked:
        raise LeakageError(f"fit coordinates contain forbidden scales: {sorted(leaked)}")
    if any(str(row["cell"]) not in CELLS for row in records):
        raise LeakageError("fit coordinates contain a non-cell composition")
    if len(records) != 12:
        raise LeakageError(f"expected 12 fit-scale coordinate rows, found {len(records)}")


def mixture_coordinates() -> dict[str, float]:
    measurement = load_uniform_measurement()
    return {
        "rho": float(measurement["usable_advantage_mass_per_1m_generated_tokens"]),
        "H": float(measurement["admitted_advantage_neff_fraction"]),
    }


def observed_uniform_curve() -> list[float]:
    rows = load_uniform_stress_test()
    if [int(row["budget_tokens"]) for row in rows] != list(BUDGETS):
        raise ValueError("uniform stress-test budget grid drifted")
    return [float(row["uniform_observed_utility_pp"]) for row in rows]


def released_uniform_forecast_curve() -> list[float]:
    rows = load_uniform_stress_test()
    return [float(row["uniform_forecast_utility_pp"]) for row in rows]


def observed_14b_cell_curves() -> dict[str, list[float]]:
    audit = load_uniform_audit()
    curves = {cell: [] for cell in CELLS}
    for row in audit["observed_utility_pp"]:
        if int(row["budget"]) not in BUDGETS:
            raise ValueError("unexpected audit budget")
        for cell in CELLS:
            curves[cell].append(float(row[cell]))
    return curves


def observed_8b_mean_curve() -> list[float]:
    grouped: dict[int, list[float]] = {budget: [] for budget in BUDGETS}
    for row in load_8b_observed_cell_means():
        budget = int(row["generated_action_tokens"])
        grouped[budget].append(100.0 * float(row["observed_utility_fraction"]))
    curve = []
    for budget in BUDGETS:
        values = grouped[budget]
        if len(values) != 4:
            raise ValueError(f"expected four 8B cell means at {budget}")
        curve.append(sum(values) / 4.0)
    return curve


def trajectory_inventory() -> dict:
    inventory = []
    for scale in ALL_SCALES:
        rows = [
            row
            for row in read_csv(STUDY_ROOT / POLICY_FILES[scale])
            if row["scale"] == scale and row["cell_short"] in CELLS and row["seed"]
        ]
        keys = {(row["cell_short"], int(row["seed"])) for row in rows}
        inventory.append(
            {
                "scale": scale,
                "n_policy_rows": len(rows),
                "n_trajectories": len(keys),
                "cells": sorted({cell for cell, _ in keys}),
                "seeds": sorted({seed for _, seed in keys}),
                "curve_file": CURVE_FILES[scale],
                "policy_file": POLICY_FILES[scale],
            }
        )
    total = sum(item["n_trajectories"] for item in inventory)
    return {
        "schema": "mathematics-composition-transfer-trajectory-inventory-v1",
        "n_single_cell_trajectories": total,
        "expected_single_cell_trajectories": 32,
        "scales": inventory,
        "uniform_mixture_compact_record": {
            "two_seed_mean_curve": True,
            "seed_level_uniform_minus_hl": True,
            "seed_level_uniform_pass_at_1_at_token_budgets": False,
        },
    }
