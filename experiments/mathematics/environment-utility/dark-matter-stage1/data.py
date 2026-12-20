"""Load released Qwen3 Base RL trajectories without touching held-out 14B outcomes during fitting."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = Path(__file__).resolve().parent

FIT_SCALES = ("1p7", "4b", "8b")
HELD_OUT_SCALES = ("14b",)
SCALE_PARAMS = {
    "1p7": 1.7e9,
    "4b": 4.0e9,
    "8b": 8.0e9,
    "14b": 14.0e9,
}
CELLS = ("HH", "HL", "LH", "LL")
CELL_FROM_LONG = {
    "high_mixed_high_adm": "HH",
    "high_mixed_low_adm": "HL",
    "low_mixed_high_adm": "LH",
    "low_mixed_low_adm": "LL",
}
SEEDS = (9001, 9002)
STEPS = (16, 32, 48, 64, 96, 128)
BUDGETS = (8_000_000, 16_000_000, 24_000_000)
POLICY_FILES = {
    "1p7": "results/g1/1p7b_4b_policy_summary.csv",
    "4b": "results/g1/1p7b_4b_policy_summary.csv",
    "8b": "results/g1/8b_policy_summary.csv",
    "14b": "results/g1/14b_policy_summary.csv",
}
CHECKPOINT_BUDGET_FILE = "results/mechanism/1p7b_4b_training_checkpoint_budgets.csv"
TRAINING_SUMMARY_FILES = {
    "8b": "results/mechanism/8b_training_summary.csv",
    "14b": "results/mechanism/14b_training_summary.csv",
}
CURVE_FILES = {
    "1p7": "results/g1/1p7b_4b_curves.csv",
    "4b": "results/g1/1p7b_4b_curves.csv",
    "8b": "results/g1/8b_curves.csv",
    "14b": "results/g1/14b_curves.csv",
}


class HeldOutAccessError(RuntimeError):
    """Raised when fitting code tries to read a held-out 14B outcome."""


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _policy_rows(scale: str, *, allow_held_out: bool) -> list[dict[str, str]]:
    if scale in HELD_OUT_SCALES and not allow_held_out:
        raise HeldOutAccessError(f"refusing to load held-out scale {scale} during fitting")
    rows = _read_csv(STUDY_ROOT / POLICY_FILES[scale])
    return [
        row
        for row in rows
        if row["scale"] == scale and row["cell_short"] in CELLS and row["seed"]
    ]


def load_checkpoint_tokens(scale: str, *, allow_held_out: bool) -> dict[tuple[str, int, int], float]:
    """Return cumulative generated action tokens keyed by cell, seed, and step."""
    if scale in HELD_OUT_SCALES and not allow_held_out:
        raise HeldOutAccessError(f"refusing to load held-out token budgets for {scale}")
    tokens: dict[tuple[str, int, int], float] = {}
    if scale in {"1p7", "4b"}:
        for row in _read_csv(STUDY_ROOT / CHECKPOINT_BUDGET_FILE):
            if row["scale"] != scale:
                continue
            cell = CELL_FROM_LONG[row["cell"]]
            tokens[(cell, int(row["seed"]), int(row["step"]))] = float(
                row["cumulative_generated_action_tokens"]
            )
        return tokens
    summary_path = STUDY_ROOT / TRAINING_SUMMARY_FILES[scale]
    finals: dict[tuple[str, int], float] = {}
    for row in _read_csv(summary_path):
        cell = CELL_FROM_LONG[row["cell"]]
        finals[(cell, int(row["seed"]))] = float(row["cumulative_generated_action_tokens"])
    for (cell, seed), final_tokens in finals.items():
        for step in STEPS:
            tokens[(cell, seed, step)] = final_tokens * (step / 128.0)
    return tokens


def load_trajectories(scales: tuple[str, ...], *, allow_held_out: bool = False) -> list[dict]:
    """Return seed-level checkpoint rows for the requested scales."""
    records: list[dict] = []
    for scale in scales:
        policy_rows = _policy_rows(scale, allow_held_out=allow_held_out)
        tokens = load_checkpoint_tokens(scale, allow_held_out=allow_held_out)
        pi0 = starting_policy_pass_at_1(scale, allow_held_out=allow_held_out)
        for row in policy_rows:
            cell = row["cell_short"]
            seed = int(row["seed"])
            step = int(row["step"])
            pass_at_1 = float(row["pass_at_1"])
            records.append(
                {
                    "scale": scale,
                    "n_params": SCALE_PARAMS[scale],
                    "cell": cell,
                    "seed": seed,
                    "step": step,
                    "pass_at_1": pass_at_1,
                    "error": 1.0 - pass_at_1,
                    "utility_pp": 100.0 * (pass_at_1 - pi0),
                    "pi0": pi0,
                    "generated_action_tokens": tokens[(cell, seed, step)],
                    "mean_tokens": float(row["mean_tokens"]),
                }
            )
    return records


def starting_policy_pass_at_1(scale: str, *, allow_held_out: bool = False) -> float:
    if scale in HELD_OUT_SCALES and not allow_held_out:
        raise HeldOutAccessError(f"refusing to load held-out starting policy for {scale}")
    rows = [row for row in _read_csv(STUDY_ROOT / CURVE_FILES[scale]) if row["scale"] == scale]
    if not rows:
        raise ValueError(f"no curve rows for scale {scale}")
    values = [float(row["mean_pass_at_1"]) - float(row["delta_from_pi0"]) for row in rows]
    return sum(values) / len(values)


def cell_mean_curve(records: list[dict], scale: str, cell: str) -> list[dict]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in records:
        if row["scale"] == scale and row["cell"] == cell:
            grouped[row["step"]].append(row)
    curve = []
    for step in STEPS:
        rows = grouped[step]
        curve.append(
            {
                "scale": scale,
                "cell": cell,
                "step": step,
                "pass_at_1": sum(item["pass_at_1"] for item in rows) / len(rows),
                "error": sum(item["error"] for item in rows) / len(rows),
                "utility_pp": sum(item["utility_pp"] for item in rows) / len(rows),
                "generated_action_tokens": sum(item["generated_action_tokens"] for item in rows)
                / len(rows),
                "n_params": SCALE_PARAMS[scale],
                "pi0": rows[0]["pi0"],
            }
        )
    return curve


def interpolate_utility(curve: list[dict], budget: float) -> float:
    """Linear interpolation of cell-mean utility against cumulative generated tokens."""
    points = sorted(
        ((row["generated_action_tokens"], row["utility_pp"]) for row in curve),
        key=lambda item: item[0],
    )
    if budget <= points[0][0]:
        return points[0][1]
    if budget >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= budget <= x1:
            if x1 == x0:
                return y1
            weight = (budget - x0) / (x1 - x0)
            return y0 + weight * (y1 - y0)
    return points[-1][1]


def load_released_14b_score() -> dict:
    path = STUDY_ROOT / "results/prospective/14b_final_frozen_forecast_score.json"
    return json.loads(path.read_text())


def load_released_14b_forecast() -> dict:
    path = STUDY_ROOT / "results/prospective/14b_final_frozen_forecast.json"
    return json.loads(path.read_text())


def load_uniform_stress_test() -> list[dict[str, str]]:
    path = STUDY_ROOT / "results/independent_candidate/14b_uniform_candidate_stress_test.csv"
    return _read_csv(path)


def load_uniform_audit() -> dict:
    path = STUDY_ROOT / "results/independent_candidate/audit.json"
    return json.loads(path.read_text())


def load_summary_scores() -> dict:
    path = STUDY_ROOT / "results/prospective/summary_scores.json"
    return json.loads(path.read_text())


def assert_fit_partition(records: list[dict]) -> None:
    scales = {row["scale"] for row in records}
    leaked = scales & set(HELD_OUT_SCALES)
    if leaked:
        raise HeldOutAccessError(f"fit partition contains held-out scales: {sorted(leaked)}")
    if not scales <= set(FIT_SCALES):
        raise HeldOutAccessError(f"unexpected scales in fit partition: {sorted(scales)}")
