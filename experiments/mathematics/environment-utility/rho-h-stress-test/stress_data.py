"""Load released mathematics artifacts for the (rho, H) stress test."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
STRESS_ROOT = Path(__file__).resolve().parent

SCALES = ("1p7", "4b", "8b", "14b")
FIT_SCALES_THROUGH_8B = ("1p7", "4b", "8b")
SHORT_LADDER_FIT_SCALES = ("1p7", "4b")
CELLS = ("HH", "HL", "LH", "LL")
CELL_FROM_LONG = {
    "high_mixed_high_adm": "HH",
    "high_mixed_low_adm": "HL",
    "low_mixed_high_adm": "LH",
    "low_mixed_low_adm": "LL",
}
CELL_TO_LONG = {short: long for long, short in CELL_FROM_LONG.items()}
SEEDS = (9001, 9002)
STEPS = (16, 32, 48, 64, 96, 128)
BUDGETS = (8_000_000, 16_000_000, 24_000_000)
SCALE_BILLIONS = {"1p7": 1.7, "4b": 4.0, "8b": 8.0, "14b": 14.0}
PROBE_DIRS = {"1p7": "1p7b", "4b": "4b", "8b": "8b", "14b": "14b"}
POLICY_FILES = {
    "1p7": "results/g1/1p7b_4b_policy_summary.csv",
    "4b": "results/g1/1p7b_4b_policy_summary.csv",
    "8b": "results/g1/8b_policy_summary.csv",
    "14b": "results/g1/14b_policy_summary.csv",
}
CURVE_FILES = {
    "1p7": "results/g1/1p7b_4b_curves.csv",
    "4b": "results/g1/1p7b_4b_curves.csv",
    "8b": "results/g1/8b_curves.csv",
    "14b": "results/g1/14b_curves.csv",
}
GROUP_SIZE = 8
PANEL_SIZE = 256
BUDGET_REFERENCE_TOKENS = 14_366_510.0


class LeakageError(RuntimeError):
    """Raised when a fit partition reads a forbidden outcome or coordinate."""


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_protocol() -> dict:
    return load_json(STRESS_ROOT / "protocol.json")


def x_scale(scale: str) -> float:
    return math.log(SCALE_BILLIONS[scale] / 1.7) / math.log(4.0 / 1.7)


def starting_policy_pass_at_1(scale: str, *, tolerance: float = 1e-12) -> float:
    rows = [row for row in read_csv(STUDY_ROOT / CURVE_FILES[scale]) if row["scale"] == scale]
    if not rows:
        raise ValueError(f"no curve rows for scale {scale}")
    values = [float(row["mean_pass_at_1"]) - float(row["delta_from_pi0"]) for row in rows]
    if max(values) - min(values) > tolerance:
        raise ValueError(
            f"{scale} starting-policy pass@1 is not constant across checkpoints: "
            f"min={min(values)} max={max(values)}"
        )
    return sum(values) / len(values)


def load_coordinate_table() -> list[dict[str, str]]:
    return read_csv(STUDY_ROOT / "results/sensitivity/prerl_coordinate_table.csv")


def coordinates_for_scale(scale: str) -> dict[str, dict[str, float]]:
    rows = [row for row in load_coordinate_table() if row["scale"] == scale]
    coordinates = {
        row["cell"]: {
            "rho": float(row["rho"]),
            "H": float(row["H"]),
            "baseline_success": float(row["baseline_success"]),
        }
        for row in rows
    }
    if set(coordinates) != set(CELLS):
        raise ValueError(f"expected four cells at scale {scale}")
    return coordinates


def all_coordinates() -> dict[tuple[str, str], dict[str, float]]:
    table = {}
    for scale in SCALES:
        for cell, payload in coordinates_for_scale(scale).items():
            table[(scale, cell)] = payload
    return table


def interpolate_utility(points: list[tuple[float, float]], budget: float) -> float:
    ordered = sorted(points)
    if budget <= ordered[0][0]:
        return ordered[0][1]
    if budget >= ordered[-1][0]:
        return ordered[-1][1]
    for (x0, y0), (x1, y1) in zip(ordered, ordered[1:], strict=False):
        if x0 <= budget <= x1:
            if x1 == x0:
                return y1
            weight = (budget - x0) / (x1 - x0)
            return y0 + weight * (y1 - y0)
    return ordered[-1][1]


def _checkpoint_tokens_1p7_4b() -> dict[tuple[str, str, int, int], float]:
    tokens: dict[tuple[str, str, int, int], float] = {}
    path = STUDY_ROOT / "results/mechanism/1p7b_4b_training_checkpoint_budgets.csv"
    for row in read_csv(path):
        tokens[(row["scale"], CELL_FROM_LONG[row["cell"]], int(row["seed"]), int(row["step"]))] = (
            float(row["cumulative_generated_action_tokens"])
        )
    return tokens


def _interpolate_scale_from_checkpoints(scale: str) -> dict[tuple[str, int], list[float]]:
    if scale not in {"1p7", "4b"}:
        raise ValueError("checkpoint interpolation is released only for 1.7B and 4B")
    pi0 = starting_policy_pass_at_1(scale)
    tokens = _checkpoint_tokens_1p7_4b()
    curves: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for row in read_csv(STUDY_ROOT / POLICY_FILES[scale]):
        if row["scale"] != scale or row["cell_short"] not in CELLS or not row["seed"]:
            continue
        cell = row["cell_short"]
        seed = int(row["seed"])
        step = int(row["step"])
        utility_pp = 100.0 * (float(row["pass_at_1"]) - pi0)
        curves[(cell, seed)].append((tokens[(scale, cell, seed, step)], utility_pp))
    observed: dict[tuple[str, int], list[float]] = {}
    for cell in CELLS:
        for budget in BUDGETS:
            seed_values = [interpolate_utility(curves[(cell, seed)], budget) for seed in SEEDS]
            observed[(cell, budget)] = seed_values
    return observed


def _released_seed_means(path: Path, fraction_key: str) -> dict[tuple[str, int], float]:
    payload = load_json(path)
    observed: dict[tuple[str, int], float] = {}
    if "observed_cell_means" in payload:
        for row in payload["observed_cell_means"]:
            observed[(row["cell"], int(row["generated_action_tokens"]))] = 100.0 * float(
                row[fraction_key]
            )
        return observed
    for row in payload["forecast_vs_observed"]:
        observed[(row["cell"], int(row["generated_action_tokens"]))] = float(
            row["observed_utility_pp"]
        )
    return observed


def observed_two_seed_means() -> dict[tuple[str, str, int], float]:
    """Return two-seed mean utility in percentage points on the scoring grid."""
    observed: dict[tuple[str, str, int], float] = {}
    for scale in ("1p7", "4b"):
        seed_values = _interpolate_scale_from_checkpoints(scale)
        for cell in CELLS:
            for budget in BUDGETS:
                values = seed_values[(cell, budget)]
                observed[(scale, cell, budget)] = sum(values) / len(values)
    released_8b = _released_seed_means(
        STUDY_ROOT / "results/prospective/8b_frozen_forecast_score.json",
        "observed_utility_fraction",
    )
    released_14b = _released_seed_means(
        STUDY_ROOT / "results/prospective/14b_final_frozen_forecast_score.json",
        "observed_utility_fraction",
    )
    for cell in CELLS:
        for budget in BUDGETS:
            observed[("8b", cell, budget)] = released_8b[(cell, budget)]
            observed[("14b", cell, budget)] = released_14b[(cell, budget)]
    return observed


def load_through_8b_forecast() -> dict:
    forecast = load_json(STUDY_ROOT / "results/prospective/14b_final_frozen_forecast.json")
    released = float(forecast["budget_reference_tokens"])
    if released != BUDGET_REFERENCE_TOKENS:
        raise ValueError(
            "BUDGET_REFERENCE_TOKENS "
            f"{BUDGET_REFERENCE_TOKENS} does not match frozen forecast {released}"
        )
    return forecast


def interpolation_clamp_audit() -> dict:
    """Report 1.7B and 4B scoring budgets that fall outside seed checkpoint ranges."""
    tokens = _checkpoint_tokens_1p7_4b()
    events = []
    for scale in ("1p7", "4b"):
        for cell in CELLS:
            for seed in SEEDS:
                checkpoint_tokens = [tokens[(scale, cell, seed, step)] for step in STEPS]
                low = min(checkpoint_tokens)
                high = max(checkpoint_tokens)
                for budget in BUDGETS:
                    side = None
                    if budget < low:
                        side = "below_min_checkpoint_tokens"
                    elif budget > high:
                        side = "above_max_checkpoint_tokens"
                    if side is not None:
                        events.append(
                            {
                                "scale": scale,
                                "cell": cell,
                                "seed": seed,
                                "generated_action_tokens": budget,
                                "side": side,
                                "min_checkpoint_tokens": low,
                                "max_checkpoint_tokens": high,
                            }
                        )
    return {
        "schema": "mathematics-rho-h-interpolation-clamp-audit-v1",
        "n_clamp_events": len(events),
        "events": events,
        "rule": (
            "If a scoring budget lies outside a seed checkpoint-token range, "
            "utility is clamped to the nearest checkpoint value."
        ),
    }


def load_through_8b_score() -> dict:
    return load_json(STUDY_ROOT / "results/prospective/14b_final_frozen_forecast_score.json")


def load_summary_scores() -> dict:
    return load_json(STUDY_ROOT / "results/prospective/summary_scores.json")


def group_mass_and_tokens(rows: list[dict]) -> tuple[int, int]:
    ordered = sorted(rows, key=lambda row: int(row["sample_index"]))
    if [int(row["sample_index"]) for row in ordered] != list(range(GROUP_SIZE)):
        raise ValueError("prompt group is missing a sample index")
    successes = sum(bool(row["math_correct"]) for row in ordered)
    mass7 = 0
    tokens = 0
    for row in ordered:
        tokens += int(row["num_tokens"])
        if not bool(row["truncated"]):
            mass7 += abs(GROUP_SIZE * int(bool(row["math_correct"])) - successes)
    if tokens <= 0:
        raise ValueError("prompt group has no generated tokens")
    return mass7, tokens


def coordinates_from_groups(
    groups: list[tuple[int, int]], *, allow_empty: bool = False
) -> tuple[float, float] | None:
    mass7 = sum(mass for mass, _ in groups)
    mass7_sq = sum(mass * mass for mass, _ in groups)
    tokens = sum(token_count for _, token_count in groups)
    sample_size = len(groups)
    if mass7 <= 0 or tokens <= 0 or mass7_sq <= 0:
        if allow_empty:
            return None
        raise ValueError("subsample produced non-positive admitted mass")
    rho = 1_000_000 * mass7 / ((GROUP_SIZE - 1) * tokens)
    coverage = (mass7 * mass7) / (sample_size * mass7_sq)
    return rho, coverage


def subsample_coordinates(
    groups: list[tuple[int, int]],
    group_count: int,
    rng,
    *,
    with_replacement: bool = False,
    max_attempts: int = 10_000,
) -> tuple[float, float, int, int]:
    """Rejection-sample an exact group count in the requested sampling mode.

    Returns rho, H, the exact group count, and the number of rejected draws.
    Invalid samples are discarded and redrawn. The sampler never changes the
    requested group size or switches sampling mode.
    """
    if group_count > len(groups) and not with_replacement:
        raise ValueError("without-replacement sample cannot exceed the panel size")
    for attempt in range(max_attempts):
        if with_replacement:
            chosen = [groups[rng.randrange(len(groups))] for _ in range(group_count)]
        elif group_count == len(groups):
            chosen = list(groups)
        else:
            order = list(range(len(groups)))
            rng.shuffle(order)
            chosen = [groups[index] for index in order[:group_count]]
        coords = coordinates_from_groups(chosen, allow_empty=True)
        if coords is not None:
            return coords[0], coords[1], group_count, attempt
    raise ValueError("rejection sampler exhausted without a valid exact-size draw")


def fourteen_b_seed_spread() -> dict:
    """Report seed-level 14B utility spread on the 12-point scoring grid."""
    score = load_through_8b_score()
    seeds = {
        (row["cell"], int(row["seed"]), int(row["generated_action_tokens"])): 100.0
        * float(row["observed_utility_fraction"])
        for row in score["observed_seed_trajectories"]
    }
    diffs = []
    for cell in CELLS:
        for budget in BUDGETS:
            diffs.append(abs(seeds[(cell, 9001, budget)] - seeds[(cell, 9002, budget)]))
    return {
        "schema": "mathematics-rho-h-14b-seed-spread-v1",
        "n_points": len(diffs),
        "mean_abs_seed_difference_pp": sum(diffs) / len(diffs),
        "max_abs_seed_difference_pp": max(diffs),
        "seed_utilities_pp": [
            {
                "cell": cell,
                "generated_action_tokens": budget,
                "seed_9001_utility_pp": seeds[(cell, 9001, budget)],
                "seed_9002_utility_pp": seeds[(cell, 9002, budget)],
                "abs_difference_pp": abs(seeds[(cell, 9001, budget)] - seeds[(cell, 9002, budget)]),
            }
            for cell in CELLS
            for budget in BUDGETS
        ],
        "seed_curves": {
            9001: [seeds[(cell, 9001, budget)] for cell in CELLS for budget in BUDGETS],
            9002: [seeds[(cell, 9002, budget)] for cell in CELLS for budget in BUDGETS],
        },
    }


def load_probe_panels(scale: str) -> dict[str, list[tuple[int, int]]]:
    panels: dict[str, list[tuple[int, int]]] = {}
    directory = STUDY_ROOT / "data" / "prerl_measurements" / PROBE_DIRS[scale]
    for cell in CELLS:
        payload = load_json(directory / f"{CELL_TO_LONG[cell]}.json")
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in payload["detail"]:
            grouped[row["example_id"]].append(row)
        if len(grouped) != PANEL_SIZE:
            raise ValueError(f"{scale} {cell}: expected {PANEL_SIZE} prompt groups")
        panels[cell] = [group_mass_and_tokens(grouped[prompt_id]) for prompt_id in sorted(grouped)]
    return panels


def assert_fit_partition(
    scales: tuple[str, ...] | list[str],
    cells: tuple[str, ...] | list[str],
    *,
    allowed_scales: tuple[str, ...] | None = None,
    forbidden_scales: tuple[str, ...] = (),
) -> None:
    scale_set = set(scales)
    cell_set = set(cells)
    if not scale_set:
        raise LeakageError("fit partition has no scales")
    if not cell_set:
        raise LeakageError("fit partition has no quadrants")
    if allowed_scales is not None and not scale_set <= set(allowed_scales):
        raise LeakageError(f"fit scales {sorted(scale_set)} exceed {list(allowed_scales)}")
    leaked = scale_set & set(forbidden_scales)
    if leaked:
        raise LeakageError(f"fit partition contains forbidden scales: {sorted(leaked)}")
    unknown_cells = cell_set - set(CELLS)
    if unknown_cells:
        raise LeakageError(f"fit partition contains unknown quadrants: {sorted(unknown_cells)}")
