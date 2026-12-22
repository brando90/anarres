"""Load released artifacts for the prospective multi-mixture panel.

This module reconstructs 14B starting-policy mixture coordinates from prompt-group
probes. It never opens 14B uniform-mixture post-training outcomes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
PANEL_ROOT = Path(__file__).resolve().parent

FIT_SCALES = ("1p7", "4b", "8b")
CELLS = ("HL", "HH", "LH", "LL")
CELL_FROM_LONG = {
    "high_mixed_high_adm": "HH",
    "high_mixed_low_adm": "HL",
    "low_mixed_high_adm": "LH",
    "low_mixed_low_adm": "LL",
}
CELL_TO_LONG = {short: long for long, short in CELL_FROM_LONG.items()}
SEEDS_RELEASED = (9001, 9002)
BUDGETS = (8_000_000, 16_000_000, 24_000_000)
GROUP_SIZE = 8
PANEL_SIZE = 256
UNIFORM_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
UNIFORM_NAMESPACE = "paper1-14b-uniform-allocation-v1"
PROSPECTIVE_NAMESPACE = "anarres-prospective-multi-mixture-panel-v1"
RELEASED_UNIFORM_RHO = 13.599945045310886
RELEASED_UNIFORM_H = 0.4177218228709394
PI0_14B = 0.577
BUDGET_REFERENCE_TOKENS = 14_366_510.0
SCALE_BILLIONS = {"1p7": 1.7, "4b": 4.0, "8b": 8.0, "14b": 14.0}

SEED_CALIBRATION_PATH = STUDY_ROOT / "results/prospective/14b_final_frozen_forecast_score.json"
FORBIDDEN_OUTCOME_PATHS = (
    STUDY_ROOT / "results/independent_candidate/14b_uniform_candidate_stress_test.csv",
    STUDY_ROOT / "results/independent_candidate/audit.json",
    STUDY_ROOT / "results/independent_candidate/uniform_14b_forecast.json",
    STUDY_ROOT / "results/independent_candidate/freeze_receipt.json",
    STUDY_ROOT / "results/g1/14b_curves.csv",
    STUDY_ROOT / "results/g1/14b_policy_summary.csv",
    STUDY_ROOT / "results/g1/14b_endpoint_deltas.csv",
    STUDY_ROOT / "results/g1/14b_factorial_effects.csv",
    STUDY_ROOT / "results/mechanism/14b_training_summary.csv",
    STUDY_ROOT / "results/sensitivity/14b_decision_margin_audit.csv",
    STUDY_ROOT / "results/g4/14b_openr1_g4_audit.json",
    STUDY_ROOT / "results/prospective/14b_stage_d_decision.json",
    SEED_CALIBRATION_PATH,
)
FORBIDDEN_OUTCOME_NAMES = frozenset(path.name for path in FORBIDDEN_OUTCOME_PATHS)

POLICY_FILES = {
    "1p7": "results/g1/1p7b_4b_policy_summary.csv",
    "4b": "results/g1/1p7b_4b_policy_summary.csv",
    "8b": "results/g1/8b_policy_summary.csv",
}
CURVE_FILES = {
    "1p7": "results/g1/1p7b_4b_curves.csv",
    "4b": "results/g1/1p7b_4b_curves.csv",
    "8b": "results/g1/8b_curves.csv",
}


class LeakageError(RuntimeError):
    """Raised when a forbidden outcome partition is read."""


def _reject_forbidden_outcome(path: Path) -> None:
    resolved = path.resolve()
    for forbidden in FORBIDDEN_OUTCOME_PATHS:
        if resolved == forbidden.resolve() or path.name in FORBIDDEN_OUTCOME_NAMES:
            raise LeakageError(f"refusing to read 14B outcome file {path}")


def load_json(path: Path) -> dict:
    _reject_forbidden_outcome(path)
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict[str, str]]:
    _reject_forbidden_outcome(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_seed_calibration_score() -> dict:
    """Read 14B single-cell seed trajectories for noise calibration only."""
    return json.loads(SEED_CALIBRATION_PATH.read_text())


def load_protocol() -> dict:
    return json.loads((PANEL_ROOT / "protocol.json").read_text())


def x_scale(scale: str) -> float:
    return math.log(SCALE_BILLIONS[scale] / 1.7) / math.log(4.0 / 1.7)


def load_through_8b_forecast() -> dict:
    forecast = load_json(STUDY_ROOT / "results/prospective/14b_final_frozen_forecast.json")
    if forecast.get("uses_14b_rl_or_heldout_evaluation") is not False:
        raise LeakageError("through-8B forecast is not marked free of 14B RL outcomes")
    released = float(forecast["budget_reference_tokens"])
    if released != BUDGET_REFERENCE_TOKENS:
        raise ValueError("budget_reference_tokens drifted from the frozen through-8B forecast")
    return forecast


def load_coordinate_table() -> list[dict[str, str]]:
    return read_csv(STUDY_ROOT / "results/sensitivity/prerl_coordinate_table.csv")


def coordinates_for_scale(scale: str) -> dict[str, dict[str, float]]:
    rows = [row for row in load_coordinate_table() if row["scale"] == scale]
    coordinates = {row["cell"]: {"rho": float(row["rho"]), "H": float(row["H"])} for row in rows}
    if set(coordinates) != set(CELLS):
        raise ValueError(f"expected four cells at scale {scale}")
    return coordinates


def starting_policy_pass_at_1(scale: str, *, tolerance: float = 1e-12) -> float:
    rows = [row for row in read_csv(STUDY_ROOT / CURVE_FILES[scale]) if row["scale"] == scale]
    if not rows:
        raise ValueError(f"no curve rows for scale {scale}")
    values = [float(row["mean_pass_at_1"]) - float(row["delta_from_pi0"]) for row in rows]
    if max(values) - min(values) > tolerance:
        raise ValueError(f"{scale} starting-policy pass@1 is not constant")
    return sum(values) / len(values)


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


def fit_scale_two_seed_means() -> dict[tuple[str, str, int], float]:
    """Two-seed mean utility on 1.7B, 4B, and 8B. Never reads 14B outcomes."""
    observed: dict[tuple[str, str, int], float] = {}
    tokens = _checkpoint_tokens_1p7_4b()
    for scale in ("1p7", "4b"):
        pi0 = starting_policy_pass_at_1(scale)
        curves: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
        for row in read_csv(STUDY_ROOT / POLICY_FILES[scale]):
            if row["scale"] != scale or row["cell_short"] not in CELLS or not row["seed"]:
                continue
            cell = row["cell_short"]
            seed = int(row["seed"])
            step = int(row["step"])
            utility_pp = 100.0 * (float(row["pass_at_1"]) - pi0)
            curves[(cell, seed)].append((tokens[(scale, cell, seed, step)], utility_pp))
        for cell in CELLS:
            for budget in BUDGETS:
                seed_values = [
                    interpolate_utility(curves[(cell, seed)], budget) for seed in SEEDS_RELEASED
                ]
                observed[(scale, cell, budget)] = sum(seed_values) / len(seed_values)
    payload = load_json(STUDY_ROOT / "results/prospective/8b_frozen_forecast_score.json")
    for row in payload["observed_cell_means"]:
        observed[("8b", row["cell"], int(row["generated_action_tokens"]))] = 100.0 * float(
            row["observed_utility_fraction"]
        )
    return observed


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


def coordinates_from_groups(groups: list[tuple[int, int]]) -> tuple[float, float]:
    mass7 = sum(mass for mass, _ in groups)
    mass7_sq = sum(mass * mass for mass, _ in groups)
    tokens = sum(token_count for _, token_count in groups)
    sample_size = len(groups)
    if mass7 <= 0 or tokens <= 0 or mass7_sq <= 0:
        raise ValueError("mixture produced non-positive admitted mass")
    rho = 1_000_000 * mass7 / ((GROUP_SIZE - 1) * tokens)
    coverage = (mass7 * mass7) / (sample_size * mass7_sq)
    return rho, coverage


def selection_digest(namespace: str, example_id: str) -> str:
    payload = namespace.encode() + b"\x00" + example_id.encode()
    return hashlib.sha256(payload).hexdigest()


def load_14b_probe_groups() -> dict[str, dict[str, tuple[int, int]]]:
    panels: dict[str, dict[str, tuple[int, int]]] = {}
    directory = STUDY_ROOT / "data" / "prerl_measurements" / "14b"
    for cell in CELLS:
        payload = json.loads((directory / f"{CELL_TO_LONG[cell]}.json").read_text())
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in payload["detail"]:
            grouped[row["example_id"]].append(row)
        if len(grouped) != PANEL_SIZE:
            raise ValueError(f"14B {cell}: expected {PANEL_SIZE} prompt groups")
        panels[cell] = {
            prompt_id: group_mass_and_tokens(grouped[prompt_id]) for prompt_id in grouped
        }
    return panels


def ranked_prompt_ids(groups: dict[str, tuple[int, int]], namespace: str) -> list[str]:
    return sorted(
        groups, key=lambda example_id: (selection_digest(namespace, example_id), example_id)
    )


def mixture_groups(
    panels: dict[str, dict[str, tuple[int, int]]],
    counts: tuple[int, int, int, int],
    namespace: str,
) -> list[tuple[int, int]]:
    if sum(counts) != PANEL_SIZE:
        raise ValueError(f"mixture counts must sum to {PANEL_SIZE}, got {counts}")
    if any(count < 0 or count > PANEL_SIZE for count in counts):
        raise ValueError(f"invalid mixture counts {counts}")
    selected: list[tuple[int, int]] = []
    for cell, count in zip(CELLS, counts, strict=True):
        ranked = ranked_prompt_ids(panels[cell], namespace)
        for example_id in ranked[:count]:
            selected.append(panels[cell][example_id])
    if len(selected) != PANEL_SIZE:
        raise ValueError("mixture did not assemble 256 prompt groups")
    return selected


def reconstruct_uniform_coordinates(
    panels: dict[str, dict[str, tuple[int, int]]] | None = None,
) -> dict[str, float]:
    probe = panels if panels is not None else load_14b_probe_groups()
    groups = mixture_groups(probe, (64, 64, 64, 64), UNIFORM_NAMESPACE)
    rho, coverage = coordinates_from_groups(groups)
    return {"rho": rho, "H": coverage}


def reconstruct_component_coordinates(
    panels: dict[str, dict[str, tuple[int, int]]] | None = None,
) -> dict[str, dict[str, float]]:
    probe = panels if panels is not None else load_14b_probe_groups()
    coordinates = {}
    for cell in CELLS:
        rho, coverage = coordinates_from_groups(list(probe[cell].values()))
        coordinates[cell] = {"rho": rho, "H": coverage}
    return coordinates


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if denom_x <= 0 or denom_y <= 0:
        return 0.0
    return numerator / (denom_x * denom_y)


def fourteen_b_seed_spread() -> dict:
    """Empirical 14B two-seed utility spread from released single-cell seed files."""
    score = load_seed_calibration_score()
    seeds = {
        (row["cell"], int(row["seed"]), int(row["generated_action_tokens"])): 100.0
        * float(row["observed_utility_fraction"])
        for row in score["observed_seed_trajectories"]
    }
    diffs = []
    residuals = []
    points = []
    for cell in CELLS:
        for budget in BUDGETS:
            left = seeds[(cell, 9001, budget)]
            right = seeds[(cell, 9002, budget)]
            mean = 0.5 * (left + right)
            diffs.append(left - right)
            residuals.extend((left - mean, right - mean))
            points.append(
                {
                    "cell": cell,
                    "generated_action_tokens": budget,
                    "seed_9001_utility_pp": left,
                    "seed_9002_utility_pp": right,
                    "abs_difference_pp": abs(left - right),
                }
            )
    n = len(diffs)
    mean_diff = sum(diffs) / n
    sample_var_diff = sum((value - mean_diff) ** 2 for value in diffs) / (n - 1)
    sigma_seed = math.sqrt(sample_var_diff / 2.0)
    abs_diffs = [abs(value) for value in diffs]
    residual_pairs = {(0, 1): ([], []), (0, 2): ([], []), (1, 2): ([], [])}
    for cell in CELLS:
        for seed in SEEDS_RELEASED:
            residuals = []
            for budget in BUDGETS:
                mean = 0.5 * (seeds[(cell, 9001, budget)] + seeds[(cell, 9002, budget)])
                residuals.append(seeds[(cell, seed, budget)] - mean)
            residual_pairs[(0, 1)][0].append(residuals[0])
            residual_pairs[(0, 1)][1].append(residuals[1])
            residual_pairs[(0, 2)][0].append(residuals[0])
            residual_pairs[(0, 2)][1].append(residuals[2])
            residual_pairs[(1, 2)][0].append(residuals[1])
            residual_pairs[(1, 2)][1].append(residuals[2])
    pairwise_correlations = {
        "budget_8m_16m": _pearson(*residual_pairs[(0, 1)]),
        "budget_8m_24m": _pearson(*residual_pairs[(0, 2)]),
        "budget_16m_24m": _pearson(*residual_pairs[(1, 2)]),
    }
    empirical_checkpoint_correlation = sum(pairwise_correlations.values()) / 3.0
    return {
        "schema": "mathematics-prospective-panel-14b-seed-spread-v1",
        "source": "results/prospective/14b_final_frozen_forecast_score.json",
        "n_points": n,
        "mean_abs_seed_difference_pp": sum(abs_diffs) / n,
        "max_abs_seed_difference_pp": max(abs_diffs),
        "sample_sd_seed_difference_pp": math.sqrt(sample_var_diff),
        "sigma_seed_pp": sigma_seed,
        "two_seed_mean_se_pp": sigma_seed / math.sqrt(2.0),
        "checkpoint_residual_correlations": pairwise_correlations,
        "empirical_checkpoint_correlation": empirical_checkpoint_correlation,
        "seed_utilities": points,
        "uses_uniform_mixture_outcomes": False,
        "role": "noise_calibration_only",
    }


def assert_fit_scales(scales: tuple[str, ...] | list[str]) -> None:
    leaked = set(scales) - set(FIT_SCALES)
    if leaked:
        raise LeakageError(f"fit scales contain forbidden values: {sorted(leaked)}")
