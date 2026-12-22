"""Permutation floors, Monte Carlo power, MDE, and pairwise distinguishability."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from prospective_panel_predictors import (
    CURVE_PREDICTOR_IDS,
    RANKING_PREDICTOR_IDS,
    panel_rmse,
    top1_choice,
)

PANEL_SIZES = (4, 6, 8, 12)
SEED_COUNTS = (2, 3, 4)
ALPHA = 0.05
TARGET_POWER = 0.80
N_MONTE_CARLO = 800
POWER_SEED = 20261222
MDE_GRID_PP = tuple(round(0.25 * step, 2) for step in range(0, 33))
Z_ONE_SIDED_95 = 1.6448536269514722


def permutation_floors(panel_size: int) -> dict[str, float | int | bool | str]:
    n_labelings = math.factorial(panel_size)
    rmse_floor = 1.0 / n_labelings
    regret_floor = math.factorial(panel_size - 1) / n_labelings
    if abs(regret_floor - (1.0 / panel_size)) > 1e-15:
        raise ValueError("top-1 regret floor identity failed")
    return {
        "panel_size": panel_size,
        "n_labelings": n_labelings,
        "rmse_permutation_floor": rmse_floor,
        "top1_regret_permutation_floor": regret_floor,
        "rmse_floor_formula": "1/K!",
        "regret_floor_formula": "(K-1)!/K! = 1/K",
        "rmse_floor_reaches_alpha_0p05": bool(rmse_floor <= ALPHA),
        "regret_floor_reaches_alpha_0p05": bool(regret_floor <= ALPHA),
    }


def _as_array(curves: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray(curves, dtype=float)


def _noisy_panel(
    truth: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
) -> np.ndarray:
    noise = rng.normal(0.0, sigma_seed, size=(n_seeds, *truth.shape))
    return truth + noise.mean(axis=0)


def _rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def diebold_mariano_rejects(
    observed: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    *,
    alpha: float = ALPHA,
) -> bool:
    """One-sided Diebold-Mariano test that A has lower squared error than B."""
    del alpha
    loss_a = (observed - predicted_a) ** 2
    loss_b = (observed - predicted_b) ** 2
    delta = (loss_b - loss_a).ravel()
    n = delta.size
    mean = float(np.mean(delta))
    sd = float(np.std(delta, ddof=1))
    if sd <= 0:
        return mean > 0
    statistic = mean / (sd / math.sqrt(n))
    return statistic > Z_ONE_SIDED_95


def rmse_mde_pp(
    truth: np.ndarray,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    n_draws: int = N_MONTE_CARLO,
) -> dict[str, float | list]:
    """Minimum constant-bias RMSE gap detected at 80 percent power."""
    chosen = None
    chosen_power = 0.0
    chosen_se = 0.0
    curve = []
    predictor_a = truth
    for delta in MDE_GRID_PP:
        predictor_b = truth + delta
        wins = 0
        gaps = []
        for _ in range(n_draws):
            observed = _noisy_panel(truth, n_seeds, sigma_seed, rng)
            wins += int(diebold_mariano_rejects(observed, predictor_a, predictor_b))
            gaps.append(_rmse(observed, predictor_b) - _rmse(observed, predictor_a))
        power = wins / n_draws
        se = math.sqrt(power * (1.0 - power) / n_draws)
        curve.append(
            {
                "delta_pp": delta,
                "power": power,
                "mc_se": se,
                "mean_rmse_gap_pp": float(np.mean(gaps)),
            }
        )
        if chosen is None and power >= TARGET_POWER:
            chosen = delta
            chosen_power = power
            chosen_se = se
    if chosen is None:
        chosen = float(MDE_GRID_PP[-1])
        chosen_power = float(curve[-1]["power"])
        chosen_se = float(curve[-1]["mc_se"])
    type_i = None
    if MDE_GRID_PP[0] == 0:
        type_i = float(curve[0]["power"])
    return {
        "rmse_mde_pp": float(chosen),
        "power_at_mde": float(chosen_power),
        "power_mc_se": float(chosen_se),
        "type_i_error_at_zero_gap": type_i,
        "power_curve": curve,
    }


def top1_regret_mde_pp(
    panel_size: int,
    n_seeds: int,
    sigma_seed: float,
    rng: np.random.Generator,
    n_draws: int = N_MONTE_CARLO,
) -> dict[str, float | list]:
    """Minimum top-1 utility gap recovered at 80 percent power on a K-mixture panel."""
    chosen = None
    chosen_power = 0.0
    chosen_se = 0.0
    curve = []
    for delta in MDE_GRID_PP:
        wins = 0
        regrets = []
        for _ in range(n_draws):
            utilities = np.zeros(panel_size)
            utilities[0] = delta
            noisy = utilities + rng.normal(0.0, sigma_seed / math.sqrt(n_seeds), size=panel_size)
            picked = int(np.argmax(noisy))
            wins += int(picked == 0)
            regrets.append(float(utilities[0] - utilities[picked]))
        power = wins / n_draws
        se = math.sqrt(power * (1.0 - power) / n_draws)
        curve.append(
            {
                "delta_pp": delta,
                "power": power,
                "mc_se": se,
                "mean_regret_pp": float(np.mean(regrets)),
            }
        )
        if chosen is None and power >= TARGET_POWER:
            chosen = delta
            chosen_power = power
            chosen_se = se
    if chosen is None:
        chosen = float(MDE_GRID_PP[-1])
        chosen_power = float(curve[-1]["power"])
        chosen_se = float(curve[-1]["mc_se"])
    return {
        "top1_regret_mde_pp": float(chosen),
        "power_at_mde": float(chosen_power),
        "power_mc_se": float(chosen_se),
        "power_curve": curve,
    }


def pairwise_distinguishability(
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    ranking_scores: Mapping[str, Mapping[str, float]],
    sigma_seed: float,
) -> list[dict[str, object]]:
    rows = []
    predictor_ids = list(CURVE_PREDICTOR_IDS)
    for left_index, left in enumerate(predictor_ids):
        for right in predictor_ids[left_index + 1 :]:
            curve_rmse = panel_rmse(forecasts[left], forecasts[right])
            left_top = None
            right_top = None
            disagreement = None
            if left in RANKING_PREDICTOR_IDS and right in RANKING_PREDICTOR_IDS:
                left_top = top1_choice(ranking_scores[left])
                right_top = top1_choice(ranking_scores[right])
                disagreement = left_top != right_top
            row: dict[str, object] = {
                "predictor_a": left,
                "predictor_b": right,
                "predicted_curve_rmse_pp": curve_rmse,
                "top1_choice_a": left_top if left_top is not None else "",
                "top1_choice_b": right_top if right_top is not None else "",
                "top1_choice_disagreement": disagreement if disagreement is not None else "",
            }
            for n_seeds in SEED_COUNTS:
                se = sigma_seed / math.sqrt(n_seeds)
                row[f"curve_rmse_over_s{n_seeds}_se"] = curve_rmse / se
                row[f"exceeds_s{n_seeds}_noise_floor"] = bool(curve_rmse > se)
            rows.append(row)
    return rows


def ranking_score_maps(
    mixture_ids: Sequence[str],
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    mixtures: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, float]]:
    by_id = {str(row["mixture_id"]): row for row in mixtures}
    scores: dict[str, dict[str, float]] = {predictor: {} for predictor in RANKING_PREDICTOR_IDS}
    for index, mixture_id in enumerate(mixture_ids):
        scores["plugin_rho_h"][mixture_id] = float(forecasts["plugin_rho_h"][index][-1])
        scores["component_weighted_outcome"][mixture_id] = float(
            forecasts["component_weighted_outcome"][index][-1]
        )
        scores["component_weighted_coordinates"][mixture_id] = float(
            forecasts["component_weighted_coordinates"][index][-1]
        )
        scores["h_only_ranking"][mixture_id] = float(by_id[mixture_id]["H_mix"])
        scores["best_single_quadrant"][mixture_id] = float(
            by_id[mixture_id]["best_single_quadrant_rank_score"]
        )
    return scores


def nested_panel_ids(library_ids: Sequence[str], panel_size: int) -> list[str]:
    if panel_size > len(library_ids):
        raise ValueError("panel size exceeds the frozen mixture library")
    return list(library_ids[:panel_size])


def run_power_analysis(
    library_forecasts: Mapping[str, Sequence[Sequence[float]]],
    library_ids: Sequence[str],
    sigma_seed: float,
    *,
    n_draws: int = N_MONTE_CARLO,
    seed: int = POWER_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    floors = [permutation_floors(panel_size) for panel_size in PANEL_SIZES]
    mde_rows = []
    plugin = _as_array(library_forecasts["plugin_rho_h"])
    for panel_size in PANEL_SIZES:
        truth = plugin[:panel_size]
        for n_seeds in SEED_COUNTS:
            rmse_stats = rmse_mde_pp(truth, n_seeds, sigma_seed, rng, n_draws=n_draws)
            regret_stats = top1_regret_mde_pp(panel_size, n_seeds, sigma_seed, rng, n_draws=n_draws)
            mde_rows.append(
                {
                    "panel_size": panel_size,
                    "n_seeds": n_seeds,
                    "sigma_seed_pp": sigma_seed,
                    "s_seed_mean_se_pp": sigma_seed / math.sqrt(n_seeds),
                    "rmse_mde_pp": rmse_stats["rmse_mde_pp"],
                    "rmse_power_at_mde": rmse_stats["power_at_mde"],
                    "rmse_power_mc_se": rmse_stats["power_mc_se"],
                    "rmse_type_i_error_at_zero_gap": rmse_stats["type_i_error_at_zero_gap"],
                    "top1_regret_mde_pp": regret_stats["top1_regret_mde_pp"],
                    "top1_power_at_mde": regret_stats["power_at_mde"],
                    "top1_power_mc_se": regret_stats["power_mc_se"],
                    "rmse_permutation_floor": 1.0 / math.factorial(panel_size),
                    "top1_regret_permutation_floor": 1.0 / panel_size,
                    "n_monte_carlo": n_draws,
                    "alpha": ALPHA,
                    "target_power": TARGET_POWER,
                }
            )
    return {
        "schema": "mathematics-prospective-panel-power-v1",
        "seed": seed,
        "n_monte_carlo": n_draws,
        "alpha": ALPHA,
        "target_power": TARGET_POWER,
        "sigma_seed_pp": sigma_seed,
        "library_ids": list(library_ids),
        "permutation_floors": floors,
        "mde_rows": mde_rows,
        "rmse_test": (
            "One-sided Diebold-Mariano test on squared-error differences, "
            "alpha = 0.05, using the normal critical value 1.64485."
        ),
        "top1_rule": (
            "A draw succeeds when the noisy S-seed mean selects the planted best mixture. "
            "This recovery rate is a power calculation, separate from the exact "
            "top-1 permutation floor 1/K."
        ),
        "noise_model": (
            "Independent Gaussian seed noise with standard deviation sigma_seed, "
            "estimated from the released 14B two-seed single-cell utility differences. "
            "The S-seed mean has standard error sigma_seed / sqrt(S)."
        ),
    }
