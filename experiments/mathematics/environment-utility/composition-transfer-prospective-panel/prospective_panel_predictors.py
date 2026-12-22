"""Frozen through-8B candidate predictors for the prospective mixture panel."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from prospective_panel_data import (
    BUDGET_REFERENCE_TOKENS,
    BUDGETS,
    CELLS,
    FIT_SCALES,
    LeakageError,
    assert_fit_scales,
    coordinates_for_scale,
    fit_scale_two_seed_means,
    load_through_8b_forecast,
    x_scale,
)

PREDICTOR_IDS = (
    "plugin_rho_h",
    "component_weighted_outcome",
    "component_weighted_coordinates",
    "h_only_ranking",
    "starting_policy",
    "best_single_quadrant",
)
CURVE_PREDICTOR_IDS = PREDICTOR_IDS
RANKING_PREDICTOR_IDS = (
    "plugin_rho_h",
    "component_weighted_outcome",
    "component_weighted_coordinates",
    "h_only_ranking",
    "best_single_quadrant",
)


def saturating_budget(tokens: int, reference_tokens: float = BUDGET_REFERENCE_TOKENS) -> float:
    return tokens / (tokens + reference_tokens)


def population_standardizer(values: Iterable[float]) -> dict[str, float]:
    series = list(values)
    mean = sum(series) / len(series)
    variance = sum((value - mean) ** 2 for value in series) / len(series)
    sd = math.sqrt(variance)
    if sd <= 0:
        raise ValueError("standardizer sd must be positive")
    return {"mean": mean, "sd": sd}


def standardize(value: float, stats: Mapping[str, float]) -> float:
    return (value - float(stats["mean"])) / float(stats["sd"])


def frozen_joint_law() -> dict:
    forecast = load_through_8b_forecast()
    return {
        "label": "frozen_through_8b_joint",
        "terms": ["rho", "H"],
        "coefficients": [float(value) for value in forecast["coefficients"]],
        "budget_reference_tokens": float(forecast["budget_reference_tokens"]),
        "standardizers": forecast["standardizers"],
        "x_scale_14b": float(forecast["x_scale_14b"]),
        "fit_scales": list(FIT_SCALES),
        "uses_14b_rl_outcomes": False,
        "uses_uniform_mixture_outcomes": False,
    }


def predict_utility_pp(
    law: Mapping[str, object],
    rho: float,
    coverage: float,
    tokens: int,
    *,
    scale: str = "14b",
) -> float:
    if rho <= 0:
        raise ValueError("rho must be positive")
    coefficients = [float(value) for value in law["coefficients"]]  # type: ignore[arg-type]
    budget = saturating_budget(tokens, float(law["budget_reference_tokens"]))
    standardizers = law["standardizers"]  # type: ignore[assignment]
    terms = list(law["terms"])  # type: ignore[arg-type]
    features = [1.0, x_scale(scale), budget]
    if "rho" in terms:
        features.append(
            budget * standardize(math.log(rho), standardizers["log_joint_signal_density"])
        )
    if "H" in terms:
        features.append(budget * standardize(coverage, standardizers["signal_coverage"]))
    if len(coefficients) != len(features):
        raise ValueError("coefficient count does not match the feature row")
    fraction = sum(coef * feature for coef, feature in zip(coefficients, features, strict=True))
    return 100.0 * fraction


def predict_curve(law: Mapping[str, object], rho: float, coverage: float) -> list[float]:
    return [predict_utility_pp(law, rho, coverage, tokens) for tokens in BUDGETS]


def fit_h_only_law(
    *,
    outcomes: Mapping[tuple[str, str, int], float] | None = None,
    coordinates: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
) -> dict:
    """Fit an H-only through-8B law on 1.7B, 4B, and 8B single-quadrant data."""
    assert_fit_scales(FIT_SCALES)
    observed = dict(outcomes) if outcomes is not None else fit_scale_two_seed_means()
    coords = (
        {scale: dict(coordinates[scale]) for scale in FIT_SCALES}
        if coordinates is not None
        else {scale: coordinates_for_scale(scale) for scale in FIT_SCALES}
    )
    leaked = [key for key in observed if key[0] not in FIT_SCALES]
    if leaked:
        raise LeakageError(
            f"H-only fit outcomes contain forbidden scales: {sorted({k[0] for k in leaked})}"
        )
    standardizers = {
        "signal_coverage": population_standardizer(
            float(coords[scale][cell]["H"]) for scale in FIT_SCALES for cell in CELLS
        )
    }
    rows = []
    targets = []
    for scale in FIT_SCALES:
        for cell in CELLS:
            coverage = float(coords[scale][cell]["H"])
            for budget in BUDGETS:
                key = (scale, cell, budget)
                if key not in observed:
                    raise LeakageError(f"missing fit outcome {key}")
                s_budget = saturating_budget(budget)
                z_h = standardize(coverage, standardizers["signal_coverage"])
                rows.append([1.0, x_scale(scale), s_budget, s_budget * z_h])
                targets.append(float(observed[key]) / 100.0)
    coefficients = np.linalg.lstsq(np.asarray(rows, dtype=float), np.asarray(targets), rcond=None)[
        0
    ]
    return {
        "label": "through_8b_h_only",
        "terms": ["H"],
        "coefficients": [float(value) for value in coefficients],
        "budget_reference_tokens": BUDGET_REFERENCE_TOKENS,
        "standardizers": standardizers,
        "fit_scales": list(FIT_SCALES),
        "uses_14b_rl_outcomes": False,
        "uses_uniform_mixture_outcomes": False,
        "n_fit_points": len(targets),
    }


def component_curves(
    law: Mapping[str, object], component: Mapping[str, Mapping[str, float]]
) -> dict:
    return {
        cell: predict_curve(law, float(component[cell]["rho"]), float(component[cell]["H"]))
        for cell in CELLS
    }


def weighted_curve(weights: Sequence[float], curves: Mapping[str, Sequence[float]]) -> list[float]:
    return [
        sum(float(weights[index]) * float(curves[cell][budget]) for index, cell in enumerate(CELLS))
        for budget in range(len(BUDGETS))
    ]


def weighted_coordinates(
    weights: Sequence[float], component: Mapping[str, Mapping[str, float]]
) -> dict[str, float]:
    return {
        "rho": sum(
            float(weights[index]) * float(component[cell]["rho"])
            for index, cell in enumerate(CELLS)
        ),
        "H": sum(
            float(weights[index]) * float(component[cell]["H"]) for index, cell in enumerate(CELLS)
        ),
    }


def best_single_quadrant(
    law: Mapping[str, object], component: Mapping[str, Mapping[str, float]]
) -> str:
    curves = component_curves(law, component)
    # Rank by 24-million-token predicted utility, then by cell name for ties.
    return sorted(CELLS, key=lambda cell: (-curves[cell][-1], cell))[0]


def forecast_mixture(
    mixture: Mapping[str, object],
    *,
    joint_law: Mapping[str, object],
    h_only_law: Mapping[str, object],
    component: Mapping[str, Mapping[str, float]],
    best_quadrant: str,
) -> dict[str, object]:
    weights = [float(mixture[f"w_{cell}"]) for cell in CELLS]
    rho = float(mixture["rho_mix"])
    coverage = float(mixture["H_mix"])
    plugin = predict_curve(joint_law, rho, coverage)
    components = component_curves(joint_law, component)
    outcome = weighted_curve(weights, components)
    averaged = weighted_coordinates(weights, component)
    coord = predict_curve(joint_law, averaged["rho"], averaged["H"])
    h_only = predict_curve(h_only_law, rho, coverage)
    starting = [0.0, 0.0, 0.0]
    best = list(components[best_quadrant])
    return {
        "plugin_rho_h": plugin,
        "component_weighted_outcome": outcome,
        "component_weighted_coordinates": coord,
        "h_only_ranking": h_only,
        "starting_policy": starting,
        "best_single_quadrant": best,
        "component_weighted_rho": averaged["rho"],
        "component_weighted_H": averaged["H"],
        "h_only_rank_score": coverage,
        "best_single_quadrant_rank_score": float(mixture[f"w_{best_quadrant}"]),
    }


def rmse_pp(observed: Sequence[float], predicted: Sequence[float]) -> float:
    if len(observed) != len(predicted) or not observed:
        raise ValueError("observed and predicted values must be aligned and nonempty")
    squared = sum((o - p) ** 2 for o, p in zip(observed, predicted, strict=True))
    return math.sqrt(squared / len(observed))


def panel_rmse(observed: Sequence[Sequence[float]], predicted: Sequence[Sequence[float]]) -> float:
    flat_obs = [value for curve in observed for value in curve]
    flat_pred = [value for curve in predicted for value in curve]
    return rmse_pp(flat_obs, flat_pred)


def rank_mixtures(scores: Mapping[str, float]) -> list[str]:
    return sorted(scores, key=lambda mixture_id: (-float(scores[mixture_id]), mixture_id))


def top1_choice(scores: Mapping[str, float]) -> str:
    return rank_mixtures(scores)[0]


def allocation_regret(observed_utility: Mapping[str, float], chosen: str) -> float:
    best = max(observed_utility.values())
    return float(best) - float(observed_utility[chosen])
