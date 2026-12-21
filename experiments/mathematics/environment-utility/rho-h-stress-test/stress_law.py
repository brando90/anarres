"""Ordinary-least-squares (rho, H) law, scoring metrics, and prediction helpers."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from stress_data import (
    BUDGET_REFERENCE_TOKENS,
    BUDGETS,
    CELLS,
    LeakageError,
    all_coordinates,
    assert_fit_partition,
    observed_two_seed_means,
    x_scale,
)


def saturating_budget(tokens: int, reference_tokens: float = BUDGET_REFERENCE_TOKENS) -> float:
    return tokens / (tokens + reference_tokens)


def population_standardizer(values: Iterable[float]) -> dict[str, float]:
    series = list(values)
    if len(series) < 2:
        raise ValueError("standardizer needs at least two fit coordinates")
    mean = sum(series) / len(series)
    variance = sum((value - mean) ** 2 for value in series) / len(series)
    sd = math.sqrt(variance)
    if sd <= 0:
        raise ValueError("standardizer sd must be positive")
    return {"mean": mean, "sd": sd}


def standardize(value: float, stats: Mapping[str, float]) -> float:
    return (value - float(stats["mean"])) / float(stats["sd"])


def predict_utility_pp(
    law: Mapping[str, object],
    scale: str,
    rho: float,
    coverage: float,
    tokens: int,
) -> float:
    if rho <= 0:
        raise ValueError("rho must be positive")
    coefficients = [float(value) for value in law["coefficients"]]  # type: ignore[arg-type]
    features = feature_row(law, scale, rho, coverage, tokens)
    if len(coefficients) != len(features):
        raise ValueError("coefficient count does not match the feature row")
    fraction = sum(coef * feature for coef, feature in zip(coefficients, features, strict=True))
    return 100.0 * fraction


def feature_row(
    law: Mapping[str, object],
    scale: str,
    rho: float,
    coverage: float,
    tokens: int,
) -> list[float]:
    terms = list(law["terms"])  # type: ignore[arg-type]
    budget = saturating_budget(tokens, float(law["budget_reference_tokens"]))
    standardizers = law["standardizers"]  # type: ignore[assignment]
    values = {
        "intercept": 1.0,
        "x_scale": x_scale(scale),
        "saturating_budget": budget,
    }
    if "rho" in terms:
        values["saturating_budget_x_log_rho"] = budget * standardize(
            math.log(rho), standardizers["log_joint_signal_density"]
        )
    if "H" in terms:
        values["saturating_budget_x_H"] = budget * standardize(
            coverage, standardizers["signal_coverage"]
        )
    return [values[term] for term in TERM_ORDER if term in values]


TERM_ORDER = (
    "intercept",
    "x_scale",
    "saturating_budget",
    "saturating_budget_x_log_rho",
    "saturating_budget_x_H",
)


def frozen_law_from_forecast(forecast: Mapping[str, object]) -> dict:
    return {
        "label": "frozen_through_8b",
        "terms": ["rho", "H"],
        "coefficients": [float(value) for value in forecast["coefficients"]],  # type: ignore[index]
        "budget_reference_tokens": float(forecast["budget_reference_tokens"]),
        "standardizers": forecast["standardizers"],
        "fit_scales": ["1p7", "4b", "8b"],
        "fit_cells": list(CELLS),
        "uses_14b_rl_outcomes": False,
    }


def _design_terms(use_rho: bool, use_h: bool) -> list[str]:
    terms = ["rho"] if use_rho else []
    if use_h:
        terms.append("H")
    return terms


def fit_law(
    fit_scales: Sequence[str],
    fit_cells: Sequence[str],
    *,
    use_rho: bool = True,
    use_h: bool = True,
    allowed_scales: Sequence[str] | None = None,
    forbidden_scales: Sequence[str] = ("14b",),
    coordinates: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
    outcomes: Mapping[tuple[str, str, int], float] | None = None,
) -> dict:
    """Fit the declared law on the requested scales and quadrants only."""
    assert_fit_partition(
        fit_scales,
        fit_cells,
        allowed_scales=tuple(allowed_scales) if allowed_scales is not None else None,
        forbidden_scales=tuple(forbidden_scales),
    )
    coords = dict(coordinates) if coordinates is not None else all_coordinates()
    observed = dict(outcomes) if outcomes is not None else observed_two_seed_means()
    fit_keys = [(scale, cell) for scale in fit_scales for cell in fit_cells]
    standardizers: dict[str, dict[str, float]] = {}
    if use_rho:
        standardizers["log_joint_signal_density"] = population_standardizer(
            math.log(float(coords[(scale, cell)]["rho"])) for scale, cell in fit_keys
        )
    if use_h:
        standardizers["signal_coverage"] = population_standardizer(
            float(coords[(scale, cell)]["H"]) for scale, cell in fit_keys
        )
    terms = _design_terms(use_rho, use_h)
    skeleton = {
        "terms": terms,
        "budget_reference_tokens": BUDGET_REFERENCE_TOKENS,
        "standardizers": standardizers,
    }
    rows = []
    targets = []
    for scale, cell in fit_keys:
        rho = float(coords[(scale, cell)]["rho"])
        coverage = float(coords[(scale, cell)]["H"])
        for budget in BUDGETS:
            key = (scale, cell, budget)
            if key not in observed:
                raise LeakageError(f"missing fit outcome {key}")
            rows.append(feature_row(skeleton, scale, rho, coverage, budget))
            targets.append(float(observed[key]) / 100.0)
    coefficients = np.linalg.lstsq(np.asarray(rows, dtype=float), np.asarray(targets), rcond=None)[
        0
    ]
    return {
        "label": "compact_record_ols",
        "terms": terms,
        "coefficients": [float(value) for value in coefficients],
        "budget_reference_tokens": BUDGET_REFERENCE_TOKENS,
        "standardizers": standardizers,
        "fit_scales": list(fit_scales),
        "fit_cells": list(fit_cells),
        "n_fit_points": len(targets),
        "uses_14b_rl_outcomes": "14b" in set(fit_scales),
        "feature_names": [
            name
            for name in TERM_ORDER
            if name
            in {
                "intercept",
                "x_scale",
                "saturating_budget",
                *(["saturating_budget_x_log_rho"] if use_rho else []),
                *(["saturating_budget_x_H"] if use_h else []),
            }
        ],
    }


def predict_panel(
    law: Mapping[str, object],
    scale: str,
    cells: Sequence[str],
    coordinates: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
) -> dict[tuple[str, int], float]:
    coords = coordinates if coordinates is not None else all_coordinates()
    predictions = {}
    for cell in cells:
        rho = float(coords[(scale, cell)]["rho"])
        coverage = float(coords[(scale, cell)]["H"])
        for budget in BUDGETS:
            predictions[(cell, budget)] = predict_utility_pp(law, scale, rho, coverage, budget)
    return predictions


def rmse_pp(observed: Sequence[float], predicted: Sequence[float]) -> float:
    if len(observed) != len(predicted) or not observed:
        raise ValueError("observed and predicted values must be aligned and nonempty")
    squared = sum((o - p) ** 2 for o, p in zip(observed, predicted, strict=True))
    return math.sqrt(squared / len(observed))


def mae_pp(observed: Sequence[float], predicted: Sequence[float]) -> float:
    return sum(abs(o - p) for o, p in zip(observed, predicted, strict=True)) / len(observed)


def score_predictions(
    scale: str,
    cells: Sequence[str],
    predictions: Mapping[tuple[str, int], float],
    outcomes: Mapping[tuple[str, str, int], float] | None = None,
) -> dict:
    observed_map = outcomes if outcomes is not None else observed_two_seed_means()
    observed = []
    predicted = []
    points = []
    for cell in cells:
        for budget in BUDGETS:
            obs = float(observed_map[(scale, cell, budget)])
            pred = float(predictions[(cell, budget)])
            observed.append(obs)
            predicted.append(pred)
            points.append(
                {
                    "scale": scale,
                    "cell": cell,
                    "generated_action_tokens": budget,
                    "observed_utility_pp": obs,
                    "predicted_utility_pp": pred,
                }
            )
    ranking = ranking_and_regret(points, cells)
    return {
        "scale": scale,
        "cells": list(cells),
        "n_points": len(points),
        "curve_rmse_pp": rmse_pp(observed, predicted),
        "curve_mae_pp": mae_pp(observed, predicted),
        **ranking,
        "points": points,
    }


def ranking_and_regret(points: Sequence[Mapping[str, object]], cells: Sequence[str]) -> dict:
    by_budget: dict[int, list[Mapping[str, object]]] = defaultdict(list)
    for row in points:
        by_budget[int(row["generated_action_tokens"])].append(row)
    decisions = []
    regrets = []
    wins = 0
    pairwise_hits = 0
    pairwise_total = 0
    cell_list = list(cells)
    ranked = len(cell_list) >= 2
    tied_panel = False
    for budget in BUDGETS:
        rows = by_budget[budget]
        observed = {str(row["cell"]): float(row["observed_utility_pp"]) for row in rows}
        predicted = {str(row["cell"]): float(row["predicted_utility_pp"]) for row in rows}
        if not ranked:
            decisions.append(
                {
                    "generated_action_tokens": budget,
                    "observed_best": max(cell_list, key=lambda cell: (observed[cell], cell)),
                    "predicted_best": None,
                    "allocation_regret_pp": None,
                }
            )
            continue
        observed_order = sorted(cell_list, key=lambda cell: (-observed[cell], cell))
        predicted_values = [predicted[cell] for cell in cell_list]
        if max(predicted_values) - min(predicted_values) <= 1e-15:
            decisions.append(
                {
                    "generated_action_tokens": budget,
                    "observed_best": observed_order[0],
                    "predicted_best": None,
                    "allocation_regret_pp": None,
                    "tie": True,
                }
            )
            tied_panel = True
            continue
        predicted_order = sorted(cell_list, key=lambda cell: (-predicted[cell], cell))
        observed_best = observed_order[0]
        predicted_best = predicted_order[0]
        regret = observed[observed_best] - observed[predicted_best]
        regrets.append(regret)
        wins += int(predicted_best == observed_best)
        for index, left in enumerate(cell_list):
            for right in cell_list[index + 1 :]:
                obs_delta = observed[left] - observed[right]
                pred_delta = predicted[left] - predicted[right]
                if obs_delta == 0:
                    continue
                pairwise_total += 1
                pairwise_hits += int(np.sign(obs_delta) == np.sign(pred_delta))
        decisions.append(
            {
                "generated_action_tokens": budget,
                "observed_best": observed_best,
                "predicted_best": predicted_best,
                "observed_order": observed_order,
                "predicted_order": predicted_order,
                "allocation_regret_pp": regret,
            }
        )
    if (not ranked) or tied_panel or len(regrets) != len(BUDGETS):
        return {
            "mean_allocation_regret_pp": None,
            "max_allocation_regret_pp": None,
            "predicted_best_wins": None,
            "predicted_best_trials": len(BUDGETS),
            "pairwise_rank_accuracy": None,
            "top1_accuracy": None,
            "per_budget_decisions": decisions,
        }
    return {
        "mean_allocation_regret_pp": float(sum(regrets) / len(regrets)),
        "max_allocation_regret_pp": float(max(regrets)),
        "predicted_best_wins": wins,
        "predicted_best_trials": len(BUDGETS),
        "pairwise_rank_accuracy": (pairwise_hits / pairwise_total) if pairwise_total else None,
        "top1_accuracy": wins / len(BUDGETS),
        "per_budget_decisions": decisions,
    }


def constant_predictions(
    scale: str, cells: Sequence[str], value_pp: float
) -> dict[tuple[str, int], float]:
    return {(cell, budget): value_pp for cell in cells for budget in BUDGETS}


def always_hl_predictions(cells: Sequence[str]) -> dict[tuple[str, int], float]:
    """Rank HL first at every budget. Other cells receive a strictly lower score."""
    return {(cell, budget): (1.0 if cell == "HL" else 0.0) for cell in cells for budget in BUDGETS}


def scale_mean_predictions(
    fit_scales: Sequence[str],
    fit_cells: Sequence[str],
    held_out_scale: str,
    held_out_cells: Sequence[str],
    outcomes: Mapping[tuple[str, str, int], float] | None = None,
) -> dict[tuple[str, int], float]:
    observed = outcomes if outcomes is not None else observed_two_seed_means()
    predictions = {}
    for budget in BUDGETS:
        values = [
            float(observed[(scale, cell, budget)]) for scale in fit_scales for cell in fit_cells
        ]
        mean_value = sum(values) / len(values)
        for cell in held_out_cells:
            predictions[(cell, budget)] = mean_value
    return predictions
