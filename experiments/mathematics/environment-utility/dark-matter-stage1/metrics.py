"""Held-out comparison metrics on the released 14B utility grid."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from data import BUDGETS, CELLS


def rmse_pp(observed: list[float], predicted: list[float]) -> float:
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((obs - pred) ** 2)))


def mae_pp(observed: list[float], predicted: list[float]) -> float:
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(obs - pred)))


def ranking_and_regret(points: list[dict]) -> dict:
    """Score candidate ranking and allocation regret at each generated-token budget.

    Allocation regret is the observed utility of the best cell minus the observed
    utility of the predicted-best cell, in percentage points.
    """
    by_budget: dict[int, list[dict]] = defaultdict(list)
    for row in points:
        by_budget[int(row["generated_action_tokens"])].append(row)
    decisions = []
    pairwise_hits = 0
    pairwise_total = 0
    regrets = []
    wins = 0
    for budget in BUDGETS:
        rows = by_budget[budget]
        observed = {row["cell"]: row["observed_utility_pp"] for row in rows}
        predicted = {row["cell"]: row["predicted_utility_pp"] for row in rows}
        observed_order = sorted(CELLS, key=lambda cell: (-observed[cell], cell))
        predicted_order = sorted(CELLS, key=lambda cell: (-predicted[cell], cell))
        observed_best = observed_order[0]
        predicted_best = predicted_order[0]
        regret = observed[observed_best] - observed[predicted_best]
        regrets.append(regret)
        wins += int(predicted_best == observed_best)
        for i, left in enumerate(CELLS):
            for right in CELLS[i + 1 :]:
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
    return {
        "mean_allocation_regret_pp": float(np.mean(regrets)),
        "max_allocation_regret_pp": float(np.max(regrets)),
        "predicted_best_wins": wins,
        "predicted_best_trials": len(BUDGETS),
        "pairwise_rank_accuracy": (pairwise_hits / pairwise_total) if pairwise_total else float("nan"),
        "per_budget_decisions": decisions,
    }


def score_curve(points: list[dict]) -> dict:
    observed = [row["observed_utility_pp"] for row in points]
    predicted = [row["predicted_utility_pp"] for row in points]
    ranking = ranking_and_regret(points)
    return {
        "n_points": len(points),
        "curve_rmse_pp": rmse_pp(observed, predicted),
        "curve_mae_pp": mae_pp(observed, predicted),
        **ranking,
    }
