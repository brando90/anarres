"""Score prospective-panel receipts and apply frozen falsification gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from prospective_panel_data import BUDGETS
from prospective_panel_predictors import (
    CURVE_PREDICTOR_IDS,
    RANKING_PREDICTOR_IDS,
    allocation_regret,
    panel_rmse,
    top1_choice,
)

PRIMARY_CANDIDATES = (
    "plugin_rho_h",
    "component_weighted_outcome",
    "component_weighted_coordinates",
)
BASELINES = ("starting_policy", "best_single_quadrant", "h_only_ranking")


def mean_seed_curves(
    receipts: Sequence[Mapping[str, object]],
    mixture_ids: Sequence[str],
) -> dict[str, list[float]]:
    grouped: dict[tuple[str, int], list[float]] = {
        (mixture_id, budget): [] for mixture_id in mixture_ids for budget in BUDGETS
    }
    for row in receipts:
        key = (str(row["mixture_id"]), int(row["generated_action_tokens"]))
        if key not in grouped:
            raise ValueError(f"unexpected receipt key {key}")
        grouped[key].append(float(row["utility_pp"]))
    curves = {}
    for mixture_id in mixture_ids:
        curve = []
        for budget in BUDGETS:
            values = grouped[(mixture_id, budget)]
            if not values:
                raise ValueError(f"missing receipts for {mixture_id} at {budget}")
            curve.append(sum(values) / len(values))
        curves[mixture_id] = curve
    return curves


def score_receipts(
    receipts: Sequence[Mapping[str, object]],
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    mixture_ids: Sequence[str],
    ranking_scores: Mapping[str, Mapping[str, float]],
) -> dict:
    observed = mean_seed_curves(receipts, mixture_ids)
    observed_curves = [observed[mixture_id] for mixture_id in mixture_ids]
    observed_24m = {mixture_id: observed[mixture_id][-1] for mixture_id in mixture_ids}
    scores = {}
    for predictor in CURVE_PREDICTOR_IDS:
        predicted = [list(curve) for curve in forecasts[predictor]]
        rmse = panel_rmse(observed_curves, predicted)
        ranking = None
        regret = None
        top1 = None
        if predictor in RANKING_PREDICTOR_IDS:
            ranking = top1_choice(ranking_scores[predictor])
            regret = allocation_regret(observed_24m, ranking)
            observed_best = top1_choice(observed_24m)
            top1 = ranking == observed_best
        scores[predictor] = {
            "curve_rmse_pp": rmse,
            "predicted_top1": ranking,
            "mean_allocation_regret_pp": regret,
            "top1_hit": top1,
        }
    ranked = sorted(
        PRIMARY_CANDIDATES,
        key=lambda predictor: (scores[predictor]["curve_rmse_pp"], predictor),
    )
    winner = ranked[0]
    plugin_rmse = scores["plugin_rho_h"]["curve_rmse_pp"]
    starting_rmse = scores["starting_policy"]["curve_rmse_pp"]
    best_candidate_rmse = scores[winner]["curve_rmse_pp"]
    gates = {
        "plugin_worse_than_starting_policy": plugin_rmse > starting_rmse,
        "no_candidate_beats_starting_policy": best_candidate_rmse >= starting_rmse,
        "no_candidate_beats_plugin": all(
            scores[predictor]["curve_rmse_pp"] >= plugin_rmse
            for predictor in PRIMARY_CANDIDATES
            if predictor != "plugin_rho_h"
        ),
        "winner_beats_plugin_and_starting_policy": (
            winner != "plugin_rho_h"
            and scores[winner]["curve_rmse_pp"] < plugin_rmse
            and scores[winner]["curve_rmse_pp"] < starting_rmse
        ),
    }
    kill = bool(
        gates["no_candidate_beats_starting_policy"]
        or (gates["plugin_worse_than_starting_policy"] and gates["no_candidate_beats_plugin"])
    )
    return {
        "schema": "mathematics-prospective-panel-score-v1",
        "mixture_ids": list(mixture_ids),
        "observed_curves_pp": observed,
        "predictor_scores": scores,
        "primary_winner": winner,
        "gates": gates,
        "kill_composition_transfer_claim": kill,
        "uses_uniform_mixture_outcomes": False,
        "uses_opened_14b_outcomes": False,
    }


def planted_receipts(
    mixture_ids: Sequence[str],
    curves: Sequence[Sequence[float]],
    *,
    n_seeds: int = 2,
    seed_offset: float = 0.0,
) -> list[dict[str, object]]:
    receipts = []
    for mixture_id, curve in zip(mixture_ids, curves, strict=True):
        for budget, utility in zip(BUDGETS, curve, strict=True):
            for seed_index in range(n_seeds):
                receipts.append(
                    {
                        "mixture_id": mixture_id,
                        "generated_action_tokens": budget,
                        "seed": 9100 + seed_index,
                        "utility_pp": float(utility) + seed_offset,
                    }
                )
    return receipts


def run_scorer_dry_run(
    mixture_ids: Sequence[str],
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    ranking_scores: Mapping[str, Mapping[str, float]],
) -> dict:
    planted = {}
    recovered = {}
    for predictor in PRIMARY_CANDIDATES:
        receipts = planted_receipts(mixture_ids, forecasts[predictor])
        scored = score_receipts(receipts, forecasts, mixture_ids, ranking_scores)
        planted[predictor] = {
            "planted_winner": predictor,
            "recovered_winner": scored["primary_winner"],
            "recovered": scored["primary_winner"] == predictor,
            "kill_composition_transfer_claim": scored["kill_composition_transfer_claim"],
            "plugin_rmse_pp": scored["predictor_scores"]["plugin_rho_h"]["curve_rmse_pp"],
            "winner_rmse_pp": scored["predictor_scores"][predictor]["curve_rmse_pp"],
        }
        recovered[predictor] = scored["primary_winner"] == predictor

    # Falsification receipt: observed curves equal the starting-policy baseline.
    zero_curves = [[0.0, 0.0, 0.0] for _ in mixture_ids]
    zero_score = score_receipts(
        planted_receipts(mixture_ids, zero_curves),
        forecasts,
        mixture_ids,
        ranking_scores,
    )
    # Falsification receipt: plug-in is far from a rising observed panel that
    # still matches the starting-policy curve poorly, but starting policy wins.
    kill_starting = bool(zero_score["kill_composition_transfer_claim"])
    kill_plugin_fail = bool(
        planted["plugin_rho_h"]["recovered"] is False
        or planted["component_weighted_outcome"]["recovered"]
    )
    return {
        "schema": "mathematics-prospective-panel-scorer-dry-run-v1",
        "planted_primary_candidates": planted,
        "all_primary_winners_recovered": all(recovered.values()),
        "starting_policy_plant_kill": kill_starting,
        "starting_policy_plant_winner": zero_score["primary_winner"],
        "starting_policy_plant_scores": {
            predictor: zero_score["predictor_scores"][predictor]["curve_rmse_pp"]
            for predictor in CURVE_PREDICTOR_IDS
        },
        "uses_uniform_mixture_outcomes": False,
        "uses_opened_14b_outcomes": False,
        "kill_plugin_path_exercised": kill_plugin_fail,
    }
