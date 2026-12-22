"""Score prospective-panel receipts and apply frozen falsification gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from prospective_panel_data import BUDGETS
from prospective_panel_power import clustered_dm_report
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
KILL_GATES = (
    (
        "Kill the composition-transfer claim if no primary candidate beats "
        "the starting-policy baseline on mixture-curve RMSE."
    ),
    "Kill plug-in transfer if plug-in RMSE exceeds starting-policy RMSE.",
    (
        "Treat a candidate as supported only if it beats both plug-in transfer "
        "and the starting-policy baseline on the primary RMSE endpoint."
    ),
)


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


def signed_bias_pred_minus_obs_pp(
    observed: Sequence[Sequence[float]], predicted: Sequence[Sequence[float]]
) -> float:
    values = [
        pred - obs
        for obs_curve, pred_curve in zip(observed, predicted, strict=True)
        for obs, pred in zip(obs_curve, pred_curve, strict=True)
    ]
    return sum(values) / len(values)


def per_budget_mean_error_pred_minus_obs_pp(
    observed: Sequence[Sequence[float]], predicted: Sequence[Sequence[float]]
) -> dict[str, float]:
    errors = {}
    for index, budget in enumerate(BUDGETS):
        diffs = [
            pred_curve[index] - obs_curve[index]
            for obs_curve, pred_curve in zip(observed, predicted, strict=True)
        ]
        errors[str(budget)] = sum(diffs) / len(diffs)
    return errors


def score_receipts(
    receipts: Sequence[Mapping[str, object]],
    forecasts: Mapping[str, Sequence[Sequence[float]]],
    mixture_ids: Sequence[str],
    ranking_scores: Mapping[str, Mapping[str, float]],
) -> dict:
    observed = mean_seed_curves(receipts, mixture_ids)
    observed_curves = [observed[mixture_id] for mixture_id in mixture_ids]
    observed_24m = {mixture_id: observed[mixture_id][-1] for mixture_id in mixture_ids}
    observed_array = np.asarray(observed_curves, dtype=float)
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
            "signed_bias_pred_minus_obs_pp": signed_bias_pred_minus_obs_pp(
                observed_curves, predicted
            ),
            "per_budget_mean_error_pred_minus_obs_pp": per_budget_mean_error_pred_minus_obs_pp(
                observed_curves, predicted
            ),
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
    plugin_killed = bool(plugin_rmse > starting_rmse)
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
        "plugin_killed": plugin_killed,
        "plugin_passes_starting_policy": plugin_rmse < starting_rmse,
    }
    kill = bool(gates["no_candidate_beats_starting_policy"])
    dm_plugin_vs_outcome = clustered_dm_report(
        observed_array,
        np.asarray(forecasts["plugin_rho_h"], dtype=float),
        np.asarray(forecasts["component_weighted_outcome"], dtype=float),
    )
    dm_plugin_vs_starting = clustered_dm_report(
        observed_array,
        np.asarray(forecasts["plugin_rho_h"], dtype=float),
        np.asarray(forecasts["starting_policy"], dtype=float),
    )
    return {
        "schema": "mathematics-prospective-panel-score-v3",
        "mixture_ids": list(mixture_ids),
        "observed_curves_pp": observed,
        "predictor_scores": scores,
        "primary_winner": winner,
        "gates": gates,
        "plugin_killed": plugin_killed,
        "kill_composition_transfer_claim": kill,
        "kill_gates": list(KILL_GATES),
        "clustered_dm": {
            "plugin_rho_h_vs_component_weighted_outcome": dm_plugin_vs_outcome,
            "plugin_rho_h_vs_starting_policy": dm_plugin_vs_starting,
        },
        "secondary_endpoints": {
            "top1_allocation_24m": {
                predictor: scores[predictor]["predicted_top1"]
                for predictor in RANKING_PREDICTOR_IDS
            },
            "mean_allocation_regret_pp": {
                predictor: scores[predictor]["mean_allocation_regret_pp"]
                for predictor in RANKING_PREDICTOR_IDS
            },
            "signed_bias_pred_minus_obs_pp": {
                predictor: scores[predictor]["signed_bias_pred_minus_obs_pp"]
                for predictor in CURVE_PREDICTOR_IDS
            },
            "per_budget_mean_error_pred_minus_obs_pp": {
                predictor: scores[predictor]["per_budget_mean_error_pred_minus_obs_pp"]
                for predictor in CURVE_PREDICTOR_IDS
            },
        },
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
            "plugin_killed": scored["plugin_killed"],
            "plugin_passes_starting_policy": scored["gates"]["plugin_passes_starting_policy"],
            "plugin_rmse_pp": scored["predictor_scores"]["plugin_rho_h"]["curve_rmse_pp"],
            "winner_rmse_pp": scored["predictor_scores"][predictor]["curve_rmse_pp"],
            "signed_bias_pred_minus_obs_pp": scored["predictor_scores"][predictor][
                "signed_bias_pred_minus_obs_pp"
            ],
            "per_budget_mean_error_pred_minus_obs_pp": scored["predictor_scores"][predictor][
                "per_budget_mean_error_pred_minus_obs_pp"
            ],
            "clustered_dm": scored["clustered_dm"],
        }
        recovered[predictor] = scored["primary_winner"] == predictor

    zero_curves = [[0.0, 0.0, 0.0] for _ in mixture_ids]
    zero_score = score_receipts(
        planted_receipts(mixture_ids, zero_curves),
        forecasts,
        mixture_ids,
        ranking_scores,
    )
    plugin_pass = score_receipts(
        planted_receipts(mixture_ids, forecasts["plugin_rho_h"]),
        forecasts,
        mixture_ids,
        ranking_scores,
    )
    # Plant the unshifted outcome-average curves. Plug-in then loses to the
    # starting-policy baseline while the outcome-average candidate wins.
    outcome_curves = [list(curve) for curve in forecasts["component_weighted_outcome"]]
    plugin_fail = score_receipts(
        planted_receipts(mixture_ids, outcome_curves),
        forecasts,
        mixture_ids,
        ranking_scores,
    )
    offset_score = score_receipts(
        planted_receipts(mixture_ids, forecasts["plugin_rho_h"], seed_offset=1.0),
        forecasts,
        mixture_ids,
        ranking_scores,
    )
    return {
        "schema": "mathematics-prospective-panel-scorer-dry-run-v3",
        "planted_primary_candidates": planted,
        "all_primary_winners_recovered": all(recovered.values()),
        "starting_policy_plant_kill": bool(zero_score["kill_composition_transfer_claim"]),
        "starting_policy_plant_winner": zero_score["primary_winner"],
        "starting_policy_plant_scores": {
            predictor: zero_score["predictor_scores"][predictor]["curve_rmse_pp"]
            for predictor in CURVE_PREDICTOR_IDS
        },
        "plugin_pass_scenario": {
            "planted": "plugin_rho_h",
            "plugin_killed": plugin_pass["plugin_killed"],
            "plugin_passes_starting_policy": plugin_pass["gates"]["plugin_passes_starting_policy"],
            "primary_winner": plugin_pass["primary_winner"],
            "plugin_rmse_pp": plugin_pass["predictor_scores"]["plugin_rho_h"]["curve_rmse_pp"],
            "clustered_dm": plugin_pass["clustered_dm"],
        },
        "plugin_fail_scenario": {
            "planted": "component_weighted_outcome",
            "plugin_killed": plugin_fail["plugin_killed"],
            "plugin_worse_than_starting_policy": plugin_fail["gates"][
                "plugin_worse_than_starting_policy"
            ],
            "another_candidate_beats_plugin": not plugin_fail["gates"]["no_candidate_beats_plugin"],
            "primary_winner": plugin_fail["primary_winner"],
            "plugin_rmse_pp": plugin_fail["predictor_scores"]["plugin_rho_h"]["curve_rmse_pp"],
            "outcome_rmse_pp": plugin_fail["predictor_scores"]["component_weighted_outcome"][
                "curve_rmse_pp"
            ],
            "starting_rmse_pp": plugin_fail["predictor_scores"]["starting_policy"]["curve_rmse_pp"],
            "clustered_dm": plugin_fail["clustered_dm"],
        },
        "nonzero_offset_scenario": {
            "planted": "plugin_rho_h",
            "seed_offset_pp": 1.0,
            "plugin_signed_bias_pred_minus_obs_pp": offset_score["predictor_scores"][
                "plugin_rho_h"
            ]["signed_bias_pred_minus_obs_pp"],
            "plugin_per_budget_mean_error_pred_minus_obs_pp": offset_score["predictor_scores"][
                "plugin_rho_h"
            ]["per_budget_mean_error_pred_minus_obs_pp"],
        },
        "uses_uniform_mixture_outcomes": False,
        "uses_opened_14b_outcomes": False,
    }
