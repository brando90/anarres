#!/usr/bin/env python3
"""CPU-only composition-transfer diagnostic on the released 14B uniform mixture."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from data import (
    BUDGETS,
    CELLS,
    DIAGNOSTIC_ROOT,
    PI0_14B,
    STUDY_ROOT,
    coordinates_for_scale,
    fit_scale_coordinates,
    load_protocol,
    load_released_uniform_forecast,
    load_through_8b_forecast,
    load_uniform_audit,
    load_uniform_stress_test,
    mixture_coordinates,
    observed_14b_cell_curves,
    observed_8b_mean_curve,
    observed_uniform_curve,
    released_uniform_forecast_curve,
    trajectory_inventory,
)
from predictor import (
    arithmetic_mean,
    coefficient_of_variation,
    geometric_mean,
    harmonic_mean,
    mean_curves,
    population_standardizer,
    predict_curve,
    score_curve,
)

RESULTS = DIAGNOSTIC_ROOT / "results"
REFERENCE_BASELINE_RULES = ("eight_b_unweighted_mean", "fourteen_b_starting_policy")
LAW_BASED_RULES = (
    "plug_in_mixture",
    "mean_component_predictions",
    "arithmetic_mean_coordinates",
    "geometric_mean_coordinates",
    "harmonic_mean_coordinates",
    "min_dominated_coordinates",
    "cv_penalized_mixture",
)


def results_dir(path: Path | None = None) -> Path:
    return RESULTS if path is None else path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def utility_to_pass_at_1(utility_pp: float) -> float:
    return PI0_14B + utility_pp / 100.0


def coordinate_aggregates(component: dict[str, dict[str, float]], mixture: dict[str, float]) -> dict:
    rhos = [component[cell]["rho"] for cell in CELLS]
    coverages = [component[cell]["H"] for cell in CELLS]
    cv_rho = coefficient_of_variation(rhos)
    cv_h = coefficient_of_variation(coverages)
    return {
        "component": component,
        "mixture": mixture,
        "arithmetic_mean": {"rho": arithmetic_mean(rhos), "H": arithmetic_mean(coverages)},
        "geometric_mean": {"rho": geometric_mean(rhos), "H": geometric_mean(coverages)},
        "harmonic_mean": {"rho": harmonic_mean(rhos), "H": harmonic_mean(coverages)},
        "min_dominated": {"rho": min(rhos), "H": min(coverages)},
        "cv_penalized_mixture": {
            "rho": mixture["rho"] / (1.0 + cv_rho),
            "H": mixture["H"] / (1.0 + cv_h),
            "cv_rho": cv_rho,
            "cv_H": cv_h,
        },
    }


def aggregation_predictions(law: dict, aggregates: dict) -> dict[str, list[float]]:
    component_curves = [
        predict_curve(law, aggregates["component"][cell]["rho"], aggregates["component"][cell]["H"])
        for cell in CELLS
    ]
    return {
        "plug_in_mixture": predict_curve(law, aggregates["mixture"]["rho"], aggregates["mixture"]["H"]),
        "mean_component_predictions": mean_curves(component_curves),
        "arithmetic_mean_coordinates": predict_curve(
            law,
            aggregates["arithmetic_mean"]["rho"],
            aggregates["arithmetic_mean"]["H"],
        ),
        "geometric_mean_coordinates": predict_curve(
            law,
            aggregates["geometric_mean"]["rho"],
            aggregates["geometric_mean"]["H"],
        ),
        "harmonic_mean_coordinates": predict_curve(
            law,
            aggregates["harmonic_mean"]["rho"],
            aggregates["harmonic_mean"]["H"],
        ),
        "min_dominated_coordinates": predict_curve(
            law,
            aggregates["min_dominated"]["rho"],
            aggregates["min_dominated"]["H"],
        ),
        "cv_penalized_mixture": predict_curve(
            law,
            aggregates["cv_penalized_mixture"]["rho"],
            aggregates["cv_penalized_mixture"]["H"],
        ),
        "component_predictions": {
            cell: predict_curve(
                law,
                aggregates["component"][cell]["rho"],
                aggregates["component"][cell]["H"],
            )
            for cell in CELLS
        },
    }


def freeze_predictions(output_dir: Path | None = None) -> dict:
    """Write aggregation forecasts from frozen laws and pre-RL measurements only."""
    protocol = load_protocol()
    released_law = load_released_uniform_forecast()
    through_8b_law = load_through_8b_forecast()
    fit_coordinates = fit_scale_coordinates()
    reconstructed = {
        "log_joint_signal_density": population_standardizer(
            math.log(float(row["rho"])) for row in fit_coordinates
        ),
        "signal_coverage": population_standardizer(float(row["H"]) for row in fit_coordinates),
    }
    released_std = through_8b_law["standardizers"]
    for key in ("log_joint_signal_density", "signal_coverage"):
        for field in ("mean", "sd"):
            delta = abs(reconstructed[key][field] - float(released_std[key][field]))
            if delta > 1e-12:
                raise AssertionError(f"through-8B standardizer {key}.{field} drifted by {delta}")

    component = coordinates_for_scale("14b")
    mixture = mixture_coordinates()
    aggregates = coordinate_aggregates(component, mixture)
    released_predictions = aggregation_predictions(released_law, aggregates)
    through_8b_predictions = aggregation_predictions(through_8b_law, aggregates)
    payload = {
        "schema": "mathematics-composition-transfer-frozen-predictions-v1",
        "uses_uniform_mixture_outcomes": False,
        "aggregation_uses_only_starting_policy_probes": True,
        "through_8b_law_fit_scales": sorted({str(row["scale"]) for row in fit_coordinates}),
        "through_8b_standardizers_reconstructed_from_fit_scales": reconstructed,
        "coordinates": aggregates,
        "released_four_scale_law": {
            "source": "results/independent_candidate/uniform_14b_forecast.json",
            "fit_outcomes": "1.7B, 4B, 8B, and 14B single-cell RL outcomes",
            "uses_14b_single_cell_outcomes": True,
            "uses_14b_mixture_outcomes": False,
            "leakage_scope": "zero-leakage with respect to 14B mixture outcomes only",
            "predictions": released_predictions,
        },
        "through_8b_law": {
            "source": "results/prospective/14b_final_frozen_forecast.json",
            "fit_outcomes": "1.7B, 4B, and 8B single-cell RL outcomes only",
            "uses_14b_single_cell_outcomes": False,
            "uses_14b_mixture_outcomes": False,
            "leakage_scope": "strict zero-14B-outcome panel",
            "predictions": through_8b_predictions,
        },
        "protocol_rule_ids": [rule["id"] for rule in protocol["aggregation_rules"]],
    }
    write_json(results_dir(output_dir) / "frozen_predictions.json", payload)
    return payload


def decompose_error(observed: list[float], predicted: list[float]) -> dict:
    cell_curves = observed_14b_cell_curves()
    mean_curve = mean_curves([cell_curves[cell] for cell in CELLS])
    best_curve = [max(cell_curves[cell][index] for cell in CELLS) for index in range(len(BUDGETS))]
    worst_curve = [min(cell_curves[cell][index] for cell in CELLS) for index in range(len(BUDGETS))]
    stress = load_uniform_stress_test()
    audit = load_uniform_audit()
    budgets = []
    for index, budget in enumerate(BUDGETS):
        row = stress[index]
        budgets.append(
            {
                "generated_action_tokens": budget,
                "observed_utility_pp": observed[index],
                "predicted_utility_pp": predicted[index],
                "observed_pass_at_1": utility_to_pass_at_1(observed[index]),
                "predicted_pass_at_1": utility_to_pass_at_1(predicted[index]),
                "error_observed_minus_predicted_pp": observed[index] - predicted[index],
                "unweighted_mean_14b_cells_pp": mean_curve[index],
                "best_14b_cell_pp": best_curve[index],
                "worst_14b_cell_pp": worst_curve[index],
                "uniform_minus_unweighted_mean_pp": observed[index] - mean_curve[index],
                "uniform_minus_best_cell_pp": observed[index] - best_curve[index],
                "uniform_minus_worst_cell_pp": observed[index] - worst_curve[index],
                "seed9001_uniform_minus_HL_pp": float(row["seed9001_uniform_minus_HL_pp"]),
                "seed9002_uniform_minus_HL_pp": float(row["seed9002_uniform_minus_HL_pp"]),
                "HL_observed_utility_pp": float(row["HL_observed_utility_pp"]),
            }
        )
    plugin_score = score_curve(observed, predicted)
    return {
        "schema": "mathematics-composition-transfer-error-decomposition-v1",
        "starting_policy_pass_at_1": PI0_14B,
        "plugin_score": plugin_score,
        "observed_budget_delta_24m_minus_8m_pp": observed[-1] - observed[0],
        "predicted_budget_delta_24m_minus_8m_pp": predicted[-1] - predicted[0],
        "oracle_reference_curves": {
            "unweighted_mean_14b_cells": score_curve(observed, mean_curve),
            "best_14b_cell": score_curve(observed, best_curve),
            "worst_14b_cell": score_curve(observed, worst_curve),
        },
        "released_uniform_minus_pure_average": [
            item
            for item in audit["paired_comparisons"]
            if item["contrast"] == "UNIFORM_minus_pure_average"
        ],
        "budgets": budgets,
        "seed_level_note": (
            "The compact release records two-seed mean uniform utilities at the three "
            "token budgets and seed-level UNIFORM minus HL contrasts. Seed-level uniform "
            "pass@1 at those token budgets is not a released table entry."
        ),
    }


def decompose_component_mean_gap(law: dict, aggregates: dict) -> dict:
    """Split plug-in minus mean-component gap into H and log(rho) terms.

    The frozen law is linear in standardized log(rho) and H, so the mean of
    component predictions equals f(geometric-mean rho, arithmetic-mean H).
    """
    mixture = aggregates["mixture"]
    geometric_rho = aggregates["geometric_mean"]["rho"]
    arithmetic_h = aggregates["arithmetic_mean"]["H"]
    plugin = predict_curve(law, mixture["rho"], mixture["H"])
    component_mean = [
        sum(
            predict_curve(law, aggregates["component"][cell]["rho"], aggregates["component"][cell]["H"])[
                index
            ]
            for cell in CELLS
        )
        / 4.0
        for index in range(len(BUDGETS))
    ]
    at_geometric_rho_arithmetic_h = predict_curve(law, geometric_rho, arithmetic_h)
    at_mixture_rho_arithmetic_h = predict_curve(law, mixture["rho"], arithmetic_h)
    identity_delta = max(
        abs(left - right) for left, right in zip(component_mean, at_geometric_rho_arithmetic_h)
    )
    if identity_delta > 1e-12:
        raise AssertionError(f"component-mean identity drifted by {identity_delta}")
    h_gap = [plugin[index] - at_mixture_rho_arithmetic_h[index] for index in range(len(BUDGETS))]
    log_rho_gap = [
        at_mixture_rho_arithmetic_h[index] - at_geometric_rho_arithmetic_h[index]
        for index in range(len(BUDGETS))
    ]
    total_gap = [plugin[index] - component_mean[index] for index in range(len(BUDGETS))]
    reconstruction = [h_gap[index] + log_rho_gap[index] for index in range(len(BUDGETS))]
    reconstruction_delta = max(abs(left - right) for left, right in zip(total_gap, reconstruction))
    if reconstruction_delta > 1e-12:
        raise AssertionError(f"gap decomposition drifted by {reconstruction_delta}")
    return {
        "identity": "mean_component_predictions == f(geometric_mean_rho, arithmetic_mean_H)",
        "geometric_mean_rho": geometric_rho,
        "arithmetic_mean_H": arithmetic_h,
        "measured_mixture_rho": mixture["rho"],
        "measured_mixture_H": mixture["H"],
        "plugin_minus_component_mean_pp": total_gap,
        "coverage_gap_mixture_H_minus_arithmetic_mean_H_pp": h_gap,
        "log_rho_gap_mixture_rho_minus_geometric_mean_rho_pp": log_rho_gap,
        "component_mean_equals_f_geometric_rho_arithmetic_H": at_geometric_rho_arithmetic_h,
    }


def curves_match(left: list[float], right: list[float], tolerance: float = 1e-12) -> bool:
    return len(left) == len(right) and all(
        abs(a - b) <= tolerance for a, b in zip(left, right)
    )


def min_dominated_equals_ll_component(frozen: dict) -> bool:
    return all(
        curves_match(
            frozen[panel]["predictions"]["min_dominated_coordinates"],
            frozen[panel]["predictions"]["component_predictions"]["LL"],
        )
        for panel in ("released_four_scale_law", "through_8b_law")
    )


def through_8b_claim(best_law_rmse: float, starting_policy_rmse: float) -> str:
    baseline = f"{starting_policy_rmse:.2f} pp RMSE"
    if best_law_rmse > starting_policy_rmse:
        return (
            "The strict through-8B law does not beat the 14B starting-policy baseline "
            f"({baseline})."
        )
    if best_law_rmse < starting_policy_rmse:
        return (
            "The strict through-8B law has lower RMSE than the 14B starting-policy baseline "
            f"({baseline})."
        )
    return (
        "The strict through-8B law ties the 14B starting-policy baseline "
        f"({baseline})."
    )


def score_panel(
    observed: list[float],
    predictions: dict[str, list[float]],
    extra: dict[str, list[float]],
) -> dict:
    scored = {}
    for rule_id, curve in {**predictions, **extra}.items():
        if rule_id == "component_predictions":
            continue
        scored[rule_id] = score_curve(observed, curve)
    ranking = sorted(scored, key=lambda rule_id: (scored[rule_id]["rmse_pp"], rule_id))
    return {"scores": scored, "rmse_ranking": ranking}


def comparison_rows(panel_name: str, panel: dict) -> list[dict]:
    rows = []
    for rule_id in panel["rmse_ranking"]:
        score = panel["scores"][rule_id]
        rows.append(
            {
                "panel": panel_name,
                "rule": rule_id,
                "rmse_pp": f"{score['rmse_pp']:.12f}",
                "signed_bias_pp": f"{score['signed_bias_pp']:.12f}",
                "mae_pp": f"{score['mae_pp']:.12f}",
                "shape_rmse_pp": f"{score['shape_rmse_pp']:.12f}",
                "pred_8m_pp": f"{score['predicted_utility_pp'][0]:.12f}",
                "pred_16m_pp": f"{score['predicted_utility_pp'][1]:.12f}",
                "pred_24m_pp": f"{score['predicted_utility_pp'][2]:.12f}",
                "err_8m_pp": f"{score['per_budget_error_observed_minus_predicted_pp'][0]:.12f}",
                "err_16m_pp": f"{score['per_budget_error_observed_minus_predicted_pp'][1]:.12f}",
                "err_24m_pp": f"{score['per_budget_error_observed_minus_predicted_pp'][2]:.12f}",
            }
        )
    return rows


def run(output_dir: Path | None = None) -> dict:
    destination = results_dir(output_dir)
    frozen = freeze_predictions(destination)
    observed = observed_uniform_curve()
    released_forecast = released_uniform_forecast_curve()
    plugin = frozen["released_four_scale_law"]["predictions"]["plug_in_mixture"]
    if plugin != released_forecast:
        max_delta = max(abs(a - b) for a, b in zip(plugin, released_forecast))
        if max_delta > 1e-12:
            raise AssertionError(f"released plug-in forecast drifted by {max_delta}")

    decomposition = decompose_error(observed, plugin)
    extra = {
        "eight_b_unweighted_mean": observed_8b_mean_curve(),
        "fourteen_b_starting_policy": [0.0, 0.0, 0.0],
    }
    released_panel = score_panel(
        observed,
        frozen["released_four_scale_law"]["predictions"],
        extra,
    )
    through_8b_panel = score_panel(
        observed,
        frozen["through_8b_law"]["predictions"],
        extra,
    )
    released_rmse = released_panel["scores"]["plug_in_mixture"]["rmse_pp"]
    audit_rmse = next(
        item["rmse_pp"]
        for item in load_uniform_audit()["prespecified_model_transfer_to_uniform"]
        if item["model"] == "joint_signal_density_coverage"
    )
    if abs(released_rmse - audit_rmse) > 1e-12:
        raise AssertionError("released 5.58 pp RMSE was not reproduced")

    inventory = trajectory_inventory()
    if inventory["n_single_cell_trajectories"] != 32:
        raise AssertionError("expected 32 released single-cell trajectories")

    released_gap = decompose_component_mean_gap(
        load_released_uniform_forecast(),
        frozen["coordinates"],
    )
    through_8b_gap = decompose_component_mean_gap(
        load_through_8b_forecast(),
        frozen["coordinates"],
    )
    comparison = {
        "schema": "mathematics-composition-transfer-aggregation-comparison-v1",
        "evidence_tier": "exploratory_retrospective",
        "observed_uniform_utility_pp": observed,
        "released_four_scale_law": released_panel,
        "through_8b_law": through_8b_panel,
        "component_mean_gap_released_law": released_gap,
        "component_mean_gap_through_8b_law": through_8b_gap,
        "min_dominated_equals_ll_component": min_dominated_equals_ll_component(frozen),
    }
    starting_policy_rmse = released_panel["scores"]["fourteen_b_starting_policy"]["rmse_pp"]
    through_8b_plugin_rmse = through_8b_panel["scores"]["plug_in_mixture"]["rmse_pp"]
    through_8b_best_law_rule = min(
        LAW_BASED_RULES,
        key=lambda rule_id: (through_8b_panel["scores"][rule_id]["rmse_pp"], rule_id),
    )
    through_8b_best_law_rmse = through_8b_panel["scores"][through_8b_best_law_rule]["rmse_pp"]
    summary = {
        "schema": "mathematics-composition-transfer-diagnostic-summary-v1",
        "evidence_tier": "exploratory_retrospective",
        "released_plugin_rmse_pp": released_rmse,
        "released_plugin_rmse_pp_rounded": round(released_rmse, 2),
        "released_plugin_signed_bias_pp": released_panel["scores"]["plug_in_mixture"]["signed_bias_pp"],
        "mean_component_rmse_pp": released_panel["scores"]["mean_component_predictions"]["rmse_pp"],
        "starting_policy_rmse_pp": starting_policy_rmse,
        "through_8b_plugin_rmse_pp": through_8b_plugin_rmse,
        "through_8b_best_law_rule": through_8b_best_law_rule,
        "through_8b_best_law_rule_rmse_pp": through_8b_best_law_rmse,
        "lowest_rmse_released_law_rule": released_panel["rmse_ranking"][0],
        "lowest_rmse_through_8b_rule": through_8b_panel["rmse_ranking"][0],
        "n_single_cell_trajectories": inventory["n_single_cell_trajectories"],
        "study_root": str(STUDY_ROOT.relative_to(STUDY_ROOT.parents[2])),
        "claim": (
            "On the opened 14B uniform mixture, the released four-scale plug-in (rho, H) "
            "forecast under-predicts a rising utility curve. The two-seed mean mixture "
            "utility sits above the unweighted mean of the four single-cell curves, with "
            "budget-level uncertainty. Mean of component predictions has lower RMSE than "
            "plug-in mixture coordinates on the released four-scale law. "
            f"{through_8b_claim(through_8b_best_law_rmse, starting_policy_rmse)} "
            "Rule rankings on this one 3-point, "
            "2-seed curve are descriptive only. A later composition-transfer claim needs "
            "a new frozen multi-mixture panel."
        ),
    }

    write_json(destination / "trajectory_inventory.json", inventory)
    write_json(destination / "error_decomposition.json", decomposition)
    write_json(destination / "aggregation_comparison.json", comparison)
    write_json(destination / "diagnostic_summary.json", summary)
    write_csv(
        destination / "error_decomposition.csv",
        [
            "generated_action_tokens",
            "observed_utility_pp",
            "predicted_utility_pp",
            "observed_pass_at_1",
            "predicted_pass_at_1",
            "error_observed_minus_predicted_pp",
            "unweighted_mean_14b_cells_pp",
            "best_14b_cell_pp",
            "worst_14b_cell_pp",
            "uniform_minus_unweighted_mean_pp",
            "uniform_minus_best_cell_pp",
            "uniform_minus_worst_cell_pp",
            "seed9001_uniform_minus_HL_pp",
            "seed9002_uniform_minus_HL_pp",
        ],
        [
            {key: row[key] for key in (
                "generated_action_tokens",
                "observed_utility_pp",
                "predicted_utility_pp",
                "observed_pass_at_1",
                "predicted_pass_at_1",
                "error_observed_minus_predicted_pp",
                "unweighted_mean_14b_cells_pp",
                "best_14b_cell_pp",
                "worst_14b_cell_pp",
                "uniform_minus_unweighted_mean_pp",
                "uniform_minus_best_cell_pp",
                "uniform_minus_worst_cell_pp",
                "seed9001_uniform_minus_HL_pp",
                "seed9002_uniform_minus_HL_pp",
            )}
            for row in decomposition["budgets"]
        ],
    )
    write_csv(
        destination / "aggregation_comparison.csv",
        [
            "panel",
            "rule",
            "rmse_pp",
            "signed_bias_pp",
            "mae_pp",
            "shape_rmse_pp",
            "pred_8m_pp",
            "pred_16m_pp",
            "pred_24m_pp",
            "err_8m_pp",
            "err_16m_pp",
            "err_24m_pp",
        ],
        comparison_rows("released_four_scale_law", released_panel)
        + comparison_rows("through_8b_law", through_8b_panel),
    )
    return summary


def main() -> None:
    summary = run()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
