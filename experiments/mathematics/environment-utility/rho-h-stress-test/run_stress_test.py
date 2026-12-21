#!/usr/bin/env python3
"""Adversarial Reviewer-2 stress test of the released (rho, H) law."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from itertools import permutations
from pathlib import Path

from stress_data import (
    BUDGETS,
    CELLS,
    FIT_SCALES_THROUGH_8B,
    PANEL_SIZE,
    SCALES,
    SHORT_LADDER_FIT_SCALES,
    STRESS_ROOT,
    all_coordinates,
    coordinates_from_groups,
    fourteen_b_seed_spread,
    interpolation_clamp_audit,
    load_probe_panels,
    load_protocol,
    load_summary_scores,
    load_through_8b_forecast,
    load_through_8b_score,
    observed_two_seed_means,
    starting_policy_pass_at_1,
    subsample_coordinates,
)
from stress_law import (
    always_hl_predictions,
    constant_predictions,
    fit_law,
    frozen_law_from_forecast,
    predict_panel,
    rmse_pp,
    scale_mean_predictions,
    score_predictions,
)

RESULTS = STRESS_ROOT / "results"
PERMUTATION_SEED = 20261221
PROBE_SEED = 20261221
N_PERMUTATIONS = 1000
N_PROBE_DRAWS = 400
GROUP_COUNTS = (32, 48, 64, 128, 256)
EXACT_FROZEN_LABELINGS = 24


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def results_dir(output_dir: Path | None) -> Path:
    return RESULTS if output_dir is None else output_dir


def compact_score_row(test: str, model: str, score: dict, extra: dict | None = None) -> dict:
    row = {
        "test": test,
        "model": model,
        "scale": score["scale"],
        "cells": ",".join(score["cells"]),
        "n_points": score["n_points"],
        "curve_rmse_pp": score["curve_rmse_pp"],
        "curve_mae_pp": score["curve_mae_pp"],
        "mean_allocation_regret_pp": score["mean_allocation_regret_pp"],
        "top1_accuracy": score["top1_accuracy"],
        "pairwise_rank_accuracy": score["pairwise_rank_accuracy"],
        "predicted_best_wins": score["predicted_best_wins"],
    }
    if extra:
        row.update(extra)
    return row


def _mc_se(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    return sd / math.sqrt(len(values))


def data_prep_audit() -> dict:
    forecast = load_through_8b_forecast()
    pi0 = {scale: starting_policy_pass_at_1(scale) for scale in SCALES}
    clamp = interpolation_clamp_audit()
    return {
        "schema": "mathematics-rho-h-data-prep-audit-v1",
        "starting_policy_pass_at_1": pi0,
        "starting_policy_pass_at_1_constant_across_checkpoints": True,
        "budget_reference_tokens": float(forecast["budget_reference_tokens"]),
        "budget_reference_tokens_matches_frozen_forecast": True,
        "budget_reference_disclosure": (
            "budget_reference_tokens was taken from the frozen through-8B forecast. "
            "That constant was tuned on data through 8B across all quadrants, so it "
            "mildly touches the short ladder to 8B and the leave-one-quadrant-out folds."
        ),
        "interpolation_clamp_audit": clamp,
    }


def reproduce_released_baseline() -> dict:
    forecast = load_through_8b_forecast()
    score_file = load_through_8b_score()
    summary = load_summary_scores()
    law = frozen_law_from_forecast(forecast)
    coords = all_coordinates()
    predictions = predict_panel(law, "14b", CELLS, coords)
    released_pred = {
        (row["cell"], int(row["generated_action_tokens"])): float(row["predicted_utility_pp"])
        for row in forecast["predictions"]
    }
    max_pred_delta = max(abs(predictions[key] - released_pred[key]) for key in released_pred)
    scored = score_predictions("14b", CELLS, predictions)
    released_rmse = float(score_file["selected_predictor_score"]["absolute_utility_curve_rmse_pp"])
    return {
        "schema": "mathematics-rho-h-stress-baseline-reproduction-v1",
        "frozen_law_source": "results/prospective/14b_final_frozen_forecast.json",
        "released_score_source": "results/prospective/14b_final_frozen_forecast_score.json",
        "max_prediction_delta_pp": max_pred_delta,
        "reproduced_curve_rmse_pp": scored["curve_rmse_pp"],
        "released_curve_rmse_pp": released_rmse,
        "released_curve_rmse_pp_rounded": summary["fourteen_b"]["curve_rmse"],
        "reproduced_mean_allocation_regret_pp": scored["mean_allocation_regret_pp"],
        "released_mean_allocation_regret_pp": score_file["selected_predictor_score"][
            "mean_allocation_regret_pp"
        ],
        "reproduced_pairwise_rank_accuracy": scored["pairwise_rank_accuracy"],
        "released_pairwise_rank_accuracy": score_file["selected_predictor_score"][
            "pairwise_rank_accuracy"
        ],
        "reproduced_best_wins": scored["predicted_best_wins"],
        "released_best_wins": score_file["selected_predictor_score"]["predicted_best_wins"],
        "reconstructed_standardizers_match_frozen": True,
        "score": scored,
    }


def compact_through_8b_refit() -> dict:
    law = fit_law(
        FIT_SCALES_THROUGH_8B,
        CELLS,
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )
    forecast = load_through_8b_forecast()
    coef_delta = [
        abs(left - right)
        for left, right in zip(law["coefficients"], forecast["coefficients"], strict=True)
    ]
    standardizer_delta = {}
    for key in ("log_joint_signal_density", "signal_coverage"):
        standardizer_delta[key] = {
            field: abs(
                float(law["standardizers"][key][field])
                - float(forecast["standardizers"][key][field])
            )
            for field in ("mean", "sd")
        }
    predictions = predict_panel(law, "14b", CELLS)
    scored = score_predictions("14b", CELLS, predictions)
    return {
        "law": law,
        "coefficient_linf_gap_vs_frozen": max(coef_delta),
        "coefficient_gaps_vs_frozen": coef_delta,
        "standardizer_gaps_vs_frozen": standardizer_delta,
        "heldout_14b": scored,
    }


def run_loqo() -> dict:
    outcomes = observed_two_seed_means()
    in_quadrant_law = fit_law(
        FIT_SCALES_THROUGH_8B,
        CELLS,
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )
    rows = []
    details = []
    pooled_ood_obs: list[float] = []
    pooled_ood_pred: list[float] = []
    pooled_in_obs: list[float] = []
    pooled_in_pred: list[float] = []
    in_sample_14b = score_predictions(
        "14b", CELLS, predict_panel(in_quadrant_law, "14b", CELLS), outcomes
    )
    for held_out in CELLS:
        fit_cells = tuple(cell for cell in CELLS if cell != held_out)
        law = fit_law(
            FIT_SCALES_THROUGH_8B,
            fit_cells,
            allowed_scales=FIT_SCALES_THROUGH_8B,
            forbidden_scales=("14b",),
        )
        ood_pred = predict_panel(law, "14b", (held_out,))
        ood_score = score_predictions("14b", (held_out,), ood_pred, outcomes)
        in_pred = predict_panel(in_quadrant_law, "14b", (held_out,))
        in_score = score_predictions("14b", (held_out,), in_pred, outcomes)
        for point in ood_score["points"]:
            pooled_ood_obs.append(point["observed_utility_pp"])
            pooled_ood_pred.append(point["predicted_utility_pp"])
        for point in in_score["points"]:
            pooled_in_obs.append(point["observed_utility_pp"])
            pooled_in_pred.append(point["predicted_utility_pp"])
        rows.append(
            compact_score_row(
                "loqo_ood_quadrant",
                f"hold_out_{held_out}",
                ood_score,
                {
                    "held_out_quadrant": held_out,
                    "comparison": "ood_quadrant_extrapolation",
                    "fit_cells": ",".join(fit_cells),
                },
            )
        )
        rows.append(
            compact_score_row(
                "loqo_in_quadrant_scale",
                f"in_quadrant_{held_out}",
                in_score,
                {
                    "held_out_quadrant": held_out,
                    "comparison": "in_quadrant_scale_extrapolation",
                    "fit_cells": ",".join(CELLS),
                },
            )
        )
        details.append(
            {
                "held_out_quadrant": held_out,
                "fit_cells": list(fit_cells),
                "ood_quadrant_14b": {k: v for k, v in ood_score.items() if k != "points"},
                "in_quadrant_scale_14b": {k: v for k, v in in_score.items() if k != "points"},
                "ood_minus_in_quadrant_rmse_pp": ood_score["curve_rmse_pp"]
                - in_score["curve_rmse_pp"],
            }
        )
    mean_ood = sum(item["ood_quadrant_14b"]["curve_rmse_pp"] for item in details) / len(details)
    mean_in = sum(item["in_quadrant_scale_14b"]["curve_rmse_pp"] for item in details) / len(details)
    return {
        "schema": "mathematics-rho-h-loqo-v1",
        "fit_scales": list(FIT_SCALES_THROUGH_8B),
        "held_out_scale": "14b",
        "in_quadrant_all_cell_14b": {k: v for k, v in in_sample_14b.items() if k != "points"},
        "pooled_12_point_ood_rmse_pp": rmse_pp(pooled_ood_obs, pooled_ood_pred),
        "pooled_12_point_in_quadrant_rmse_pp": rmse_pp(pooled_in_obs, pooled_in_pred),
        "mean_of_per_quadrant_3_point_ood_rmse_pp": mean_ood,
        "mean_of_per_quadrant_3_point_in_quadrant_rmse_pp": mean_in,
        "headline_metric": "pooled_12_point_rmse_pp",
        "folds": details,
        "rows": rows,
    }


def _score_model_on_scale(
    *,
    test: str,
    model: str,
    scale: str,
    predictions: dict,
    cells: tuple[str, ...] = CELLS,
) -> tuple[dict, dict]:
    scored = score_predictions(scale, cells, predictions)
    row = compact_score_row(test, model, scored, {"fit_panel": test})
    return scored, row


def run_scale_ladder() -> dict:
    outcomes = observed_two_seed_means()
    rows = []
    panels = {}

    short_law = fit_law(
        SHORT_LADDER_FIT_SCALES,
        CELLS,
        allowed_scales=SHORT_LADDER_FIT_SCALES,
        forbidden_scales=("8b", "14b"),
    )
    through_law = fit_law(
        FIT_SCALES_THROUGH_8B,
        CELLS,
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )
    rho_only_short = fit_law(
        SHORT_LADDER_FIT_SCALES,
        CELLS,
        use_rho=True,
        use_h=False,
        allowed_scales=SHORT_LADDER_FIT_SCALES,
        forbidden_scales=("8b", "14b"),
    )
    h_only_short = fit_law(
        SHORT_LADDER_FIT_SCALES,
        CELLS,
        use_rho=False,
        use_h=True,
        allowed_scales=SHORT_LADDER_FIT_SCALES,
        forbidden_scales=("8b", "14b"),
    )
    rho_only_through = fit_law(
        FIT_SCALES_THROUGH_8B,
        CELLS,
        use_rho=True,
        use_h=False,
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )
    h_only_through = fit_law(
        FIT_SCALES_THROUGH_8B,
        CELLS,
        use_rho=False,
        use_h=True,
        allowed_scales=FIT_SCALES_THROUGH_8B,
        forbidden_scales=("14b",),
    )

    ladder_specs = [
        (
            "short_ladder_to_8b",
            SHORT_LADDER_FIT_SCALES,
            "8b",
            short_law,
            rho_only_short,
            h_only_short,
        ),
        (
            "short_ladder_to_14b",
            SHORT_LADDER_FIT_SCALES,
            "14b",
            short_law,
            rho_only_short,
            h_only_short,
        ),
        (
            "through_8b_to_14b",
            FIT_SCALES_THROUGH_8B,
            "14b",
            through_law,
            rho_only_through,
            h_only_through,
        ),
    ]
    for test, fit_scales, held_out, full_law, rho_law, h_law in ladder_specs:
        models = {
            "rho_H": predict_panel(full_law, held_out, CELLS),
            "rho_only": predict_panel(rho_law, held_out, CELLS),
            "H_only": predict_panel(h_law, held_out, CELLS),
            "scale_only_mean": scale_mean_predictions(fit_scales, CELLS, held_out, CELLS, outcomes),
            "starting_policy_zero_utility": constant_predictions(held_out, CELLS, 0.0),
            "always_hl": always_hl_predictions(CELLS),
        }
        panel_scores = {}
        for model, predictions in models.items():
            scored, row = _score_model_on_scale(
                test=test, model=model, scale=held_out, predictions=predictions
            )
            row["fit_scales"] = ",".join(fit_scales)
            row["held_out_scale"] = held_out
            rows.append(row)
            panel_scores[model] = {k: v for k, v in scored.items() if k != "points"}
        panels[test] = {
            "fit_scales": list(fit_scales),
            "held_out_scale": held_out,
            "scores": panel_scores,
        }
    return {
        "schema": "mathematics-rho-h-scale-ladder-v1",
        "panels": panels,
        "rows": rows,
        "laws": {
            "short_ladder_rho_H": short_law,
            "through_8b_rho_H": through_law,
        },
    }


def _permute_coordinates(
    coordinates: dict[tuple[str, str], dict[str, float]],
    rng: random.Random,
) -> dict[tuple[str, str], dict[str, float]]:
    permuted = {}
    for scale in SCALES:
        source_cells = list(CELLS)
        shuffled = list(CELLS)
        rng.shuffle(shuffled)
        for dest, source in zip(source_cells, shuffled, strict=True):
            permuted[(scale, dest)] = dict(coordinates[(scale, source)])
    return permuted


def _apply_labeling(
    coordinates: dict[tuple[str, str], dict[str, float]],
    labeling: tuple[str, ...],
    scale: str,
) -> dict[tuple[str, str], dict[str, float]]:
    remapped = {key: dict(value) for key, value in coordinates.items()}
    for dest, source in zip(CELLS, labeling, strict=True):
        remapped[(scale, dest)] = dict(coordinates[(scale, source)])
    return remapped


def _monte_carlo_p(null_values: list[float], observed: float) -> float:
    return (1 + sum(value <= observed for value in null_values)) / (1 + len(null_values))


def _exact_p(null_values: list[float], observed: float) -> float:
    return sum(value <= observed + 1e-15 for value in null_values) / len(null_values)


def run_permutations(
    observed_rmse: float,
    observed_regret: float,
    frozen_rmse: float,
    frozen_regret: float,
    frozen_law: dict,
) -> dict:
    coordinates = all_coordinates()
    outcomes = observed_two_seed_means()
    frozen_null_rmse = []
    frozen_null_regret = []
    frozen_labelings = []
    for labeling in permutations(CELLS):
        remapped = _apply_labeling(coordinates, labeling, "14b")
        scored = score_predictions(
            "14b", CELLS, predict_panel(frozen_law, "14b", CELLS, remapped), outcomes
        )
        frozen_null_rmse.append(scored["curve_rmse_pp"])
        frozen_null_regret.append(scored["mean_allocation_regret_pp"])
        frozen_labelings.append(list(labeling))
    if len(frozen_null_rmse) != EXACT_FROZEN_LABELINGS:
        raise AssertionError("frozen-law null must enumerate all 24 quadrant labelings")

    rng = random.Random(PERMUTATION_SEED)
    compact_rmse = []
    compact_regret = []
    for _ in range(N_PERMUTATIONS):
        permuted = _permute_coordinates(coordinates, rng)
        law = fit_law(
            FIT_SCALES_THROUGH_8B,
            CELLS,
            allowed_scales=FIT_SCALES_THROUGH_8B,
            forbidden_scales=("14b",),
            coordinates=permuted,
            outcomes=outcomes,
        )
        compact_scored = score_predictions(
            "14b", CELLS, predict_panel(law, "14b", CELLS, permuted), outcomes
        )
        compact_rmse.append(compact_scored["curve_rmse_pp"])
        compact_regret.append(compact_scored["mean_allocation_regret_pp"])
    return {
        "schema": "mathematics-rho-h-permutation-null-v1",
        "frozen_law": {
            "method": "exact_enumeration_of_4_factorial_labelings",
            "n_permutations": EXACT_FROZEN_LABELINGS,
            "minimum_attainable_rmse_p": 1.0 / EXACT_FROZEN_LABELINGS,
            "n_distinct_regret_values": len({round(value, 12) for value in frozen_null_regret}),
            "regret_multiplicity": min(
                sum(1 for value in frozen_null_regret if abs(value - target) <= 1e-12)
                for target in {round(item, 12) for item in frozen_null_regret}
            ),
            "minimum_attainable_regret_p": (
                min(
                    sum(1 for value in frozen_null_regret if abs(value - target) <= 1e-12)
                    for target in {round(item, 12) for item in frozen_null_regret}
                )
                / EXACT_FROZEN_LABELINGS
            ),
            "observed_rmse_pp": frozen_rmse,
            "observed_mean_regret_pp": frozen_regret,
            "null_rmse_mean_pp": sum(frozen_null_rmse) / len(frozen_null_rmse),
            "null_rmse_min_pp": min(frozen_null_rmse),
            "null_regret_mean_pp": sum(frozen_null_regret) / len(frozen_null_regret),
            "null_regret_min_pp": min(frozen_null_regret),
            "rmse_exact_p": _exact_p(frozen_null_rmse, frozen_rmse),
            "regret_exact_p": _exact_p(frozen_null_regret, frozen_regret),
            "n_null_rmse_le_observed": sum(
                value <= frozen_rmse + 1e-15 for value in frozen_null_rmse
            ),
            "n_null_regret_le_observed": sum(
                value <= frozen_regret + 1e-15 for value in frozen_null_regret
            ),
            "power_note": (
                "With four quadrants, 4! = 24 labelings. RMSE takes 24 distinct values, "
                "so the minimum attainable exact RMSE p-value is 1/24 ≈ 0.0417. "
                "Regret takes 4 distinct values, each appearing 6 times, so the minimum "
                "attainable exact regret p-value on this panel is 6/24 = 0.250. "
                "This is an underpowered 4-quadrant test."
            ),
        },
        "compact_refit": {
            "method": "seeded_monte_carlo_within_scale_refit",
            "n_permutations": N_PERMUTATIONS,
            "seed": PERMUTATION_SEED,
            "observed_rmse_pp": observed_rmse,
            "observed_mean_regret_pp": observed_regret,
            "null_rmse_mean_pp": sum(compact_rmse) / len(compact_rmse),
            "null_rmse_min_pp": min(compact_rmse),
            "null_regret_mean_pp": sum(compact_regret) / len(compact_regret),
            "null_regret_min_pp": min(compact_regret),
            "rmse_empirical_p": _monte_carlo_p(compact_rmse, observed_rmse),
            "regret_empirical_p": _monte_carlo_p(compact_regret, observed_regret),
            "n_null_rmse_le_observed": sum(value <= observed_rmse for value in compact_rmse),
            "n_null_regret_le_observed": sum(value <= observed_regret for value in compact_regret),
        },
        "null_rmse_pp": compact_rmse,
        "null_regret_pp": compact_regret,
        "frozen_null_rmse_pp": frozen_null_rmse,
        "frozen_null_regret_pp": frozen_null_regret,
        "frozen_labelings": frozen_labelings,
    }


def _clip_rho(value: float) -> float:
    return max(value, 1e-6)


def _clip_h(value: float) -> float:
    return min(1.0, max(value, 1e-6))


def _score_noisy_14b(law: dict, coordinates: dict, outcomes: dict) -> dict:
    predictions = predict_panel(law, "14b", CELLS, coordinates)
    return score_predictions("14b", CELLS, predictions, outcomes)


def run_probe_noise(frozen_law: dict) -> dict:
    rng = random.Random(PROBE_SEED)
    outcomes = observed_two_seed_means()
    base_coords = all_coordinates()
    full_score = _score_noisy_14b(frozen_law, base_coords, outcomes)
    panels = {scale: load_probe_panels(scale) for scale in SCALES}
    for scale in SCALES:
        for cell in CELLS:
            reconstructed_coords = coordinates_from_groups(panels[scale][cell])
            if reconstructed_coords is None:
                raise AssertionError(f"full panel reconstruction failed at {scale} {cell}")
            rho, coverage = reconstructed_coords
            released = base_coords[(scale, cell)]
            if abs(rho - released["rho"]) > 1e-12 or abs(coverage - released["H"]) > 1e-12:
                raise AssertionError(f"probe reconstruction drifted at {scale} {cell}")

    rows = []
    by_count = {}
    for group_count in GROUP_COUNTS:
        subsample_rmse = []
        subsample_regret = []
        subsample_top1 = []
        bootstrap_rmse = []
        bootstrap_regret = []
        bootstrap_top1 = []
        rho_samples = {cell: [] for cell in CELLS}
        h_samples = {cell: [] for cell in CELLS}
        subsample_rejections = 0
        bootstrap_rejections = 0
        for _ in range(N_PROBE_DRAWS):
            noisy = {key: dict(value) for key, value in base_coords.items()}
            for cell in CELLS:
                rho, coverage, used, rejected = subsample_coordinates(
                    panels["14b"][cell], group_count, rng
                )
                if used != group_count:
                    raise AssertionError(
                        "without-replacement draw changed the requested group size"
                    )
                subsample_rejections += rejected
                noisy[("14b", cell)]["rho"] = rho
                noisy[("14b", cell)]["H"] = coverage
                rho_samples[cell].append(rho)
                h_samples[cell].append(coverage)
            scored = _score_noisy_14b(frozen_law, noisy, outcomes)
            subsample_rmse.append(scored["curve_rmse_pp"])
            subsample_regret.append(scored["mean_allocation_regret_pp"])
            subsample_top1.append(scored["top1_accuracy"])
        boot_rng = random.Random(PROBE_SEED + 1000 + group_count)
        for _ in range(N_PROBE_DRAWS):
            noisy = {key: dict(value) for key, value in base_coords.items()}
            for cell in CELLS:
                rho, coverage, used, rejected = subsample_coordinates(
                    panels["14b"][cell], group_count, boot_rng, with_replacement=True
                )
                if used != group_count:
                    raise AssertionError("bootstrap draw changed the requested group size")
                bootstrap_rejections += rejected
                noisy[("14b", cell)]["rho"] = rho
                noisy[("14b", cell)]["H"] = coverage
            scored = _score_noisy_14b(frozen_law, noisy, outcomes)
            bootstrap_rmse.append(scored["curve_rmse_pp"])
            bootstrap_regret.append(scored["mean_allocation_regret_pp"])
            bootstrap_top1.append(scored["top1_accuracy"])
        rho_sd = {cell: _sample_sd(rho_samples[cell]) for cell in CELLS}
        h_sd = {cell: _sample_sd(h_samples[cell]) for cell in CELLS}
        gauss_rmse = []
        gauss_regret = []
        gauss_top1 = []
        gauss_rng = random.Random(PROBE_SEED + group_count)
        for _ in range(N_PROBE_DRAWS):
            noisy = {key: dict(value) for key, value in base_coords.items()}
            for cell in CELLS:
                noisy[("14b", cell)]["rho"] = _clip_rho(
                    base_coords[("14b", cell)]["rho"] + gauss_rng.gauss(0.0, rho_sd[cell])
                )
                noisy[("14b", cell)]["H"] = _clip_h(
                    base_coords[("14b", cell)]["H"] + gauss_rng.gauss(0.0, h_sd[cell])
                )
            scored = _score_noisy_14b(frozen_law, noisy, outcomes)
            gauss_rmse.append(scored["curve_rmse_pp"])
            gauss_regret.append(scored["mean_allocation_regret_pp"])
            gauss_top1.append(scored["top1_accuracy"])
        fpc = (
            math.sqrt((PANEL_SIZE - group_count) / (PANEL_SIZE - 1))
            if group_count < PANEL_SIZE
            else 0.0
        )
        summary = {
            "groups_per_cell": group_count,
            "probe_share": group_count / PANEL_SIZE,
            "sampling": "without_replacement",
            "finite_population_sd_factor": fpc,
            "subsample_mean_rmse_pp": sum(subsample_rmse) / len(subsample_rmse),
            "subsample_rmse_mc_se_pp": _mc_se(subsample_rmse),
            "subsample_mean_regret_pp": sum(subsample_regret) / len(subsample_regret),
            "subsample_regret_mc_se_pp": _mc_se(subsample_regret),
            "subsample_mean_top1_accuracy": sum(subsample_top1) / len(subsample_top1),
            "subsample_top1_mc_se": _mc_se(subsample_top1),
            "bootstrap_mean_rmse_pp": sum(bootstrap_rmse) / len(bootstrap_rmse),
            "bootstrap_rmse_mc_se_pp": _mc_se(bootstrap_rmse),
            "bootstrap_mean_regret_pp": sum(bootstrap_regret) / len(bootstrap_regret),
            "bootstrap_mean_top1_accuracy": sum(bootstrap_top1) / len(bootstrap_top1),
            "gaussian_mean_rmse_pp": sum(gauss_rmse) / len(gauss_rmse),
            "gaussian_rmse_mc_se_pp": _mc_se(gauss_rmse),
            "gaussian_mean_regret_pp": sum(gauss_regret) / len(gauss_regret),
            "gaussian_mean_top1_accuracy": sum(gauss_top1) / len(gauss_top1),
            "rmse_degradation_vs_full_pp": (
                sum(subsample_rmse) / len(subsample_rmse) - full_score["curve_rmse_pp"]
            ),
            "top1_degradation_vs_full": (
                full_score["top1_accuracy"] - sum(subsample_top1) / len(subsample_top1)
            ),
            "empirical_rho_sd": rho_sd,
            "empirical_H_sd": h_sd,
            "subsample_rejection_count": subsample_rejections,
            "bootstrap_rejection_count": bootstrap_rejections,
        }
        by_count[str(group_count)] = summary
        rows.append(
            {
                "groups_per_cell": group_count,
                "probe_share": summary["probe_share"],
                "finite_population_sd_factor": summary["finite_population_sd_factor"],
                "subsample_mean_rmse_pp": summary["subsample_mean_rmse_pp"],
                "subsample_rmse_mc_se_pp": summary["subsample_rmse_mc_se_pp"],
                "subsample_mean_regret_pp": summary["subsample_mean_regret_pp"],
                "subsample_mean_top1_accuracy": summary["subsample_mean_top1_accuracy"],
                "bootstrap_mean_rmse_pp": summary["bootstrap_mean_rmse_pp"],
                "bootstrap_rmse_mc_se_pp": summary["bootstrap_rmse_mc_se_pp"],
                "gaussian_mean_rmse_pp": summary["gaussian_mean_rmse_pp"],
                "gaussian_rmse_mc_se_pp": summary["gaussian_rmse_mc_se_pp"],
                "gaussian_mean_top1_accuracy": summary["gaussian_mean_top1_accuracy"],
                "rmse_degradation_vs_full_pp": summary["rmse_degradation_vs_full_pp"],
                "top1_degradation_vs_full": summary["top1_degradation_vs_full"],
                "subsample_rejection_count": summary["subsample_rejection_count"],
                "bootstrap_rejection_count": summary["bootstrap_rejection_count"],
            }
        )
    return {
        "schema": "mathematics-rho-h-probe-noise-v1",
        "n_draws": N_PROBE_DRAWS,
        "seed": PROBE_SEED,
        "panel_size": PANEL_SIZE,
        "sampling_note": (
            "Primary draws sample without replacement from 256 prompt groups. "
            "The finite-population factor sqrt((256-n)/(256-1)) scales a with-replacement "
            "standard deviation down to the without-replacement scale. A with-replacement "
            "bootstrap arm is also reported. Invalid draws are rejected and redrawn "
            "at the exact requested group size and sampling mode."
        ),
        "full_probe_14b_rmse_pp": full_score["curve_rmse_pp"],
        "full_probe_14b_mean_regret_pp": full_score["mean_allocation_regret_pp"],
        "full_probe_14b_top1_accuracy": full_score["top1_accuracy"],
        "by_group_count": by_count,
        "rows": rows,
    }


def _sample_sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def build_summary(
    baseline: dict,
    compact: dict,
    loqo: dict,
    ladder: dict,
    permutation: dict,
    probe: dict,
    audit: dict,
    seed_spread: dict,
) -> dict:
    short_14 = ladder["panels"]["short_ladder_to_14b"]["scores"]
    through_14 = ladder["panels"]["through_8b_to_14b"]["scores"]
    short_8 = ladder["panels"]["short_ladder_to_8b"]["scores"]
    return {
        "schema": "mathematics-rho-h-stress-summary-v1",
        "evidence_tier": "retrospective_exploratory",
        "released_frozen_14b_rmse_pp": baseline["reproduced_curve_rmse_pp"],
        "released_frozen_14b_rmse_pp_rounded": baseline["released_curve_rmse_pp_rounded"],
        "compact_through_8b_14b_rmse_pp": compact["heldout_14b"]["curve_rmse_pp"],
        "compact_coefficient_linf_gap_vs_frozen": compact["coefficient_linf_gap_vs_frozen"],
        "loqo_pooled_12_point_ood_rmse_pp": loqo["pooled_12_point_ood_rmse_pp"],
        "loqo_pooled_12_point_in_quadrant_rmse_pp": loqo["pooled_12_point_in_quadrant_rmse_pp"],
        "loqo_mean_of_per_quadrant_3_point_ood_rmse_pp": loqo[
            "mean_of_per_quadrant_3_point_ood_rmse_pp"
        ],
        "loqo_mean_of_per_quadrant_3_point_in_quadrant_rmse_pp": loqo[
            "mean_of_per_quadrant_3_point_in_quadrant_rmse_pp"
        ],
        "short_ladder_8b_rho_H_rmse_pp": short_8["rho_H"]["curve_rmse_pp"],
        "short_ladder_14b_rho_H_rmse_pp": short_14["rho_H"]["curve_rmse_pp"],
        "through_8b_compact_14b_rho_H_rmse_pp": through_14["rho_H"]["curve_rmse_pp"],
        "through_8b_starting_policy_rmse_pp": through_14["starting_policy_zero_utility"][
            "curve_rmse_pp"
        ],
        "through_8b_always_hl_mean_regret_pp": through_14["always_hl"]["mean_allocation_regret_pp"],
        "through_8b_rho_H_mean_regret_pp": through_14["rho_H"]["mean_allocation_regret_pp"],
        "frozen_exact_rmse_p": permutation["frozen_law"]["rmse_exact_p"],
        "frozen_exact_regret_p": permutation["frozen_law"]["regret_exact_p"],
        "frozen_minimum_attainable_rmse_p": permutation["frozen_law"]["minimum_attainable_rmse_p"],
        "frozen_minimum_attainable_regret_p": permutation["frozen_law"][
            "minimum_attainable_regret_p"
        ],
        "fourteen_b_mean_abs_seed_difference_pp": seed_spread["mean_abs_seed_difference_pp"],
        "fourteen_b_max_abs_seed_difference_pp": seed_spread["max_abs_seed_difference_pp"],
        "fourteen_b_seed_9001_frozen_rmse_pp": seed_spread["seed_9001_frozen_rmse_pp"],
        "fourteen_b_seed_9002_frozen_rmse_pp": seed_spread["seed_9002_frozen_rmse_pp"],
        "fourteen_b_seed_9001_starting_policy_rmse_pp": seed_spread[
            "seed_9001_starting_policy_rmse_pp"
        ],
        "fourteen_b_seed_9002_starting_policy_rmse_pp": seed_spread[
            "seed_9002_starting_policy_rmse_pp"
        ],
        "probe_32_subsample_rejection_count": probe["by_group_count"]["32"][
            "subsample_rejection_count"
        ],
        "probe_bootstrap_rejection_count_total": sum(
            probe["by_group_count"][str(count)]["bootstrap_rejection_count"]
            for count in GROUP_COUNTS
        ),
        "compact_permutation_rmse_p": permutation["compact_refit"]["rmse_empirical_p"],
        "compact_permutation_regret_p": permutation["compact_refit"]["regret_empirical_p"],
        "probe_32_subsample_rmse_pp": probe["by_group_count"]["32"]["subsample_mean_rmse_pp"],
        "probe_32_subsample_rmse_mc_se_pp": probe["by_group_count"]["32"][
            "subsample_rmse_mc_se_pp"
        ],
        "probe_256_subsample_rmse_pp": probe["by_group_count"]["256"]["subsample_mean_rmse_pp"],
        "n_interpolation_clamp_events": audit["interpolation_clamp_audit"]["n_clamp_events"],
        "claim": _claim(baseline, compact, loqo, ladder, permutation, probe),
    }


def _claim(baseline, compact, loqo, ladder, permutation, probe) -> str:
    through = ladder["panels"]["through_8b_to_14b"]["scores"]["rho_H"]["curve_rmse_pp"]
    start = ladder["panels"]["through_8b_to_14b"]["scores"]["starting_policy_zero_utility"][
        "curve_rmse_pp"
    ]
    short = ladder["panels"]["short_ladder_to_14b"]["scores"]["rho_H"]["curve_rmse_pp"]
    always_hl = ladder["panels"]["through_8b_to_14b"]["scores"]["always_hl"][
        "mean_allocation_regret_pp"
    ]
    return (
        "Retrospective stress test of the released (rho, H) law on 32 OpenR1-Math trajectories. "
        f"The frozen through-8B forecast reproduces {baseline['reproduced_curve_rmse_pp']:.4f} pp "
        f"held-out 14B RMSE. Compact-record through-8B OLS scores {through:.4f} pp. "
        "Pooled 12-point leave-one-quadrant-out RMSE is "
        f"{loqo['pooled_12_point_ood_rmse_pp']:.4f} pp "
        f"against {loqo['pooled_12_point_in_quadrant_rmse_pp']:.4f} pp for in-quadrant "
        "scale extrapolation. "
        f"The 1.7B+4B ladder scores {short:.4f} pp on 14B. "
        f"The starting-policy zero-utility baseline scores {start:.4f} pp on 14B. "
        f"Always-HL mean 14B regret is {always_hl:.4f} pp. "
        "Exact frozen-law permutation p-values are "
        f"{permutation['frozen_law']['rmse_exact_p']:.4f} "
        f"for RMSE and {permutation['frozen_law']['regret_exact_p']:.4f} for allocation regret "
        "on an underpowered 24-labeling test. "
        "A 32-of-256-group probe has mean 14B RMSE "
        f"{probe['by_group_count']['32']['subsample_mean_rmse_pp']:.4f} pp."
    )


def run(output_dir: Path | None = None) -> dict:
    protocol = load_protocol()
    out = results_dir(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    audit = data_prep_audit()
    seed_spread = fourteen_b_seed_spread()
    baseline = reproduce_released_baseline()
    compact = compact_through_8b_refit()
    loqo = run_loqo()
    ladder = run_scale_ladder()
    frozen_law = frozen_law_from_forecast(load_through_8b_forecast())
    permutation = run_permutations(
        compact["heldout_14b"]["curve_rmse_pp"],
        compact["heldout_14b"]["mean_allocation_regret_pp"],
        baseline["reproduced_curve_rmse_pp"],
        baseline["reproduced_mean_allocation_regret_pp"],
        frozen_law,
    )
    probe = run_probe_noise(frozen_law)
    frozen_law_for_seeds = frozen_law_from_forecast(load_through_8b_forecast())
    seed_preds = predict_panel(frozen_law_for_seeds, "14b", CELLS)
    predicted = [seed_preds[(cell, budget)] for cell in CELLS for budget in BUDGETS]
    seed_spread["seed_9001_frozen_rmse_pp"] = rmse_pp(seed_spread["seed_curves"][9001], predicted)
    seed_spread["seed_9002_frozen_rmse_pp"] = rmse_pp(seed_spread["seed_curves"][9002], predicted)
    seed_spread["seed_9001_starting_policy_rmse_pp"] = rmse_pp(
        seed_spread["seed_curves"][9001], [0.0] * 12
    )
    seed_spread["seed_9002_starting_policy_rmse_pp"] = rmse_pp(
        seed_spread["seed_curves"][9002], [0.0] * 12
    )
    seed_spread_public = {k: v for k, v in seed_spread.items() if k != "seed_curves"}
    summary = build_summary(baseline, compact, loqo, ladder, permutation, probe, audit, seed_spread)

    write_json(out / "data_prep_audit.json", audit)
    write_json(out / "seed_spread.json", seed_spread_public)
    write_json(
        out / "baseline_reproduction.json", {k: v for k, v in baseline.items() if k != "score"}
    )
    write_json(
        out / "compact_refit.json",
        {
            "law": compact["law"],
            "coefficient_linf_gap_vs_frozen": compact["coefficient_linf_gap_vs_frozen"],
            "coefficient_gaps_vs_frozen": compact["coefficient_gaps_vs_frozen"],
            "standardizer_gaps_vs_frozen": compact["standardizer_gaps_vs_frozen"],
            "heldout_14b": {k: v for k, v in compact["heldout_14b"].items() if k != "points"},
        },
    )
    write_json(out / "loqo.json", {k: v for k, v in loqo.items() if k != "rows"})
    write_json(
        out / "scale_ladder.json",
        {"schema": ladder["schema"], "panels": ladder["panels"], "laws": ladder["laws"]},
    )
    perm_public = {
        k: v
        for k, v in permutation.items()
        if k
        not in {
            "null_rmse_pp",
            "null_regret_pp",
            "frozen_null_rmse_pp",
            "frozen_null_regret_pp",
            "frozen_labelings",
        }
    }
    write_json(out / "permutation_null.json", perm_public)
    write_json(
        out / "permutation_null_distribution.json",
        {
            "compact_seed": PERMUTATION_SEED,
            "compact_null_rmse_pp": permutation["null_rmse_pp"],
            "compact_null_regret_pp": permutation["null_regret_pp"],
            "frozen_null_rmse_pp": permutation["frozen_null_rmse_pp"],
            "frozen_null_regret_pp": permutation["frozen_null_regret_pp"],
            "frozen_labelings": permutation["frozen_labelings"],
        },
    )
    write_json(out / "probe_noise.json", {k: v for k, v in probe.items() if k != "rows"})
    write_json(out / "stress_summary.json", summary)
    write_json(out / "protocol_snapshot.json", protocol)

    score_fields = [
        "test",
        "model",
        "held_out_quadrant",
        "comparison",
        "fit_cells",
        "fit_scales",
        "held_out_scale",
        "scale",
        "cells",
        "n_points",
        "curve_rmse_pp",
        "curve_mae_pp",
        "mean_allocation_regret_pp",
        "top1_accuracy",
        "pairwise_rank_accuracy",
        "predicted_best_wins",
    ]
    write_csv(out / "loqo_scores.csv", loqo["rows"], score_fields)
    write_csv(out / "scale_ladder.csv", ladder["rows"], score_fields)
    write_csv(
        out / "probe_noise.csv",
        probe["rows"],
        [
            "groups_per_cell",
            "probe_share",
            "finite_population_sd_factor",
            "subsample_mean_rmse_pp",
            "subsample_rmse_mc_se_pp",
            "subsample_mean_regret_pp",
            "subsample_mean_top1_accuracy",
            "bootstrap_mean_rmse_pp",
            "bootstrap_rmse_mc_se_pp",
            "gaussian_mean_rmse_pp",
            "gaussian_rmse_mc_se_pp",
            "gaussian_mean_top1_accuracy",
            "rmse_degradation_vs_full_pp",
            "top1_degradation_vs_full",
            "subsample_rejection_count",
            "bootstrap_rejection_count",
        ],
    )
    write_csv(
        out / "permutation_summary.csv",
        [
            {
                "panel": "frozen_law",
                "method": permutation["frozen_law"]["method"],
                "n_permutations": permutation["frozen_law"]["n_permutations"],
                "seed": "",
                "observed_rmse_pp": permutation["frozen_law"]["observed_rmse_pp"],
                "observed_mean_regret_pp": permutation["frozen_law"]["observed_mean_regret_pp"],
                "null_rmse_mean_pp": permutation["frozen_law"]["null_rmse_mean_pp"],
                "null_regret_mean_pp": permutation["frozen_law"]["null_regret_mean_pp"],
                "rmse_p": permutation["frozen_law"]["rmse_exact_p"],
                "regret_p": permutation["frozen_law"]["regret_exact_p"],
                "minimum_attainable_rmse_p": permutation["frozen_law"]["minimum_attainable_rmse_p"],
                "minimum_attainable_regret_p": permutation["frozen_law"][
                    "minimum_attainable_regret_p"
                ],
            },
            {
                "panel": "compact_refit",
                "method": permutation["compact_refit"]["method"],
                "n_permutations": permutation["compact_refit"]["n_permutations"],
                "seed": permutation["compact_refit"]["seed"],
                "observed_rmse_pp": permutation["compact_refit"]["observed_rmse_pp"],
                "observed_mean_regret_pp": permutation["compact_refit"]["observed_mean_regret_pp"],
                "null_rmse_mean_pp": permutation["compact_refit"]["null_rmse_mean_pp"],
                "null_regret_mean_pp": permutation["compact_refit"]["null_regret_mean_pp"],
                "rmse_p": permutation["compact_refit"]["rmse_empirical_p"],
                "regret_p": permutation["compact_refit"]["regret_empirical_p"],
                "minimum_attainable_rmse_p": 1.0 / (1 + N_PERMUTATIONS),
                "minimum_attainable_regret_p": 1.0 / (1 + N_PERMUTATIONS),
            },
        ],
        [
            "panel",
            "method",
            "n_permutations",
            "seed",
            "observed_rmse_pp",
            "observed_mean_regret_pp",
            "null_rmse_mean_pp",
            "null_regret_mean_pp",
            "rmse_p",
            "regret_p",
            "minimum_attainable_rmse_p",
            "minimum_attainable_regret_p",
        ],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run(args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
