#!/usr/bin/env python3
"""Freeze the prospective multi-mixture panel and run the CPU power harness."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from prospective_panel_data import (
    BUDGETS,
    CELLS,
    PANEL_ROOT,
    PANEL_SIZE,
    PROSPECTIVE_NAMESPACE,
    RELEASED_UNIFORM_H,
    RELEASED_UNIFORM_RHO,
    UNIFORM_NAMESPACE,
    coordinates_from_groups,
    fourteen_b_seed_spread,
    load_14b_probe_groups,
    load_protocol,
    mixture_groups,
    reconstruct_component_coordinates,
    reconstruct_uniform_coordinates,
)
from prospective_panel_power import (
    nested_panel_ids,
    pairwise_distinguishability,
    ranking_score_maps,
    run_power_analysis,
)
from prospective_panel_predictors import (
    CURVE_PREDICTOR_IDS,
    best_single_quadrant,
    fit_h_only_law,
    forecast_mixture,
    frozen_joint_law,
)
from prospective_panel_score import run_scorer_dry_run

RESULTS = PANEL_ROOT / "results"

# Counts are (n_HL, n_HH, n_LH, n_LL) and sum to 256. Uniform 64/64/64/64 is excluded.
FROZEN_LIBRARY = (
    {
        "mixture_id": "M01_hl_heavy",
        "profile": "HL-heavy",
        "counts": (160, 32, 32, 32),
        "panel_role": "primary",
    },
    {
        "mixture_id": "M02_ll_heavy",
        "profile": "LL-heavy",
        "counts": (32, 32, 32, 160),
        "panel_role": "primary",
    },
    {
        "mixture_id": "M03_hh_corner",
        "profile": "HH corner-tilted",
        "counts": (32, 160, 32, 32),
        "panel_role": "primary",
    },
    {
        "mixture_id": "M04_lh_corner",
        "profile": "LH corner-tilted",
        "counts": (32, 32, 160, 32),
        "panel_role": "primary",
    },
    {
        "mixture_id": "M05_high_mixed_pair",
        "profile": "high-mixed pair-heavy",
        "counts": (96, 96, 32, 32),
        "panel_role": "primary",
    },
    {
        "mixture_id": "M06_low_adm_pair",
        "profile": "low-admissibility pair-heavy",
        "counts": (96, 32, 32, 96),
        "panel_role": "primary",
    },
    {
        "mixture_id": "M07_low_mixed_pair",
        "profile": "low-mixed pair-heavy",
        "counts": (32, 32, 96, 96),
        "panel_role": "sensitivity",
    },
    {
        "mixture_id": "M08_high_adm_pair",
        "profile": "high-admissibility pair-heavy",
        "counts": (32, 96, 96, 32),
        "panel_role": "sensitivity",
    },
    {
        "mixture_id": "M09_hl_ll_contrast",
        "profile": "HL-LL contrast",
        "counts": (112, 16, 16, 112),
        "panel_role": "sensitivity",
    },
    {
        "mixture_id": "M10_hh_ll_contrast",
        "profile": "HH-LL contrast",
        "counts": (16, 112, 16, 112),
        "panel_role": "sensitivity",
    },
    {
        "mixture_id": "M11_hl_lh_contrast",
        "profile": "HL-LH contrast",
        "counts": (112, 16, 112, 16),
        "panel_role": "sensitivity",
    },
    {
        "mixture_id": "M12_hl_hh_tilt",
        "profile": "HL-HH tilt",
        "counts": (80, 80, 48, 48),
        "panel_role": "sensitivity",
    },
)
PRIMARY_IDS = tuple(
    item["mixture_id"] for item in FROZEN_LIBRARY if item["panel_role"] == "primary"
)
LIBRARY_IDS = tuple(item["mixture_id"] for item in FROZEN_LIBRARY)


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


def weights_from_counts(counts: tuple[int, int, int, int]) -> dict[str, float]:
    return {f"w_{cell}": count / PANEL_SIZE for cell, count in zip(CELLS, counts, strict=True)}


def freeze_design() -> tuple[list[dict], dict]:
    """Return the frozen panel and forecasts. This path never reads 14B RL outcomes."""
    return assemble_library()


def assemble_library() -> tuple[list[dict], dict]:
    protocol = load_protocol()
    panels = load_14b_probe_groups()
    uniform = reconstruct_uniform_coordinates(panels)
    if (
        abs(uniform["rho"] - RELEASED_UNIFORM_RHO) > 1e-12
        or abs(uniform["H"] - RELEASED_UNIFORM_H) > 1e-12
    ):
        raise ValueError(
            "uniform-mixture coordinate reconstruction drifted from the released values"
        )
    component = reconstruct_component_coordinates(panels)
    joint = frozen_joint_law()
    h_only = fit_h_only_law()
    best_quadrant = best_single_quadrant(joint, component)
    mixtures = []
    for item in FROZEN_LIBRARY:
        counts = tuple(item["counts"])
        if counts == (64, 64, 64, 64):
            raise ValueError("frozen library must exclude the opened uniform mixture")
        if sum(1 for count in counts if count > 0) < 2:
            raise ValueError("each prospective mixture must use at least two quadrants")
        groups = mixture_groups(panels, counts, PROSPECTIVE_NAMESPACE)
        rho, coverage = coordinates_from_groups(groups)
        row = {
            "mixture_id": item["mixture_id"],
            "profile": item["profile"],
            "panel_role": item["panel_role"],
            "n_HL": counts[0],
            "n_HH": counts[1],
            "n_LH": counts[2],
            "n_LL": counts[3],
            **weights_from_counts(counts),
            "rho_mix": rho,
            "H_mix": coverage,
            "selection_namespace": PROSPECTIVE_NAMESPACE,
        }
        forecast = forecast_mixture(
            row,
            joint_law=joint,
            h_only_law=h_only,
            component=component,
            best_quadrant=best_quadrant,
        )
        row.update(forecast)
        mixtures.append(row)
    sanity = {
        "uniform_namespace": UNIFORM_NAMESPACE,
        "reconstructed_rho": uniform["rho"],
        "reconstructed_H": uniform["H"],
        "released_rho": RELEASED_UNIFORM_RHO,
        "released_H": RELEASED_UNIFORM_H,
        "rho_match": uniform["rho"] == RELEASED_UNIFORM_RHO,
        "H_match": uniform["H"] == RELEASED_UNIFORM_H,
        "uses_uniform_mixture_outcomes": False,
        "component_coordinates": component,
        "best_single_quadrant": best_quadrant,
        "protocol_status": protocol["status"],
    }
    laws = {"joint": joint, "h_only": h_only, "best_single_quadrant": best_quadrant}
    return mixtures, {"sanity": sanity, "laws": laws, "component": component}


def forecasts_for(mixtures: list[dict], mixture_ids: tuple[str, ...] | list[str]) -> dict:
    by_id = {row["mixture_id"]: row for row in mixtures}
    forecasts = {predictor: [] for predictor in CURVE_PREDICTOR_IDS}
    selected = []
    for mixture_id in mixture_ids:
        row = by_id[mixture_id]
        selected.append(row)
        for predictor in CURVE_PREDICTOR_IDS:
            forecasts[predictor].append(list(row[predictor]))
    return forecasts, selected


def panel_design_rows(mixtures: list[dict]) -> list[dict]:
    rows = []
    for row in mixtures:
        payload = {
            "mixture_id": row["mixture_id"],
            "profile": row["profile"],
            "panel_role": row["panel_role"],
            "n_HL": row["n_HL"],
            "n_HH": row["n_HH"],
            "n_LH": row["n_LH"],
            "n_LL": row["n_LL"],
            "w_HL": row["w_HL"],
            "w_HH": row["w_HH"],
            "w_LH": row["w_LH"],
            "w_LL": row["w_LL"],
            "rho_mix": row["rho_mix"],
            "H_mix": row["H_mix"],
            "component_weighted_rho": row["component_weighted_rho"],
            "component_weighted_H": row["component_weighted_H"],
            "h_only_rank_score": row["h_only_rank_score"],
            "best_single_quadrant_rank_score": row["best_single_quadrant_rank_score"],
        }
        for predictor in CURVE_PREDICTOR_IDS:
            for budget, value in zip(BUDGETS, row[predictor], strict=True):
                payload[f"{predictor}_{budget}"] = value
        rows.append(payload)
    return rows


def go_no_go(power: dict, pairwise: list[dict], seed_spread: dict) -> dict:
    primary = next(
        row for row in power["mde_rows"] if row["panel_size"] == 6 and row["n_seeds"] == 2
    )
    plugin_vs_outcome = next(
        row
        for row in pairwise
        if {row["predictor_a"], row["predictor_b"]}
        == {"plugin_rho_h", "component_weighted_outcome"}
    )
    plugin_vs_coord = next(
        row
        for row in pairwise
        if {row["predictor_a"], row["predictor_b"]}
        == {"plugin_rho_h", "component_weighted_coordinates"}
    )
    separation = float(plugin_vs_outcome["predicted_curve_rmse_pp"])
    mde = float(primary["rmse_mde_pp"])
    recommend_seeds = 2
    if separation < mde:
        three = next(
            row for row in power["mde_rows"] if row["panel_size"] == 6 and row["n_seeds"] == 3
        )
        recommend_seeds = 3 if separation >= float(three["rmse_mde_pp"]) else 4
    decision = "go" if separation >= mde or recommend_seeds > 2 else "no_go_until_more_seeds"
    if separation < mde and recommend_seeds == 4:
        four = next(
            row for row in power["mde_rows"] if row["panel_size"] == 6 and row["n_seeds"] == 4
        )
        if separation < float(four["rmse_mde_pp"]):
            decision = "no_go_primary_pair_below_mde"
    return {
        "schema": "mathematics-prospective-panel-go-no-go-v1",
        "primary_panel_size": 6,
        "primary_pair": "plugin_rho_h vs component_weighted_outcome",
        "predicted_curve_rmse_pp": separation,
        "plugin_vs_coordinate_average_rmse_pp": float(plugin_vs_coord["predicted_curve_rmse_pp"]),
        "rmse_mde_k6_s2_pp": mde,
        "top1_regret_mde_k6_s2_pp": float(primary["top1_regret_mde_pp"]),
        "rmse_permutation_floor_k6": float(primary["rmse_permutation_floor"]),
        "top1_regret_permutation_floor_k6": float(primary["top1_regret_permutation_floor"]),
        "sigma_seed_pp": float(seed_spread["sigma_seed_pp"]),
        "two_seed_mean_se_pp": float(seed_spread["two_seed_mean_se_pp"]),
        "recommended_seeds_per_mixture": recommend_seeds,
        "recommended_rl_runs": 6 * recommend_seeds,
        "decision": decision,
        "regret_floor_note": (
            "The exact top-1 regret permutation floor on the primary K=6 panel is 1/6, "
            "which is above alpha = 0.05. Primary inference uses mixture-curve RMSE."
        ),
    }


def run(output_dir: Path | None = None) -> dict:
    out = RESULTS if output_dir is None else output_dir
    out.mkdir(parents=True, exist_ok=True)
    mixtures, meta = assemble_library()
    seed_spread = fourteen_b_seed_spread()
    primary_forecasts, primary_mixtures = forecasts_for(mixtures, PRIMARY_IDS)
    ranking = ranking_score_maps(PRIMARY_IDS, primary_forecasts, primary_mixtures)
    pairwise = pairwise_distinguishability(
        primary_forecasts, ranking, float(seed_spread["sigma_seed_pp"])
    )
    library_forecasts, _ = forecasts_for(mixtures, LIBRARY_IDS)
    power = run_power_analysis(
        library_forecasts,
        LIBRARY_IDS,
        float(seed_spread["sigma_seed_pp"]),
    )
    dry_run = run_scorer_dry_run(PRIMARY_IDS, primary_forecasts, ranking)
    decision = go_no_go(power, pairwise, seed_spread)

    frozen = {
        "schema": "mathematics-prospective-panel-frozen-forecasts-v1",
        "status": "declared before prospective RL runs exist",
        "primary_mixture_ids": list(PRIMARY_IDS),
        "library_mixture_ids": list(LIBRARY_IDS),
        "laws": meta["laws"],
        "sanity": meta["sanity"],
        "mixtures": [
            {
                "mixture_id": row["mixture_id"],
                "profile": row["profile"],
                "panel_role": row["panel_role"],
                "counts": {
                    "HL": row["n_HL"],
                    "HH": row["n_HH"],
                    "LH": row["n_LH"],
                    "LL": row["n_LL"],
                },
                "weights": {cell: row[f"w_{cell}"] for cell in CELLS},
                "rho_mix": row["rho_mix"],
                "H_mix": row["H_mix"],
                "predictions": {predictor: row[predictor] for predictor in CURVE_PREDICTOR_IDS},
                "component_weighted_rho": row["component_weighted_rho"],
                "component_weighted_H": row["component_weighted_H"],
            }
            for row in mixtures
        ],
        "uses_14b_rl_outcomes_for_fitting": False,
        "uses_uniform_mixture_outcomes": False,
    }
    write_json(out / "frozen_forecasts.json", frozen)
    write_json(out / "uniform_reconstruction_sanity.json", meta["sanity"])
    write_json(out / "seed_spread.json", seed_spread)
    write_json(out / "power_analysis.json", power)
    write_json(out / "pairwise_distinguishability.json", {"rows": pairwise})
    write_json(out / "scorer_dry_run.json", dry_run)
    write_json(out / "go_no_go.json", decision)
    write_json(
        out / "protocol_snapshot.json",
        {
            "status": load_protocol()["status"],
            "primary_mixture_ids": list(PRIMARY_IDS),
            "library_mixture_ids": list(LIBRARY_IDS),
            "nested_panels": {
                str(size): nested_panel_ids(LIBRARY_IDS, size) for size in (4, 6, 8, 12)
            },
        },
    )

    design_fields = [
        "mixture_id",
        "profile",
        "panel_role",
        "n_HL",
        "n_HH",
        "n_LH",
        "n_LL",
        "w_HL",
        "w_HH",
        "w_LH",
        "w_LL",
        "rho_mix",
        "H_mix",
        "component_weighted_rho",
        "component_weighted_H",
        "h_only_rank_score",
        "best_single_quadrant_rank_score",
    ]
    for predictor in CURVE_PREDICTOR_IDS:
        for budget in BUDGETS:
            design_fields.append(f"{predictor}_{budget}")
    write_csv(out / "panel_design.csv", design_fields, panel_design_rows(mixtures))
    write_csv(
        out / "power_mde.csv",
        [
            "panel_size",
            "n_seeds",
            "sigma_seed_pp",
            "s_seed_mean_se_pp",
            "rmse_mde_pp",
            "rmse_power_at_mde",
            "rmse_power_mc_se",
            "rmse_type_i_error_at_zero_gap",
            "top1_regret_mde_pp",
            "top1_power_at_mde",
            "top1_power_mc_se",
            "rmse_permutation_floor",
            "top1_regret_permutation_floor",
            "n_monte_carlo",
            "alpha",
            "target_power",
        ],
        power["mde_rows"],
    )
    write_csv(
        out / "permutation_floors.csv",
        [
            "panel_size",
            "n_labelings",
            "rmse_permutation_floor",
            "top1_regret_permutation_floor",
            "rmse_floor_formula",
            "regret_floor_formula",
            "rmse_floor_reaches_alpha_0p05",
            "regret_floor_reaches_alpha_0p05",
        ],
        power["permutation_floors"],
    )
    pairwise_fields = [
        "predictor_a",
        "predictor_b",
        "predicted_curve_rmse_pp",
        "top1_choice_a",
        "top1_choice_b",
        "top1_choice_disagreement",
        "curve_rmse_over_s2_se",
        "exceeds_s2_noise_floor",
        "curve_rmse_over_s3_se",
        "exceeds_s3_noise_floor",
        "curve_rmse_over_s4_se",
        "exceeds_s4_noise_floor",
    ]
    write_csv(out / "pairwise_distinguishability.csv", pairwise_fields, pairwise)
    summary = {
        "schema": "mathematics-prospective-panel-summary-v1",
        "status": "declared before prospective RL runs exist",
        "n_primary_mixtures": 6,
        "n_library_mixtures": 12,
        "uniform_rho": meta["sanity"]["reconstructed_rho"],
        "uniform_H": meta["sanity"]["reconstructed_H"],
        "best_single_quadrant": meta["sanity"]["best_single_quadrant"],
        "sigma_seed_pp": seed_spread["sigma_seed_pp"],
        "mean_abs_seed_difference_pp": seed_spread["mean_abs_seed_difference_pp"],
        "max_abs_seed_difference_pp": seed_spread["max_abs_seed_difference_pp"],
        "plugin_vs_outcome_rmse_pp": decision["predicted_curve_rmse_pp"],
        "rmse_mde_k6_s2_pp": decision["rmse_mde_k6_s2_pp"],
        "top1_regret_mde_k6_s2_pp": decision["top1_regret_mde_k6_s2_pp"],
        "rmse_permutation_floor_k4": 1.0 / 24.0,
        "top1_regret_permutation_floor_k4": 0.25,
        "rmse_permutation_floor_k6": 1.0 / 720.0,
        "top1_regret_permutation_floor_k6": 1.0 / 6.0,
        "scorer_recovered_all_planted_winners": dry_run["all_primary_winners_recovered"],
        "scorer_starting_policy_kill": dry_run["starting_policy_plant_kill"],
        "decision": decision["decision"],
        "recommended_seeds_per_mixture": decision["recommended_seeds_per_mixture"],
        "recommended_rl_runs": decision["recommended_rl_runs"],
        "uses_uniform_mixture_outcomes": False,
    }
    write_json(out / "panel_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run(args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
