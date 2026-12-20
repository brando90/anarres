#!/usr/bin/env python3
"""Issue #122 Stage 1: CPU-only retrospective power-law evaluation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

STAGE_ROOT = Path(__file__).resolve().parent
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from data import (  # noqa: E402
    BUDGETS,
    CELLS,
    FIT_SCALES,
    SCALE_PARAMS,
    assert_fit_partition,
    cell_mean_curve,
    interpolate_utility,
    load_released_14b_forecast,
    load_released_14b_score,
    load_summary_scores,
    load_trajectories,
    load_uniform_audit,
    load_uniform_stress_test,
    starting_policy_pass_at_1,
)
from lrt import (  # noqa: E402
    bootstrap_nested_joint_lrt,
    bootstrap_two_term_lrt,
    calibrate_token_lrt,
)
from metrics import rmse_pp, score_curve  # noqa: E402
from models import (  # noqa: E402
    D_REF,
    N_REF,
    fit_joint,
    fit_nested_joint,
    fit_one_term,
    fit_two_term,
    predict_joint,
    predict_nested_joint,
    predict_one_term,
    predict_two_term,
    rmse,
)

RESULTS = STAGE_ROOT / "results"
PROTOCOL = json.loads((STAGE_ROOT / "protocol.json").read_text())
SEEDS = PROTOCOL["seeds"]


def _json_dump(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def load_fit_records() -> list[dict]:
    records = load_trajectories(FIT_SCALES, allow_held_out=False)
    assert_fit_partition(records)
    return records


def _cell_records(records: list[dict], cell: str, scales: tuple[str, ...] | None = None) -> list[dict]:
    allowed = set(scales) if scales is not None else None
    return [
        row
        for row in records
        if row["cell"] == cell and (allowed is None or row["scale"] in allowed)
    ]


def fit_cell_models(records: list[dict], cell: str) -> dict:
    rows = _cell_records(records, cell)
    n_params = np.array([row["n_params"] for row in rows])
    tokens = np.array([row["generated_action_tokens"] for row in rows])
    error = np.array([row["error"] for row in rows])
    joint = fit_joint(n_params, tokens, error)
    nested = fit_nested_joint(n_params, tokens, error)
    token_one = fit_one_term(tokens, error, xref=D_REF, family="one_term_D")
    token_two = None
    token_two_error = None
    try:
        token_two = fit_two_term(tokens, error, xref=D_REF, family="two_term_D")
    except ValueError as exc:
        token_two_error = str(exc)
    scale_fits = {}
    scales_present = tuple(sorted({row["scale"] for row in rows}, key=FIT_SCALES.index))
    for budget in BUDGETS:
        xs = []
        ys = []
        for scale in scales_present:
            curve = cell_mean_curve(records, scale, cell)
            # Convert interpolated utility back to error using the scale-matched pi0.
            utility = interpolate_utility(curve, budget)
            pi0 = curve[0]["pi0"]
            pass_at_1 = pi0 + utility / 100.0
            xs.append(SCALE_PARAMS[scale])
            ys.append(1.0 - pass_at_1)
        xs_arr = np.array(xs)
        ys_arr = np.array(ys)
        one_n = fit_one_term(xs_arr, ys_arr, xref=N_REF, family="one_term_N")
        two_n = None
        two_n_error = None
        try:
            two_n = fit_two_term(xs_arr, ys_arr, xref=N_REF, family="two_term_N")
        except ValueError as exc:
            two_n_error = str(exc)
        scale_fits[str(budget)] = {
            "one_term_N": one_n.to_dict(),
            "two_term_N": None if two_n is None else two_n.to_dict(),
            "two_term_N_error": two_n_error,
            "n_distinct": len(scales_present),
        }
    return {
        "cell": cell,
        "n_points": len(rows),
        "joint_N_D": joint.to_dict(),
        "nested_joint_fast_N": nested.to_dict(),
        "one_term_D": token_one.to_dict(),
        "two_term_D": None if token_two is None else token_two.to_dict(),
        "two_term_D_error": token_two_error,
        "budget_scale_laws": scale_fits,
        "in_sample_rmse_error": {
            "joint_N_D": rmse(
                error,
                predict_joint(
                    n_params,
                    tokens,
                    joint.E,
                    joint.params["A"],
                    joint.params["alpha"],
                    joint.params["B"],
                    joint.params["beta"],
                ),
            ),
            "nested_joint_fast_N": rmse(
                error,
                predict_nested_joint(
                    n_params,
                    tokens,
                    nested.E,
                    nested.params["A"],
                    nested.params["alpha"],
                    nested.params["B"],
                    nested.params["beta"],
                    nested.params["C"],
                    nested.params["gamma"],
                ),
            ),
        },
    }


def predict_error(model_name: str, fit: dict, n_params: float, tokens: float, budget: int) -> float:
    if model_name == "joint_N_D":
        params = fit["joint_N_D"]
        return float(
            predict_joint(
                np.array([n_params]),
                np.array([tokens]),
                params["E"],
                params["params"]["A"],
                params["params"]["alpha"],
                params["params"]["B"],
                params["params"]["beta"],
            )[0]
        )
    if model_name == "nested_joint_fast_N":
        params = fit["nested_joint_fast_N"]
        return float(
            predict_nested_joint(
                np.array([n_params]),
                np.array([tokens]),
                params["E"],
                params["params"]["A"],
                params["params"]["alpha"],
                params["params"]["B"],
                params["params"]["beta"],
                params["params"]["C"],
                params["params"]["gamma"],
            )[0]
        )
    if model_name == "one_term_N":
        params = fit["budget_scale_laws"][str(budget)]["one_term_N"]
        return float(
            predict_one_term(
                np.array([n_params]),
                params["E"],
                params["params"]["A"],
                params["params"]["alpha"],
                N_REF,
            )[0]
        )
    if model_name == "two_term_N":
        packed = fit["budget_scale_laws"][str(budget)]["two_term_N"]
        if packed is None:
            raise ValueError("two-term N model is unavailable")
        return float(
            predict_two_term(
                np.array([n_params]),
                packed["E"],
                packed["params"]["A"],
                packed["params"]["alpha"],
                packed["params"]["B"],
                packed["params"]["beta"],
                N_REF,
            )[0]
        )
    raise ValueError(f"unknown model {model_name}")


def error_to_utility_pp(error: float, pi0: float) -> float:
    pass_at_1 = min(max(1.0 - error, 0.0), 1.0)
    return 100.0 * (pass_at_1 - pi0)


def loso_select(records: list[dict]) -> dict:
    families = ["joint_N_D", "nested_joint_fast_N", "one_term_N"]
    fold_scores = {family: [] for family in families}
    for held in FIT_SCALES:
        train_scales = tuple(scale for scale in FIT_SCALES if scale != held)
        train = [row for row in records if row["scale"] in train_scales]
        pi0 = starting_policy_pass_at_1(held, allow_held_out=False)
        observed = []
        predicted = {family: [] for family in families}
        for cell in CELLS:
            fit = fit_cell_models(train, cell)
            curve = cell_mean_curve(records, held, cell)
            for budget in BUDGETS:
                observed.append(interpolate_utility(curve, budget))
                for family in families:
                    error = predict_error(family, fit, SCALE_PARAMS[held], float(budget), budget)
                    predicted[family].append(error_to_utility_pp(error, pi0))
        for family in families:
            fold_scores[family].append(
                {
                    "held_out_fit_scale": held,
                    "rmse_pp": rmse_pp(observed, predicted[family]),
                }
            )
    summary = []
    for family in families:
        mean_rmse = float(np.mean([row["rmse_pp"] for row in fold_scores[family]]))
        summary.append({"family": family, "mean_loso_rmse_pp": mean_rmse, "folds": fold_scores[family]})
    summary.sort(key=lambda row: (row["mean_loso_rmse_pp"], row["family"]))
    return {
        "selection_metric": "mean leave-one-fit-scale-out utility RMSE on 1.7B, 4B, and 8B",
        "held_out_14b_used": False,
        "candidates": summary,
        "selected_family": summary[0]["family"],
    }


def run_controls(records: list[dict]) -> dict:
    hh = [row for row in records if row["scale"] == "8b" and row["cell"] == "HH"]
    hh = sorted(hh, key=lambda row: (row["seed"], row["step"]))
    x = np.array([row["generated_action_tokens"] for row in hh])
    y = np.array([row["error"] for row in hh])
    one = fit_one_term(x, y, xref=D_REF, family="one_term_D")
    sigma = float(np.sqrt(max(one.rss, 1e-12) / max(len(y) - 3, 1)))
    calibration = calibrate_token_lrt(
        x,
        n_null=24,
        n_power=16,
        B=39,
        seed=SEEDS["null_calibration"],
        sigma=max(sigma, 0.005),
    )
    additive_pass = calibration["additive_null_rejection_rate"] <= PROTOCOL["controls_first"][
        "null_gate_max_rejection"
    ]
    ar1_pass = calibration["ar1_null_rejection_rate"] <= PROTOCOL["controls_first"][
        "null_gate_max_rejection"
    ]
    power_pass = calibration["power_detection_rate"] >= PROTOCOL["controls_first"][
        "power_gate_min_detection"
    ]
    real_token = {}
    real_nested = {}
    rng_seed = SEEDS["bootstrap"]
    for cell in CELLS:
        rows = _cell_records(records, cell)
        tokens = np.array([row["generated_action_tokens"] for row in rows])
        error = np.array([row["error"] for row in rows])
        n_params = np.array([row["n_params"] for row in rows])
        real_token[cell] = bootstrap_two_term_lrt(
            tokens,
            error,
            xref=D_REF,
            family="D",
            B=39,
            rng=np.random.default_rng(rng_seed + CELLS.index(cell)),
        ).to_dict()
        real_nested[cell] = bootstrap_nested_joint_lrt(
            n_params,
            tokens,
            error,
            B=19,
            rng=np.random.default_rng(rng_seed + 10 + CELLS.index(cell)),
        ).to_dict()
    n_only = {
        "testable": False,
        "reason": (
            "The fit partition has three model scales, so an N-only two-term ladder "
            "has three distinct sizes and cannot support a five-parameter test."
        ),
        "distinct_N": 3,
    }
    gates_pass = bool(additive_pass and power_pass)
    return {
        "token_design": {
            "scale": "8b",
            "cell": "HH",
            "n_points": int(x.size),
            "sigma_hat": sigma,
        },
        "calibration": calibration,
        "gates": {
            "additive_null_pass": additive_pass,
            "ar1_null_reported": True,
            "ar1_null_pass": ar1_pass,
            "power_pass": power_pass,
            "controls_first_pass": gates_pass,
            "null_gate_max_rejection": PROTOCOL["controls_first"]["null_gate_max_rejection"],
            "power_gate_min_detection": PROTOCOL["controls_first"]["power_gate_min_detection"],
        },
        "n_only_two_term_lrt": n_only,
        "real_token_lrt_by_cell": real_token,
        "real_nested_lrt_by_cell": real_nested,
        "interpret_two_term": gates_pass,
    }


def freeze_predictions(records: list[dict], selected_family: str) -> dict:
    fits = {cell: fit_cell_models(records, cell) for cell in CELLS}
    predictions = []
    for cell in CELLS:
        for budget in BUDGETS:
            error = predict_error(
                selected_family, fits[cell], SCALE_PARAMS["14b"], float(budget), budget
            )
            predictions.append(
                {
                    "cell": cell,
                    "generated_action_tokens": budget,
                    "predicted_error": error,
                    "model": selected_family,
                }
            )
    persistence = []
    mean_utility = []
    for cell in CELLS:
        curve_8b = cell_mean_curve(records, "8b", cell)
        fit_utils = []
        for scale in FIT_SCALES:
            curve = cell_mean_curve(records, scale, cell)
            for budget in BUDGETS:
                fit_utils.append(interpolate_utility(curve, budget))
        cell_mean = float(np.mean(fit_utils))
        for budget in BUDGETS:
            persistence.append(
                {
                    "cell": cell,
                    "generated_action_tokens": budget,
                    "predicted_utility_pp": interpolate_utility(curve_8b, budget),
                }
            )
            mean_utility.append(
                {
                    "cell": cell,
                    "generated_action_tokens": budget,
                    "predicted_utility_pp": cell_mean,
                }
            )
    payload = {
        "status": "FROZEN_BEFORE_HELD_OUT_14B_SCORING",
        "selected_family": selected_family,
        "uses_14b_rl_outcomes": False,
        "cell_fits": fits,
        "selected_predictions": predictions,
        "eight_b_utility_persistence": persistence,
        "fit_scale_mean_utility": mean_utility,
    }
    _json_dump(RESULTS / "frozen_14b_predictions.json", payload)
    return payload


def _index_predictions(rows: list[dict], value_key: str) -> dict[tuple[str, int], float]:
    return {(row["cell"], int(row["generated_action_tokens"])): float(row[value_key]) for row in rows}


def score_held_out(frozen: dict) -> dict:
    score = load_released_14b_score()
    forecast = load_released_14b_forecast()
    pi0 = float(score["pi0_pass_at_1"])
    observed_points = []
    rho_points = []
    selected_points = []
    persist_points = []
    mean_points = []
    selected_map = {
        (row["cell"], int(row["generated_action_tokens"])): row for row in frozen["selected_predictions"]
    }
    persist_map = _index_predictions(frozen["eight_b_utility_persistence"], "predicted_utility_pp")
    mean_map = _index_predictions(frozen["fit_scale_mean_utility"], "predicted_utility_pp")
    forecast_map = {
        (row["cell"], int(row["generated_action_tokens"])): float(row["predicted_utility_pp"])
        for row in forecast["predictions"]
    }
    for row in score["forecast_vs_observed"]:
        key = (row["cell"], int(row["generated_action_tokens"]))
        observed = float(row["observed_utility_pp"])
        observed_points.append(observed)
        rho_points.append(
            {
                "cell": row["cell"],
                "generated_action_tokens": key[1],
                "observed_utility_pp": observed,
                "predicted_utility_pp": forecast_map[key],
            }
        )
        selected_error = selected_map[key]["predicted_error"]
        selected_points.append(
            {
                "cell": row["cell"],
                "generated_action_tokens": key[1],
                "observed_utility_pp": observed,
                "predicted_utility_pp": error_to_utility_pp(selected_error, pi0),
                "predicted_error": selected_error,
            }
        )
        persist_points.append(
            {
                "cell": row["cell"],
                "generated_action_tokens": key[1],
                "observed_utility_pp": observed,
                "predicted_utility_pp": persist_map[key],
            }
        )
        mean_points.append(
            {
                "cell": row["cell"],
                "generated_action_tokens": key[1],
                "observed_utility_pp": observed,
                "predicted_utility_pp": mean_map[key],
            }
        )
    uniform_rows = load_uniform_stress_test()
    audit = load_uniform_audit()
    rho_uniform = next(
        item for item in audit["prespecified_model_transfer_to_uniform"] if item["model"] == "joint_signal_density_coverage"
    )
    # Power-law transfer uses the arithmetic mean of the four cell predictions.
    uniform_eval = []
    for row in uniform_rows:
        budget = int(row["budget_tokens"])
        cell_preds = [
            error_to_utility_pp(selected_map[(cell, budget)]["predicted_error"], pi0) for cell in CELLS
        ]
        uniform_eval.append(
            {
                "generated_action_tokens": budget,
                "observed_utility_pp": float(row["uniform_observed_utility_pp"]),
                "predicted_utility_pp": float(np.mean(cell_preds)),
                "rho_h_predicted_utility_pp": float(row["uniform_forecast_utility_pp"]),
            }
        )
    selected_score = score_curve(selected_points)
    rho_score = score_curve(rho_points)
    persist_score = score_curve(persist_points)
    mean_score = score_curve(mean_points)
    uniform_rmse = rmse_pp(
        [row["observed_utility_pp"] for row in uniform_eval],
        [row["predicted_utility_pp"] for row in uniform_eval],
    )
    rho_uniform_rmse = float(rho_uniform["rmse_pp"])
    released = load_summary_scores()
    comparison = {
        "selected_family": frozen["selected_family"],
        "held_out_14b": {
            "selected_power_law": selected_score,
            "rho_H_predictor": rho_score,
            "eight_b_utility_persistence": persist_score,
            "fit_scale_mean_utility": mean_score,
            "released_rho_H_rmse_pp": released["fourteen_b"]["curve_rmse"],
            "released_rho_H_mean_allocation_regret_pp": released["fourteen_b"]["mean_allocation_regret"],
        },
        "uniform_mixture_transfer": {
            "power_law_mean_of_cells_rmse_pp": uniform_rmse,
            "rho_H_rmse_pp": rho_uniform_rmse,
            "released_status": "composition-transfer-failed",
            "points": uniform_eval,
            "other_released_predictors": audit["prespecified_model_transfer_to_uniform"],
        },
        "selected_points": selected_points,
        "rho_H_points": rho_points,
    }
    _json_dump(RESULTS / "heldout_14b_scores.json", comparison)
    _write_csv(
        RESULTS / "heldout_14b_curve.csv",
        selected_points,
        [
            "cell",
            "generated_action_tokens",
            "observed_utility_pp",
            "predicted_utility_pp",
            "predicted_error",
        ],
    )
    _write_csv(
        RESULTS / "uniform_mixture_transfer.csv",
        uniform_eval,
        [
            "generated_action_tokens",
            "observed_utility_pp",
            "predicted_utility_pp",
            "rho_h_predicted_utility_pp",
        ],
    )
    return comparison


def stage2_verdict(controls: dict, scores: dict) -> dict:
    selected_rmse = scores["held_out_14b"]["selected_power_law"]["curve_rmse_pp"]
    rho_rmse = scores["held_out_14b"]["rho_H_predictor"]["curve_rmse_pp"]
    mixture_power = scores["uniform_mixture_transfer"]["power_law_mean_of_cells_rmse_pp"]
    mixture_rho = scores["uniform_mixture_transfer"]["rho_H_rmse_pp"]
    gates = controls["gates"]["controls_first_pass"]
    match_or_improve_rmse = selected_rmse <= rho_rmse
    match_or_improve_mixture = mixture_power <= mixture_rho
    promote = bool(gates and (match_or_improve_rmse or match_or_improve_mixture))
    if not gates:
        decision = "DO_NOT_OPEN_STAGE_2_RFC"
        reason = (
            "Controls-first gates failed, so a two-term improvement is not interpretable "
            "and Stage 2 promotion is closed."
        )
    elif promote:
        decision = "STAGE_2_RFC_ELIGIBLE"
        reason = (
            "Controls passed and the selected power-law family matched or improved "
            "held-out 14B RMSE or uniform-mixture transfer against the (rho, H) predictor."
        )
    else:
        decision = "DO_NOT_OPEN_STAGE_2_RFC"
        reason = (
            "Controls passed, and the selected power-law family did not match or improve "
            "held-out 14B RMSE or uniform-mixture transfer against the (rho, H) predictor."
        )
    return {
        "decision": decision,
        "reason": reason,
        "controls_first_pass": gates,
        "selected_14b_rmse_pp": selected_rmse,
        "rho_H_14b_rmse_pp": rho_rmse,
        "power_law_uniform_rmse_pp": mixture_power,
        "rho_H_uniform_rmse_pp": mixture_rho,
        "match_or_improve_14b_rmse": match_or_improve_rmse,
        "match_or_improve_mixture_transfer": match_or_improve_mixture,
        "promote_to_stage2_rfc": promote,
    }


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    records = load_fit_records()
    _json_dump(
        RESULTS / "fit_partition_summary.json",
        {
            "n_seed_checkpoints": len(records),
            "scales": sorted({row["scale"] for row in records}),
            "cells": sorted({row["cell"] for row in records}),
            "held_out_excluded": True,
        },
    )
    selection = loso_select(records)
    _json_dump(RESULTS / "model_selection.json", selection)
    controls = run_controls(records)
    _json_dump(RESULTS / "controls.json", controls)
    frozen = freeze_predictions(records, selection["selected_family"])
    scores = score_held_out(frozen)
    verdict = stage2_verdict(controls, scores)
    summary = {
        "protocol": PROTOCOL["schema"],
        "selected_family": selection["selected_family"],
        "controls_first_pass": controls["gates"]["controls_first_pass"],
        "held_out_14b_rmse_pp": scores["held_out_14b"]["selected_power_law"]["curve_rmse_pp"],
        "rho_H_14b_rmse_pp": scores["held_out_14b"]["rho_H_predictor"]["curve_rmse_pp"],
        "uniform_power_law_rmse_pp": scores["uniform_mixture_transfer"]["power_law_mean_of_cells_rmse_pp"],
        "uniform_rho_H_rmse_pp": scores["uniform_mixture_transfer"]["rho_H_rmse_pp"],
        "stage2": verdict,
    }
    _json_dump(RESULTS / "stage1_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
