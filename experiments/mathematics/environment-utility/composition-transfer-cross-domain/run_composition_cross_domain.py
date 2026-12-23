#!/usr/bin/env python3
"""Cross-domain mixture composition-transfer and synergy-law test on 915 Marin Grug mixtures + Math
14B.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
MARIN_DIR = REPO_ROOT / "experiments/surrogate-models/prospective-marin-rl-mixture-v1"
MATH_PANEL_CSV = HERE.parent / "composition-transfer-prospective-panel/results/panel_design.csv"
RESULTS_DIR = HERE / "results"
PROTOCOL_PATH = HERE / "PROTOCOL.json"

SEED = 20261223
BOOTSTRAP_SAMPLES = 5000
RIDGE_ALPHA = 100.0
POLY_ALPHA = 10.0


def _load_grug() -> Any:
    spec = importlib.util.spec_from_file_location(
        "anarres_grug_mod2", MARIN_DIR / "run_grug_swarm_baselines.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GRUG = _load_grug()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shannon_entropy(weights: np.ndarray) -> np.ndarray:
    """Compute natural-log Shannon entropy H(w) = -sum_{w_i > 0} w_i ln(w_i) per row."""
    w = np.maximum(weights, 0.0)
    row_sums = np.sum(w, axis=1, keepdims=True)
    row_sums[row_sums <= 0.0] = 1.0
    p = w / row_sums
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, -p * np.log(p), 0.0)
    return np.sum(terms, axis=1)


def entropy_features(x: np.ndarray) -> np.ndarray:
    """Extract phase-wise entropy, effective source count, support size, and Hellinger shift."""
    w0 = x[:, :200]
    w1 = x[:, 200:]
    h0 = shannon_entropy(w0)
    h1 = shannon_entropy(w1)
    supp0 = np.sum(w0 > 1e-12, axis=1).astype(float)
    supp1 = np.sum(w1 > 1e-12, axis=1).astype(float)
    p0 = w0 / np.maximum(np.sum(w0, axis=1, keepdims=True), 1e-12)
    p1 = w1 / np.maximum(np.sum(w1, axis=1, keepdims=True), 1e-12)
    hell_shift = np.sqrt(
        0.5 * np.sum((np.sqrt(np.maximum(p0, 0.0)) - np.sqrt(np.maximum(p1, 0.0))) ** 2, axis=1)
    )
    return np.column_stack(
        [
            h0,
            h1,
            np.log1p(supp0),
            np.log1p(supp1),
            np.exp(h0),
            np.exp(h1),
            hell_shift,
        ]
    )


def poly2_kernel_predictor(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
) -> np.ndarray:
    """Degree-2 polynomial kernel ridge: linear + all pairwise interactions w_i w_j (exact dual)."""
    y_mean = train_y.mean(axis=0)
    y_scale = train_y.std(axis=0)
    y_scale[y_scale < 1e-12] = 1.0
    y = (train_y - y_mean) / y_scale
    k_train = (1.0 + train_x @ train_x.T) ** 2
    k_train.flat[:: len(k_train) + 1] += POLY_ALPHA
    coeffs = np.linalg.solve(k_train, y)
    k_test = (1.0 + test_x @ train_x.T) ** 2
    return y_mean + y_scale * (k_test @ coeffs)


def _fold_regrets(
    observed: np.ndarray, predicted: np.ndarray, folds: np.ndarray
) -> dict[str, float]:
    out: dict[str, float] = {}
    for f in sorted(set(folds)):
        idx = np.where(folds == f)[0]
        of, pf = observed[idx], predicted[idx]
        best = np.min(of, axis=0)
        worst = np.max(of, axis=0)
        chosen = np.argmin(pf, axis=0)
        chosen_obs = of[chosen, np.arange(of.shape[1])]
        span = worst - best
        reg = np.divide(chosen_obs - best, span, out=np.zeros_like(span), where=span > 0)
        out[str(f)] = float(np.mean(reg))
    return out


def _paired_family_bootstrap(
    base_by_fold: dict[str, float],
    cand_by_fold: dict[str, float],
    lower_is_better: bool = True,
) -> dict[str, Any]:
    fams = sorted(set(base_by_fold) & set(cand_by_fold))
    b = np.asarray([base_by_fold[f] for f in fams], dtype=float)
    c = np.asarray([cand_by_fold[f] for f in fams], dtype=float)
    deltas = (b - c) if lower_is_better else (c - b)
    obs = float(np.mean(deltas))
    rng = np.random.default_rng(SEED)
    draws = rng.choice(deltas, size=(BOOTSTRAP_SAMPLES, len(deltas)), replace=True).mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(BOOTSTRAP_SAMPLES, len(deltas)))
    null_means = (signs * deltas[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(null_means) >= abs(obs) - 1e-15) + 1) / (BOOTSTRAP_SAMPLES + 1))
    return {
        "families": len(fams),
        "improvement_mean": obs,
        "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "p_two_sided": p_val,
        "families_improved": int(np.sum(deltas > 1e-12)),
        "families_worsened": int(np.sum(deltas < -1e-12)),
    }


def analyze_math_panel_entropy() -> list[dict[str, Any]]:
    """Compute Shannon entropy H(w), exp(H(w)), and pairwise diversity for frozen Math 14B panel."""
    rows_out = []
    # Load opened uniform-mixture observed & predicted values directly from released stress-test CSV
    uniform_csv = (
        HERE.parent / "results/independent_candidate/14b_uniform_candidate_stress_test.csv"
    )
    with uniform_csv.open() as uf:
        u_rows = {int(r["budget_tokens"]): r for r in csv.DictReader(uf)}
    u24 = u_rows[24000000]
    u_w = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
    u_plugin = float(u24["uniform_forecast_utility_pp"])
    u_obs = float(u24["uniform_observed_utility_pp"])
    rows_out.append(
        {
            "mixture_id": "OPENED_uniform_14b",
            "panel_role": "opened_reference_not_prospective",
            "shannon_entropy_H_w": float(-np.sum(u_w * np.log(u_w))),
            "effective_sources_exp_H_w": float(np.exp(-np.sum(u_w * np.log(u_w)))),
            "pairwise_diversity_1_minus_sum_w2": float(1.0 - np.sum(u_w**2)),
            "plugin_24m": u_plugin,
            "outcome_avg_24m": None,
            "observed_24m": u_obs,
            "gap_reference_minus_plugin_24m": u_obs - u_plugin,
        }
    )
    with MATH_PANEL_CSV.open() as f:
        for r in csv.DictReader(f):
            w = np.array(
                [float(r["w_HL"]), float(r["w_HH"]), float(r["w_LH"]), float(r["w_LL"])],
                dtype=float,
            )
            h_w = float(-np.sum(w * np.log(w)))
            p_24 = float(r["plugin_rho_h_24000000"])
            o_24 = float(r["component_weighted_outcome_24000000"])
            rows_out.append(
                {
                    "mixture_id": r["mixture_id"],
                    "panel_role": r["panel_role"],
                    "shannon_entropy_H_w": h_w,
                    "effective_sources_exp_H_w": float(math.exp(h_w)),
                    "pairwise_diversity_1_minus_sum_w2": float(1.0 - np.sum(w**2)),
                    "plugin_24m": p_24,
                    "outcome_avg_24m": o_24,
                    "observed_24m": None,
                    "gap_reference_minus_plugin_24m": o_24 - p_24,
                }
            )
    return rows_out


def run_all() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    inputs = GRUG.read_rows(GRUG.INPUTS)
    labels_by_key = {row["record_key"]: row for row in GRUG.read_rows(GRUG.LABELS)}
    x = np.asarray(
        [
            row["prediction_time"]["phase0_cell_weights"]
            + row["prediction_time"]["phase1_cell_weights"]
            for row in inputs
        ],
        dtype=float,
    )
    content_basis = np.asarray(GRUG.read_gzip_json(GRUG.CONTENT)["matrix"], dtype=float)
    content_x = np.concatenate([x[:, :200] @ content_basis, x[:, 200:] @ content_basis], axis=1)
    y = np.asarray(
        [
            [outcome["value"] for outcome in labels_by_key[row["record_key"]]["outcomes"]]
            for row in inputs
        ],
        dtype=float,
    )
    lineages = np.asarray([row["lineage_key"] for row in inputs])
    folds = np.asarray([row["design_family"] for row in inputs])

    ent_feats = entropy_features(x)
    x_plus_ent = np.concatenate([x, ent_feats], axis=1)

    model_specs = {
        "M1_linear_component_weights": (x, GRUG.ridge_predictor),
        "M2_linear_plus_entropy_synergy": (x_plus_ent, GRUG.ridge_predictor),
        "M3_linear_plus_pairwise_quadratic": (x, poly2_kernel_predictor),
        "M4_plugin_content_linear": (content_x, GRUG.ridge_predictor),
        "M5_hellinger_rbf_nonlinear": (content_x, GRUG.kernel_predictor),
    }

    # Verify exact reproduction of released Marin Grug content_hellinger_rbf_kernel
    released = json.loads((MARIN_DIR / "GRUG_SWARM_BASELINE_RESULTS.json").read_text())
    rel_lodo = released["results"]["leave_one_design_family_out"]["content_hellinger_rbf_kernel"][
        "all_targets"
    ]

    model_results: dict[str, Any] = {}
    preds_by_model: dict[str, np.ndarray] = {}
    regrets_by_model: dict[str, dict[str, float]] = {}

    for name, (feats, pred_fn) in model_specs.items():
        preds, metrics = GRUG.evaluate(feats, y, folds, lineages, pred_fn)
        preds_by_model[name] = preds
        lin_obs, lin_pred, lin_folds = GRUG.aggregate_lineages(y, preds, folds, lineages)
        regrets_by_model[name] = _fold_regrets(lin_obs, lin_pred, lin_folds)
        model_results[name] = metrics

    repro_diff = max(
        abs(
            model_results["M5_hellinger_rbf_nonlinear"]["fold_macro_pairwise_ordering_accuracy"]
            - rel_lodo["fold_macro_pairwise_ordering_accuracy"]
        ),
        abs(
            model_results["M5_hellinger_rbf_nonlinear"]["fold_macro_normalized_allocation_regret"]
            - rel_lodo["fold_macro_normalized_allocation_regret"]
        ),
    )
    if repro_diff > 1e-4:
        raise ValueError(f"Marin Grug baseline reproduction mismatch: {repro_diff}")

    # Paired family-clustered comparisons on fold-macro regret
    paired_comparisons = {
        "M2_entropy_vs_M1_linear": _paired_family_bootstrap(
            regrets_by_model["M1_linear_component_weights"],
            regrets_by_model["M2_linear_plus_entropy_synergy"],
            lower_is_better=True,
        ),
        "M3_pairwise_vs_M1_linear": _paired_family_bootstrap(
            regrets_by_model["M1_linear_component_weights"],
            regrets_by_model["M3_linear_plus_pairwise_quadratic"],
            lower_is_better=True,
        ),
        "M3_pairwise_vs_M2_entropy": _paired_family_bootstrap(
            regrets_by_model["M2_linear_plus_entropy_synergy"],
            regrets_by_model["M3_linear_plus_pairwise_quadratic"],
            lower_is_better=True,
        ),
        "M5_hellinger_vs_M4_plugin_linear": _paired_family_bootstrap(
            regrets_by_model["M4_plugin_content_linear"],
            regrets_by_model["M5_hellinger_rbf_nonlinear"],
            lower_is_better=True,
        ),
    }

    # Super-additivity residual analysis: positive delta_syn means observed loss is LOWER (better)
    # than linear M1 prediction
    y_std = np.maximum(y.std(axis=0), 1e-12)
    m1_preds = preds_by_model["M1_linear_component_weights"]
    std_synergy = (m1_preds - y) / y_std[None, :]  # (934, 162)
    mean_syn_per_run = np.mean(std_synergy, axis=1)
    h_pooled = 0.5 * (ent_feats[:, 0] + ent_feats[:, 1])

    # Aggregate to unique lineages
    lin_syn = []
    lin_h = []
    lin_fam = []
    for f in sorted(set(folds)):
        for lin in sorted(set(lineages[folds == f])):
            m = (folds == f) & (lineages == lin)
            lin_syn.append(float(np.mean(mean_syn_per_run[m])))
            lin_h.append(float(np.mean(h_pooled[m])))
            lin_fam.append(str(f))
    lin_syn_arr = np.asarray(lin_syn, dtype=float)
    lin_h_arr = np.asarray(lin_h, dtype=float)
    lin_fam_arr = np.asarray(lin_fam)

    sp_r, sp_p = spearmanr(lin_h_arr, lin_syn_arr)
    pe_r, pe_p = pearsonr(lin_h_arr, lin_syn_arr)

    # Family-clustered bootstrap for super-additivity rate and Spearman(H(w), synergy)
    rng = np.random.default_rng(SEED)
    uniq_fams = sorted(set(lin_fam))
    fam_indices = {f: np.where(lin_fam_arr == f)[0] for f in uniq_fams}
    boot_rates = []
    boot_sps = []
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = rng.choice(uniq_fams, size=len(uniq_fams), replace=True)
        idx = np.concatenate([fam_indices[f] for f in chosen])
        boot_rates.append(float(np.mean(lin_syn_arr[idx] > 0.0)))
        if np.std(lin_h_arr[idx]) > 1e-12 and np.std(lin_syn_arr[idx]) > 1e-12:
            boot_sps.append(float(spearmanr(lin_h_arr[idx], lin_syn_arr[idx]).statistic))

    math_panel = analyze_math_panel_entropy()

    summary = {
        "artifact": "anarres_composition_transfer_cross_domain_v1",
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "reproduction_check": {"passed": True, "max_abs_diff": repro_diff},
        "marin_grug_models": model_results,
        "paired_family_comparisons": paired_comparisons,
        "super_additivity_audit": {
            "lineages": int(len(lin_syn_arr)),
            "design_families": len(uniq_fams),
            "targets": int(y.shape[1]),
            "super_additive_lineage_fraction": float(np.mean(lin_syn_arr > 0.0)),
            "super_additive_fraction_ci_95": [
                float(np.quantile(boot_rates, 0.025)),
                float(np.quantile(boot_rates, 0.975)),
            ],
            "mean_standardized_synergy": float(np.mean(lin_syn_arr)),
            "spearman_entropy_vs_synergy": float(sp_r),
            "spearman_p_naive": float(sp_p),
            "spearman_ci_95_family_cluster": [
                float(np.quantile(boot_sps, 0.025)),
                float(np.quantile(boot_sps, 0.975)),
            ],
            "pearson_entropy_vs_synergy": float(pe_r),
            "pearson_p_naive": float(pe_p),
        },
        "math_14b_panel_entropy_bridge": math_panel,
    }

    (RESULTS_DIR / "composition_cross_domain_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    with (RESULTS_DIR / "math_14b_panel_entropy_bridge.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(math_panel[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(math_panel)
    return summary


if __name__ == "__main__":
    out = run_all()
    print(
        json.dumps(
            {
                "repro_diff": out["reproduction_check"]["max_abs_diff"],
                "models": {
                    k: {
                        "ordering": round(v["fold_macro_pairwise_ordering_accuracy"], 4),
                        "regret": round(v["fold_macro_normalized_allocation_regret"], 4),
                        "nrmse": round(v["mean_target_normalized_rmse"], 4),
                    }
                    for k, v in out["marin_grug_models"].items()
                },
                "paired": out["paired_family_comparisons"],
                "super_additivity": out["super_additivity_audit"],
            },
            indent=2,
        )
    )
