#!/usr/bin/env python3
"""Exact 10-model composition-feature decomposition on the 915 lineage-deduplicated Marin Grug
benchmark (10 construction families, 162 held-out metrics).

Evaluates all 10 contiguous models (M1, M2a, M2b, M2c, M2d, M2, M3, M4_content_linear,
M5_content_hellinger_rbf, M6_content_hellinger_rbf_plus_entropy) using `GRUG.aggregate_lineages`
so every comparison matches the released 915-lineage Marin Grug benchmark with zero skipped model
numbers, reporting exact 2^10 = 1,024 sign-flip p-values, Holm-Bonferroni adjusted p-values,
direct M2a-vs-M2 and M6-vs-M5 tests, and mean target NRMSE.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[3]
MARIN_DIR = REPO_ROOT / "experiments/surrogate-models/prospective-marin-rl-mixture-v1"
RESULTS_DIR = STUDY_DIR / "results"

SEED = 20261226
BOOTSTRAP_SAMPLES = 5000
RIDGE_ALPHA = 100.0
POLY_ALPHA = 10.0
RBF_ALPHAS = (0.1, 1.0, 10.0)
RBF_GAMMAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _load_grug() -> Any:
    spec = importlib.util.spec_from_file_location(
        "anarres_grug_ablation", MARIN_DIR / "run_grug_swarm_baselines.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shannon_entropy(weights: np.ndarray) -> np.ndarray:
    w = np.maximum(weights, 0.0)
    rs = np.sum(w, axis=1, keepdims=True)
    rs[rs <= 0.0] = 1.0
    p = w / rs
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, -p * np.log(p), 0.0)
    return np.sum(terms, axis=1)


def extract_ablation_features(x: np.ndarray, subset: str) -> np.ndarray:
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
    if subset == "shannon_entropy_only":
        return np.column_stack([h0, h1])
    if subset == "support_size_only":
        return np.column_stack([np.log1p(supp0), np.log1p(supp1)])
    if subset == "effective_sources_only":
        return np.column_stack([np.exp(h0), np.exp(h1)])
    if subset == "hellinger_shift_only":
        return hell_shift[:, None]
    if subset == "full_7feat_bundle":
        return np.column_stack(
            [h0, h1, np.log1p(supp0), np.log1p(supp1), np.exp(h0), np.exp(h1), hell_shift]
        )
    raise ValueError(f"Unknown feature subset: {subset}")


def poly2_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    y_mean = train_y.mean(axis=0)
    y_sd = train_y.std(axis=0)
    y_sd[y_sd < 1e-12] = 1.0
    y_tr = (train_y - y_mean) / y_sd
    k_tr = (1.0 + train_x @ train_x.T) ** 2
    k_tr.flat[:: len(k_tr) + 1] += POLY_ALPHA
    coeffs = np.linalg.solve(k_tr, y_tr)
    k_te = (1.0 + test_x @ train_x.T) ** 2
    return y_mean + y_sd * (k_te @ coeffs)


def hellinger_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sa = np.sqrt(np.maximum(a, 0.0))
    sb = np.sqrt(np.maximum(b, 0.0))
    aa = np.sum(sa * sa, axis=1, keepdims=True)
    bb = np.sum(sb * sb, axis=1, keepdims=True).T
    return np.maximum(aa + bb - 2.0 * (sa @ sb.T), 0.0)


def hellinger_rbf_plus_entropy_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    alpha: float,
    gamma: float,
    extra_train: np.ndarray,
    extra_test: np.ndarray,
) -> np.ndarray:
    y_mean = train_y.mean(axis=0)
    y_sd = train_y.std(axis=0)
    y_sd[y_sd < 1e-12] = 1.0
    y_tr = (train_y - y_mean) / y_sd

    d_tr = hellinger_sq_dists(train_x, train_x)
    d_te = hellinger_sq_dists(test_x, train_x)
    k_tr = np.exp(-gamma * d_tr)
    k_te = np.exp(-gamma * d_te)

    e_mean = extra_train.mean(axis=0)
    e_sd = extra_train.std(axis=0)
    e_sd[e_sd < 1e-12] = 1.0
    et_tr = (extra_train - e_mean) / e_sd
    et_te = (extra_test - e_mean) / e_sd
    k_tr = k_tr + (et_tr @ et_tr.T) / max(1, et_tr.shape[1])
    k_te = k_te + (et_te @ et_tr.T) / max(1, et_tr.shape[1])

    k_tr.flat[:: len(k_tr) + 1] += alpha
    coeffs = np.linalg.solve(k_tr, y_tr)
    return y_mean + y_sd * (k_te @ coeffs)


def lineage_fold_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    folds: np.ndarray,
    lineages: np.ndarray,
    grug: Any,
) -> dict[str, Any]:
    lin_obs, lin_pred, lin_folds = grug.aggregate_lineages(observed, predicted, folds, lineages)
    by_fam_reg: dict[str, float] = {}
    by_fam_ord: dict[str, float] = {}
    for f in sorted(set(lin_folds)):
        idx = np.where(lin_folds == f)[0]
        of, pf = lin_obs[idx], lin_pred[idx]
        best = np.min(of, axis=0)
        worst = np.max(of, axis=0)
        chosen = np.argmin(pf, axis=0)
        chosen_obs = of[chosen, np.arange(of.shape[1])]
        span = worst - best
        reg = np.divide(chosen_obs - best, span, out=np.zeros_like(span), where=span > 0)
        by_fam_reg[str(f)] = float(np.mean(reg))

        n_f = of.shape[0]
        if n_f >= 2:
            ii, jj = np.triu_indices(n_f, k=1)
            obs_d = of[ii] - of[jj]
            pred_d = pf[ii] - pf[jj]
            non_tied = np.abs(obs_d) > 1e-12
            agree = (obs_d * pred_d) > 0
            ties = np.abs(pred_d) <= 1e-12
            score = np.where(agree, 1.0, np.where(ties, 0.5, 0.0))
            by_fam_ord[str(f)] = float(np.mean(score[non_tied])) if np.any(non_tied) else 0.5
        else:
            by_fam_ord[str(f)] = 0.5

    t_sd = lin_obs.std(axis=0)
    t_sd[t_sd < 1e-12] = 1.0
    nrmse = np.sqrt(np.mean(((lin_pred - lin_obs) / t_sd) ** 2, axis=0))
    return {
        "n_lineages": int(lin_obs.shape[0]),
        "family_macro_regret": float(np.mean(list(by_fam_reg.values()))),
        "family_macro_ordering": float(np.mean(list(by_fam_ord.values()))),
        "mean_target_nrmse": float(np.mean(nrmse)),
        "per_family_regret": by_fam_reg,
    }


def exact_paired_family_test(
    reg_base: dict[str, float], reg_cand: dict[str, float], *, seed: int = SEED
) -> dict[str, Any]:
    """Exact 2^K sign-flip permutation p-value + 5,000 paired family bootstrap 95% CI."""
    fams = sorted(reg_base.keys())
    diffs = np.asarray([reg_base[f] - reg_cand[f] for f in fams], dtype=float)
    obs = float(np.mean(diffs))
    wins = int(np.sum(diffs > 1e-12))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fams), size=(BOOTSTRAP_SAMPLES, len(fams)))
    b_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])

    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(fams)):
        val = float(np.mean(np.asarray(signs) * diffs))
        if abs(val) >= abs(obs) - 1e-12:
            extreme += 1
        total += 1

    return {
        "n_families": len(fams),
        "regret_reduction_base_minus_cand": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "exact_two_sided_signflip_p": float(extreme / total),
        "families_improved": wins,
    }


def apply_holm_bonferroni(comparisons: dict[str, dict[str, Any]]) -> None:
    """Attach Holm-Bonferroni and Bonferroni adjusted p-values in place."""
    keys = sorted(comparisons.keys(), key=lambda k: comparisons[k]["exact_two_sided_signflip_p"])
    m = len(keys)
    running_max = 0.0
    for rank, k in enumerate(keys):
        raw_p = float(comparisons[k]["exact_two_sided_signflip_p"])
        holm_p = min(1.0, max(running_max, raw_p * (m - rank)))
        running_max = holm_p
        comparisons[k]["holm_bonferroni_p"] = float(holm_p)
        comparisons[k]["bonferroni_p"] = float(min(1.0, raw_p * m))


def nested_tune_content_m6(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_folds: np.ndarray,
    train_lineages: np.ndarray,
    extra_train: np.ndarray,
    grug: Any,
) -> tuple[float, float]:
    inner_fams = sorted(set(train_folds))
    best_pair = (1.0, 1.0)
    best_reg = float("inf")
    for alpha in RBF_ALPHAS:
        for gamma in RBF_GAMMAS:
            oof = np.zeros_like(train_y)
            for fam in inner_fams:
                val_mask = train_folds == fam
                tr_mask = ~val_mask
                oof[val_mask] = hellinger_rbf_plus_entropy_predict(
                    train_x[tr_mask],
                    train_y[tr_mask],
                    train_x[val_mask],
                    alpha=alpha,
                    gamma=gamma,
                    extra_train=extra_train[tr_mask],
                    extra_test=extra_train[val_mask],
                )
            reg = lineage_fold_metrics(train_y, oof, train_folds, train_lineages, grug)[
                "family_macro_regret"
            ]
            if reg < best_reg - 1e-12:
                best_reg = reg
                best_pair = (alpha, gamma)
    return best_pair


def run_all(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    grug = _load_grug()
    inputs_path = MARIN_DIR / "GRUG_SWARM_INPUTS.jsonl.gz"
    labels_path = MARIN_DIR / "GRUG_SWARM_PROTECTED_LABELS.jsonl.gz"

    rows_in = grug.read_rows(grug.INPUTS)
    labels_by_key = {row["record_key"]: row for row in grug.read_rows(grug.LABELS)}
    x_w = np.asarray(
        [
            row["prediction_time"]["phase0_cell_weights"]
            + row["prediction_time"]["phase1_cell_weights"]
            for row in rows_in
        ],
        dtype=float,
    )
    content_basis = np.asarray(grug.read_gzip_json(grug.CONTENT)["matrix"], dtype=float)
    content_x = np.concatenate([x_w[:, :200] @ content_basis, x_w[:, 200:] @ content_basis], axis=1)
    first_outcomes = labels_by_key[rows_in[0]["record_key"]]["outcomes"]
    target_keys = [str(o.get("metric", i)) for i, o in enumerate(first_outcomes)]
    y = np.asarray(
        [
            [float(outcome["value"]) for outcome in labels_by_key[row["record_key"]]["outcomes"]]
            for row in rows_in
        ],
        dtype=float,
    )
    lineages = np.asarray([str(row["lineage_key"]) for row in rows_in])
    folds = np.asarray([str(row["design_family"]) for row in rows_in])
    unique_folds = sorted(set(folds))

    ent_only = extract_ablation_features(x_w, "shannon_entropy_only")
    subsets = {
        "M2a_shannon_entropy_only": ("shannon_entropy_only", 2),
        "M2b_support_size_only": ("support_size_only", 2),
        "M2c_effective_sources_only": ("effective_sources_only", 2),
        "M2d_hellinger_shift_only": ("hellinger_shift_only", 1),
        "M2_full_7feat_bundle": ("full_7feat_bundle", 7),
    }

    preds: dict[str, np.ndarray] = {}
    feature_counts: dict[str, int] = {}

    # M1..M5 evaluated via exact GRUG.evaluate (matching composition-transfer-cross-domain)
    preds["M1_linear_weights"], _ = grug.evaluate(x_w, y, folds, lineages, grug.ridge_predictor)
    feature_counts["M1_linear_weights"] = 0

    for mname, (sub, n_feat) in subsets.items():
        x_aug = np.hstack([x_w, extract_ablation_features(x_w, sub)])
        preds[mname], _ = grug.evaluate(x_aug, y, folds, lineages, grug.ridge_predictor)
        feature_counts[mname] = n_feat

    # M3 quadratic polynomial kernel
    p_m3 = np.zeros_like(y)
    for fam in unique_folds:
        te = folds == fam
        p_m3[te] = poly2_predict(x_w[~te], y[~te], x_w[te])
    preds["M3_poly2_quadratic"] = p_m3
    feature_counts["M3_poly2_quadratic"] = 0

    # M4 content-projected linear ridge & M5 content-projected Hellinger-RBF
    preds["M4_content_linear"], _ = grug.evaluate(
        content_x, y, folds, lineages, grug.ridge_predictor
    )
    feature_counts["M4_content_linear"] = 0

    preds["M5_content_hellinger_rbf"], _ = grug.evaluate(
        content_x, y, folds, lineages, grug.kernel_predictor
    )
    feature_counts["M5_content_hellinger_rbf"] = 0

    # M6 content-projected Hellinger-RBF + 2 scalar Shannon entropies (nested inner-LOFO tuned)
    p_m6 = np.zeros_like(y)
    selected_m6_params: dict[str, dict[str, float]] = {}
    for fam in unique_folds:
        te = folds == fam
        tr = ~te
        a6, g6 = nested_tune_content_m6(
            content_x[tr], y[tr], folds[tr], lineages[tr], ent_only[tr], grug
        )
        selected_m6_params[str(fam)] = {"alpha": a6, "gamma": g6}
        p_m6[te] = hellinger_rbf_plus_entropy_predict(
            content_x[tr],
            y[tr],
            content_x[te],
            alpha=a6,
            gamma=g6,
            extra_train=ent_only[tr],
            extra_test=ent_only[te],
        )
    preds["M6_content_hellinger_rbf_plus_entropy"] = p_m6
    feature_counts["M6_content_hellinger_rbf_plus_entropy"] = 2

    model_results: dict[str, Any] = {}
    for mname, p_arr in preds.items():
        fm = lineage_fold_metrics(y, p_arr, folds, lineages, grug)
        fm["added_summary_features"] = feature_counts[mname]
        model_results[mname] = fm

    base_m1 = model_results["M1_linear_weights"]["per_family_regret"]
    base_m2 = model_results["M2_full_7feat_bundle"]["per_family_regret"]
    base_m5 = model_results["M5_content_hellinger_rbf"]["per_family_regret"]

    comparisons_vs_m1 = {
        mname: exact_paired_family_test(base_m1, model_results[mname]["per_family_regret"])
        for mname in preds
        if mname != "M1_linear_weights"
    }
    apply_holm_bonferroni(comparisons_vs_m1)

    direct_comparisons = {
        "M2a_vs_M2_bundle": exact_paired_family_test(
            base_m2, model_results["M2a_shannon_entropy_only"]["per_family_regret"]
        ),
        "M6_content_vs_M5_content": exact_paired_family_test(
            base_m5, model_results["M6_content_hellinger_rbf_plus_entropy"]["per_family_regret"]
        ),
    }

    payload = {
        "artifact": "anarres_composition_feature_ablation_v2",
        "evidence_tier": "retrospective_nested_lofo_915_lineage_feature_ablation",
        "dataset": {
            "n_raw_rows": int(len(rows_in)),
            "n_lineages": int(model_results["M1_linear_weights"]["n_lineages"]),
            "n_families": int(len(unique_folds)),
            "n_metrics": int(len(target_keys)),
            "inputs_sha256": sha256_file(inputs_path),
            "labels_sha256": sha256_file(labels_path),
        },
        "models": model_results,
        "paired_vs_M1": comparisons_vs_m1,
        "direct_comparisons": direct_comparisons,
        "selected_nested_m6_params": selected_m6_params,
    }
    out_path = output_dir / "composition_feature_ablation_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    res = run_all(args.output_dir)
    print(f"Lineages: {res['dataset']['n_lineages']} (raw rows: {res['dataset']['n_raw_rows']})")
    for k, v in res["models"].items():
        p_info = ""
        if k in res["paired_vs_M1"]:
            c = res["paired_vs_M1"][k]
            p_info = f" p={c['exact_two_sided_signflip_p']:.4f} holm={c['holm_bonferroni_p']:.4f}"
        print(
            f"{k:40s} feat={v['added_summary_features']} "
            f"regret={v['family_macro_regret']:.4f} "
            f"order={v['family_macro_ordering']:.4f} "
            f"nrmse={v['mean_target_nrmse']:.4f}{p_info}"
        )
    print("Direct comparisons:", json.dumps(res["direct_comparisons"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
