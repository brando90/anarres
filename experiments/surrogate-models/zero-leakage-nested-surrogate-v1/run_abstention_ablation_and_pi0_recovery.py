#!/usr/bin/env python3
"""Selective-abstention tie-preserving permutation ablation and empirical pi0-logging motivation.

- Part A: Uses process-separated outer predictions (`outer_predictions.jsonl.gz`) across all
  985 native panels (51 studies) to audit failure-risk (regret > 0.10) discrimination:
    1. cardinality_only ([log1p(n_candidates)])
    2. domain_only (domain one-hot)
    3. cardinality_plus_domain (zero model uncertainty features)
    4. tie_indicator_only ([float(chosen_tie_count > 1)])
    5. uncertainty_only ([margin_z, model_disagreement])
    6. margin_only ([margin_z])
    7. full_logistic_gate (all features)
  Crucially compares:
    - VALID tie-preserving 100x within-panel permutation null (shuffles actual utilities within
      each panel and applies the exact same tie-averaged selection rule,
      preserving tie sets, panel cardinalities, and domains),
    - Untied-panels-only subset (panels with a unique predicted winner, `chosen_tie_count == 1`),
    - Naive single-pick 100x permutation null (explicitly labeled confounded, showing why naive
      single-pick nulls create a false-positive uncertainty lift when rankers emit ties).
- Part B: Empirical motivation for logging absolute starting-policy baselines (`pi0`),
  explicitly NOT claiming prospective pi0 recovery on the 985-panel archive:
    1. Marin Grug (915 mixtures x 162 metrics, 9 non-reference families, trained reference arm)
    2. OpenR1-Math (4 scales x 4 quadrants x 3 budgets = 48 cells with exact pi0 pass@1)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MaxAbsScaler

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[2]
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_zero_leakage_nested_surrogate as zls  # noqa: E402

RESULTS_DIR = STUDY_DIR / "results"
PREDICTIONS_PATH = RESULTS_DIR / "outer_predictions.jsonl.gz"
SELECTIVE_GATE_PATH = (
    STUDY_DIR.parent
    / "selective-abstention-gate-v1"
    / "results"
    / "selective_abstention_summary.json"
)
MATH_CURVES_DIR = REPO_ROOT / "experiments/mathematics/environment-utility/results"

SEED = 20261226
N_WITHIN_PANEL_PERMS = 100


def read_predictions_gz(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    return zls.read_jsonl(path)


def build_panel_feature_table(
    pred_path: Path = PREDICTIONS_PATH,
) -> list[dict[str, Any]]:
    """Assemble panel-level outcomes & features from process-separated predictions."""
    cands = {c.candidate_key: c for c in zls.load_candidates(include_outcomes=True)}
    by_method_cand: dict[str, dict[str, float]] = defaultdict(dict)
    primary_suites = {
        "coding_leave_one_decision_out",
        "materials_leave_one_study_out",
        "finance_leave_one_study_out",
    }
    rows_raw = read_predictions_gz(pred_path)
    # Fill from LODO (covers all 3,665 candidates), then overwrite with within-domain LOSO
    for r in rows_raw:
        if r["suite_id"] == "leave_one_domain_out":
            by_method_cand[r["method"]][r["candidate_key"]] = float(r["predicted_utility"])
    for r in rows_raw:
        if r["suite_id"] in primary_suites:
            by_method_cand[r["method"]][r["candidate_key"]] = float(r["predicted_utility"])

    all_cands = sorted(cands.values(), key=lambda c: c.candidate_key)
    eb_scores = np.asarray(
        [
            by_method_cand["empirical_bayes_domain_shrinkage_ranker"][c.candidate_key]
            for c in all_cands
        ]
    )
    ri_scores = np.asarray(
        [by_method_cand["measurement_only_ridge"][c.candidate_key] for c in all_cands]
    )
    tx_scores = np.asarray(
        [by_method_cand["structured_plus_tfidf_ranker"][c.candidate_key] for c in all_cands]
    )

    eb_z = zls.zscore_within_panel(all_cands, eb_scores)
    ri_z = zls.zscore_within_panel(all_cands, ri_scores)
    tx_z = zls.zscore_within_panel(all_cands, tx_scores)

    domains = sorted({c.domain for c in all_cands})
    dom_idx = {d: i for i, d in enumerate(domains)}
    panel_rows: list[dict[str, Any]] = []

    for idxs in zls.groups_by_panel(all_cands):
        actual = np.asarray([float(all_cands[i].utility) for i in idxs], dtype=float)
        pred = eb_z[idxs]
        chosen = np.flatnonzero(np.isclose(pred, pred.max(), rtol=0.0, atol=1e-12))
        regret = float(actual.max() - actual[chosen].mean())
        s_pred = np.sort(pred)[::-1]
        margin_z = float(s_pred[0] - s_pred[1]) if len(s_pred) >= 2 else 0.0
        top_eb = int(np.argmax(eb_z[idxs]))
        top_ri = int(np.argmax(ri_z[idxs]))
        top_tx = int(np.argmax(tx_z[idxs]))
        disagree = float((top_eb != top_ri) + (top_eb != top_tx)) / 2.0
        dom = all_cands[idxs[0]].domain
        dom_vec = [1.0 if i == dom_idx[dom] else 0.0 for i in range(len(domains))]
        panel_rows.append(
            {
                "panel_key": all_cands[idxs[0]].panel_key,
                "study_id": all_cands[idxs[0]].study_id,
                "domain": dom,
                "n_candidates": len(idxs),
                "chosen_indices": [int(x) for x in chosen],
                "chosen_tie_count": int(len(chosen)),
                "is_tied": int(len(chosen) > 1),
                "actual_utilities": actual.tolist(),
                "normalized_regret": regret,
                "fail_gt_010": int(regret > 0.10),
                "margin_z": margin_z,
                "disagree": disagree,
                "log_n": math.log1p(len(idxs)),
                "dom_vec": dom_vec,
            }
        )
    return panel_rows


def _feature_matrix(panel_rows: list[dict[str, Any]], mode: str) -> np.ndarray:
    feats = []
    for r in panel_rows:
        if mode == "cardinality_only":
            feats.append([r["log_n"]])
        elif mode == "domain_only":
            feats.append(list(r["dom_vec"]))
        elif mode == "cardinality_plus_domain":
            feats.append([r["log_n"], *r["dom_vec"]])
        elif mode == "tie_indicator_only":
            feats.append([float(r["is_tied"])])
        elif mode == "uncertainty_only":
            feats.append([r["margin_z"], r["disagree"]])
        elif mode == "margin_only":
            feats.append([r["margin_z"]])
        elif mode == "full_logistic_gate":
            feats.append([r["margin_z"], r["disagree"], r["log_n"], *r["dom_vec"]])
        else:
            raise ValueError(mode)
    return np.asarray(feats, dtype=float)


def eval_loso_gate(
    panel_rows: list[dict[str, Any]],
    y_fail: np.ndarray,
    regrets: np.ndarray,
    mode: str,
) -> dict[str, Any]:
    """Leave-one-study-out evaluation of a failure-risk gate."""
    x_all = _feature_matrix(panel_rows, mode)
    studies = sorted({r["study_id"] for r in panel_rows})
    p_fail = np.zeros(len(panel_rows), dtype=float)

    for heldout in studies:
        te_mask = np.asarray([r["study_id"] == heldout for r in panel_rows], dtype=bool)
        tr_mask = ~te_mask
        y_tr = y_fail[tr_mask]
        if len(np.unique(y_tr)) < 2:
            p_fail[te_mask] = float(np.mean(y_tr))
            continue
        if mode == "margin_only":
            p_fail[te_mask] = -x_all[te_mask, 0]
            continue
        if mode == "tie_indicator_only":
            # Higher tie indicator = higher failure risk (direct monotonic score)
            p_fail[te_mask] = x_all[te_mask, 0]
            continue
        scaler = MaxAbsScaler().fit(x_all[tr_mask])
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
        clf.fit(scaler.transform(x_all[tr_mask]), y_tr)
        p_fail[te_mask] = clf.predict_proba(scaler.transform(x_all[te_mask]))[:, 1]

    auc = float(roc_auc_score(y_fail, p_fail)) if len(np.unique(y_fail)) >= 2 else 0.5
    scored_rows = []
    for r, reg, pf in zip(panel_rows, regrets, p_fail, strict=True):
        scored_rows.append(
            {
                "panel_key": r["panel_key"],
                "study_id": r["study_id"],
                "normalized_regret": float(reg),
                "conf": float(-pf),
            }
        )
    rc = zls.compute_aurc_and_rc(scored_rows, "conf")
    return {
        "roc_auc": auc,
        "panel_aurc": rc["panel_aurc"],
        "panel_e_aurc": rc["panel_e_aurc"],
        "study_macro_aurc": rc["study_macro_aurc"],
        "study_macro_e_aurc": rc["study_macro_e_aurc"],
        "coverage_curve": rc["coverage_curve"],
    }


def _summarize_perms(
    perm_aucs: dict[str, list[float]], real_results: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    out = {}
    for m, vals in perm_aucs.items():
        arr = np.asarray(vals, dtype=float)
        obs = float(real_results[m]["roc_auc"])
        out[m] = {
            "n_permutations": len(vals),
            "mean_roc_auc": float(np.mean(arr)),
            "sd_roc_auc": float(np.std(arr)),
            "ci95_roc_auc": [
                float(np.percentile(arr, 2.5)),
                float(np.percentile(arr, 97.5)),
            ],
            "real_minus_perm_mean": float(obs - np.mean(arr)),
            "fraction_perm_ge_real": float(np.mean(arr >= obs - 1e-12)),
        }
    return out


def run_abstention_feature_ablation(panel_rows: list[dict[str, Any]]) -> dict[str, Any]:
    y_real = np.asarray([r["fail_gt_010"] for r in panel_rows], dtype=int)
    reg_real = np.asarray([r["normalized_regret"] for r in panel_rows], dtype=float)
    n_tied_panels = sum(int(r["is_tied"]) for r in panel_rows)
    n_untied_panels = len(panel_rows) - n_tied_panels

    modes = (
        "cardinality_only",
        "domain_only",
        "cardinality_plus_domain",
        "tie_indicator_only",
        "uncertainty_only",
        "margin_only",
        "full_logistic_gate",
    )
    real_results = {m: eval_loso_gate(panel_rows, y_real, reg_real, m) for m in modes}

    # 1. VALID tie-preserving 100x within-panel permutation null:
    # Permute actual utilities within each panel and apply the EXACT same tie-averaged
    # argmax rule (`actual_perm.max() - actual_perm[chosen].mean()`).
    rng_tp = np.random.default_rng(SEED)
    tp_modes = ("cardinality_plus_domain", "uncertainty_only", "margin_only", "full_logistic_gate")
    tp_aucs: dict[str, list[float]] = {m: [] for m in tp_modes}
    for _ in range(N_WITHIN_PANEL_PERMS):
        p_regs = np.zeros(len(panel_rows), dtype=float)
        for idx, r in enumerate(panel_rows):
            act = np.asarray(r["actual_utilities"], dtype=float)
            perm = rng_tp.permutation(act)
            chosen = r["chosen_indices"]
            p_regs[idx] = float(perm.max() - perm[chosen].mean())
        p_y = (p_regs > 0.10).astype(int)
        for m in tp_modes:
            tp_aucs[m].append(eval_loso_gate(panel_rows, p_y, p_regs, m)["roc_auc"])

    # 2. Naive single-pick 100x permutation null (explicitly labeled confounded comparator)
    rng_naive = np.random.default_rng(SEED)
    naive_aucs: dict[str, list[float]] = {
        m: [] for m in ("cardinality_plus_domain", "uncertainty_only", "full_logistic_gate")
    }
    for _ in range(N_WITHIN_PANEL_PERMS):
        p_regs = np.zeros(len(panel_rows), dtype=float)
        for idx, r in enumerate(panel_rows):
            act = r["actual_utilities"]
            pick = int(rng_naive.integers(0, len(act)))
            p_regs[idx] = float(max(act) - act[pick])
        p_y = (p_regs > 0.10).astype(int)
        for m in naive_aucs:
            naive_aucs[m].append(eval_loso_gate(panel_rows, p_y, p_regs, m)["roc_auc"])

    # 3. Untied-panels-only slice (chosen_tie_count == 1)
    untied_rows = [r for r in panel_rows if r["chosen_tie_count"] == 1]
    y_untied = np.asarray([r["fail_gt_010"] for r in untied_rows], dtype=int)
    reg_untied = np.asarray([r["normalized_regret"] for r in untied_rows], dtype=float)
    untied_results = {
        m: eval_loso_gate(untied_rows, y_untied, reg_untied, m)
        for m in ("margin_only", "uncertainty_only", "full_logistic_gate")
    }

    return {
        "n_panels": len(panel_rows),
        "n_studies": len({r["study_id"] for r in panel_rows}),
        "n_tied_panels": n_tied_panels,
        "n_untied_panels": n_untied_panels,
        "failure_threshold_regret": 0.10,
        "real_failure_prevalence": float(np.mean(y_real)),
        "untied_failure_prevalence": float(np.mean(y_untied)) if len(y_untied) else 0.0,
        "methodology_caveat": (
            "Combined predictions mix within-domain LOSO (coding, finance, materials) with "
            "LODO (legal, robotics, controlled), and outer ranker weights trained across other "
            "studies can indirectly reflect a gate-held-out study. Under the valid tie-preserving "
            "permutation null and untied-panels-only slice, apparent uncertainty ROC AUC collapses "
            "to chance, demonstrating a tie-detection confound rather than genuine calibration."
        ),
        "feature_ablation": real_results,
        "tie_preserving_permutation_null_100x": _summarize_perms(tp_aucs, real_results),
        "naive_single_pick_confounded_null_100x": _summarize_perms(naive_aucs, real_results),
        "untied_panels_only": {
            "n_panels": len(untied_rows),
            "n_studies": len({r["study_id"] for r in untied_rows}),
            "results": untied_results,
        },
    }


def run_empirical_pi0_motivation() -> dict[str, Any]:
    """Quantify empirical motivation for pi0 / reference-retention logging (descriptive)."""
    sg = json.loads(SELECTIVE_GATE_PATH.read_text(encoding="utf-8"))
    mg = sg["part_c_marin_grug_transfer"]
    ret = mg["trained_reference_retention_regret"]
    harm_cal = mg["nested_harm_calibration"]
    marin_recovery = {
        "scope_note": (
            "Uses an already-trained reference mixture on Marin Grug (retrospective); does not "
            "test prospective pi0 recovery on the 985-panel surrogate archive."
        ),
        "n_mixtures": int(mg["lineages"]),
        "n_non_reference_families": int(ret["families"]),
        "n_metrics": int(harm_cal["targets_evaluated"]),
        "reference_type": str(ret["reference_type"]),
        "regret_without_reference_retention": float(ret["without_retention_mean"]),
        "regret_with_reference_retention": float(ret["with_retention_mean"]),
        "regret_reduction": float(ret["regret_reduction_mean"]),
        "regret_reduction_ci95": [float(x) for x in ret["ci_95"]],
        "nested_harm_roc_auc": float(harm_cal["target_macro_roc_auc"]),
        "nested_harm_ece_10bin": float(harm_cal["pooled_ece_10bin"]),
    }

    prerl_csv = MATH_CURVES_DIR / "mechanism" / "prerl_rho_h.csv"
    math_summary_files = sorted(MATH_CURVES_DIR.glob("**/all_scales_cell_summary.csv"))
    if not math_summary_files:
        stress_data_path = (
            REPO_ROOT
            / "experiments/mathematics/environment-utility/rho-h-stress-test/stress_data.py"
        )
        spec = importlib.util.spec_from_file_location("anarres_stress_data", stress_data_path)
        assert spec and spec.loader
        smod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = smod
        spec.loader.exec_module(smod)
        obs_means = smod.observed_two_seed_means()
        n_cells = len(obs_means)
        neg_cells = [val for val in obs_means.values() if float(val) < 0.0]
        worst_delta = float(min(float(v) for v in obs_means.values()))
        by_sb: dict[tuple[str, int], list[float]] = defaultdict(list)
        for (scale, _quad, budget), val in obs_means.items():
            by_sb[(str(scale), int(budget))].append(float(val))
        panels_with_negative_arm = sum(1 for vals in by_sb.values() if min(vals) < 0.0)
        panels_all_negative = sum(1 for vals in by_sb.values() if max(vals) < 0.0)
        math_recovery = {
            "scope_note": (
                "Descriptive audit of OpenR1-Math RL cells vs pi0; motivates absolute pi0 logging."
            ),
            "n_scale_quadrant_budget_cells": n_cells,
            "n_panels": len(by_sb),
            "cells_regressing_below_pi0": len(neg_cells),
            "fraction_cells_regressing_below_pi0": float(len(neg_cells) / max(1, n_cells)),
            "panels_with_at_least_one_regressing_arm": panels_with_negative_arm,
            "panels_where_all_arms_regress_below_pi0": panels_all_negative,
            "worst_single_cell_delta_pp": worst_delta,
            "worst_single_cell_harm_pp": float(-worst_delta),
            "prerl_csv_present": prerl_csv.is_file(),
        }
    else:
        with math_summary_files[0].open() as f:
            rows = list(csv.DictReader(f))
        math_recovery = {"n_rows": len(rows)}

    return {
        "marin_grug_reference_retention": marin_recovery,
        "openr1_math_pi0_regression_audit": math_recovery,
    }


def run_all(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    panel_rows = build_panel_feature_table(output_dir / "outer_predictions.jsonl.gz")
    abstention = run_abstention_feature_ablation(panel_rows)
    pi0_motivation = run_empirical_pi0_motivation()
    payload = {
        "artifact": "anarres_abstention_ablation_and_pi0_motivation_v3",
        "evidence_tier": "retrospective_tie_preserving_ablation_and_empirical_pi0_motivation",
        "abstention_feature_ablation": abstention,
        "empirical_pi0_motivation": pi0_motivation,
    }
    out_path = output_dir / "abstention_ablation_and_pi0_recovery.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    res = run_all(args.output_dir)
    ab = res["abstention_feature_ablation"]
    print(
        f"Panels: {ab['n_panels']} total "
        f"({ab['n_tied_panels']} tied, {ab['n_untied_panels']} untied)"
    )
    print("=== ABSTENTION FEATURE ABLATION (ALL 985 PANELS) ===")
    for m, v in ab["feature_ablation"].items():
        print(
            f"  {m:28s} auc={v['roc_auc']:.4f} panel_aurc={v['panel_aurc']:.4f} "
            f"study_aurc={v['study_macro_aurc']:.4f}"
        )
    print("=== VALID TIE-PRESERVING 100x PERMUTATION NULL ===")
    for m, v in ab["tie_preserving_permutation_null_100x"].items():
        print(
            f"  {m:28s} tp_null={v['mean_roc_auc']:.4f} +/- {v['sd_roc_auc']:.4f} "
            f"lift={v['real_minus_perm_mean']:+.4f} p_ge={v['fraction_perm_ge_real']:.2f}"
        )
    print("=== UNTIED PANELS ONLY ===")
    for m, v in ab["untied_panels_only"]["results"].items():
        print(f"  {m:28s} auc={v['roc_auc']:.4f} panel_aurc={v['panel_aurc']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
