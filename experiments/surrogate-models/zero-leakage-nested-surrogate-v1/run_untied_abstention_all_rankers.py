#!/usr/bin/env python3
"""Homogeneous-suite, all-4-rankers selective-abstention audit with cardinality control,
raw vs z-scored margin diagnostics, study-clustered bootstrap 95% CIs, and tie-preserving
100x within-panel permutation nulls.

Demonstrates two distinct abstention confounds across the 5-suite frozen archive:
1. Tie-detection confound: structured-only rankers (e.g., EB) emit massive ties
   (788/985 mixed; 734/805 Materials; 985/985 LODO), inflating apparent ROC AUC to 0.90-0.93.
2. Within-panel z-score cardinality confound: even under `structured_plus_tfidf_ranker`
   (untied on 25/27 Coding, 114/149 Finance, 729/805 Materials, 706/985 LODO; controlled
   5-fold suite omitted because only 2/5 panels are untied), within-panel z-scoring pins
   `margin_z == 2.0` identically on every distinct 2-candidate panel (402/706 LODO,
   397/729 Materials, 57/114 Finance), so monotone `cardinality_only` (+n_candidates)
   beats `margin_z` in every suite and study-clustered 95% CIs cross 0.50 on LODO,
   Materials, and Finance.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_zero_leakage_nested_surrogate as zls  # noqa: E402

RESULTS_DIR = STUDY_DIR / "results"
PREDICTIONS_PATH = RESULTS_DIR / "outer_predictions.jsonl.gz"

SEED = 20261227
N_PERMS = 100
N_BOOT = 2000
SUITES = (
    "coding_leave_one_decision_out",
    "finance_leave_one_study_out",
    "materials_leave_one_study_out",
    "leave_one_domain_out",
)
METHODS = (
    "measurement_only_ridge",
    "structured_pairwise_ranker",
    "structured_plus_tfidf_ranker",
    "empirical_bayes_domain_shrinkage_ranker",
)


def read_verified_predictions_gz(output_dir: Path) -> tuple[list[dict[str, Any]], str]:
    pred_path = output_dir / "outer_predictions.jsonl.gz"
    rec_path = output_dir / "fit_receipt.json"
    pred_sha = zls.sha256_file(pred_path)
    if rec_path.is_file():
        receipt = json.loads(rec_path.read_text(encoding="utf-8"))
        if receipt.get("predictions_sha256") != pred_sha:
            raise ValueError("outer_predictions.jsonl.gz SHA-256 mismatch against fit_receipt.json")
    with gzip.open(pred_path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return rows, pred_sha


def _chosen_set(scores: np.ndarray) -> set[int]:
    return set(np.flatnonzero(np.isclose(scores, scores.max(), rtol=0.0, atol=1e-12)).tolist())


def build_suite_panel_rows(
    cands_by_key: dict[str, zls.Candidate],
    suite_preds_by_method: dict[str, dict[str, float]],
    target_method: str,
) -> list[dict[str, Any]]:
    keys = sorted(suite_preds_by_method[target_method].keys())
    cands = [cands_by_key[k] for k in keys]
    raw_scores = np.asarray([suite_preds_by_method[target_method][k] for k in keys], dtype=float)
    z_scores = zls.zscore_within_panel(cands, raw_scores)

    # Tie-safe set-based Jaccard disagreement against the other 3 rankers in the SAME suite
    other_methods = [m for m in METHODS if m != target_method]
    other_raws = [
        np.asarray([suite_preds_by_method[m][k] for k in keys], dtype=float) for m in other_methods
    ]

    rows: list[dict[str, Any]] = []
    for idxs in zls.groups_by_panel(cands):
        actual = np.asarray([float(cands[i].utility) for i in idxs], dtype=float)
        pred_z = z_scores[idxs]
        pred_r = raw_scores[idxs]
        chosen_arr = np.flatnonzero(np.isclose(pred_r, pred_r.max(), rtol=0.0, atol=1e-12))
        chosen_s = set(chosen_arr.tolist())
        regret = float(actual.max() - actual[chosen_arr].mean())

        sz = np.sort(pred_z)[::-1]
        sr = np.sort(pred_r)[::-1]
        margin_z = float(sz[0] - sz[1]) if len(sz) >= 2 else 0.0
        raw_margin = float(sr[0] - sr[1]) if len(sr) >= 2 else 0.0

        jacc_dis = []
        for oraw in other_raws:
            oc = _chosen_set(oraw[idxs])
            union = chosen_s | oc
            inter = chosen_s & oc
            jacc_dis.append(1.0 - (len(inter) / len(union)) if union else 0.0)
        disagree = float(np.mean(jacc_dis)) if jacc_dis else 0.0

        rows.append(
            {
                "panel_key": cands[idxs[0]].panel_key,
                "study_id": cands[idxs[0]].study_id,
                "domain": cands[idxs[0]].domain,
                "n_candidates": len(idxs),
                "chosen_indices": [int(x) for x in chosen_arr],
                "chosen_tie_count": int(len(chosen_arr)),
                "is_tied": int(len(chosen_arr) > 1),
                "actual_utilities": actual.tolist(),
                "normalized_regret": regret,
                "fail_gt_010": int(regret > 0.10),
                "margin_z": margin_z,
                "raw_margin": raw_margin,
                "disagree": disagree,
            }
        )
    return rows


def _risk_scores(rows: list[dict[str, Any]], mode: str) -> np.ndarray:
    if mode == "tie_indicator_only":
        return np.asarray([float(r["is_tied"]) for r in rows], dtype=float)
    if mode == "cardinality_only":
        return np.asarray([float(r["n_candidates"]) for r in rows], dtype=float)
    if mode == "margin_only":
        return np.asarray([-float(r["margin_z"]) for r in rows], dtype=float)
    if mode == "raw_margin_only":
        return np.asarray([-float(r["raw_margin"]) for r in rows], dtype=float)
    raise ValueError(mode)


def eval_score(
    rows: list[dict[str, Any]],
    y_fail: np.ndarray,
    regrets: np.ndarray,
    mode: str,
    *,
    compute_aurc: bool = True,
) -> dict[str, Any]:
    if len(rows) < 2 or len(np.unique(y_fail)) < 2:
        return {"roc_auc": None, "panel_aurc": None, "study_macro_aurc": None}
    p_fail = _risk_scores(rows, mode)
    auc = float(roc_auc_score(y_fail, p_fail))
    if not compute_aurc:
        return {"roc_auc": auc, "panel_aurc": None, "study_macro_aurc": None}
    scored = [
        {
            "panel_key": r["panel_key"],
            "study_id": r["study_id"],
            "normalized_regret": float(reg),
            "conf": float(-pf),
        }
        for r, reg, pf in zip(rows, regrets, p_fail, strict=True)
    ]
    rc = zls.compute_aurc_and_rc(scored, "conf")
    return {
        "roc_auc": auc,
        "panel_aurc": float(rc["panel_aurc"]),
        "study_macro_aurc": float(rc["study_macro_aurc"]),
    }


def study_clustered_ci(rows: list[dict[str, Any]], y_fail: np.ndarray, mode: str) -> dict[str, Any]:
    if len(rows) < 2 or len(np.unique(y_fail)) < 2:
        return {"ci95": None, "n_studies": len({r["study_id"] for r in rows}), "valid_draws": 0}
    from scipy.stats import rankdata

    p_fail = _risk_scores(rows, mode)
    by_study: dict[str, np.ndarray] = {}
    tmp_s: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        tmp_s[r["study_id"]].append(i)
    study_keys = sorted(tmp_s.keys())
    for k in study_keys:
        by_study[k] = np.asarray(tmp_s[k], dtype=int)
    n_s = len(study_keys)
    rng = np.random.default_rng(SEED)
    draws: list[float] = []
    for _ in range(N_BOOT):
        picked = rng.integers(0, n_s, size=n_s)
        idx = np.concatenate([by_study[study_keys[int(s_idx)]] for s_idx in picked])
        yb = y_fail[idx]
        n_pos = int(yb.sum())
        n_neg = len(yb) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(p_fail[idx])
        auc = float((ranks[yb == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
        draws.append(auc)
    if not draws:
        return {"ci95": None, "n_studies": n_s, "valid_draws": 0}
    return {
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "n_studies": n_s,
        "valid_draws": len(draws),
    }


def eval_tie_preserving_null(
    rows: list[dict[str, Any]],
    modes: tuple[str, ...],
    real_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    perm_aucs: dict[str, list[float]] = {m: [] for m in modes}
    for _ in range(N_PERMS):
        p_regs = np.zeros(len(rows), dtype=float)
        for idx, r in enumerate(rows):
            act = np.asarray(r["actual_utilities"], dtype=float)
            perm = rng.permutation(act)
            chosen = r["chosen_indices"]
            p_regs[idx] = float(perm.max() - perm[chosen].mean())
        p_y = (p_regs > 0.10).astype(int)
        for m in modes:
            res = eval_score(rows, p_y, p_regs, m, compute_aurc=False)
            if res["roc_auc"] is not None:
                perm_aucs[m].append(float(res["roc_auc"]))

    out: dict[str, Any] = {}
    for m, vals in perm_aucs.items():
        if not vals or real_metrics[m]["roc_auc"] is None:
            continue
        arr = np.asarray(vals, dtype=float)
        obs = float(real_metrics[m]["roc_auc"])
        out[m] = {
            "n_permutations": len(vals),
            "mean_roc_auc": float(np.mean(arr)),
            "sd_roc_auc": float(np.std(arr)),
            "ci95_roc_auc": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "real_minus_perm_mean": float(obs - np.mean(arr)),
            "fraction_perm_ge_real": float(np.mean(arr >= obs - 1e-12)),
        }
    return out


def run_all(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    raw_rows, pred_sha = read_verified_predictions_gz(output_dir)
    cands_by_key = {c.candidate_key: c for c in zls.load_candidates(include_outcomes=True)}

    grouped: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in raw_rows:
        sid, m, ck = r["suite_id"], r["method"], r["candidate_key"]
        if ck in grouped[sid][m]:
            raise ValueError(f"Duplicate outer prediction for ({sid}, {m}, {ck})")
        grouped[sid][m][ck] = float(r["predicted_utility"])

    results_by_suite: dict[str, dict[str, Any]] = {}
    for suite_id in SUITES:
        suite_out: dict[str, Any] = {}
        for method in METHODS:
            rows = build_suite_panel_rows(cands_by_key, grouped[suite_id], method)
            y_real = np.asarray([r["fail_gt_010"] for r in rows], dtype=int)
            reg_real = np.asarray([r["normalized_regret"] for r in rows], dtype=float)
            n_tied = sum(int(r["is_tied"]) for r in rows)
            n_untied = len(rows) - n_tied

            all_modes = ("tie_indicator_only", "cardinality_only", "margin_only", "raw_margin_only")
            all_metrics = {m: eval_score(rows, y_real, reg_real, m) for m in all_modes}
            tp_null = eval_tie_preserving_null(
                rows, ("cardinality_only", "margin_only", "raw_margin_only"), all_metrics
            )

            untied_rows = [r for r in rows if r["chosen_tie_count"] == 1]
            n_untied_size2 = sum(1 for r in untied_rows if r["n_candidates"] == 2)
            if len(untied_rows) >= 10:
                yu = np.asarray([r["fail_gt_010"] for r in untied_rows], dtype=int)
                ru = np.asarray([r["normalized_regret"] for r in untied_rows], dtype=float)
                u_modes = ("cardinality_only", "margin_only", "raw_margin_only")
                u_metrics = {m: eval_score(untied_rows, yu, ru, m) for m in u_modes}
                u_tp_null = eval_tie_preserving_null(untied_rows, u_modes, u_metrics)
                u_cis = {m: study_clustered_ci(untied_rows, yu, m) for m in u_modes}
            else:
                u_metrics, u_tp_null, u_cis = {}, {}, {}

            suite_out[method] = {
                "n_panels": len(rows),
                "n_studies": len({r["study_id"] for r in rows}),
                "n_tied_panels": n_tied,
                "n_untied_panels": n_untied,
                "failure_prevalence": float(np.mean(y_real)),
                "all_panels": all_metrics,
                "tie_preserving_null_100x": tp_null,
                "untied_panels_only": {
                    "n_panels": len(untied_rows),
                    "n_untied_size2_panels": n_untied_size2,
                    "metrics": u_metrics,
                    "tie_preserving_null_100x": u_tp_null,
                    "study_clustered_ci95": u_cis,
                },
            }
        results_by_suite[suite_id] = suite_out

    payload = {
        "artifact": "anarres_untied_abstention_all_rankers_v2",
        "evidence_tier": "retrospective_homogeneous_suite_two_confound_abstention_audit",
        "predictions_sha256": pred_sha,
        "n_permutations": N_PERMS,
        "n_study_bootstrap_draws": N_BOOT,
        "omitted_suite_note": (
            "controlled_leave_one_study_out (5 folds, 5 panels) is omitted because at most 2/5 "
            "panels are untied under structured_plus_tfidf_ranker (0/5 for structured-only)."
        ),
        "suites": results_by_suite,
    }
    out_path = output_dir / "untied_abstention_all_rankers.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    res = run_all(args.output_dir)
    for sid in SUITES:
        d = res["suites"][sid]["structured_plus_tfidf_ranker"]
        u = d["untied_panels_only"]
        um = u["metrics"]
        uc = u["study_clustered_ci95"]
        print(
            f"{sid:32s} untied={u['n_panels']:3d} (size2={u['n_untied_size2_panels']:3d}) | "
            f"card={um['cardinality_only']['roc_auc']:.4f} "
            f"margin_z={um['margin_only']['roc_auc']:.4f} "
            f"(CI95={uc['margin_only']['ci95']}) "
            f"raw_margin={um['raw_margin_only']['roc_auc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
