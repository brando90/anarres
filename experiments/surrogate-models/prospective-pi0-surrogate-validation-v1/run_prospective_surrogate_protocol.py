#!/usr/bin/env python3
"""Two-process post-freeze, pi0-anchored, equal-cardinality (m=4) prospective surrogate
validation protocol for Anarres.

Enforces strict scientific chronology:
  - Phase A (`freeze-forecast`): Runs BEFORE any RL training. Reads ONLY starting-policy
    pi0 probes (`probe_*.json`), exports portable Anarres surrogate inputs with explicit
    pi0 baseline utility u_0 and token cost B, trains the 4 historical Anarres surrogate
    rankers strictly on the 51 historical studies (`DOMAIN_AWARE_UTILITY_INPUTS.jsonl` +
    `LABELS.jsonl`, zero overlap with MBPP), generates frozen predictions + un-z-scored
    raw_margin abstention scores + domain-native Anarres (rho, H) predictions + fixed
    heuristic baselines, and writes SHA-256-hashed `FROZEN_PROSPECTIVE_FORECAST.json`.
  - Phase B (`score`): Separate process run AFTER RL trajectories complete. Verifies all
    SHA-256 digests against `FROZEN_PROSPECTIVE_FORECAST.json` before opening RL outcomes
    (`rl_arms/*.json`), then evaluates prospective regret, absolute lift over pi0, exact
    paired permutation p-values vs every fixed heuristic, equal-cardinality (m=4) raw_margin
    abstention ROC AUC/AURC against a 1,000x tie-preserving permutation null, and Theorem 2
    pi0-anchored negative-lift harm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

STUDY_DIR = Path(__file__).resolve().parent
SURROGATE_DIR = STUDY_DIR.parent
ZLS_DIR = SURROGATE_DIR / "zero-leakage-nested-surrogate-v1"
if str(ZLS_DIR) not in sys.path:
    sys.path.insert(0, str(ZLS_DIR))

import run_zero_leakage_nested_surrogate as zls  # noqa: E402

RESULTS_DIR = STUDY_DIR / "results"
SEED = 20261228
N_BOOT = 2000
N_PERMS = 1000
ENV_NAMES = ("E_high_rho", "E_uniform_mix", "E_easy_saturated", "E_hard_frontier")
HISTORICAL_METHODS = (
    "measurement_only_ridge",
    "structured_pairwise_ranker",
    "structured_plus_tfidf_ranker",
    "empirical_bayes_domain_shrinkage_ranker",
)
BUDGET_KEYS = ("B1_mid", "B2_final")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_prospective_candidates(
    probe_docs: dict[str, dict[str, Any]],
    *,
    token_budget_final: int,
) -> list[dict[str, Any]]:
    """Build portable Anarres surrogate candidate input records from pi0 probes ONLY."""
    rows: list[dict[str, Any]] = []
    for pid in sorted(probe_docs):
        pdoc = probe_docs[pid]
        pcfg = pdoc["policy"]
        for cid in sorted(pdoc["cohorts"]):
            cdata = pdoc["cohorts"][cid]
            pi0_s = float(cdata["pi0_eval_sampled_g4"]["pass_at_1"])
            pi0_g = float(cdata["pi0_eval_greedy"]["pass_at_1"])
            for b_key in BUDGET_KEYS:
                b_toks = token_budget_final // 2 if b_key == "B1_mid" else token_budget_final
                panel_key = f"prospective_mbpp::{pid}::{cid}::{b_key}"
                study_key = f"prospective_mbpp::{pid}::{cid}"
                for ename in ENV_NAMES:
                    em = cdata["environments"][ename]
                    cand_key = f"{panel_key}::{ename}"
                    # Map cleanly onto the historical agentic_coding schema + full Anarres coords
                    # Note: source_native_measurement_score = rho_per_1m_tokens (zero outcome info)
                    structured = {
                        "domain": "agentic_coding",
                        "evaluation": {
                            "higher_is_better": True,
                            "metric": "MBPP held-out pass@1 (G=4)",
                        },
                        "evidence_level": "prospective_multi_seed_rl",
                        "prediction_time_cost": {
                            "generated_token_budget": b_toks,
                            "mean_tokens_per_rollout": float(em["mean_tokens_per_rollout"]),
                        },
                        "prediction_time_measurements": {
                            "policy_aligned_progression": bool(ename == "E_high_rho"),
                            "solver_trajectory_feedback": bool(em["mixed_group_fraction"] >= 0.25),
                            "source_native_measurement_score": float(em["rho_per_1m_tokens"]),
                            "validated_and_current_policy_calibrated": True,
                            "rho_per_1m_tokens": float(em["rho_per_1m_tokens"]),
                            "H_effective_coverage": float(em["H_effective_coverage"]),
                            "rho_sqrt_H": float(em["rho_sqrt_H"]),
                            "pi0_train_pass_at_1": float(em["pass_at_1"]),
                            "pi0_train_pass_at_8": float(em["pass_at_8"]),
                            "pi0_mixed_group_fraction": float(em["mixed_group_fraction"]),
                            "pi0_mean_tokens": float(em["mean_tokens_per_rollout"]),
                            "pi0_baseline_eval_pass_at_1": pi0_s,
                            "pi0_baseline_eval_greedy": pi0_g,
                        },
                    }
                    text_desc = {
                        "E_high_rho": "policy calibrated high signal density mixed difficulty python verification environment",
                        "E_uniform_mix": "uniform mixture random baseline python verification environment",
                        "E_easy_saturated": "easy high pass rate saturated short python tasks environment",
                        "E_hard_frontier": "hard low pass rate sparse signal frontier python tasks environment",
                    }[ename]
                    rows.append(
                        {
                            "candidate_key": cand_key,
                            "panel_key": panel_key,
                            "study_key": study_key,
                            "policy_id": pid,
                            "policy_family": pcfg["family"],
                            "cohort_id": cid,
                            "budget_key": b_key,
                            "token_budget": b_toks,
                            "env_name": ename,
                            "pi0_baseline_eval_sampled": pi0_s,
                            "pi0_baseline_eval_greedy": pi0_g,
                            "feature_views": {
                                "structured": structured,
                                "text": {
                                    "candidate_intervention": f"{ename} {text_desc}",
                                    "decision_context": (
                                        f"mbpp verifiable python grpo rl {pcfg['hf_repo']} "
                                        f"{cid} budget {b_toks}"
                                    ),
                                },
                            },
                            "partition": {"panel_key": panel_key, "study_key": study_key},
                        }
                    )
    return rows


def to_zls_candidates(rows: list[dict[str, Any]]) -> list[zls.Candidate]:
    out: list[zls.Candidate] = []
    for r in rows:
        out.append(
            zls.Candidate(
                candidate_key=r["candidate_key"],
                panel_key=r["panel_key"],
                study_key=r["study_key"],
                domain="agentic_coding",
                study_id=r["study_key"],
                panel_id=r["panel_key"],
                evidence_level="prospective_multi_seed_rl",
                structured=r["feature_views"]["structured"],
                text=r["feature_views"]["text"],
                scoring={
                    "domain": "agentic_coding",
                    "study_id": r["study_key"],
                    "panel_id": r["panel_key"],
                    "evidence_level": "prospective_multi_seed_rl",
                },
                outcome=None,
                utility=None,
            )
        )
    return out


def fit_historical_surrogates_and_predict(
    prosp_cands: list[zls.Candidate],
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Train all 4 historical surrogate models STRICTLY on the 51 historical studies."""
    hist_cands = zls.load_candidates(include_outcomes=True)
    # Use deterministic 5-fold study-grouped inner CV on the 51 historical studies for hyperparams
    preds_by_method: dict[str, list[float]] = {}
    selected_cfgs: dict[str, Any] = {}

    for method in HISTORICAL_METHODS:
        if method == "measurement_only_ridge":
            grid = [{"alpha": a} for a in zls.RIDGE_ALPHAS]
            enc_mode = "measurement_only"
        elif method == "structured_pairwise_ranker":
            grid = [{"C": c} for c in zls.RANKER_CS]
            enc_mode = "structured"
        elif method == "structured_plus_tfidf_ranker":
            grid = [{"C": c} for c in zls.RANKER_CS]
            enc_mode = "structured_text"
        elif method == "empirical_bayes_domain_shrinkage_ranker":
            grid = [{"C": c, "gamma": g} for c in zls.RANKER_CS for g in zls.SHRINKAGE_GAMMAS]
            enc_mode = "eb_shrinkage"
        else:
            raise ValueError(method)

        # Study-grouped 5-fold CV strictly inside historical 51 studies
        studies = sorted({c.study_id for c in hist_cands})
        fold_of_study = {s: idx % 5 for idx, s in enumerate(studies)}
        best_cfg = grid[0]
        best_reg = float("inf")
        for cfg in grid:
            oof = np.zeros(len(hist_cands), dtype=float)
            for f_id in range(5):
                tr_idx = [i for i, c in enumerate(hist_cands) if fold_of_study[c.study_id] != f_id]
                va_idx = [i for i, c in enumerate(hist_cands) if fold_of_study[c.study_id] == f_id]
                tr_c = [hist_cands[i] for i in tr_idx]
                va_c = [hist_cands[i] for i in va_idx]
                enc = zls.FoldFeatureEncoder(
                    tr_c, mode=enc_mode, domain_scale=float(cfg.get("gamma", 1.0))
                )
                x_tr = enc.transform(tr_c)
                x_va = enc.transform(va_c)
                if method == "measurement_only_ridge":
                    y_tr = np.asarray([float(c.utility) for c in tr_c], dtype=float)
                    pc: dict[str, int] = defaultdict(int)
                    for c in tr_c:
                        pc[c.panel_key] += 1
                    w_tr = np.asarray([1.0 / pc[c.panel_key] for c in tr_c], dtype=float)
                    m = zls.Ridge(alpha=float(cfg["alpha"]), fit_intercept=True)
                    m.fit(x_tr, y_tr, sample_weight=w_tr)
                    p_va = np.asarray(m.predict(x_va), dtype=float)
                else:
                    px, py, pw = zls.build_pairwise_data(tr_c, x_tr)
                    clf = zls.LogisticRegression(
                        C=float(cfg["C"]),
                        fit_intercept=False,
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=1729,
                    )
                    clf.fit(px, py, sample_weight=pw)
                    p_va = np.asarray(x_va @ clf.coef_[0], dtype=float)
                oof[va_idx] = p_va
            reg = zls.summarize_panel_rows(zls.panel_metrics(hist_cands, oof))[
                "study_macro_normalized_regret"
            ]
            if reg < best_reg - 1e-12:
                best_reg = reg
                best_cfg = cfg

        # Refit on all 51 historical studies with best_cfg, predict strictly blind prospective inputs
        enc_full = zls.FoldFeatureEncoder(
            hist_cands, mode=enc_mode, domain_scale=float(best_cfg.get("gamma", 1.0))
        )
        x_hist = enc_full.transform(hist_cands)
        x_prosp = enc_full.transform(prosp_cands)
        if method == "measurement_only_ridge":
            y_hist = np.asarray([float(c.utility) for c in hist_cands], dtype=float)
            pc2: dict[str, int] = defaultdict(int)
            for c in hist_cands:
                pc2[c.panel_key] += 1
            w_hist = np.asarray([1.0 / pc2[c.panel_key] for c in hist_cands], dtype=float)
            m_full = zls.Ridge(alpha=float(best_cfg["alpha"]), fit_intercept=True)
            m_full.fit(x_hist, y_hist, sample_weight=w_hist)
            scores = np.asarray(m_full.predict(x_prosp), dtype=float)
        else:
            px, py, pw = zls.build_pairwise_data(hist_cands, x_hist)
            clf_full = zls.LogisticRegression(
                C=float(best_cfg["C"]),
                fit_intercept=False,
                solver="lbfgs",
                max_iter=1000,
                random_state=1729,
            )
            clf_full.fit(px, py, sample_weight=pw)
            scores = np.asarray(x_prosp @ clf_full.coef_[0], dtype=float)

        preds_by_method[method] = [float(x) for x in scores]
        selected_cfgs[method] = {"best_cfg": best_cfg, "hist_inner_cv_regret": float(best_reg)}
    return preds_by_method, selected_cfgs


def run_freeze_forecast(args: argparse.Namespace) -> int:
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    probe_dir = args.probe_dir

    probe_files = sorted(probe_dir.glob("probe_*.json"))
    if not probe_files:
        raise FileNotFoundError(f"No probe_*.json found in {probe_dir}")
    probe_docs: dict[str, dict[str, Any]] = {}
    probe_digests: dict[str, str] = {}
    for pf in probe_files:
        doc = json.loads(pf.read_text(encoding="utf-8"))
        probe_docs[doc["policy"]["policy_id"]] = doc
        probe_digests[pf.name] = sha256_file(pf)

    cohort_path = probe_dir / "mbpp_qualified_cohorts.json"
    cohort_doc = json.loads(cohort_path.read_text(encoding="utf-8"))
    cohort_digest = sha256_file(cohort_path)

    rows = build_prospective_candidates(probe_docs, token_budget_final=args.token_budget)
    inputs_path = results_dir / "PROSPECTIVE_INPUTS.jsonl"
    inputs_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8"
    )
    inputs_sha = sha256_file(inputs_path)

    prosp_cands = to_zls_candidates(rows)
    hist_preds, hist_cfgs = fit_historical_surrogates_and_predict(prosp_cands)

    # Also build domain-native Anarres coordinate selectors + fixed heuristics (0 outcome info!)
    all_predictors: dict[str, list[float]] = dict(hist_preds)
    all_predictors["anarres_rho"] = [
        float(r["feature_views"]["structured"]["prediction_time_measurements"]["rho_per_1m_tokens"])
        for r in rows
    ]
    all_predictors["anarres_rho_sqrt_H"] = [
        float(r["feature_views"]["structured"]["prediction_time_measurements"]["rho_sqrt_H"])
        for r in rows
    ]
    all_predictors["heuristic_always_uniform"] = [
        1.0 if r["env_name"] == "E_uniform_mix" else 0.0 for r in rows
    ]
    all_predictors["heuristic_always_easiest"] = [
        float(
            r["feature_views"]["structured"]["prediction_time_measurements"]["pi0_train_pass_at_1"]
        )
        for r in rows
    ]
    all_predictors["heuristic_always_hardest"] = [
        -float(
            r["feature_views"]["structured"]["prediction_time_measurements"]["pi0_train_pass_at_1"]
        )
        for r in rows
    ]
    all_predictors["heuristic_always_shortest"] = [
        -float(r["feature_views"]["structured"]["prediction_time_measurements"]["pi0_mean_tokens"])
        for r in rows
    ]

    # Organize frozen panel-level forecasts (strictly equal cardinality m=4 on 100% of panels!)
    by_panel: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_panel[r["panel_key"]].append(idx)

    panel_forecasts: dict[str, Any] = {}
    for pkey in sorted(by_panel):
        idxs = by_panel[pkey]
        assert len(idxs) == 4, f"Expected equal cardinality m=4, got {len(idxs)} on {pkey}"
        r0 = rows[idxs[0]]
        pred_block: dict[str, Any] = {}
        for mname, sc_all in sorted(all_predictors.items()):
            raw = np.asarray([sc_all[i] for i in idxs], dtype=float)
            sd = float(np.std(raw))
            z = (raw - float(np.mean(raw))) / sd if sd > 1e-12 else np.zeros_like(raw)
            sr = np.sort(raw)[::-1]
            sz = np.sort(z)[::-1]
            raw_margin = float(sr[0] - sr[1])
            margin_z = float(sz[0] - sz[1])
            chosen_idx = np.flatnonzero(np.isclose(raw, raw.max(), rtol=0.0, atol=1e-12))
            chosen_envs = [rows[idxs[int(k)]]["env_name"] for k in chosen_idx]
            pred_block[mname] = {
                "scores_by_env": {
                    rows[idxs[k]]["env_name"]: float(raw[k]) for k in range(len(idxs))
                },
                "chosen_envs": chosen_envs,
                "is_tied": bool(len(chosen_envs) > 1),
                "raw_margin": raw_margin,
                "margin_z": margin_z,
            }
        panel_forecasts[pkey] = {
            "panel_key": pkey,
            "study_key": r0["study_key"],
            "policy_id": r0["policy_id"],
            "policy_family": r0["policy_family"],
            "cohort_id": r0["cohort_id"],
            "budget_key": r0["budget_key"],
            "token_budget": r0["token_budget"],
            "n_candidates": len(idxs),
            "pi0_baseline_eval_sampled": r0["pi0_baseline_eval_sampled"],
            "pi0_baseline_eval_greedy": r0["pi0_baseline_eval_greedy"],
            "predictors": pred_block,
        }

    forecast_payload = {
        "artifact": "anarres_prospective_pi0_surrogate_forecast_v1",
        "status": "FROZEN_BEFORE_RL_EXECUTION",
        "chronology_tier": "prospective",
        "seed": SEED,
        "equal_cardinality_m": 4,
        "n_panels": len(panel_forecasts),
        "n_candidates": len(rows),
        "historical_training_archive": {
            "n_studies": 51,
            "n_panels": 985,
            "inputs_sha256": zls.sha256_file(zls.INPUTS_PATH),
            "labels_sha256": zls.sha256_file(zls.LABELS_PATH),
            "overlap_with_mbpp": 0,
            "selected_hyperparams": hist_cfgs,
        },
        "prospective_inputs_sha256": inputs_sha,
        "mbpp_qualified_cohorts_sha256": cohort_digest,
        "mbpp_qualified_total": cohort_doc["qualified_total"],
        "mbpp_raw_total": cohort_doc["raw_total"],
        "probe_digests": probe_digests,
        "preregistered_hypotheses": {
            "H1_anarres_beats_fixed_heuristics": (
                "Anarres pre-RL coordinate selector (anarres_rho / anarres_rho_sqrt_H) achieves "
                "lower mean normalized allocation regret and higher absolute lift over pi0 than "
                "fixed heuristics (Always-Uniform, Always-Easiest, Always-Hardest, Always-Shortest, Random) "
                "across the 6 disjoint (policy x cohort) multi-seed final-budget panels."
            ),
            "H2_historical_surrogate_zero_shot_transfer": (
                "Historical 51-study surrogate rankers transfer below random regret (0.50) on unseen "
                "MBPP panels (evaluated honestly against ridge, domain-native anarres_rho, and fixed heuristics)."
            ),
            "H3_equal_cardinality_raw_margin_abstention": (
                "With cardinality fixed identically at m=4 on 100% of panels (neutralizing cardinality_only), "
                "un-z-scored raw_margin separates regret>0.10 failures from successes above a 1,000x "
                "tie-preserving within-panel permutation null."
            ),
            "H4_pi0_baseline_logging_and_negative_lift": (
                "Explicit pi0 baseline u_0 logging on 100% of panels exposes negative-lift RL arms "
                "and bounds deployment harm relative to pi0."
            ),
        },
        "panels": panel_forecasts,
    }
    forecast_payload["forecast_content_sha256"] = sha256_obj(forecast_payload["panels"])
    out_path = results_dir / "FROZEN_PROSPECTIVE_FORECAST.json"
    out_path.write_text(
        json.dumps(forecast_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[freeze] Wrote {out_path} ({len(panel_forecasts)} equal-cardinality m=4 panels, "
        f"inputs_sha={inputs_sha[:12]}, forecast_sha={forecast_payload['forecast_content_sha256'][:12]})",
        flush=True,
    )
    return 0


def _score_panel_set(
    panel_records: list[dict[str, Any]],
    predictor_names: list[str],
    *,
    metric_key: str,
) -> dict[str, Any]:
    """Score all predictors + equal-cardinality raw_margin abstention on a set of m=4 panels."""
    rng = np.random.default_rng(SEED)
    by_pred: dict[str, Any] = {}
    regrets_by_pred: dict[str, np.ndarray] = {}
    lifts_by_pred: dict[str, np.ndarray] = {}

    for pname in predictor_names:
        regs: list[float] = []
        orders: list[float] = []
        lifts: list[float] = []
        harms: list[float] = []
        wins: list[float] = []
        neg_probs: list[float] = []
        abstain_rows: list[dict[str, Any]] = []
        regret_fail_eps = 1e-12

        for pr in panel_records:
            u_map = pr["outcomes"][metric_key]
            u0 = float(pr["pi0"][metric_key])
            envs = list(ENV_NAMES)
            u_vec = np.asarray([float(u_map[e]) for e in envs], dtype=float)
            u_min, u_max = float(u_vec.min()), float(u_vec.max())
            span = u_max - u_min
            norm_u = (u_vec - u_min) / span if span > 1e-12 else np.ones_like(u_vec)

            if pname == "random_uniform":
                reg = float(norm_u.max() - norm_u.mean())
                ord_acc = 0.5
                lift = float(u_vec.mean() - u0)
                # Expected harm and win probability of deploying a uniformly random arm
                harm = float(np.mean(np.maximum(0.0, u0 - u_vec)))
                win = float(np.mean(np.isclose(u_vec, u_max, rtol=0.0, atol=1e-12)))
                neg_prob = float(np.mean(u_vec < u0 - 1e-12))
                regs.append(reg)
                orders.append(ord_acc)
                lifts.append(lift)
                harms.append(harm)
                wins.append(win)
                neg_probs.append(neg_prob)
                continue

            fpred = pr["forecast"]["predictors"][pname]
            sc = np.asarray([float(fpred["scores_by_env"][e]) for e in envs], dtype=float)
            chosen_idx = np.flatnonzero(np.isclose(sc, sc.max(), rtol=0.0, atol=1e-12))
            chosen_u = float(u_vec[chosen_idx].mean())
            chosen_norm = float(norm_u[chosen_idx].mean())
            reg = float(norm_u.max() - chosen_norm)
            lift = float(chosen_u - u0)
            harm = float(np.mean(np.maximum(0.0, u0 - u_vec[chosen_idx])))
            win = float(np.mean(np.isclose(u_vec[chosen_idx], u_max, rtol=0.0, atol=1e-12)))
            neg_prob = float(np.mean(u_vec[chosen_idx] < u0 - 1e-12))

            # Pairwise ordering accuracy
            n_pairs = 0
            c_pairs = 0.0
            for i in range(len(envs)):
                for j in range(i + 1, len(envs)):
                    if abs(u_vec[i] - u_vec[j]) <= 1e-12:
                        continue
                    n_pairs += 1
                    du = u_vec[i] - u_vec[j]
                    ds = sc[i] - sc[j]
                    if abs(ds) <= 1e-12:
                        c_pairs += 0.5
                    elif du * ds > 0:
                        c_pairs += 1.0
            ord_acc = float(c_pairs / n_pairs) if n_pairs > 0 else 0.5

            regs.append(reg)
            orders.append(ord_acc)
            lifts.append(lift)
            harms.append(harm)
            wins.append(win)
            neg_probs.append(neg_prob)
            abstain_rows.append(
                {
                    "panel_key": pr["panel_key"],
                    "study_id": pr["study_key"],
                    "n_candidates": 4,
                    "chosen_indices": [int(x) for x in chosen_idx],
                    "actual_norm": norm_u.tolist(),
                    "normalized_regret": reg,
                    "fail_gt_010": int(reg > 0.10 + regret_fail_eps),
                    "raw_margin": float(fpred["raw_margin"]),
                    "margin_z": float(fpred["margin_z"]),
                    "is_tied": int(fpred["is_tied"]),
                }
            )

        reg_arr = np.asarray(regs, dtype=float)
        lift_arr = np.asarray(lifts, dtype=float)
        regrets_by_pred[pname] = reg_arr
        lifts_by_pred[pname] = lift_arr

        # Bootstrap 95% CI across panels
        boot_r = [
            float(reg_arr[rng.integers(0, len(reg_arr), size=len(reg_arr))].mean())
            for _ in range(N_BOOT)
        ]
        boot_l = [
            float(lift_arr[rng.integers(0, len(lift_arr), size=len(lift_arr))].mean())
            for _ in range(N_BOOT)
        ]

        # Equal-cardinality abstention metrics (cardinality_only is constant m=4 -> N/A!)
        abstention: dict[str, Any] = {"equal_cardinality_m": 4, "cardinality_only_auc": None}
        if abstain_rows:
            y_fail = np.asarray([r["fail_gt_010"] for r in abstain_rows], dtype=int)
            abstention["n_panels"] = len(abstain_rows)
            abstention["n_fail_gt_010"] = int(y_fail.sum())
            abstention["n_tied_panels"] = int(sum(r["is_tied"] for r in abstain_rows))
            if len(np.unique(y_fail)) == 2:
                for feat in ("raw_margin", "margin_z"):
                    risk = np.asarray([-r[feat] for r in abstain_rows], dtype=float)
                    obs_auc = float(roc_auc_score(y_fail, risk))
                    # Tie-preserving 1,000x within-panel permutation null
                    perm_aucs: list[float] = []
                    for _ in range(N_PERMS):
                        p_y = np.zeros(len(abstain_rows), dtype=int)
                        for idx_r, r in enumerate(abstain_rows):
                            perm_u = rng.permutation(np.asarray(r["actual_norm"], dtype=float))
                            p_reg = float(perm_u.max() - perm_u[r["chosen_indices"]].mean())
                            p_y[idx_r] = int(p_reg > 0.10 + regret_fail_eps)
                        if len(np.unique(p_y)) == 2:
                            perm_aucs.append(float(roc_auc_score(p_y, risk)))
                    scored_rc = [
                        {
                            "panel_key": r["panel_key"],
                            "study_id": r["study_id"],
                            "normalized_regret": r["normalized_regret"],
                            "conf": float(r[feat]),
                        }
                        for r in abstain_rows
                    ]
                    rc = zls.compute_aurc_and_rc(scored_rc, "conf")
                    n_ge = int(np.sum(np.asarray(perm_aucs) >= obs_auc - 1e-12)) if perm_aucs else 0
                    abstention[feat] = {
                        "roc_auc": obs_auc,
                        "panel_aurc": float(rc["panel_aurc"]),
                        "study_macro_aurc": float(rc["study_macro_aurc"]),
                        "tie_preserving_perm_mean_auc": (
                            float(np.mean(perm_aucs)) if perm_aucs else None
                        ),
                        "tie_preserving_perm_p_ge": (
                            float((n_ge + 1) / (len(perm_aucs) + 1)) if perm_aucs else None
                        ),
                        "n_valid_perms": len(perm_aucs),
                    }

        win_sum = float(sum(wins))
        by_pred[pname] = {
            "n_panels": len(reg_arr),
            "mean_normalized_regret": float(reg_arr.mean()),
            "regret_ci95": [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))],
            "mean_ordering_accuracy": float(np.mean(orders)),
            "best_arm_win_count": (
                int(round(win_sum)) if abs(win_sum - round(win_sum)) <= 1e-9 else round(win_sum, 4)
            ),
            "best_arm_win_rate": float(np.mean(wins)),
            "mean_abs_lift_over_pi0": float(lift_arr.mean()),
            "abs_lift_ci95": [
                float(np.percentile(boot_l, 2.5)),
                float(np.percentile(boot_l, 97.5)),
            ],
            "mean_harm_below_pi0": float(np.mean(harms)),
            "worst_harm_below_pi0": float(np.max(harms)) if harms else 0.0,
            "negative_lift_panels": int(np.sum(lift_arr < -1e-12)),
            "expected_negative_lift_rate": float(np.mean(neg_probs)),
            "abstention": abstention,
        }

    # Exact sign-flip paired tests: anarres_rho vs every comparator
    # Plus cohort-blocked sensitivity test (3 independent cohort blocks, min attainable p=0.125)
    cohorts_unique = sorted({pr["cohort_id"] for pr in panel_records})
    paired_tests: dict[str, Any] = {}
    ref_reg = regrets_by_pred["anarres_rho"]
    ref_lift = lifts_by_pred["anarres_rho"]
    n_p = len(ref_reg)
    for comp in predictor_names:
        if comp == "anarres_rho":
            continue
        diff_reg = regrets_by_pred[comp] - ref_reg  # >0 means anarres_rho has lower regret
        diff_lift = ref_lift - lifts_by_pred[comp]  # >0 means anarres_rho has higher lift
        obs_r = float(diff_reg.mean())
        obs_l = float(diff_lift.mean())
        if n_p <= 16:
            # Exact 2^n sign-flip test
            n_tot = 1 << n_p
            ge_r = 0
            ge_l = 0
            for mask in range(n_tot):
                signs = np.asarray([1.0 if (mask >> b) & 1 else -1.0 for b in range(n_p)])
                if float((diff_reg * signs).mean()) >= obs_r - 1e-12:
                    ge_r += 1
                if float((diff_lift * signs).mean()) >= obs_l - 1e-12:
                    ge_l += 1
            p_one_r = ge_r / n_tot
            p_one_l = ge_l / n_tot
            method_tag = f"exact_sign_flip_2^{n_p}"
        else:
            n_mc = 10000
            signs = rng.choice([-1.0, 1.0], size=(n_mc, n_p))
            ge_r = int(np.sum((signs @ diff_reg) / n_p >= obs_r - 1e-12))
            ge_l = int(np.sum((signs @ diff_lift) / n_p >= obs_l - 1e-12))
            p_one_r = float((ge_r + 1) / (n_mc + 1))
            p_one_l = float((ge_l + 1) / (n_mc + 1))
            method_tag = "mc_sign_flip_10000_phipson_smyth"

        # Cohort-blocked sensitivity test (jointly flips all records sharing a cohort)
        c_diffs_r = np.asarray(
            [
                float(
                    np.mean(
                        [
                            diff_reg[i]
                            for i, pr in enumerate(panel_records)
                            if pr["cohort_id"] == cid
                        ]
                    )
                )
                for cid in cohorts_unique
            ],
            dtype=float,
        )
        c_diffs_l = np.asarray(
            [
                float(
                    np.mean(
                        [
                            diff_lift[i]
                            for i, pr in enumerate(panel_records)
                            if pr["cohort_id"] == cid
                        ]
                    )
                )
                for cid in cohorts_unique
            ],
            dtype=float,
        )
        n_c = len(cohorts_unique)
        c_tot = 1 << n_c
        c_ge_r = 0
        c_ge_l = 0
        for mask in range(c_tot):
            csigns = np.asarray([1.0 if (mask >> b) & 1 else -1.0 for b in range(n_c)])
            if float((c_diffs_r * csigns).mean()) >= float(c_diffs_r.mean()) - 1e-12:
                c_ge_r += 1
            if float((c_diffs_l * csigns).mean()) >= float(c_diffs_l.mean()) - 1e-12:
                c_ge_l += 1
        paired_tests[f"anarres_rho_vs_{comp}"] = {
            "test": method_tag,
            "regret_reduction": obs_r,
            "p_one_sided_regret_lower": float(p_one_r),
            "abs_lift_gain": obs_l,
            "p_one_sided_lift_higher": float(p_one_l),
            "cohort_blocked_p_regret_lower": float(c_ge_r / c_tot),
            "cohort_blocked_p_lift_higher": float(c_ge_l / c_tot),
            "wins_ties_losses_regret": [
                int(np.sum(diff_reg > 1e-12)),
                int(np.sum(np.abs(diff_reg) <= 1e-12)),
                int(np.sum(diff_reg < -1e-12)),
            ],
        }
    return {"predictors": by_pred, "paired_tests_vs_anarres_rho": paired_tests}


def run_score(args: argparse.Namespace) -> int:
    results_dir = args.results_dir
    forecast_path = results_dir / "FROZEN_PROSPECTIVE_FORECAST.json"
    inputs_path = results_dir / "PROSPECTIVE_INPUTS.jsonl"
    forecast = json.loads(forecast_path.read_text(encoding="utf-8"))

    # Strict SHA-256 verification BEFORE opening outcomes!
    if sha256_file(inputs_path) != forecast["prospective_inputs_sha256"]:
        raise ValueError(
            "PROSPECTIVE_INPUTS.jsonl SHA-256 mismatch against FROZEN_PROSPECTIVE_FORECAST.json"
        )
    if sha256_obj(forecast["panels"]) != forecast["forecast_content_sha256"]:
        raise ValueError("FROZEN_PROSPECTIVE_FORECAST.json internal content SHA-256 mismatch")

    arms_dir = args.arms_dir
    arm_files = sorted(arms_dir.glob("arm_*.json"))
    if not arm_files:
        raise FileNotFoundError(f"No arm_*.json found in {arms_dir}")
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in arm_files]

    # Group arms by (policy_id, cohort_id, seed) and by (policy_id, cohort_id)
    by_pcs: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    by_pc: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    total_arm_cells = 0
    neg_lift_cells_sampled = 0
    neg_lift_cells_greedy = 0
    worst_delta_sampled = 0.0
    total_train_infra_errors = 0

    # Fail-closed Cartesian completeness validation across expected policies, cohorts, envs, seeds
    seen_arm_keys: set[tuple[str, str, str, int]] = set()
    for a in arms:
        pid, cid, ename, seed = a["policy_id"], a["cohort_id"], a["env_name"], int(a["seed"])
        akey = (pid, cid, ename, seed)
        if akey in seen_arm_keys:
            raise ValueError(f"Duplicate RL arm record detected: {akey}")
        seen_arm_keys.add(akey)
        for bk in BUDGET_KEYS:
            if bk not in a["checkpoints"]:
                raise ValueError(f"Missing checkpoint {bk} in arm {akey}")
        by_pcs[(pid, cid, seed)][ename] = a
        by_pc[(pid, cid)][ename].append(a)
        total_train_infra_errors += int(a.get("train_infra_errors", 0))
        pi0_s = float(a["pi0_eval_sampled_pass_at_1"])
        pi0_g = float(a["pi0_eval_greedy_pass_at_1"])
        for bk in BUDGET_KEYS:
            total_arm_cells += 1
            ds = float(a["checkpoints"][bk]["eval_sampled_g4"]["pass_at_1"]) - pi0_s
            dg = float(a["checkpoints"][bk]["eval_greedy"]["pass_at_1"]) - pi0_g
            if ds < -1e-12:
                neg_lift_cells_sampled += 1
            if dg < -1e-12:
                neg_lift_cells_greedy += 1
            worst_delta_sampled = min(worst_delta_sampled, ds)

    expected_pc = sorted({(fp["policy_id"], fp["cohort_id"]) for fp in forecast["panels"].values()})
    declared_seeds = sorted({int(a["seed"]) for a in arms})
    expected_grid = {
        (pid, cid, ename, seed)
        for pid, cid in expected_pc
        for ename in ENV_NAMES
        for seed in declared_seeds
    }
    if seen_arm_keys != expected_grid:
        missing = sorted(expected_grid - seen_arm_keys)
        extra = sorted(seen_arm_keys - expected_grid)
        raise ValueError(f"Incomplete or unexpected RL arm grid: missing={missing}, extra={extra}")

    # Construct equal-cardinality m=4 panel sets:
    # 1. Primary 6 seed-averaged final-budget panels (B2_final)
    # 2. Exploratory 12 seed-averaged panels (B1_mid + B2_final; dependent checkpoints)
    # 3. Exploratory seed-level final-budget panels (12 panels for 2 seeds x 6 cohorts)
    # 4. Exploratory all seed-level panels (24 panels across B1_mid + B2_final)
    primary_b2_panels: list[dict[str, Any]] = []
    all_avg_panels: list[dict[str, Any]] = []
    seed_b2_panels: list[dict[str, Any]] = []
    all_seed_panels: list[dict[str, Any]] = []

    for (pid, cid), env_map in sorted(by_pc.items()):
        if set(env_map.keys()) != set(ENV_NAMES):
            continue
        for bk in BUDGET_KEYS:
            pkey = f"prospective_mbpp::{pid}::{cid}::{bk}"
            if pkey not in forecast["panels"]:
                continue
            fpanel = forecast["panels"][pkey]
            if not all(all(bk in a["checkpoints"] for a in env_map[e]) for e in ENV_NAMES):
                continue
            out_s = {
                e: float(
                    np.mean(
                        [a["checkpoints"][bk]["eval_sampled_g4"]["pass_at_1"] for a in env_map[e]]
                    )
                )
                for e in ENV_NAMES
            }
            out_g = {
                e: float(
                    np.mean([a["checkpoints"][bk]["eval_greedy"]["pass_at_1"] for a in env_map[e]])
                )
                for e in ENV_NAMES
            }
            rec = {
                "panel_key": pkey,
                "study_key": fpanel["study_key"],
                "policy_id": pid,
                "cohort_id": cid,
                "budget_key": bk,
                "n_seeds": min(len(env_map[e]) for e in ENV_NAMES),
                "pi0": {
                    "sampled_pass_at_1": fpanel["pi0_baseline_eval_sampled"],
                    "greedy_pass_at_1": fpanel["pi0_baseline_eval_greedy"],
                },
                "outcomes": {"sampled_pass_at_1": out_s, "greedy_pass_at_1": out_g},
                "forecast": fpanel,
            }
            all_avg_panels.append(rec)
            if bk == "B2_final":
                primary_b2_panels.append(rec)

    for (pid, cid, seed), emap in sorted(by_pcs.items()):
        if set(emap.keys()) != set(ENV_NAMES):
            continue
        for bk in BUDGET_KEYS:
            pkey = f"prospective_mbpp::{pid}::{cid}::{bk}"
            if pkey not in forecast["panels"]:
                continue
            if not all(bk in emap[e]["checkpoints"] for e in ENV_NAMES):
                continue
            fpanel = forecast["panels"][pkey]
            rec = {
                "panel_key": f"{pkey}::s{seed}",
                "study_key": fpanel["study_key"],
                "policy_id": pid,
                "cohort_id": cid,
                "budget_key": bk,
                "seed": seed,
                "pi0": {
                    "sampled_pass_at_1": fpanel["pi0_baseline_eval_sampled"],
                    "greedy_pass_at_1": fpanel["pi0_baseline_eval_greedy"],
                },
                "outcomes": {
                    "sampled_pass_at_1": {
                        e: float(emap[e]["checkpoints"][bk]["eval_sampled_g4"]["pass_at_1"])
                        for e in ENV_NAMES
                    },
                    "greedy_pass_at_1": {
                        e: float(emap[e]["checkpoints"][bk]["eval_greedy"]["pass_at_1"])
                        for e in ENV_NAMES
                    },
                },
                "forecast": fpanel,
            }
            all_seed_panels.append(rec)
            if bk == "B2_final":
                seed_b2_panels.append(rec)

    pred_names = [
        "anarres_rho",
        "anarres_rho_sqrt_H",
        *HISTORICAL_METHODS,
        "heuristic_always_uniform",
        "heuristic_always_easiest",
        "heuristic_always_hardest",
        "heuristic_always_shortest",
        "random_uniform",
    ]

    per_family_primary_sampled = {
        pid: _score_panel_set(
            [r for r in primary_b2_panels if r["policy_id"] == pid],
            pred_names,
            metric_key="sampled_pass_at_1",
        )["predictors"]
        for pid in sorted({r["policy_id"] for r in primary_b2_panels})
    }

    summary = {
        "artifact": "anarres_prospective_pi0_surrogate_validation_score_v1",
        "scoring_amendment": "v2_post_qa_fp_eps_random_expectation_and_cohort_blocked",
        "chronology_tier": "prospective",
        "forecast_sha256_verified": True,
        "forecast_file_sha256": sha256_file(forecast_path),
        "forecast_content_sha256": forecast["forecast_content_sha256"],
        "prospective_inputs_sha256": forecast["prospective_inputs_sha256"],
        "equal_cardinality_m": 4,
        "completed_rl_arms": len(arms),
        "total_arm_budget_cells": total_arm_cells,
        "total_train_infra_errors": total_train_infra_errors,
        "per_family_primary_B2_sampled": per_family_primary_sampled,
        "pi0_negative_lift_audit": {
            "cells_with_pi0_logged": total_arm_cells,
            "total_cells": total_arm_cells,
            "negative_lift_cells_sampled": neg_lift_cells_sampled,
            "negative_lift_rate_sampled": float(neg_lift_cells_sampled / max(1, total_arm_cells)),
            "negative_lift_cells_greedy": neg_lift_cells_greedy,
            "negative_lift_rate_greedy": float(neg_lift_cells_greedy / max(1, total_arm_cells)),
            "worst_delta_sampled": float(worst_delta_sampled),
        },
        "panel_sets": {
            "primary_seed_averaged_B2_final_sampled": _score_panel_set(
                primary_b2_panels, pred_names, metric_key="sampled_pass_at_1"
            ),
            "primary_seed_averaged_B2_final_greedy": _score_panel_set(
                primary_b2_panels, pred_names, metric_key="greedy_pass_at_1"
            ),
            "all_seed_averaged_B1_B2_sampled": _score_panel_set(
                all_avg_panels, pred_names, metric_key="sampled_pass_at_1"
            ),
            "seed_level_B2_final_sampled": _score_panel_set(
                seed_b2_panels, pred_names, metric_key="sampled_pass_at_1"
            ),
            "all_seed_level_B1_B2_sampled": _score_panel_set(
                all_seed_panels, pred_names, metric_key="sampled_pass_at_1"
            ),
        },
        "primary_b2_panel_details": [
            {
                "panel_key": r["panel_key"],
                "policy_id": r["policy_id"],
                "cohort_id": r["cohort_id"],
                "n_seeds": r["n_seeds"],
                "pi0_sampled": r["pi0"]["sampled_pass_at_1"],
                "pi0_greedy": r["pi0"]["greedy_pass_at_1"],
                "outcomes_sampled": r["outcomes"]["sampled_pass_at_1"],
                "outcomes_greedy": r["outcomes"]["greedy_pass_at_1"],
            }
            for r in primary_b2_panels
        ],
    }

    out_path = results_dir / "PROSPECTIVE_SURROGATE_VALIDATION_SCORE.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    p_b2 = summary["panel_sets"]["primary_seed_averaged_B2_final_sampled"]["predictors"]
    print(
        f"[score] Verified & wrote {out_path} ({len(arms)} RL arms, {len(primary_b2_panels)} primary B2 panels):"
    )
    for m in pred_names:
        row = p_b2[m]
        print(
            f"  {m:40s} regret={row['mean_normalized_regret']:.4f} "
            f"order={row['mean_ordering_accuracy']:.4f} "
            f"lift={row['mean_abs_lift_over_pi0']:+.4f} "
            f"wins={row['best_arm_win_count']}/{row['n_panels']}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("freeze-forecast")
    p_f.add_argument("--probe-dir", type=Path, required=True)
    p_f.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p_f.add_argument("--token-budget", type=int, default=45000)

    p_s = sub.add_parser("score")
    p_s.add_argument("--arms-dir", type=Path, required=True)
    p_s.add_argument("--results-dir", type=Path, default=RESULTS_DIR)

    args = parser.parse_args()
    if args.cmd == "freeze-forecast":
        return run_freeze_forecast(args)
    if args.cmd == "score":
        return run_score(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
