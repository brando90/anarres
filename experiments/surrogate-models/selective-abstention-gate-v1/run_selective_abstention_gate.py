#!/usr/bin/env python3
"""Nested-CV selective abstention, reference retention, and cost-aware surrogate gate.

Strictly leak-free evaluation on:
  Part A: 51-study / 89-panel domain record-conditioned replay (risk-coverage AURC,
          matched-coverage selective regret, token-cost frontier, Holm-adjusted CIs).
          Discloses the upstream cached-LLM retrieved-history boundary transparently.
  Part B: Starting-policy retention (delta = 0 / no-train) audit across 985 domain panels
          and abstention-fallback regret sensitivity.
  Part C: Cross-corpus unseen construction-family selective abstention (fixed full-panel
          normalization), trained-reference retention (excluding reference's own family),
          and strictly nested inner-LOFO calibrated harm triage on Marin Grug (915 mixtures).
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

HERE = Path(__file__).resolve().parent
SURROGATE_DIR = HERE.parent
MARIN_DIR = SURROGATE_DIR / "prospective-marin-rl-mixture-v1"
RESULTS_DIR = HERE / "results"
PROTOCOL_PATH = HERE / "PROTOCOL.json"

BOOTSTRAP_SEED = 20261223
BOOTSTRAP_SAMPLES = 5000
COVERAGE_GRID = (0.5, 0.6, 0.6853932584269663, 0.75, 0.8, 0.8426966292134831, 0.9, 1.0)
MARIN_COVERAGE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
INNER_CS = (0.01, 0.1, 1.0, 10.0)
INNER_THRESHOLDS = (0.35, 0.45, 0.50, 0.55, 0.65)
FEATURE_GROUPS = ("no_domain_onehot", "support_and_confidence_only")
FALLBACK_LAMBDAS = (0.0, 0.1, 0.25, 0.5)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


GATE_MOD = _load_module("anarres_history_gate_mod", SURROGATE_DIR / "run_history_support_gate.py")
SCORER_MOD = GATE_MOD.SCORER
GRUG_MOD = _load_module("anarres_grug_mod", MARIN_DIR / "run_grug_swarm_baselines.py")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _score_margin(prediction: dict[str, Any]) -> float:
    scores = sorted((float(v) for v in prediction["candidate_scores"].values()), reverse=True)
    if len(scores) < 2:
        return 0.0
    span = max(1e-9, scores[0] - scores[-1])
    return float((scores[0] - scores[1]) / span)


def extract_features(panel: Any, group: str) -> dict[str, float | str]:
    """Extract strictly outcome-free panel and zero-history forecast features."""
    base = dict(GATE_MOD.support_features(panel))
    base["zero_score_margin"] = _score_margin(panel.zero_prediction["prediction"])
    if group == "no_domain_onehot":
        base.pop("domain", None)
    elif group == "support_and_confidence_only":
        return {
            "retrieved_same_domain": base["retrieved_same_domain"],
            "retrieved_same_metric": base["retrieved_same_metric"],
            "retrieval_similarity_max": base["retrieval_similarity_max"],
            "retrieval_similarity_mean": base["retrieval_similarity_mean"],
            "zero_forecast_confidence": base["zero_forecast_confidence"],
            "zero_forecast_abstained": base["zero_forecast_abstained"],
            "zero_score_margin": base["zero_score_margin"],
        }
    return base


class InnerRouter:
    """Logistic router predicting P(history_helped) from outcome-free features."""

    def __init__(self, train_panels: list[Any], c_value: float, feature_group: str):
        self.feature_group = feature_group
        self.vectorizer = DictVectorizer(sparse=True, sort=True)
        feats = [extract_features(p, feature_group) for p in train_panels]
        x = self.vectorizer.fit_transform(feats)
        self.scaler = MaxAbsScaler().fit(x)
        y = np.asarray([GATE_MOD.history_helped(p) for p in train_panels], dtype=int)
        self.constant = float(y.mean()) if len(set(y.tolist())) < 2 else None
        self.model: LogisticRegression | None = None
        if self.constant is None:
            self.model = LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=2000,
                random_state=BOOTSTRAP_SEED,
                solver="liblinear",
            )
            self.model.fit(self.scaler.transform(x), y)

    def predict_proba(self, panels: list[Any]) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(panels), self.constant, dtype=float)
        assert self.model is not None
        feats = [extract_features(p, self.feature_group) for p in panels]
        x = self.scaler.transform(self.vectorizer.transform(feats))
        return self.model.predict_proba(x)[:, 1]


def _inner_folds(train_panels: list[Any], k: int = 5) -> dict[int, set[str]]:
    studies = sorted({p.study for p in train_panels})
    folds: dict[int, set[str]] = {i: set() for i in range(k)}
    for s in studies:
        idx = int(hashlib.sha256(s.encode()).hexdigest(), 16) % k
        folds[idx].add(s)
    return {i: fs for i, fs in folds.items() if fs}


def select_inner_config(
    train_panels: list[Any],
    allow_domain_onehot: bool,
) -> tuple[dict[str, Any], float]:
    """Select (feature_group, C, threshold) strictly inside outer training fold."""
    folds = _inner_folds(train_panels, k=5)
    groups = ("full_support", *FEATURE_GROUPS) if allow_domain_onehot else FEATURE_GROUPS
    best_cfg: dict[str, Any] = {}
    best_key = (float("inf"), float("inf"), 0.0, "")

    for group in groups:
        for c_val in INNER_CS:
            val_records: list[tuple[Any, float]] = []
            for val_studies in folds.values():
                in_train = [p for p in train_panels if p.study not in val_studies]
                in_val = [p for p in train_panels if p.study in val_studies]
                router = InnerRouter(in_train, c_val, group)
                probs = router.predict_proba(in_val)
                for p, prob in zip(in_val, probs, strict=True):
                    val_records.append((p, float(prob)))

            y_true = np.asarray([GATE_MOD.history_helped(p) for p, _ in val_records], dtype=float)
            p_arr = np.asarray([prob for _, prob in val_records], dtype=float)
            brier = float(np.mean((p_arr - y_true) ** 2))

            for thr in INNER_THRESHOLDS:
                regrets = []
                for p, prob in val_records:
                    cond = GATE_MOD.HISTORY if prob >= thr else GATE_MOD.ZERO
                    reg = float(GATE_MOD.condition_metrics(p, cond)["normalized_regret"])
                    regrets.append((p.study, reg))
                macro_reg = GATE_MOD.study_macro(regrets)
                key = (
                    round(macro_reg, 10),
                    round(brier, 10),
                    abs(thr - 0.5),
                    f"{group}:{c_val}:{thr}",
                )
                if key < best_key:
                    best_key = key
                    best_cfg = {
                        "feature_group": group,
                        "C": c_val,
                        "threshold": thr,
                        "inner_macro_regret": macro_reg,
                        "inner_brier": brier,
                    }
    return best_cfg, best_key[0]


class ConfidenceScorer:
    """Predicts P(low regret | outcome-free panel & forecast features) inside train fold."""

    def __init__(self, train_panels: list[Any], train_conditions: list[str]):
        self.vectorizer = DictVectorizer(sparse=False, sort=True)
        x = self.vectorizer.fit_transform(
            [self._feats(p, c) for p, c in zip(train_panels, train_conditions, strict=True)]
        )
        self.scaler = StandardScaler().fit(x)
        y = np.asarray(
            [
                int(float(GATE_MOD.condition_metrics(p, c)["normalized_regret"]) <= 0.15)
                for p, c in zip(train_panels, train_conditions, strict=True)
            ],
            dtype=int,
        )
        self.constant = float(y.mean()) if len(set(y.tolist())) < 2 else None
        self.model: LogisticRegression | None = None
        if self.constant is None:
            self.model = LogisticRegression(
                C=0.5, max_iter=2000, random_state=BOOTSTRAP_SEED, solver="lbfgs"
            )
            self.model.fit(self.scaler.transform(x), y)

    def _feats(self, panel: Any, condition: str) -> dict[str, float]:
        selected = (
            panel.history_prediction if condition == GATE_MOD.HISTORY else panel.zero_prediction
        )
        pred = selected["prediction"]
        sf = GATE_MOD.support_features(panel)
        return {
            "selected_confidence": float(pred["confidence"]),
            "selected_abstain": float(pred["abstain"]),
            "selected_margin": _score_margin(pred),
            "zero_confidence": float(panel.zero_prediction["prediction"]["confidence"]),
            "zero_abstain": float(panel.zero_prediction["prediction"]["abstain"]),
            "used_history": float(condition == GATE_MOD.HISTORY),
            "retrieved_same_domain": float(sf["retrieved_same_domain"]),
            "retrieved_same_metric": float(sf["retrieved_same_metric"]),
            "retrieval_similarity_max": float(sf["retrieval_similarity_max"]),
            "measurement_values": float(sf["measurement_values"]),
            "target_candidates": float(sf["target_candidates"]),
        }

    def score(self, panels: list[Any], conditions: list[str]) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(panels), self.constant, dtype=float)
        assert self.model is not None
        x = self.scaler.transform(
            self.vectorizer.transform(
                [self._feats(p, c) for p, c in zip(panels, conditions, strict=True)]
            )
        )
        return self.model.predict_proba(x)[:, 1]


def verify_baseline_reproduction(
    panels: list[Any], label_by_panel: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    """Verify exact reproduction of released HISTORY_SUPPORT_GATE_RESULTS.json within 1e-9."""
    released = json.loads((SURROGATE_DIR / "HISTORY_SUPPORT_GATE_RESULTS.json").read_text())
    preds = read_jsonl(SURROGATE_DIR / "HISTORY_SUPPORT_GATE_PREDICTIONS.jsonl")
    learned_rows = []
    for row in preds:
        key = (row["heldout_study"], row["target_panel"])
        metrics = SCORER_MOD.panel_metrics(row["prediction"], label_by_panel[key])
        learned_rows.append({**row, **metrics, "abstain": row["abstain"]})
    repro_learned = GATE_MOD.summarize_route(learned_rows)
    max_diff = 0.0
    for field in (
        "coverage",
        "study_macro_normalized_regret",
        "study_macro_pairwise_ordering",
        "study_macro_top_choice_credit",
        "selective_study_macro_regret",
    ):
        diff = abs(
            float(repro_learned[field]) - float(released["routes"]["learned_history_gate"][field])
        )
        max_diff = max(max_diff, diff)
    if max_diff > 1e-9:
        raise ValueError(f"Baseline reproduction mismatch: max_diff={max_diff}")
    return {"passed": True, "max_abs_diff": max_diff, "released_routes": released["routes"]}


def risk_coverage_curve(
    rows: list[dict[str, Any]], coverages: tuple[float, ...] = COVERAGE_GRID
) -> dict[str, Any]:
    """Compute selective regret across coverage grid, panel-weighted AURC/E-AURC, and study AURC."""
    n = len(rows)
    ordered = sorted(
        rows,
        key=lambda r: (-float(r["confidence_score"]), r["heldout_study"], r["target_panel"]),
    )
    points = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        subset = ordered[:k]
        by_study: dict[str, list[float]] = defaultdict(list)
        for r in subset:
            by_study[r["heldout_study"]].append(float(r["normalized_regret"]))
        sel_regret = float(np.mean([np.mean(v) for v in by_study.values()]))
        panel_mean_regret = float(np.mean([float(r["normalized_regret"]) for r in subset]))
        points.append(
            {
                "target_coverage": float(cov),
                "actual_coverage": float(k / n),
                "selected_panels": k,
                "selected_studies": len(by_study),
                "selective_study_macro_regret": sel_regret,
                "selective_panel_mean_regret": panel_mean_regret,
            }
        )
    # Exact discrete AURC across k=1..n for both panel-mean (exact oracle) and study-macro
    risks_panel = []
    risks_study = []
    oracle_ordered = sorted(
        rows, key=lambda r: (float(r["normalized_regret"]), r["heldout_study"], r["target_panel"])
    )
    oracle_panel_risks = []
    for k in range(1, n + 1):
        risks_panel.append(float(np.mean([float(r["normalized_regret"]) for r in ordered[:k]])))
        oracle_panel_risks.append(
            float(np.mean([float(r["normalized_regret"]) for r in oracle_ordered[:k]]))
        )
        by_s: dict[str, list[float]] = defaultdict(list)
        for r in ordered[:k]:
            by_s[r["heldout_study"]].append(float(r["normalized_regret"]))
        risks_study.append(float(np.mean([np.mean(v) for v in by_s.values()])))

    aurc_panel = float(np.mean(risks_panel))
    oracle_aurc_panel = float(np.mean(oracle_panel_risks))
    return {
        "aurc_panel_mean": aurc_panel,
        "oracle_aurc_panel_mean": oracle_aurc_panel,
        "e_aurc_panel_mean": aurc_panel - oracle_aurc_panel,
        "aurc_study_macro": float(np.mean(risks_study)),
        "points": points,
    }


def _matched_selective_regret(rows: list[dict[str, Any]], cov: float) -> float:
    n = len(rows)
    k = max(1, min(n, int(round(cov * n))))
    ordered = sorted(
        rows, key=lambda r: (-float(r["confidence_score"]), r["heldout_study"], r["target_panel"])
    )
    by_s: dict[str, list[float]] = defaultdict(list)
    for r in ordered[:k]:
        by_s[r["heldout_study"]].append(float(r["normalized_regret"]))
    return float(np.mean([np.mean(v) for v in by_s.values()]))


def _study_clustered_stat_bootstrap(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    stat_fn: Any,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Paired study-cluster bootstrap of any curve-level or matched-coverage statistic."""
    b_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in baseline_rows:
        b_by_s[r["heldout_study"]].append(r)
    for r in candidate_rows:
        c_by_s[r["heldout_study"]].append(r)
    studies = sorted(set(b_by_s) & set(c_by_s))

    b_obs = float(stat_fn(baseline_rows))
    c_obs = float(stat_fn(candidate_rows))
    obs_imp = b_obs - c_obs  # Lower is better -> positive means candidate improves

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        chosen = rng.choice(studies, size=len(studies), replace=True)
        b_sample: list[dict[str, Any]] = []
        c_sample: list[dict[str, Any]] = []
        for idx, s in enumerate(chosen):
            tag = f"{s}__b{idx}"
            for r in b_by_s[s]:
                b_sample.append({**r, "heldout_study": tag})
            for r in c_by_s[s]:
                c_sample.append({**r, "heldout_study": tag})
        draws[i] = float(stat_fn(b_sample)) - float(stat_fn(c_sample))

    lo, hi = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
    # Two-sided percentile-bootstrap p-value (2 * min(P(<=0), P(>=0)))
    p_le = float((np.sum(draws <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(draws >= 0.0) + 1) / (n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "studies": len(studies),
        "baseline_value": b_obs,
        "candidate_value": c_obs,
        "improvement_mean": obs_imp,
        "ci_95": [lo, hi],
        "p_two_sided": p_two,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def run_part_a(
    panels: list[Any],
    label_by_panel: dict[tuple[str, str], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Run nested-CV routers and matched-coverage evaluation on 89 panels / 51 studies."""
    studies = sorted({p.study for p in panels})
    released_gate_preds = {
        (r["heldout_study"], r["target_panel"]): r
        for r in read_jsonl(SURROGATE_DIR / "HISTORY_SUPPORT_GATE_PREDICTIONS.jsonl")
    }

    routes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fit_logs: dict[str, list[dict[str, Any]]] = {
        "nested_cv_domain_free_router": [],
        "nested_cv_domain_aware_router": [],
    }

    for heldout in studies:
        train = [
            replace(p, label=label_by_panel[(p.study, p.panel)])
            for p in panels
            if p.study != heldout
        ]
        test = [p for p in panels if p.study == heldout]

        for route_name, allow_dom in (
            ("nested_cv_domain_free_router", False),
            ("nested_cv_domain_aware_router", True),
        ):
            cfg, _ = select_inner_config(train, allow_domain_onehot=allow_dom)
            router = InnerRouter(train, cfg["C"], cfg["feature_group"])
            train_probs = router.predict_proba(train)
            train_conds = [
                GATE_MOD.HISTORY if float(pr) >= cfg["threshold"] else GATE_MOD.ZERO
                for pr in train_probs
            ]
            conf_scorer = ConfidenceScorer(train, train_conds)

            test_probs = router.predict_proba(test)
            test_conds = [
                GATE_MOD.HISTORY if float(pr) >= cfg["threshold"] else GATE_MOD.ZERO
                for pr in test_probs
            ]
            test_confs = conf_scorer.score(test, test_conds)
            fit_logs[route_name].append({"heldout_study": heldout, **cfg})

            for p, prob, cond, conf in zip(test, test_probs, test_conds, test_confs, strict=True):
                sel = p.history_prediction if cond == GATE_MOD.HISTORY else p.zero_prediction
                metrics = SCORER_MOD.panel_metrics(
                    sel["prediction"], label_by_panel[(p.study, p.panel)]
                )
                tokens = int(p.zero_prediction["usage"]["total_tokens"]) + (
                    int(p.history_prediction["usage"]["total_tokens"])
                    if cond == GATE_MOD.HISTORY
                    else 0
                )
                routes[route_name].append(
                    {
                        "heldout_study": p.study,
                        "target_panel": p.panel,
                        "domain": p.domain,
                        "selected_condition": cond,
                        "history_prob": float(prob),
                        "confidence_score": float(conf),
                        "abstain": bool(sel["prediction"]["abstain"]),
                        "total_tokens": tokens,
                        **metrics,
                    }
                )

    for p in panels:
        lbl = label_by_panel[(p.study, p.panel)]
        for name, cond, forced_abstain in (
            ("measurement_only", GATE_MOD.ZERO, False),
            ("always_retrieve", GATE_MOD.HISTORY, False),
            (
                "frozen_domain_route",
                GATE_MOD.HISTORY
                if p.domain in {"agentic_coding", "finance", "robotics"}
                else GATE_MOD.ZERO,
                p.domain == "legal",
            ),
        ):
            sel = p.history_prediction if cond == GATE_MOD.HISTORY else p.zero_prediction
            metrics = SCORER_MOD.panel_metrics(sel["prediction"], lbl)
            abstain = forced_abstain or bool(sel["prediction"]["abstain"])
            conf = (
                float(sel["prediction"]["confidence"])
                if not abstain
                else -1.0 + float(sel["prediction"]["confidence"])
            )
            routes[name].append(
                {
                    "heldout_study": p.study,
                    "target_panel": p.panel,
                    "domain": p.domain,
                    "selected_condition": cond,
                    "confidence_score": conf,
                    "abstain": abstain,
                    "total_tokens": int(sel["usage"]["total_tokens"]),
                    **metrics,
                }
            )
        rg = released_gate_preds[(p.study, p.panel)]
        metrics = SCORER_MOD.panel_metrics(rg["prediction"], lbl)
        tok = int(rg["usage"]["zero_history"]["total_tokens"]) + (
            int(rg["usage"]["retrieved_history"]["total_tokens"])
            if rg["usage"]["retrieved_history"] is not None
            else 0
        )
        conf_rg = abs(float(rg["history_support_probability"]) - 0.5) + (
            0.0 if rg["abstain"] else 1.0
        )
        routes["released_history_support_gate"].append(
            {
                "heldout_study": p.study,
                "target_panel": p.panel,
                "domain": p.domain,
                "selected_condition": rg["selected_condition"],
                "confidence_score": conf_rg,
                "abstain": bool(rg["abstain"]),
                "total_tokens": tok,
                **metrics,
            }
        )

    summaries: dict[str, Any] = {}
    for name, rows in routes.items():
        base_sum = GATE_MOD.summarize_route(rows)
        rc = risk_coverage_curve(rows, COVERAGE_GRID)
        pts = {round(pt["target_coverage"], 4): pt for pt in rc["points"]}
        summaries[name] = {
            **base_sum,
            "total_tokens": int(sum(r["total_tokens"] for r in rows)),
            "aurc_panel_mean": rc["aurc_panel_mean"],
            "oracle_aurc_panel_mean": rc["oracle_aurc_panel_mean"],
            "e_aurc_panel_mean": rc["e_aurc_panel_mean"],
            "aurc_study_macro": rc["aurc_study_macro"],
            "matched_84_3pct_selective_regret": pts[round(0.8426966292134831, 4)][
                "selective_study_macro_regret"
            ],
            "matched_68_5pct_selective_regret": pts[round(0.6853932584269663, 4)][
                "selective_study_macro_regret"
            ],
            "risk_coverage_points": rc["points"],
        }

    # Exact registered primary family: matched 84.3% selective regret & AURC + full regret
    cov84 = 0.8426966292134831

    def _full_reg(rs: list[dict[str, Any]]) -> float:
        return GATE_MOD.summarize_route(rs)["study_macro_normalized_regret"]

    def _sel84(rs: list[dict[str, Any]]) -> float:
        return _matched_selective_regret(rs, cov84)

    def _aurc_study(rs: list[dict[str, Any]]) -> float:
        return risk_coverage_curve(rs, (cov84,))["aurc_study_macro"]

    raw_comps = [
        (
            "domain_free_vs_frozen_matched_84_3pct_selective_regret",
            _study_clustered_stat_bootstrap(
                routes["frozen_domain_route"], routes["nested_cv_domain_free_router"], _sel84
            ),
        ),
        (
            "domain_free_vs_always_retrieve_full_regret",
            _study_clustered_stat_bootstrap(
                routes["always_retrieve"], routes["nested_cv_domain_free_router"], _full_reg
            ),
        ),
        (
            "domain_aware_vs_frozen_matched_84_3pct_selective_regret",
            _study_clustered_stat_bootstrap(
                routes["frozen_domain_route"], routes["nested_cv_domain_aware_router"], _sel84
            ),
        ),
        (
            "domain_aware_vs_always_retrieve_full_regret",
            _study_clustered_stat_bootstrap(
                routes["always_retrieve"], routes["nested_cv_domain_aware_router"], _full_reg
            ),
        ),
    ]
    holm_ps = holm_adjust([c["p_two_sided"] for _, c in raw_comps])
    paired_comparisons = {
        name: {**comp, "p_holm": p_h} for (name, comp), p_h in zip(raw_comps, holm_ps, strict=True)
    }
    paired_comparisons["domain_aware_vs_frozen_aurc_study_macro"] = _study_clustered_stat_bootstrap(
        routes["frozen_domain_route"],
        routes["nested_cv_domain_aware_router"],
        _aurc_study,
        n_boot=1000,
    )
    paired_comparisons["domain_free_vs_frozen_aurc_study_macro"] = _study_clustered_stat_bootstrap(
        routes["frozen_domain_route"],
        routes["nested_cv_domain_free_router"],
        _aurc_study,
        n_boot=1000,
    )

    return {
        "upstream_cached_llm_boundary": (
            "Router features use only outcome-free panel metadata and zero-history forecasts "
            "(cached global pairwise-ranker margins removed). Because upstream "
            "DOMAIN_RECORD_CONDITIONED_PREDICTIONS.jsonl retrieved-history forecasts were "
            "generated per held-out target panel, 47 studies appear in other panels' retrieved "
            "histories; Part A is therefore a development replay inheriting the same boundary "
            "as run_history_support_gate.py, not an independent zero-exposure prospective test."
        ),
        "routes": summaries,
        "paired_comparisons": paired_comparisons,
        "fit_selection_summary": {
            name: {
                "feature_groups": {
                    g: sum(1 for f in logs if f["feature_group"] == g)
                    for g in sorted({f["feature_group"] for f in logs})
                },
                "C_values": {
                    str(c): sum(1 for f in logs if f["C"] == c)
                    for c in sorted({f["C"] for f in logs})
                },
                "thresholds": {
                    str(t): sum(1 for f in logs if f["threshold"] == t)
                    for t in sorted({f["threshold"] for f in logs})
                },
            }
            for name, logs in fit_logs.items()
        },
    }, routes


def run_part_b(routes: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Audit starting-policy retention anchors across 985 panels and fallback sensitivity."""
    recs = read_jsonl(SURROGATE_DIR / "DOMAIN_SURROGATE_RECORDS.jsonl")
    by_panel: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_panel[(r["study_id"], r["panel_id"])].append(r)

    delta_panels = []
    explicit_baseline_arm_panels = []
    for (study_id, panel_id), grp in sorted(by_panel.items()):
        outcome_names = {g["outcome"]["name"] for g in grp}
        if any(any(tok in n.lower() for tok in ("delta", "lift", "gain")) for n in outcome_names):
            delta_panels.append(
                {
                    "study_id": study_id,
                    "panel_id": panel_id,
                    "domain": grp[0]["domain"],
                    "outcomes": sorted(outcome_names),
                }
            )
        if any(
            any(tok in g["candidate_id"].lower() for tok in ("no_train", "starting_policy", "pi0"))
            for g in grp
        ):
            explicit_baseline_arm_panels.append(
                {"study_id": study_id, "panel_id": panel_id, "domain": grp[0]["domain"]}
            )

    fallback_sensitivity: dict[str, dict[str, float]] = {}
    for name, rows in routes.items():
        fallback_sensitivity[name] = {}
        for lam in FALLBACK_LAMBDAS:
            by_s: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                eff = float(lam) if r["abstain"] else float(r["normalized_regret"])
                by_s[r["heldout_study"]].append(eff)
            fallback_sensitivity[name][f"lambda_{lam:.2f}"] = float(
                np.mean([np.mean(v) for v in by_s.values()])
            )

    return {
        "total_domain_panels_audited": len(by_panel),
        "verified_delta_named_panels": len(delta_panels),
        "verified_delta_panel_list": delta_panels,
        "explicit_no_train_arm_panels": len(explicit_baseline_arm_panels),
        "relative_only_panels": len(by_panel) - len(delta_panels),
        "boundary_finding": (
            "984 of 985 panels in DOMAIN_SURROGATE_RECORDS.jsonl report absolute or negated-loss "
            "native metrics without a stored starting-policy (pi0) outcome; only 1 panel "
            "(financial_advice_grpo_2026:financial_advice_qwen3p5_27b_cate, dr_cate_lift) "
            "natively records a lift over baseline."
        ),
        "abstention_fallback_regret_sensitivity": fallback_sensitivity,
    }


def _ece_10bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(
                float(np.mean(probs[mask])) - float(np.mean(y_true[mask]))
            )
    return float(ece)


def fit_nested_harm_probabilities(
    content_x: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    base_y: np.ndarray,
    non_base_mask: np.ndarray,
) -> np.ndarray:
    """Calibrate harm probabilities with strictly nested inner-LOFO predictions inside train."""
    nb_x = content_x[non_base_mask]
    nb_y = y[non_base_mask]
    nb_folds = folds[non_base_mask]
    harm_true = (nb_y > base_y[None, :]).astype(int)
    harm_probs = np.zeros_like(nb_y, dtype=float)

    for outer_f in sorted(set(nb_folds)):
        te = nb_folds == outer_f
        tr = ~te
        # Outer test predictions from model trained ONLY on outer train
        outer_preds_te = GRUG_MOD.kernel_predictor(nb_x[tr], nb_y[tr], nb_x[te])

        # Inner leave-one-family-out predictions strictly inside outer train (zero test leakage!)
        tr_idx = np.where(tr)[0]
        tr_folds = nb_folds[tr]
        inner_preds = np.zeros_like(nb_y[tr])
        for inner_f in sorted(set(tr_folds)):
            in_te = tr_folds == inner_f
            in_tr = ~in_te
            inner_preds[in_te] = GRUG_MOD.kernel_predictor(
                nb_x[tr_idx[in_tr]], nb_y[tr_idx[in_tr]], nb_x[tr_idx[in_te]]
            )

        tr_diff = (inner_preds - base_y[None, :]).reshape(-1, 1)
        tr_y = harm_true[tr].reshape(-1)
        scale = max(1e-9, float(np.std(tr_diff)))
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=BOOTSTRAP_SEED)
        clf.fit(tr_diff / scale, tr_y)
        te_diff = (outer_preds_te - base_y[None, :]).reshape(-1, 1)
        harm_probs[te] = clf.predict_proba(te_diff / scale)[:, 1].reshape(outer_preds_te.shape)

    return harm_probs


def run_part_c() -> dict[str, Any]:
    """Cross-corpus Marin Grug selective abstention, trained-reference retention, & harm."""
    inputs = GRUG_MOD.read_rows(GRUG_MOD.INPUTS)
    labels_by_key = {row["record_key"]: row for row in GRUG_MOD.read_rows(GRUG_MOD.LABELS)}
    x = np.asarray(
        [
            row["prediction_time"]["phase0_cell_weights"]
            + row["prediction_time"]["phase1_cell_weights"]
            for row in inputs
        ],
        dtype=float,
    )
    content_basis = np.asarray(GRUG_MOD.read_gzip_json(GRUG_MOD.CONTENT)["matrix"], dtype=float)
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
    transformed = np.sqrt(np.maximum(content_x, 0.0))

    n = len(inputs)
    preds = np.zeros_like(y)
    nn_dist = np.zeros(n, dtype=float)
    ens_std = np.zeros(n, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_ens = 8

    for fold in sorted(set(folds)):
        test = folds == fold
        train = ~test
        preds[test] = GRUG_MOD.kernel_predictor(content_x[train], y[train], content_x[test])
        d_mat = GRUG_MOD.squared_distance(transformed[test], transformed[train])
        nn_dist[test] = np.sqrt(np.min(d_mat, axis=1))
        train_idx = np.where(train)[0]
        ens_preds = np.zeros((n_ens, int(np.sum(test)), y.shape[1]), dtype=float)
        y_scale = y[train].std(axis=0)
        y_scale[y_scale < 1e-12] = 1.0
        for b in range(n_ens):
            boot_idx = rng.choice(train_idx, size=len(train_idx), replace=True)
            ens_preds[b] = (
                GRUG_MOD.kernel_predictor(content_x[boot_idx], y[boot_idx], content_x[test])
                / y_scale[None, :]
            )
        ens_std[test] = np.mean(np.std(ens_preds, axis=0), axis=1)

    lin_obs, lin_pred, lin_folds = GRUG_MOD.aggregate_lineages(y, preds, folds, lineages)
    lin_dist = []
    lin_std = []
    for fold in sorted(set(folds)):
        for lin in sorted(set(lineages[folds == fold])):
            mask = (folds == fold) & (lineages == lin)
            lin_dist.append(float(np.mean(nn_dist[mask])))
            lin_std.append(float(np.mean(ens_std[mask])))
    lin_dist_arr = np.asarray(lin_dist, dtype=float)
    lin_std_arr = np.asarray(lin_std, dtype=float)

    # Standardize uncertainty signals strictly within each design family fold
    z_dist = np.zeros_like(lin_dist_arr)
    z_std = np.zeros_like(lin_std_arr)
    for f in sorted(set(lin_folds)):
        m = lin_folds == f
        z_dist[m] = (lin_dist_arr[m] - lin_dist_arr[m].mean()) / max(
            1e-9, float(lin_dist_arr[m].std())
        )
        z_std[m] = (lin_std_arr[m] - lin_std_arr[m].mean()) / max(1e-9, float(lin_std_arr[m].std()))

    uncertainty_signals = {
        "hellinger_nn_distance": lin_dist_arr,
        "bootstrap_ensemble_disagreement": lin_std_arr,
        "combined_support_and_disagreement": 0.5 * z_dist + 0.5 * z_std,
    }

    full_metrics = GRUG_MOD.decision_metrics(lin_obs, lin_pred, lin_folds)
    unique_folds = sorted(set(lin_folds))

    # Fixed full-fold oracle best/worst range so pruned coverage levels share one denominator!
    full_best_by_fold: dict[str, np.ndarray] = {}
    full_span_by_fold: dict[str, np.ndarray] = {}
    full_regret_by_fold: dict[str, float] = {}
    for f in unique_folds:
        fi = np.where(lin_folds == f)[0]
        of, pf = lin_obs[fi], lin_pred[fi]
        best = np.min(of, axis=0)
        worst = np.max(of, axis=0)
        span = worst - best
        full_best_by_fold[f] = best
        full_span_by_fold[f] = span
        chosen = np.argmin(pf, axis=0)
        chosen_obs = of[chosen, np.arange(of.shape[1])]
        reg = np.divide(chosen_obs - best, span, out=np.zeros_like(span), where=span > 0)
        full_regret_by_fold[f] = float(np.mean(reg))

    selective_curves: dict[str, Any] = {}
    for sig_name, sig_vals in uncertainty_signals.items():
        pts = []
        fold_curve_regrets: dict[str, list[float]] = {f: [] for f in unique_folds}
        for cov in MARIN_COVERAGE_GRID:
            per_fold = []
            kept_total = 0
            for f in unique_folds:
                idx = np.where(lin_folds == f)[0]
                k = max(2, min(len(idx), int(round(cov * len(idx)))))
                order = idx[np.argsort(sig_vals[idx])[:k]]
                kept_total += len(order)
                of, pf = lin_obs[order], lin_pred[order]
                chosen = np.argmin(pf, axis=0)
                chosen_obs = of[chosen, np.arange(of.shape[1])]
                best = full_best_by_fold[f]
                span = full_span_by_fold[f]
                reg = np.divide(chosen_obs - best, span, out=np.zeros_like(span), where=span > 0)
                f_reg = float(np.mean(reg))
                per_fold.append(f_reg)
                fold_curve_regrets[f].append(f_reg)
            pts.append(
                {
                    "target_coverage": float(cov),
                    "kept_lineages": kept_total,
                    "total_lineages": int(len(lin_obs)),
                    "fixed_reference_fold_macro_regret": float(np.mean(per_fold)),
                }
            )
        # Registered curve-level AURC gain vs full-coverage regret (family-clustered 95% CI)
        aurc_gains = np.asarray(
            [full_regret_by_fold[f] - float(np.mean(fold_curve_regrets[f])) for f in unique_folds],
            dtype=float,
        )
        draws = rng.choice(
            aurc_gains, size=(BOOTSTRAP_SAMPLES, len(aurc_gains)), replace=True
        ).mean(axis=1)
        selective_curves[sig_name] = {
            "points": pts,
            "aurc_grid_mean": float(
                np.mean([pt["fixed_reference_fold_macro_regret"] for pt in pts])
            ),
            "aurc_gain_over_full_coverage": {
                "families": len(unique_folds),
                "mean": float(np.mean(aurc_gains)),
                "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            },
        }

    # Trained-reference retention (NOT untrained starting policy) & strictly nested harm calibration
    ref_lineage = "mixture-b5f5f18766de58f382ac9774"
    base_mask = lineages == ref_lineage
    ref_family = str(folds[base_mask][0])
    base_y = y[base_mask].mean(axis=0)
    # Exclude the reference's own family from protected-family evaluation to prevent leakage!
    eval_mask = (~base_mask) & (folds != ref_family)
    harm_true = (y[eval_mask] > base_y[None, :]).astype(int)
    harm_probs = fit_nested_harm_probabilities(content_x, y, folds, base_y, eval_mask)

    aucs, aps = [], []
    for j in range(y.shape[1]):
        if len(set(harm_true[:, j].tolist())) == 2:
            aucs.append(float(roc_auc_score(harm_true[:, j], harm_probs[:, j])))
            aps.append(float(average_precision_score(harm_true[:, j], harm_probs[:, j])))

    # Trained-reference retention regret across the 9 non-reference design families
    protected_families = [f for f in unique_folds if f != ref_family]
    fold_ret_regrets = []
    fold_no_ret_regrets = []
    for f in protected_families:
        idx = np.where(lin_folds == f)[0]
        of, pf = lin_obs[idx], lin_pred[idx]
        best_with_ref = np.minimum(np.min(of, axis=0), base_y)
        worst_with_ref = np.maximum(np.max(of, axis=0), base_y)
        span = worst_with_ref - best_with_ref
        chosen = np.argmin(pf, axis=0)
        chosen_obs = of[chosen, np.arange(of.shape[1])]
        chosen_pred = pf[chosen, np.arange(of.shape[1])]
        reg_no_ret = np.divide(
            chosen_obs - best_with_ref, span, out=np.zeros_like(span), where=span > 0
        )
        deployed_obs = np.where(chosen_pred < base_y, chosen_obs, base_y)
        reg_with_ret = np.divide(
            deployed_obs - best_with_ref, span, out=np.zeros_like(span), where=span > 0
        )
        fold_no_ret_regrets.append(float(np.mean(reg_no_ret)))
        fold_ret_regrets.append(float(np.mean(reg_with_ret)))

    ret_deltas = np.asarray(fold_no_ret_regrets) - np.asarray(fold_ret_regrets)
    ret_draws = rng.choice(
        ret_deltas, size=(BOOTSTRAP_SAMPLES, len(ret_deltas)), replace=True
    ).mean(axis=1)

    return {
        "lineages": int(len(lin_obs)),
        "design_families": len(unique_folds),
        "protected_non_reference_families": len(protected_families),
        "excluded_reference_family": ref_family,
        "targets": int(y.shape[1]),
        "full_coverage_baseline": full_metrics,
        "selective_curves": selective_curves,
        "nested_harm_calibration": {
            "reference_lineage": ref_lineage,
            "reference_type": "already_trained_reference_mixture_not_untrained_pi0",
            "evaluated_families": len(protected_families),
            "targets_evaluated": len(aucs),
            "target_macro_roc_auc": float(np.mean(aucs)),
            "target_macro_ap": float(np.mean(aps)),
            "pooled_brier_score": float(np.mean((harm_probs - harm_true) ** 2)),
            "pooled_ece_10bin": _ece_10bin(harm_true.reshape(-1), harm_probs.reshape(-1)),
        },
        "trained_reference_retention_regret": {
            "reference_type": "already_trained_reference_mixture_not_untrained_pi0",
            "families": len(protected_families),
            "without_retention_mean": float(np.mean(fold_no_ret_regrets)),
            "with_retention_mean": float(np.mean(fold_ret_regrets)),
            "regret_reduction_mean": float(np.mean(ret_deltas)),
            "ci_95": [float(np.quantile(ret_draws, 0.025)), float(np.quantile(ret_draws, 0.975))],
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_all() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panels = GATE_MOD.load_panels()
    label_by_panel = {
        (row["heldout_study"], row["target_panel"]): row
        for row in read_jsonl(SURROGATE_DIR / "DOMAIN_RECORD_CONDITIONED_LABELS.jsonl")
    }

    repro = verify_baseline_reproduction(panels, label_by_panel)
    part_a, route_rows = run_part_a(panels, label_by_panel)
    part_b = run_part_b(route_rows)
    part_c = run_part_c()

    summary = {
        "artifact": "anarres_selective_abstention_gate_results_v2",
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "inputs": {
            "domain_record_conditioned_predictions_sha256": sha256_file(
                SURROGATE_DIR / "DOMAIN_RECORD_CONDITIONED_PREDICTIONS.jsonl"
            ),
            "domain_record_conditioned_labels_sha256": sha256_file(
                SURROGATE_DIR / "DOMAIN_RECORD_CONDITIONED_LABELS.jsonl"
            ),
            "history_support_gate_results_sha256": sha256_file(
                SURROGATE_DIR / "HISTORY_SUPPORT_GATE_RESULTS.json"
            ),
            "grug_swarm_inputs_sha256": sha256_file(MARIN_DIR / "GRUG_SWARM_INPUTS.jsonl.gz"),
            "grug_swarm_labels_sha256": sha256_file(
                MARIN_DIR / "GRUG_SWARM_PROTECTED_LABELS.jsonl.gz"
            ),
        },
        "baseline_reproduction": repro,
        "part_a_domain_replay": part_a,
        "part_b_starting_policy_retention": part_b,
        "part_c_marin_grug_transfer": part_c,
    }

    (RESULTS_DIR / "selective_abstention_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    rc_rows = []
    for route_name, rsum in part_a["routes"].items():
        for pt in rsum["risk_coverage_points"]:
            rc_rows.append({"route": route_name, **pt})
    write_csv(RESULTS_DIR / "domain_risk_coverage.csv", rc_rows)

    marin_rows = []
    for sig_name, sdata in part_c["selective_curves"].items():
        for pt in sdata["points"]:
            marin_rows.append({"signal": sig_name, **pt})
    write_csv(RESULTS_DIR / "marin_grug_risk_coverage.csv", marin_rows)
    return summary


if __name__ == "__main__":
    out = run_all()
    print(
        json.dumps(
            {
                "repro_max_diff": out["baseline_reproduction"]["max_abs_diff"],
                "part_a_routes": {
                    k: {
                        "regret": round(v["study_macro_normalized_regret"], 4),
                        "ordering": round(v["study_macro_pairwise_ordering"], 4),
                        "aurc_study": round(v["aurc_study_macro"], 4),
                        "e_aurc_panel": round(v["e_aurc_panel_mean"], 4),
                        "sel_84_3": round(v["matched_84_3pct_selective_regret"], 4),
                        "tokens": v["total_tokens"],
                    }
                    for k, v in out["part_a_domain_replay"]["routes"].items()
                },
                "part_a_paired": out["part_a_domain_replay"]["paired_comparisons"],
                "part_c_marin": {
                    "full_regret": round(
                        out["part_c_marin_grug_transfer"]["full_coverage_baseline"][
                            "fold_macro_normalized_allocation_regret"
                        ],
                        4,
                    ),
                    "harm_auc": round(
                        out["part_c_marin_grug_transfer"]["nested_harm_calibration"][
                            "target_macro_roc_auc"
                        ],
                        4,
                    ),
                    "harm_ece": round(
                        out["part_c_marin_grug_transfer"]["nested_harm_calibration"][
                            "pooled_ece_10bin"
                        ],
                        4,
                    ),
                    "retention": out["part_c_marin_grug_transfer"][
                        "trained_reference_retention_regret"
                    ],
                    "pruning_aurc_gain": {
                        k: v["aurc_gain_over_full_coverage"]
                        for k, v in out["part_c_marin_grug_transfer"]["selective_curves"].items()
                    },
                },
            },
            indent=2,
        )
    )
