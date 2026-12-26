#!/usr/bin/env python3
"""Zero-leakage end-to-end nested-CV surrogate & pi0-identifiability audit.

Evaluates 7 strictly leak-free surrogate methods across all 985 native panels
(3,665 candidate lineages, 51 independent studies) in DOMAIN_AWARE_UTILITY_INPUTS
with ZERO cached LLM predictions, ZERO global vocabulary/scaler/retrieval leakage,
strictly nested inner-grouped-CV hyperparameter & abstention calibration,
study-clustered bootstrap 95% CIs, paired permutation p-values, and an explicit
label-scramble leakage guard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MaxAbsScaler, normalize

STUDY_DIR = Path(__file__).resolve().parent
SURROGATE_DIR = STUDY_DIR.parent
RESULTS_DIR = STUDY_DIR / "results"

INPUTS_PATH = SURROGATE_DIR / "DOMAIN_AWARE_UTILITY_INPUTS.jsonl"
LABELS_PATH = SURROGATE_DIR / "DOMAIN_AWARE_UTILITY_LABELS.jsonl"
SPLITS_PATH = SURROGATE_DIR / "DOMAIN_AWARE_NESTED_SPLITS.json"
MANIFEST_PATH = SURROGATE_DIR / "DOMAIN_AWARE_TRAINING_VIEW.json"
REGRESSION_AUDIT_PATH = SURROGATE_DIR / "REGRESSION_EVIDENCE_AUDIT.json"
SELECTIVE_GATE_RESULTS_PATH = (
    SURROGATE_DIR / "selective-abstention-gate-v1" / "results" / "selective_abstention_summary.json"
)

RANDOM_STATE = 42
BOOTSTRAP_RESAMPLES = 2000
PERMUTATION_RESAMPLES = 2000
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
RANKER_CS = (0.1, 1.0, 10.0)
SHRINKAGE_GAMMAS = (0.25, 1.0, 2.0)
KNN_BETAS = (0.0, 0.15, 0.30, 0.50)
COVERAGE_GRID = (0.60, 0.70, 0.80, 0.90, 1.00)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key_digest(keys: list[str]) -> str:
    payload = "".join(f"{k}\n" for k in sorted(keys))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@dataclass(frozen=True)
class Candidate:
    candidate_key: str
    panel_key: str
    study_key: str
    domain: str
    study_id: str
    panel_id: str
    evidence_level: str
    structured: dict[str, Any]
    text: dict[str, str]
    scoring: dict[str, Any]
    outcome: dict[str, Any] | None
    utility: float | None


def load_candidates(include_outcomes: bool = True) -> list[Candidate]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["artifacts"]["inputs"]["sha256"] != sha256_file(INPUTS_PATH):
        raise ValueError("DOMAIN_AWARE_UTILITY_INPUTS.jsonl digest mismatch")
    if manifest["artifacts"]["protected_labels"]["sha256"] != sha256_file(LABELS_PATH):
        raise ValueError("DOMAIN_AWARE_UTILITY_LABELS.jsonl digest mismatch")
    if manifest["artifacts"]["nested_splits"]["sha256"] != sha256_file(SPLITS_PATH):
        raise ValueError("DOMAIN_AWARE_NESTED_SPLITS.json digest mismatch")

    inputs = {row["candidate_key"]: row for row in read_jsonl(INPUTS_PATH)}
    # When include_outcomes=False, drop protected `outcome` and `cost` at the JSON parser
    # boundary, retaining only public split-alignment `scoring` selectors.
    labels: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(LABELS_PATH):
        key = row["candidate_key"]
        if include_outcomes:
            labels[key] = row
        else:
            labels[key] = {"candidate_key": key, "scoring": row["scoring"]}
    if inputs.keys() != labels.keys():
        raise ValueError("Input and protected-label candidate keys differ")

    rows: list[Candidate] = []
    for key in sorted(inputs):
        src = inputs[key]
        lab = labels[key]
        rows.append(
            Candidate(
                candidate_key=key,
                panel_key=src["partition"]["panel_key"],
                study_key=src["partition"]["study_key"],
                domain=str(lab["scoring"]["domain"]),
                study_id=str(lab["scoring"]["study_id"]),
                panel_id=str(lab["scoring"]["panel_id"]),
                evidence_level=str(lab["scoring"]["evidence_level"]),
                structured=src["feature_views"]["structured"],
                text=src["feature_views"]["text"],
                scoring=lab["scoring"],
                outcome=lab["outcome"] if include_outcomes else None,
                utility=(
                    float(lab["outcome"]["within_panel_normalized_utility"])
                    if include_outcomes
                    else None
                ),
            )
        )
    if not include_outcomes:
        assert all(c.outcome is None and c.utility is None for c in rows)
    return rows


def flatten_dict(value: Any, prefix: str = "") -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    if isinstance(value, dict):
        for k, child in sorted(value.items()):
            path = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_dict(child, path))
    elif isinstance(value, bool):
        out[prefix] = float(value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if math.isfinite(val):
            out[prefix] = val
    elif isinstance(value, str):
        out[prefix] = value
    elif (
        isinstance(value, list)
        and value
        and all(isinstance(item, (int, float, bool)) for item in value)
    ):
        arr = np.asarray(value, dtype=float)
        if np.isfinite(arr).all():
            out[f"{prefix}.length"] = float(len(arr))
            out[f"{prefix}.mean"] = float(arr.mean())
            out[f"{prefix}.sd"] = float(arr.std())
    return out


def extract_global_structured(candidate: Candidate) -> dict[str, float | str]:
    return flatten_dict(candidate.structured)


def extract_domain_interacted(candidate: Candidate) -> dict[str, float | str]:
    domain = str(candidate.structured.get("domain", candidate.domain))
    measurements = candidate.structured.get("prediction_time_measurements", {})
    out: dict[str, float | str] = {}
    for k, v in flatten_dict(measurements).items():
        out[f"domain_measurement.{domain}.{k}"] = v
    return out


def extract_measurement_only(candidate: Candidate) -> dict[str, float | str]:
    measurements = candidate.structured.get("prediction_time_measurements", {})
    out = flatten_dict(measurements)
    domain = str(candidate.structured.get("domain", candidate.domain))
    for k, v in list(out.items()):
        out[f"domain_measurement.{domain}.{k}"] = v
    return out


def extract_text(candidate: Candidate) -> str:
    return (
        f"domain {candidate.domain} "
        f"intervention {candidate.text.get('candidate_intervention', '')} "
        f"context {candidate.text.get('decision_context', '')}"
    )


class FoldFeatureEncoder:
    """Strictly fold-local feature encoder (fits ONLY on outer/inner train split)."""

    def __init__(
        self,
        train_candidates: list[Candidate],
        *,
        mode: str,
        domain_scale: float = 1.0,
    ) -> None:
        self.mode = mode
        self.domain_scale = float(domain_scale)
        self.train_study_ids = frozenset(c.study_id for c in train_candidates)
        self.global_vec: DictVectorizer | None = None
        self.global_scaler: MaxAbsScaler | None = None
        self.domain_vec: DictVectorizer | None = None
        self.domain_scaler: MaxAbsScaler | None = None
        self.tfidf: TfidfVectorizer | None = None

        if mode == "measurement_only":
            self.global_vec = DictVectorizer(sparse=True, sort=True)
            mat = self.global_vec.fit_transform(
                [extract_measurement_only(c) for c in train_candidates]
            )
            self.global_scaler = MaxAbsScaler().fit(mat)
        elif mode in {"structured", "structured_text", "eb_shrinkage"}:
            self.global_vec = DictVectorizer(sparse=True, sort=True)
            g_mat = self.global_vec.fit_transform(
                [extract_global_structured(c) for c in train_candidates]
            )
            self.global_scaler = MaxAbsScaler().fit(g_mat)

            self.domain_vec = DictVectorizer(sparse=True, sort=True)
            d_mat = self.domain_vec.fit_transform(
                [extract_domain_interacted(c) for c in train_candidates]
            )
            self.domain_scaler = MaxAbsScaler().fit(d_mat)

            if mode == "structured_text":
                self.tfidf = TfidfVectorizer(
                    lowercase=True,
                    max_features=2048,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )
                self.tfidf.fit([extract_text(c) for c in train_candidates])
        else:
            raise ValueError(f"Unsupported encoder mode: {mode}")

    def transform(self, candidates: list[Candidate]) -> sparse.csr_matrix:
        assert self.global_vec is not None and self.global_scaler is not None
        if self.mode == "measurement_only":
            return sparse.csr_matrix(
                self.global_scaler.transform(
                    self.global_vec.transform([extract_measurement_only(c) for c in candidates])
                )
            )
        assert self.domain_vec is not None and self.domain_scaler is not None
        g = self.global_scaler.transform(
            self.global_vec.transform([extract_global_structured(c) for c in candidates])
        )
        d = self.domain_scaler.transform(
            self.domain_vec.transform([extract_domain_interacted(c) for c in candidates])
        )
        if self.domain_scale != 1.0:
            d = d.multiply(self.domain_scale)
        blocks = [sparse.csr_matrix(g), sparse.csr_matrix(d)]
        if self.tfidf is not None:
            t = self.tfidf.transform([extract_text(c) for c in candidates])
            blocks.append(sparse.csr_matrix(t))
        return sparse.hstack(blocks, format="csr")


def groups_by_panel(candidates: list[Candidate]) -> list[list[int]]:
    panels: dict[str, list[int]] = defaultdict(list)
    for idx, c in enumerate(candidates):
        panels[c.panel_key].append(idx)
    return [panels[k] for k in sorted(panels)]


def build_pairwise_data(
    candidates: list[Candidate], matrix: sparse.csr_matrix
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    diff_blocks: list[sparse.csr_matrix] = []
    y_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []
    for indices in groups_by_panel(candidates):
        pairs = [
            (i, j)
            for i, j in combinations(indices, 2)
            if not math.isclose(
                float(candidates[i].utility),
                float(candidates[j].utility),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ]
        if not pairs:
            continue
        w = 1.0 / (2.0 * len(pairs))
        left = np.asarray([p[0] for p in pairs], dtype=int)
        right = np.asarray([p[1] for p in pairs], dtype=int)
        delta = matrix[left] - matrix[right]
        pos = np.asarray(
            [float(candidates[i].utility) > float(candidates[j].utility) for i, j in pairs],
            dtype=int,
        )
        diff_blocks.extend((delta, -delta))
        y_blocks.extend((pos, 1 - pos))
        w_blocks.extend((np.full(len(pairs), w), np.full(len(pairs), w)))
    if not diff_blocks:
        return sparse.csr_matrix((0, matrix.shape[1])), np.zeros(0, dtype=int), np.zeros(0)
    return (
        sparse.vstack(diff_blocks, format="csr"),
        np.concatenate(y_blocks),
        np.concatenate(w_blocks),
    )


def fit_pairwise_logistic(
    train: list[Candidate],
    test: list[Candidate],
    *,
    mode: str,
    c_val: float,
    domain_scale: float = 1.0,
) -> np.ndarray:
    encoder = FoldFeatureEncoder(train, mode=mode, domain_scale=domain_scale)
    x_tr = encoder.transform(train)
    px, py, pw = build_pairwise_data(train, x_tr)
    if len(py) == 0 or len(np.unique(py)) < 2:
        return np.zeros(len(test), dtype=float)
    clf = LogisticRegression(
        C=c_val,
        fit_intercept=False,
        max_iter=2000,
        random_state=RANDOM_STATE,
        solver="liblinear",
    )
    clf.fit(px, py, sample_weight=pw)
    x_te = encoder.transform(test)
    return np.asarray(clf.decision_function(x_te), dtype=float)


def fit_measurement_ridge(
    train: list[Candidate],
    test: list[Candidate],
    *,
    alpha: float,
) -> np.ndarray:
    encoder = FoldFeatureEncoder(train, mode="measurement_only")
    x_tr = encoder.transform(train)
    y_tr = np.asarray([float(c.utility) for c in train], dtype=float)
    panel_counts: dict[str, int] = defaultdict(int)
    for c in train:
        panel_counts[c.panel_key] += 1
    weights = np.asarray([1.0 / panel_counts[c.panel_key] for c in train], dtype=float)
    model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
    model.fit(x_tr, y_tr, sample_weight=weights)
    x_te = encoder.transform(test)
    return np.asarray(model.predict(x_te), dtype=float)


def knn_history_prior_scores(
    train: list[Candidate],
    test: list[Candidate],
    *,
    k: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-local outcome-blind kNN retrieval over training candidates.

    Returns (prior_score, max_cosine_sim) for each test candidate.
    """
    encoder = FoldFeatureEncoder(train, mode="structured_text")
    x_tr = normalize(encoder.transform(train), norm="l2", axis=1)
    x_te = normalize(encoder.transform(test), norm="l2", axis=1)
    y_tr = np.asarray([float(c.utility) for c in train], dtype=float)

    sims = (x_te @ x_tr.T).toarray()
    n_tr = sims.shape[1]
    k_eff = min(k, max(1, n_tr))
    prior = np.zeros(len(test), dtype=float)
    max_sim = np.zeros(len(test), dtype=float)
    for i in range(len(test)):
        row = sims[i]
        top_idx = np.argpartition(row, -k_eff)[-k_eff:]
        top_sim = np.maximum(row[top_idx], 0.0)
        max_sim[i] = float(top_sim.max()) if len(top_sim) else 0.0
        denom = float(top_sim.sum())
        if denom > 1e-12:
            prior[i] = float(np.dot(top_sim, y_tr[top_idx]) / denom)
        else:
            prior[i] = 0.5
    return prior, max_sim


def zscore_within_panel(candidates: list[Candidate], scores: np.ndarray) -> np.ndarray:
    out = np.zeros_like(scores, dtype=float)
    for idxs in groups_by_panel(candidates):
        vals = scores[idxs]
        sd = float(np.std(vals))
        if sd > 1e-12:
            out[idxs] = (vals - float(np.mean(vals))) / sd
        else:
            out[idxs] = 0.0
    return out


def panel_metrics(candidates: list[Candidate], scores: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idxs in groups_by_panel(candidates):
        actual = np.asarray([float(candidates[i].utility) for i in idxs], dtype=float)
        pred = np.asarray([float(scores[i]) for i in idxs], dtype=float)
        chosen = np.flatnonzero(np.isclose(pred, pred.max(), rtol=0.0, atol=1e-12))
        observed_best = np.flatnonzero(np.isclose(actual, actual.max(), rtol=0.0, atol=1e-12))
        ordering: list[float] = []
        for a, b in combinations(range(len(idxs)), 2):
            obs_s = np.sign(actual[a] - actual[b])
            pred_s = np.sign(pred[a] - pred[b])
            if obs_s == 0 or pred_s == 0:
                ordering.append(0.5)
            else:
                ordering.append(float(obs_s == pred_s))
        sorted_pred = np.sort(pred)[::-1]
        margin = float(sorted_pred[0] - sorted_pred[1]) if len(sorted_pred) >= 2 else 0.0
        rows.append(
            {
                "domain": candidates[idxs[0]].domain,
                "study_id": candidates[idxs[0]].study_id,
                "panel_id": candidates[idxs[0]].panel_id,
                "panel_key": candidates[idxs[0]].panel_key,
                "n_candidates": len(idxs),
                "normalized_regret": float(actual.max() - actual[chosen].mean()),
                "random_expected_regret": float(actual.max() - actual.mean()),
                "pairwise_ordering": float(np.mean(ordering)) if ordering else 0.5,
                "top_choice_credit": float(np.mean(np.isin(chosen, observed_best))),
                "pred_margin": margin,
            }
        )
    return rows


def summarize_panel_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_study[r["study_id"]].append(r)
    regrets = [float(np.mean([x["normalized_regret"] for x in g])) for g in by_study.values()]
    orders = [float(np.mean([x["pairwise_ordering"] for x in g])) for g in by_study.values()]
    top1s = [float(np.mean([x["top_choice_credit"] for x in g])) for g in by_study.values()]
    return {
        "studies": len(by_study),
        "panels": len(rows),
        "study_macro_normalized_regret": float(np.mean(regrets)) if regrets else 0.0,
        "study_macro_pairwise_ordering": float(np.mean(orders)) if orders else 0.5,
        "study_macro_top_choice_credit": float(np.mean(top1s)) if top1s else 0.0,
        "panel_mean_normalized_regret": float(np.mean([r["normalized_regret"] for r in rows]))
        if rows
        else 0.0,
    }


def make_inner_study_folds(train: list[Candidate], n_splits: int = 5) -> list[list[str]]:
    studies = sorted({c.study_id for c in train})
    k = min(n_splits, len(studies))
    if k < 2:
        return [studies]
    buckets: list[list[str]] = [[] for _ in range(k)]
    for idx, sid in enumerate(studies):
        buckets[idx % k].append(sid)
    return [b for b in buckets if b]


def select_hyperparam_loso(
    train: list[Candidate],
    method: str,
    inner_folds: list[list[str]],
) -> tuple[dict[str, Any], np.ndarray]:
    """Inner-grouped-CV hyperparameter selection returning best config and inner OOF scores.

    Precomputes fold-local encoded matrices ONCE per inner fold (strictly fit on inner_train)
    so scanning C/alpha/gamma is fast and mathematically identical.
    """
    n = len(train)
    if method == "measurement_only_ridge":
        grid = [{"alpha": a} for a in RIDGE_ALPHAS]
        enc_mode = "measurement_only"
    elif method == "structured_pairwise_ranker":
        grid = [{"C": c} for c in RANKER_CS]
        enc_mode = "structured"
    elif method == "structured_plus_tfidf_ranker":
        grid = [{"C": c} for c in RANKER_CS]
        enc_mode = "structured_text"
    elif method == "empirical_bayes_domain_shrinkage_ranker":
        grid = [{"C": c, "gamma": g} for c in RANKER_CS for g in SHRINKAGE_GAMMAS]
        enc_mode = "eb_shrinkage"
    else:
        raise ValueError(f"Unknown method for inner CV: {method}")

    # Precompute fold-local encodings once per (inner_fold, domain_scale)
    gammas = SHRINKAGE_GAMMAS if method == "empirical_bayes_domain_shrinkage_ranker" else (1.0,)
    prepared: dict[tuple[int, float], Any] = {}
    for f_idx, val_studies in enumerate(inner_folds):
        val_set = set(val_studies)
        in_tr = [c for c in train if c.study_id not in val_set]
        val_indices = [i for i, c in enumerate(train) if c.study_id in val_set]
        in_val = [train[i] for i in val_indices]
        if not in_tr or not in_val:
            continue
        if method == "measurement_only_ridge":
            enc = FoldFeatureEncoder(in_tr, mode=enc_mode)
            x_tr = enc.transform(in_tr)
            x_val = enc.transform(in_val)
            y_tr = np.asarray([float(c.utility) for c in in_tr], dtype=float)
            pcounts: dict[str, int] = defaultdict(int)
            for c in in_tr:
                pcounts[c.panel_key] += 1
            w_tr = np.asarray([1.0 / pcounts[c.panel_key] for c in in_tr], dtype=float)
            prepared[(f_idx, 1.0)] = (val_indices, x_tr, y_tr, w_tr, x_val)
        else:
            enc = FoldFeatureEncoder(in_tr, mode=enc_mode, domain_scale=1.0)
            if method == "empirical_bayes_domain_shrinkage_ranker":
                assert enc.global_vec is not None and enc.global_scaler is not None
                assert enc.domain_vec is not None and enc.domain_scaler is not None
                g_tr = sparse.csr_matrix(
                    enc.global_scaler.transform(
                        enc.global_vec.transform([extract_global_structured(c) for c in in_tr])
                    )
                )
                d_tr = sparse.csr_matrix(
                    enc.domain_scaler.transform(
                        enc.domain_vec.transform([extract_domain_interacted(c) for c in in_tr])
                    )
                )
                g_val = sparse.csr_matrix(
                    enc.global_scaler.transform(
                        enc.global_vec.transform([extract_global_structured(c) for c in in_val])
                    )
                )
                d_val = sparse.csr_matrix(
                    enc.domain_scaler.transform(
                        enc.domain_vec.transform([extract_domain_interacted(c) for c in in_val])
                    )
                )
                for g in gammas:
                    x_tr = sparse.hstack((g_tr, d_tr.multiply(g)), format="csr")
                    px, py, pw = build_pairwise_data(in_tr, x_tr)
                    x_val = sparse.hstack((g_val, d_val.multiply(g)), format="csr")
                    prepared[(f_idx, g)] = (val_indices, px, py, pw, x_val)
            else:
                x_tr = enc.transform(in_tr)
                px, py, pw = build_pairwise_data(in_tr, x_tr)
                x_val = enc.transform(in_val)
                prepared[(f_idx, 1.0)] = (val_indices, px, py, pw, x_val)

    best_cfg: dict[str, Any] = grid[0]
    best_loss = float("inf")
    best_oof = np.zeros(n, dtype=float)

    for cfg in grid:
        oof = np.zeros(n, dtype=float)
        g_key = float(cfg.get("gamma", 1.0))
        for f_idx in range(len(inner_folds)):
            item = prepared.get((f_idx, g_key))
            if item is None:
                continue
            if method == "measurement_only_ridge":
                val_indices, x_tr, y_tr, w_tr, x_val = item
                model = Ridge(alpha=cfg["alpha"], random_state=RANDOM_STATE)
                model.fit(x_tr, y_tr, sample_weight=w_tr)
                oof[val_indices] = np.asarray(model.predict(x_val), dtype=float)
            else:
                val_indices, px, py, pw, x_val = item
                if len(py) == 0 or len(np.unique(py)) < 2:
                    oof[val_indices] = 0.0
                else:
                    clf = LogisticRegression(
                        C=cfg["C"],
                        fit_intercept=False,
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                        solver="liblinear",
                    )
                    clf.fit(px, py, sample_weight=pw)
                    oof[val_indices] = np.asarray(clf.decision_function(x_val), dtype=float)
        loss = summarize_panel_rows(panel_metrics(train, oof))["study_macro_normalized_regret"]
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_cfg = cfg
            best_oof = oof
    return best_cfg, best_oof


def fit_predict_with_cfg(
    train: list[Candidate], test: list[Candidate], method: str, cfg: dict[str, Any]
) -> np.ndarray:
    if method == "measurement_only_ridge":
        return fit_measurement_ridge(train, test, alpha=cfg["alpha"])
    if method == "structured_pairwise_ranker":
        return fit_pairwise_logistic(train, test, mode="structured", c_val=cfg["C"])
    if method == "structured_plus_tfidf_ranker":
        return fit_pairwise_logistic(train, test, mode="structured_text", c_val=cfg["C"])
    if method == "empirical_bayes_domain_shrinkage_ranker":
        return fit_pairwise_logistic(
            train,
            test,
            mode="eb_shrinkage",
            c_val=cfg["C"],
            domain_scale=cfg["gamma"],
        )
    raise ValueError(method)


def compute_aurc_and_rc(
    panel_records: list[dict[str, Any]],
    confidence_key: str,
) -> dict[str, Any]:
    """Compute panel-level AURC, E-AURC, and selective regret at target coverages."""
    ordered = sorted(panel_records, key=lambda r: (-float(r[confidence_key]), r["panel_key"]))
    n = len(ordered)
    if n == 0:
        return {"aurc": 0.0, "e_aurc": 0.0, "oracle_aurc": 0.0, "coverage_curve": {}}
    regrets = np.asarray([float(r["normalized_regret"]) for r in ordered], dtype=float)
    cum_risk = np.cumsum(regrets) / np.arange(1, n + 1, dtype=float)
    aurc = float(np.mean(cum_risk))

    oracle_regrets = np.sort(regrets)
    oracle_cum = np.cumsum(oracle_regrets) / np.arange(1, n + 1, dtype=float)
    oracle_aurc = float(np.mean(oracle_cum))
    e_aurc = float(aurc - oracle_aurc)

    rc: dict[str, float] = {}
    for cov in COVERAGE_GRID:
        k = max(1, int(round(cov * n)))
        rc[f"{int(round(cov * 100))}pct"] = float(np.mean(regrets[:k]))

    # Study-macro AURC: sort studies by mean confidence, evaluate cumulative study-macro regret
    by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in panel_records:
        by_study[r["study_id"]].append(r)
    study_items = sorted(
        (
            (
                float(np.mean([x[confidence_key] for x in g])),
                sid,
                float(np.mean([x["normalized_regret"] for x in g])),
            )
            for sid, g in by_study.items()
        ),
        key=lambda t: (-t[0], t[1]),
    )
    s_reg = np.asarray([t[2] for t in study_items], dtype=float)
    study_aurc = float(np.mean(np.cumsum(s_reg) / np.arange(1, len(s_reg) + 1, dtype=float)))
    s_oracle = np.sort(s_reg)
    study_oracle_aurc = float(
        np.mean(np.cumsum(s_oracle) / np.arange(1, len(s_oracle) + 1, dtype=float))
    )

    return {
        "panel_aurc": aurc,
        "panel_oracle_aurc": oracle_aurc,
        "panel_e_aurc": e_aurc,
        "study_macro_aurc": study_aurc,
        "study_macro_e_aurc": float(study_aurc - study_oracle_aurc),
        "coverage_curve": rc,
    }


def study_clustered_bootstrap_diff(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str,
    *,
    seed: int = RANDOM_STATE,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    n_perm: int = PERMUTATION_RESAMPLES,
) -> dict[str, Any]:
    """Compute study-clustered bootstrap 95% CI and paired sign-flip p-value for (B - A)."""
    by_study_a: dict[str, list[float]] = defaultdict(list)
    by_study_b: dict[str, list[float]] = defaultdict(list)
    for r in rows_a:
        by_study_a[r["study_id"]].append(float(r[metric]))
    for r in rows_b:
        by_study_b[r["study_id"]].append(float(r[metric]))
    studies = sorted(set(by_study_a) & set(by_study_b))
    va = np.asarray([float(np.mean(by_study_a[s])) for s in studies], dtype=float)
    vb = np.asarray([float(np.mean(by_study_b[s])) for s in studies], dtype=float)
    diff = vb - va
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(studies), size=(n_boot, len(studies)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(studies)))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    return {
        "n_studies": len(studies),
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "diff_b_minus_a": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "two_sided_permutation_p": p_val,
    }


def run_unified_loso51(
    candidates: list[Candidate],
    *,
    scramble_labels: bool = False,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run strictly leak-free 51-study LOSO across all 985 native panels."""
    rng = np.random.default_rng(seed)
    all_studies = sorted({c.study_id for c in candidates})
    method_names = (
        "random_panel_baseline",
        "measurement_only_ridge",
        "structured_pairwise_ranker",
        "structured_plus_tfidf_ranker",
        "empirical_bayes_domain_shrinkage_ranker",
        "history_knn_transfer_ranker",
    )
    panel_outputs: dict[str, list[dict[str, Any]]] = {m: [] for m in method_names}
    abstention_panels: list[dict[str, Any]] = []
    leakage_assertions_passed = 0

    for heldout_study in all_studies:
        test = [c for c in candidates if c.study_id == heldout_study]
        train_raw = [c for c in candidates if c.study_id != heldout_study]

        # Explicit leakage guard: zero overlap in study_id or candidate_key
        assert heldout_study not in {c.study_id for c in train_raw}
        assert not ({c.candidate_key for c in train_raw} & {c.candidate_key for c in test})
        leakage_assertions_passed += 1

        if scramble_labels:
            perm = rng.permutation([float(c.utility) for c in train_raw])
            train = [replace(c, utility=float(u)) for c, u in zip(train_raw, perm, strict=True)]
        else:
            train = train_raw

        inner_folds = make_inner_study_folds(train, n_splits=3)

        # 1. Random baseline (analytic expected regret & tie-aware top-1 credit on test panels)
        for row, idxs in zip(
            panel_metrics(test, np.zeros(len(test), dtype=float)),
            groups_by_panel(test),
            strict=True,
        ):
            actual = np.asarray([float(test[i].utility) for i in idxs], dtype=float)
            n_best = int(np.sum(np.isclose(actual, actual.max(), rtol=0.0, atol=1e-12)))
            row_r = dict(row)
            row_r["normalized_regret"] = row["random_expected_regret"]
            row_r["pairwise_ordering"] = 0.5
            row_r["top_choice_credit"] = float(n_best / row["n_candidates"])
            panel_outputs["random_panel_baseline"].append(row_r)

        # 2-5. Strictly nested models
        oof_by_method: dict[str, np.ndarray] = {}
        test_preds: dict[str, np.ndarray] = {}
        for m in (
            "measurement_only_ridge",
            "structured_pairwise_ranker",
            "structured_plus_tfidf_ranker",
            "empirical_bayes_domain_shrinkage_ranker",
        ):
            cfg, oof = select_hyperparam_loso(train, m, inner_folds)
            preds = fit_predict_with_cfg(train, test, m, cfg)
            oof_by_method[m] = oof
            test_preds[m] = preds
            panel_outputs[m].extend(panel_metrics(test, preds))

        # 6. History-kNN transfer ranker: blend EB ranker + fold-local kNN prior using inner-CV beta
        # Compute inner-fold kNN prior strictly without leaking validation studies
        oof_knn = np.zeros(len(train), dtype=float)
        oof_max_sim = np.zeros(len(train), dtype=float)
        for val_studies in inner_folds:
            val_set = set(val_studies)
            in_tr = [c for c in train if c.study_id not in val_set]
            val_idx = [i for i, c in enumerate(train) if c.study_id in val_set]
            in_val = [train[i] for i in val_idx]
            p_val, s_val = knn_history_prior_scores(in_tr, in_val, k=15)
            oof_knn[val_idx] = p_val
            oof_max_sim[val_idx] = s_val

        eb_oof_z = zscore_within_panel(
            train, oof_by_method["empirical_bayes_domain_shrinkage_ranker"]
        )
        knn_oof_z = zscore_within_panel(train, oof_knn)
        best_beta = 0.0
        best_knn_loss = float("inf")
        for beta in KNN_BETAS:
            blend_oof = (1.0 - beta) * eb_oof_z + beta * knn_oof_z
            loss = summarize_panel_rows(panel_metrics(train, blend_oof))[
                "study_macro_normalized_regret"
            ]
            if loss < best_knn_loss - 1e-12:
                best_knn_loss = loss
                best_beta = beta

        te_knn, te_max_sim = knn_history_prior_scores(train, test, k=15)
        eb_te_z = zscore_within_panel(test, test_preds["empirical_bayes_domain_shrinkage_ranker"])
        knn_te_z = zscore_within_panel(test, te_knn)
        te_blend = (1.0 - best_beta) * eb_te_z + best_beta * knn_te_z
        panel_outputs["history_knn_transfer_ranker"].extend(panel_metrics(test, te_blend))

        # 7. Strictly nested Conformal / Uncertainty Selective Abstention Gate
        # Fit a binary failure-risk calibrator (regret > 0.10) on inner OOF features ONLY
        train_domain_counts: dict[str, set[str]] = defaultdict(set)
        for c in train:
            train_domain_counts[c.domain].add(c.study_id)

        def build_gate_features(
            cands: list[Candidate],
            eb_scores: np.ndarray,
            ridge_scores: np.ndarray,
            txt_scores: np.ndarray,
            max_sims: np.ndarray,
            dom_counts: dict[str, set[str]] = train_domain_counts,
        ) -> tuple[np.ndarray, list[dict[str, Any]]]:
            eb_z = zscore_within_panel(cands, eb_scores)
            ri_z = zscore_within_panel(cands, ridge_scores)
            tx_z = zscore_within_panel(cands, txt_scores)
            p_rows = panel_metrics(cands, eb_scores)
            feats = []
            for p_row, idxs in zip(p_rows, groups_by_panel(cands), strict=True):
                eb_s = np.sort(eb_z[idxs])[::-1]
                margin_z = float(eb_s[0] - eb_s[1]) if len(eb_s) >= 2 else 0.0
                top_eb = int(np.argmax(eb_z[idxs]))
                top_ri = int(np.argmax(ri_z[idxs]))
                top_tx = int(np.argmax(tx_z[idxs]))
                disagree = float((top_eb != top_ri) + (top_eb != top_tx)) / 2.0
                mean_sim = float(np.mean(max_sims[idxs]))
                dom_studies = len(dom_counts.get(p_row["domain"], set()))
                has_dom_support = 1.0 if dom_studies >= 2 else 0.0
                feats.append(
                    [
                        margin_z,
                        disagree,
                        mean_sim,
                        math.log1p(dom_studies),
                        has_dom_support,
                        math.log1p(p_row["n_candidates"]),
                    ]
                )
            return np.asarray(feats, dtype=float), p_rows

        tr_gate_x, tr_p_rows = build_gate_features(
            train,
            oof_by_method["empirical_bayes_domain_shrinkage_ranker"],
            oof_by_method["measurement_only_ridge"],
            oof_by_method["structured_plus_tfidf_ranker"],
            oof_max_sim,
        )
        tr_gate_y = np.asarray(
            [1 if r["normalized_regret"] > 0.10 else 0 for r in tr_p_rows], dtype=int
        )
        te_gate_x, te_p_rows = build_gate_features(
            test,
            test_preds["empirical_bayes_domain_shrinkage_ranker"],
            test_preds["measurement_only_ridge"],
            test_preds["structured_plus_tfidf_ranker"],
            te_max_sim,
        )
        if len(np.unique(tr_gate_y)) >= 2:
            gate_scaler = MaxAbsScaler().fit(tr_gate_x)
            gate_clf = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)
            gate_clf.fit(gate_scaler.transform(tr_gate_x), tr_gate_y)
            fail_prob = gate_clf.predict_proba(gate_scaler.transform(te_gate_x))[:, 1]
        else:
            fail_prob = np.full(len(te_p_rows), 0.5, dtype=float)

        for row, fp, feat in zip(te_p_rows, fail_prob, te_gate_x, strict=True):
            rec = dict(row)
            rec["predicted_failure_prob"] = float(fp)
            rec["gate_confidence"] = float(1.0 - fp)
            rec["margin_confidence"] = float(feat[0])
            rec["domain_support_studies"] = int(len(train_domain_counts.get(row["domain"], set())))
            abstention_panels.append(rec)

    summaries = {}
    for m in method_names:
        s = summarize_panel_rows(panel_outputs[m])
        s["by_domain"] = {
            d: summarize_panel_rows([r for r in panel_outputs[m] if r["domain"] == d])
            for d in sorted({r["domain"] for r in panel_outputs[m]})
        }
        summaries[m] = s

    # Selective abstention metrics
    gate_rc = compute_aurc_and_rc(abstention_panels, "gate_confidence")
    margin_rc = compute_aurc_and_rc(abstention_panels, "margin_confidence")
    y_fail = np.asarray([1 if r["normalized_regret"] > 0.10 else 0 for r in abstention_panels])
    p_fail = np.asarray([r["predicted_failure_prob"] for r in abstention_panels])
    gate_roc_auc = float(roc_auc_score(y_fail, p_fail)) if len(np.unique(y_fail)) >= 2 else 0.5

    # Paired bootstrap CIs vs measurement_only_ridge
    comparisons: dict[str, Any] = {}
    if not scramble_labels:
        for m in (
            "structured_pairwise_ranker",
            "structured_plus_tfidf_ranker",
            "empirical_bayes_domain_shrinkage_ranker",
            "history_knn_transfer_ranker",
        ):
            comparisons[f"{m}_vs_measurement_only_ridge"] = {
                "regret": study_clustered_bootstrap_diff(
                    panel_outputs["measurement_only_ridge"],
                    panel_outputs[m],
                    "normalized_regret",
                ),
                "pairwise_ordering": study_clustered_bootstrap_diff(
                    panel_outputs["measurement_only_ridge"],
                    panel_outputs[m],
                    "pairwise_ordering",
                ),
            }
        comparisons["eb_shrinkage_vs_structured_pairwise"] = {
            "regret": study_clustered_bootstrap_diff(
                panel_outputs["structured_pairwise_ranker"],
                panel_outputs["empirical_bayes_domain_shrinkage_ranker"],
                "normalized_regret",
            ),
            "pairwise_ordering": study_clustered_bootstrap_diff(
                panel_outputs["structured_pairwise_ranker"],
                panel_outputs["empirical_bayes_domain_shrinkage_ranker"],
                "pairwise_ordering",
            ),
        }

    return {
        "protocol": "unified_loso_51_studies_985_panels",
        "scramble_labels": scramble_labels,
        "leakage_assertions_passed": leakage_assertions_passed,
        "methods": summaries,
        "selective_abstention": {
            "base_model": "empirical_bayes_domain_shrinkage_ranker",
            "failure_threshold_regret": 0.10,
            "failure_prevalence": float(np.mean(y_fail)),
            "failure_risk_roc_auc": gate_roc_auc,
            "conformal_gate": gate_rc,
            "margin_only_gate": margin_rc,
        },
        "paired_comparisons": comparisons,
    }


def run_frozen_lodo(candidates: list[Candidate]) -> dict[str, Any]:
    """Run strictly zero-leakage Leave-One-Domain-Out across all 5 domains."""
    domains = sorted({c.domain for c in candidates})
    out: dict[str, list[dict[str, Any]]] = {
        "measurement_only_ridge": [],
        "structured_pairwise_ranker": [],
        "structured_plus_tfidf_ranker": [],
        "empirical_bayes_domain_shrinkage_ranker": [],
    }
    for heldout_domain in domains:
        test = [c for c in candidates if c.domain == heldout_domain]
        train = [c for c in candidates if c.domain != heldout_domain]
        assert heldout_domain not in {c.domain for c in train}
        inner_folds = make_inner_study_folds(train, n_splits=3)
        for m in out:
            cfg, _ = select_hyperparam_loso(train, m, inner_folds)
            preds = fit_predict_with_cfg(train, test, m, cfg)
            out[m].extend(panel_metrics(test, preds))
    res = {}
    for m, rows in out.items():
        s = summarize_panel_rows(rows)
        s["by_domain"] = {
            d: summarize_panel_rows([r for r in rows if r["domain"] == d]) for d in domains
        }
        res[m] = s
    return {
        "protocol": "leave_one_domain_out_5_domains_985_panels",
        "methods": res,
    }


def audit_pi0_and_identifiability(candidates: list[Candidate]) -> dict[str, Any]:
    """Quantify pi0 outcome missingness, measurement coverage, and single-study domains."""
    by_panel: dict[str, list[Candidate]] = defaultdict(list)
    by_domain_studies: dict[str, set[str]] = defaultdict(set)
    for c in candidates:
        by_panel[c.panel_key].append(c)
        by_domain_studies[c.domain].add(c.study_id)

    panels_with_pi0_lift = 0
    panels_with_measurements = 0
    panels_with_cost = 0
    by_domain_summary: dict[str, dict[str, int]] = defaultdict(
        lambda: {"panels": 0, "studies": 0, "with_pi0_baseline": 0, "with_measurements": 0}
    )

    for _pkey, cands in by_panel.items():
        dom = cands[0].domain
        by_domain_summary[dom]["panels"] += 1
        has_pi0 = any(
            any(
                k in c.outcome
                for k in (
                    "starting_policy_mean",
                    "starting_policy_outcome",
                    "native_lift",
                    "baseline_mean",
                    "delta_from_starting_policy",
                )
            )
            for c in cands
        )
        has_meas = any(bool(c.structured.get("prediction_time_measurements")) for c in cands)
        has_cost = any(bool(c.structured.get("prediction_time_cost")) for c in cands)
        if has_pi0:
            panels_with_pi0_lift += 1
            by_domain_summary[dom]["with_pi0_baseline"] += 1
        if has_meas:
            panels_with_measurements += 1
            by_domain_summary[dom]["with_measurements"] += 1
        if has_cost:
            panels_with_cost += 1

    for dom, sset in by_domain_studies.items():
        by_domain_summary[dom]["studies"] = len(sset)

    single_study_domains = sorted(d for d, s in by_domain_studies.items() if len(s) < 2)
    return {
        "total_candidates": len(candidates),
        "total_panels": len(by_panel),
        "total_studies": len({c.study_id for c in candidates}),
        "panels_with_stored_pi0_outcome": panels_with_pi0_lift,
        "panels_missing_stored_pi0_outcome": len(by_panel) - panels_with_pi0_lift,
        "panels_with_prediction_time_measurements": panels_with_measurements,
        "panels_with_prediction_time_cost": panels_with_cost,
        "single_study_domains": single_study_domains,
        "by_domain": dict(sorted(by_domain_summary.items())),
    }


def summarize_localized_regression() -> dict[str, Any]:
    reg = json.loads(REGRESSION_AUDIT_PATH.read_text(encoding="utf-8"))
    out_sources = []
    for src in reg["sources"]:
        out_sources.append(
            {
                "source_id": src["source_id"],
                "domain": src["domain"],
                "endpoint_class": src["endpoint_class"],
                "chronology": src["chronology"],
                "result": src["result"],
                "shared_model_eligibility": src["shared_model_eligibility"],
                "primary_metrics": src["primary_metrics"],
            }
        )
    marin_harm = None
    if SELECTIVE_GATE_RESULTS_PATH.is_file():
        sg = json.loads(SELECTIVE_GATE_RESULTS_PATH.read_text(encoding="utf-8"))
        marin_harm = sg.get("part_b_marin_grug", {}).get("nested_harm_calibration")
    return {
        "regression_audit_sha256": sha256_file(REGRESSION_AUDIT_PATH),
        "fit_shared_localized_model": reg["decision"]["fit_shared_localized_model"],
        "sources": out_sources,
        "marin_grug_nested_harm_calibration": marin_harm,
    }


def run_all(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates(include_outcomes=True)

    loso51 = run_unified_loso51(candidates, scramble_labels=False, seed=RANDOM_STATE)
    scramble_ctrl = run_unified_loso51(candidates, scramble_labels=True, seed=RANDOM_STATE + 1)
    lodo = run_frozen_lodo(candidates)
    identifiability = audit_pi0_and_identifiability(candidates)
    localized_regression = summarize_localized_regression()

    # Check whether any leak-free method clears strict advancement gate
    ridge_reg = loso51["methods"]["measurement_only_ridge"]["study_macro_normalized_regret"]
    best_learned_name = min(
        (
            "structured_pairwise_ranker",
            "structured_plus_tfidf_ranker",
            "empirical_bayes_domain_shrinkage_ranker",
            "history_knn_transfer_ranker",
        ),
        key=lambda m: loso51["methods"][m]["study_macro_normalized_regret"],
    )
    best_learned_reg = loso51["methods"][best_learned_name]["study_macro_normalized_regret"]
    best_comp = loso51["paired_comparisons"][f"{best_learned_name}_vs_measurement_only_ridge"][
        "regret"
    ]
    beats_ridge_sig = bool(best_comp["ci95"][1] < 0.0)
    lodo_eb = lodo["methods"]["empirical_bayes_domain_shrinkage_ranker"][
        "study_macro_normalized_regret"
    ]
    lodo_rand = loso51["methods"]["random_panel_baseline"]["study_macro_normalized_regret"]

    payload = {
        "artifact": "anarres_zero_leakage_nested_surrogate_v1",
        "evidence_tier": "retrospective zero-leakage nested development audit",
        "inputs": {
            "inputs_sha256": sha256_file(INPUTS_PATH),
            "labels_sha256": sha256_file(LABELS_PATH),
            "splits_sha256": sha256_file(SPLITS_PATH),
            "manifest_sha256": sha256_file(MANIFEST_PATH),
        },
        "pi0_and_identifiability_audit": identifiability,
        "unified_loso_51": loso51,
        "leave_one_domain_out": lodo,
        "label_scramble_negative_control": {
            "leakage_assertions_passed": scramble_ctrl["leakage_assertions_passed"],
            "eb_shrinkage_pairwise_ordering": scramble_ctrl["methods"][
                "empirical_bayes_domain_shrinkage_ranker"
            ]["study_macro_pairwise_ordering"],
            "eb_shrinkage_regret": scramble_ctrl["methods"][
                "empirical_bayes_domain_shrinkage_ranker"
            ]["study_macro_normalized_regret"],
            "gate_failure_roc_auc": scramble_ctrl["selective_abstention"]["failure_risk_roc_auc"],
        },
        "localized_regression_audit": localized_regression,
        "advancement_verdict": {
            "best_learned_method": best_learned_name,
            "best_learned_loso_regret": best_learned_reg,
            "measurement_only_ridge_loso_regret": ridge_reg,
            "significantly_beats_measurement_ridge": beats_ridge_sig,
            "lodo_eb_regret": lodo_eb,
            "random_baseline_regret": lodo_rand,
            "prospective_advancement_gate_open": False,
            "reason": (
                "Retrospective archive only; 0 independent post-freeze prospective surrogate "
                "validations exist, and stored pi0 baseline outcome fields are absent on "
                "985/985 normalized panels (1/985 records native lift upstream)."
            ),
        },
    }
    out_path = output_dir / "zero_leakage_nested_surrogate_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    res = run_all(args.output_dir)
    print(json.dumps(res["advancement_verdict"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
