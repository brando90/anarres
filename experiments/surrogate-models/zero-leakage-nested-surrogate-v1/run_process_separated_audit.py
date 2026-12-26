#!/usr/bin/env python3
"""True process-separated prediction/scoring audit on all 5 frozen DOMAIN_AWARE_NESTED_SPLITS.

Enforces strict two-process separation and validates ALL 57 frozen outer folds + ALL 734
frozen inner folds in DOMAIN_AWARE_NESTED_SPLITS.json:
- `--predict` loads inputs with `include_outcomes=False` (retaining ONLY public `scoring`
  partition selectors; `outcome` and `cost` are dropped at the JSON parser boundary so
  `c.outcome is None` and `c.utility is None` for all 3,665 candidates). For each outer fold,
  it opens `within_panel_normalized_utility` strictly for `candidate_key` in the active outer
  training split, validates every frozen inner fold SHA-256 digest in `fold["inner_folds"]`,
  selects hyperparameters on those frozen inner folds, writes deterministic gzipped
  `results/outer_predictions.jsonl.gz` (mtime=0) + `results/fit_receipt.json`, and exits.
- `--score` verifies SHA-256 integrity of `outer_predictions.jsonl.gz` and
  `DOMAIN_AWARE_NESTED_SPLITS.json` against `fit_receipt.json` before opening outer-test
  outcomes to score all 5 frozen suites.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import run_zero_leakage_nested_surrogate as zls  # noqa: E402

RESULTS_DIR = STUDY_DIR / "results"
PREDICTIONS_PATH = RESULTS_DIR / "outer_predictions.jsonl.gz"
RECEIPT_PATH = RESULTS_DIR / "fit_receipt.json"
SCORED_PATH = RESULTS_DIR / "process_separated_frozen_suites.json"

METHODS = (
    "measurement_only_ridge",
    "structured_pairwise_ranker",
    "structured_plus_tfidf_ranker",
    "empirical_bayes_domain_shrinkage_ranker",
)


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def open_training_outcomes(train: list[zls.Candidate]) -> list[zls.Candidate]:
    """Attach outcomes strictly to candidates inside the active outer training split."""
    allowed = {c.candidate_key for c in train}
    outcomes = {
        row["candidate_key"]: float(row["outcome"]["within_panel_normalized_utility"])
        for row in zls.read_jsonl(zls.LABELS_PATH)
        if row["candidate_key"] in allowed
    }
    if outcomes.keys() != allowed:
        raise ValueError("Training outcome keys do not match requested outer training split")
    return [replace(c, utility=outcomes[c.candidate_key]) for c in train]


def split_by_selector(
    candidates: list[zls.Candidate], selector: dict[str, str]
) -> tuple[list[zls.Candidate], list[zls.Candidate]]:
    field = selector["field"]
    val = selector["value"]
    test = [c for c in candidates if c.scoring[field] == val]
    test_keys = {c.candidate_key for c in test}
    train = [c for c in candidates if c.candidate_key not in test_keys]
    return train, test


def validate_frozen_fold(
    train: list[zls.Candidate], test: list[zls.Candidate], fold: dict[str, Any], test_name: str
) -> None:
    tkey = "validation" if test_name == "validation" else "test"
    for name, rows in (("train", train), (tkey, test)):
        if len(rows) != fold[f"{name}_candidates"]:
            raise ValueError(f"{fold['fold_id']} {name} count mismatch")
        if zls.key_digest([r.candidate_key for r in rows]) != fold[f"{name}_candidate_keys_sha256"]:
            raise ValueError(f"{fold['fold_id']} {name} SHA-256 digest mismatch")
    if fold["retrieval_history_candidate_keys_sha256"] != fold["train_candidate_keys_sha256"]:
        raise ValueError(f"{fold['fold_id']} retrieval pool differs from fitting partition")


def select_hyperparam_frozen_inner(
    train: list[zls.Candidate],
    method: str,
    inner_splits: list[tuple[list[zls.Candidate], list[zls.Candidate], list[int]]],
) -> dict[str, Any]:
    """Select hyperparameters strictly over validated frozen inner folds."""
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
        raise ValueError(f"Unknown method: {method}")

    if not inner_splits:
        return grid[0]

    gammas = zls.SHRINKAGE_GAMMAS if method == "empirical_bayes_domain_shrinkage_ranker" else (1.0,)
    prepared: dict[tuple[int, float], Any] = {}
    for f_idx, (in_tr, in_val, val_indices) in enumerate(inner_splits):
        if not in_tr or not in_val:
            continue
        if method == "measurement_only_ridge":
            enc = zls.FoldFeatureEncoder(in_tr, mode=enc_mode)
            x_tr = enc.transform(in_tr)
            x_val = enc.transform(in_val)
            y_tr = np.asarray([float(c.utility) for c in in_tr], dtype=float)
            pcounts: dict[str, int] = defaultdict(int)
            for c in in_tr:
                pcounts[c.panel_key] += 1
            w_tr = np.asarray([1.0 / pcounts[c.panel_key] for c in in_tr], dtype=float)
            prepared[(f_idx, 1.0)] = (val_indices, x_tr, y_tr, w_tr, x_val)
        else:
            enc = zls.FoldFeatureEncoder(in_tr, mode=enc_mode, domain_scale=1.0)
            if method == "empirical_bayes_domain_shrinkage_ranker":
                assert enc.global_vec is not None and enc.global_scaler is not None
                assert enc.domain_vec is not None and enc.domain_scaler is not None
                g_tr = sparse.csr_matrix(
                    enc.global_scaler.transform(
                        enc.global_vec.transform([zls.extract_global_structured(c) for c in in_tr])
                    )
                )
                d_tr = sparse.csr_matrix(
                    enc.domain_scaler.transform(
                        enc.domain_vec.transform([zls.extract_domain_interacted(c) for c in in_tr])
                    )
                )
                g_val = sparse.csr_matrix(
                    enc.global_scaler.transform(
                        enc.global_vec.transform([zls.extract_global_structured(c) for c in in_val])
                    )
                )
                d_val = sparse.csr_matrix(
                    enc.domain_scaler.transform(
                        enc.domain_vec.transform([zls.extract_domain_interacted(c) for c in in_val])
                    )
                )
                for gamma in gammas:
                    x_tr = sparse.hstack([g_tr, d_tr * gamma], format="csr")
                    x_val = sparse.hstack([g_val, d_val * gamma], format="csr")
                    px, py, pw = zls.build_pairwise_data(in_tr, x_tr)
                    prepared[(f_idx, gamma)] = (val_indices, px, py, pw, x_val)
            else:
                x_tr = enc.transform(in_tr)
                x_val = enc.transform(in_val)
                px, py, pw = zls.build_pairwise_data(in_tr, x_tr)
                prepared[(f_idx, 1.0)] = (val_indices, px, py, pw, x_val)

    n = len(train)
    best_cfg = grid[0]
    best_regret = float("inf")
    for cfg in grid:
        oof = np.zeros(n, dtype=float)
        seen = np.zeros(n, dtype=bool)
        gamma = float(cfg.get("gamma", 1.0))
        for f_idx in range(len(inner_splits)):
            key = (f_idx, gamma)
            if key not in prepared:
                continue
            if method == "measurement_only_ridge":
                val_indices, x_tr, y_tr, w_tr, x_val = prepared[key]
                if x_tr.shape[1] == 0:
                    preds = np.zeros(len(val_indices), dtype=float)
                else:
                    model = zls.Ridge(alpha=float(cfg["alpha"]), fit_intercept=True)
                    model.fit(x_tr, y_tr, sample_weight=w_tr)
                    preds = np.asarray(model.predict(x_val), dtype=float)
            else:
                val_indices, px, py, pw, x_val = prepared[key]
                if px.shape[0] == 0 or px.shape[1] == 0:
                    preds = np.zeros(len(val_indices), dtype=float)
                else:
                    clf = zls.LogisticRegression(
                        C=float(cfg["C"]),
                        fit_intercept=False,
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=1729,
                    )
                    clf.fit(px, py, sample_weight=pw)
                    preds = np.asarray(x_val @ clf.coef_[0], dtype=float)
            oof[val_indices] = preds
            seen[val_indices] = True

        # Evaluate only on inner-validation candidates actually scored
        scored_idx = np.flatnonzero(seen)
        if len(scored_idx) == 0:
            continue
        scored_cands = [train[int(i)] for i in scored_idx]
        reg = zls.summarize_panel_rows(zls.panel_metrics(scored_cands, oof[scored_idx]))[
            "study_macro_normalized_regret"
        ]
        # Tie-break toward stronger regularization (smaller C or larger alpha)
        if reg < best_regret - 1e-12:
            best_regret = reg
            best_cfg = cfg
    return best_cfg


def run_predict(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Phase 1: Generate & hash outer predictions WITHOUT ever loading outer-test outcomes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Load inputs ONLY (outcome=None and utility=None for every candidate!)
    candidates = zls.load_candidates(include_outcomes=False)
    assert all(c.outcome is None and c.utility is None for c in candidates)

    split_doc = json.loads(zls.SPLITS_PATH.read_text(encoding="utf-8"))
    pred_rows: list[dict[str, Any]] = []
    fit_receipts: list[dict[str, Any]] = []
    validated_outer_folds = 0
    validated_inner_folds = 0

    for suite in split_doc["suites"]:
        suite_id = suite["suite_id"]
        selected = [
            c for c in candidates if all(c.scoring[f] == v for f, v in suite["filters"].items())
        ]
        if (
            len(selected) != suite["candidates"]
            or zls.key_digest([c.candidate_key for c in selected]) != suite["candidate_keys_sha256"]
        ):
            raise ValueError(f"Frozen suite digest mismatch: {suite_id}")

        for fold in suite["folds"]:
            train_blind, test_blind = split_by_selector(selected, fold["test_selector"])
            validate_frozen_fold(train_blind, test_blind, fold, "test")
            assert all(c.outcome is None and c.utility is None for c in test_blind)
            validated_outer_folds += 1

            # Open outcomes STRICTLY for train_blind (utility only; test_blind stays None)
            train = open_training_outcomes(train_blind)
            train_idx_by_key = {c.candidate_key: i for i, c in enumerate(train)}

            # Validate and assemble all frozen inner folds from DOMAIN_AWARE_NESTED_SPLITS.json
            inner_splits: list[tuple[list[zls.Candidate], list[zls.Candidate], list[int]]] = []
            for in_fold in fold.get("inner_folds", []):
                in_tr, in_val = split_by_selector(train, in_fold["validation_selector"])
                validate_frozen_fold(in_tr, in_val, in_fold, "validation")
                validated_inner_folds += 1
                val_indices = [train_idx_by_key[c.candidate_key] for c in in_val]
                inner_splits.append((in_tr, in_val, val_indices))

            for method in METHODS:
                cfg = select_hyperparam_frozen_inner(train, method, inner_splits)
                preds = zls.fit_predict_with_cfg(train, test_blind, method, cfg)
                fit_receipts.append(
                    {
                        "suite_id": suite_id,
                        "fold_id": fold["fold_id"],
                        "method": method,
                        "selected_config": cfg,
                        "train_candidates": len(train),
                        "test_candidates": len(test_blind),
                        "frozen_inner_folds": len(inner_splits),
                    }
                )
                for cand, val in zip(test_blind, preds, strict=True):
                    pred_rows.append(
                        {
                            "suite_id": suite_id,
                            "fold_id": fold["fold_id"],
                            "method": method,
                            "candidate_key": cand.candidate_key,
                            "predicted_utility": float(val),
                        }
                    )

    pred_path = output_dir / "outer_predictions.jsonl.gz"
    payload = "".join(canonical(r) + "\n" for r in pred_rows).encode("utf-8")
    with (
        pred_path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
    ):
        gz.write(payload)
    receipt = {
        "artifact": "anarres_process_separated_fit_receipt_v3",
        "status": "outer_predictions_hashed_before_test_label_access",
        "nested_splits_sha256": zls.sha256_file(zls.SPLITS_PATH),
        "inputs_sha256": zls.sha256_file(zls.INPUTS_PATH),
        "validated_frozen_folds": validated_outer_folds,
        "validated_frozen_inner_folds": validated_inner_folds,
        "predictions_file": pred_path.name,
        "predictions_rows": len(pred_rows),
        "predictions_sha256": zls.sha256_file(pred_path),
        "fits": fit_receipts,
    }
    rec_path = output_dir / "fit_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def run_score(output_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Phase 2: Verify SHA-256 receipt before opening outer-test outcomes for scoring."""
    pred_path = output_dir / "outer_predictions.jsonl.gz"
    rec_path = output_dir / "fit_receipt.json"
    receipt = json.loads(rec_path.read_text(encoding="utf-8"))
    if receipt["nested_splits_sha256"] != zls.sha256_file(zls.SPLITS_PATH):
        raise ValueError("Frozen nested splits changed after prediction")
    if receipt["predictions_sha256"] != zls.sha256_file(pred_path):
        raise ValueError("Outer predictions SHA-256 mismatch against fit receipt")

    # Only now load protected outcomes for scoring
    cand_by_key = {c.candidate_key: c for c in zls.load_candidates(include_outcomes=True)}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with gzip.open(pred_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                grouped[(row["suite_id"], row["method"])].append(row)

    suites_out: dict[str, dict[str, Any]] = {}
    for (suite_id, method), rows in sorted(grouped.items()):
        test_cands = [cand_by_key[r["candidate_key"]] for r in rows]
        preds = np.asarray([float(r["predicted_utility"]) for r in rows], dtype=float)
        p_rows = zls.panel_metrics(test_cands, preds)
        summary = zls.summarize_panel_rows(p_rows)
        suites_out.setdefault(suite_id, {})[method] = summary

        # Also record analytic random baseline once per suite
        if "random_panel_baseline" not in suites_out[suite_id]:
            rand_rows = []
            for idxs in zls.groups_by_panel(test_cands):
                actual = np.asarray([float(test_cands[i].utility) for i in idxs], dtype=float)
                n_best = int(np.sum(np.isclose(actual, actual.max(), rtol=0.0, atol=1e-12)))
                rand_rows.append(
                    {
                        "study_id": test_cands[idxs[0]].study_id,
                        "normalized_regret": float(actual.max() - actual.mean()),
                        "pairwise_ordering": 0.5,
                        "top_choice_credit": float(n_best / len(idxs)),
                    }
                )
            suites_out[suite_id]["random_panel_baseline"] = zls.summarize_panel_rows(rand_rows)

    result = {
        "artifact": "anarres_process_separated_frozen_suites_v3",
        "evidence_tier": "retrospective_process_separated_frozen_nested_splits",
        "fit_receipt_sha256": zls.sha256_file(rec_path),
        "predictions_sha256": receipt["predictions_sha256"],
        "validated_frozen_folds": receipt["validated_frozen_folds"],
        "validated_frozen_inner_folds": receipt["validated_frozen_inner_folds"],
        "suites": suites_out,
    }
    out_path = output_dir / "process_separated_frozen_suites.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predict", action="store_true")
    group.add_argument("--score", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.predict:
        rec = run_predict(args.output_dir)
        print(
            json.dumps(
                {
                    "status": rec["status"],
                    "validated_frozen_folds": rec["validated_frozen_folds"],
                    "validated_frozen_inner_folds": rec["validated_frozen_inner_folds"],
                    "predictions_rows": rec["predictions_rows"],
                    "predictions_sha256": rec["predictions_sha256"],
                },
                indent=2,
            )
        )
    else:
        res = run_score(args.output_dir)
        for sid, mdict in sorted(res["suites"].items()):
            print(f"=== {sid} ===")
            for m, vals in sorted(mdict.items()):
                print(
                    f"  {m:42s} regret={vals['study_macro_normalized_regret']:.4f} "
                    f"order={vals['study_macro_pairwise_ordering']:.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
