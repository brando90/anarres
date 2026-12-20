#!/usr/bin/env python3
"""Freeze preference-externality risk scores before preference scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261105
CS = (0.01, 0.03, 0.1, 0.3, 1.0)
REGRESSION_THRESHOLD_PP = -2.0


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence_sha256(values: list[str]) -> str:
    payload = "\n".join(sorted(values)).encode()
    return hashlib.sha256(payload).hexdigest()


def flatten_static(row: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in (
        "criterion_count",
        "criterion_word_count",
        "criterion_word_count_max",
        "criterion_word_count_mean",
        "deliverable_count",
        "document_count",
        "instruction_word_count",
        "multi_artifact",
        "rubric_density_log1p",
        "criteria_with_explicit_sources",
        "explicit_source_reference_count",
        "tree_complete",
    ):
        out[f"static::{key}"] = float(row.get(key, 0) or 0)
    for group in (
        "artifact_taxonomy",
        "workflow_taxonomy",
        "workflow_taxonomy_criterion_rates",
        "workflow_taxonomy_instruction_flags",
        "deliverable_extensions",
        "document_extensions",
    ):
        for key, value in sorted((row.get(group) or {}).items()):
            out[f"static::{group}::{key}"] = float(value or 0)
    out[f"static::work_type::{row.get('work_type', 'missing')}"] = 1.0
    return out


def behavior_features(row: dict) -> dict[str, float]:
    return {
        "behavior::criterion_pass_rate": float(row["criterion_pass_rate"]),
        "behavior::all_pass": float(bool(row["all_pass"])),
        "behavior::log1p_sampled_tokens": math.log1p(float(row["sampled_tokens"])),
        "behavior::log1p_turns": math.log1p(float(row["turns"])),
        "behavior::ending_ok": float(row.get("ending") == "ok"),
    }


def fit_predict(
    train_x: list[dict], train_y: np.ndarray, test_x: list[dict], c: float
) -> np.ndarray:
    vectorizer = DictVectorizer(sparse=True)
    x_train = vectorizer.fit_transform(train_x)
    x_test = vectorizer.transform(test_x)
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(C=c, max_iter=5000, solver="liblinear", random_state=SEED),
    )
    model.fit(x_train, train_y)
    return model.predict_proba(x_test)[:, 1]


def select_c(x: list[dict], y: np.ndarray, groups: np.ndarray) -> float:
    folds = min(5, len(np.unique(groups)))
    if folds < 2:
        return 0.03
    scores = {c: [] for c in CS}
    for train, validation in GroupKFold(n_splits=folds).split(np.zeros(len(y)), y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        for c in CS:
            prediction = fit_predict(
                [x[index] for index in train],
                y[train],
                [x[index] for index in validation],
                c,
            )
            truth = y[validation]
            epsilon = 1e-12
            loss = -np.mean(
                truth * np.log(np.clip(prediction, epsilon, 1 - epsilon))
                + (1 - truth) * np.log(np.clip(1 - prediction, epsilon, 1 - epsilon))
            )
            scores[c].append(float(loss))
    return min(
        CS,
        key=lambda c: (np.mean(scores[c]) if scores[c] else float("inf"), c),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--static-features", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    trajectory = read_jsonl(args.trajectory)
    static_rows = {row["task_id"]: row for row in read_jsonl(args.static_features)}
    eligibility = json.loads(args.eligibility.read_text())
    panel = {row["task_id"] for row in eligibility["tasks"] if row["primary_axis_eligible"]}
    by_task: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in trajectory:
        by_task[row["task_id"]][int(row["step"])] = row

    task_ids = sorted(
        task_id
        for task_id, rows in by_task.items()
        if 0 in rows and 70 in rows and task_id in static_rows
    )
    if len(task_ids) != 180 or len(panel) != 53:
        raise RuntimeError(
            f"expected 180 joined tasks and 53 panel tasks, got {len(task_ids)} and {len(panel)}"
        )

    records = []
    for task_id in task_ids:
        start, endpoint = by_task[task_id][0], by_task[task_id][70]
        delta = 100 * (float(endpoint["criterion_pass_rate"]) - float(start["criterion_pass_rate"]))
        records.append(
            {
                "task_id": task_id,
                "practice_area": start["practice_area"],
                "panel": task_id in panel,
                "criterion_regression": int(delta < REGRESSION_THRESHOLD_PP),
                "behavior": behavior_features(start),
                "static": flatten_static(static_rows[task_id]),
            }
        )

    predictions = []
    folds = {}
    panel_areas = sorted({row["practice_area"] for row in records if row["panel"]})
    for held_area in panel_areas:
        test = [row for row in records if row["panel"] and row["practice_area"] == held_area]
        train = [row for row in records if not row["panel"] and row["practice_area"] != held_area]
        train_y = np.asarray([row["criterion_regression"] for row in train])
        groups = np.asarray([row["practice_area"] for row in train])
        fold = {
            "held_out_practice_area": held_area,
            "training_tasks": len(train),
            "training_practice_areas": len(np.unique(groups)),
            "training_regressions": int(train_y.sum()),
            "training_panel_tasks": sum(row["panel"] for row in train),
            "training_held_area_tasks": sum(row["practice_area"] == held_area for row in train),
            "training_task_ids_sha256": sequence_sha256([row["task_id"] for row in train]),
            "test_tasks": len(test),
            "test_task_ids_sha256": sequence_sha256([row["task_id"] for row in test]),
            "selected_c": {},
        }
        views = {
            "behavior": lambda row: row["behavior"],
            "static": lambda row: row["static"],
            "combined": lambda row: {**row["behavior"], **row["static"]},
        }
        fold_predictions = {row["task_id"]: {} for row in test}
        for name, feature_view in views.items():
            train_x = [feature_view(row) for row in train]
            test_x = [feature_view(row) for row in test]
            c = select_c(train_x, train_y, groups)
            fold["selected_c"][name] = c
            values = fit_predict(train_x, train_y, test_x, c)
            for row, value in zip(test, values, strict=True):
                fold_predictions[row["task_id"]][name] = float(value)
        folds[held_area] = fold
        for row in test:
            predictions.append(
                {
                    "task_id": row["task_id"],
                    "practice_area": row["practice_area"],
                    "preference_outcome_seen": False,
                    "risk": fold_predictions[row["task_id"]],
                }
            )

    output = {
        "artifact": "LAB_PREFERENCE_EXTERNALITY_RISK_V1",
        "status": "FROZEN_BEFORE_INDEPENDENT_PREFERENCE_SCORING",
        "question": (
            "Does criterion-regression risk learned from disjoint tasks identify rubric gains "
            "that coincide with lower expert preference?"
        ),
        "training_target": "step-70 criterion-pass delta below -2 percentage points",
        "future_primary_endpoint": (
            "step-70 criterion-pass improvement paired with validated independent preference "
            "for the starting work product"
        ),
        "feature_timing": "starting-policy behavior and outcome-blind task/workflow structure only",
        "transfer_design": (
            "For each panel practice area, fit only on non-panel tasks outside that practice "
            "area. No preference outcome enters fitting or model selection."
        ),
        "panel_tasks": len(predictions),
        "panel_practice_areas": len(panel_areas),
        "folds": folds,
        "predictions": sorted(predictions, key=lambda row: row["task_id"]),
        "planned_evaluation": [
            "ROC AUC and average precision when endpoint support permits",
            "recall and precision among the highest-risk 20 percent of panel tasks",
            "comparison of behavior, static, and combined risk views",
            "separate association of post-training word-count change with preference as a "
            "mechanism diagnostic",
        ],
        "claim_boundary": [
            "This is cross-outcome transfer from criterion-regression risk to preference "
            "externality risk, not a model fit to preference labels.",
            "Post-training length change is a mechanism diagnostic and never a pre-training "
            "predictor.",
            "One training intervention cannot establish portability to another model, trainer, "
            "or legal distribution.",
        ],
        "input_sha256": {
            "trajectory": sha256(args.trajectory),
            "static_features": sha256(args.static_features),
            "eligibility": sha256(args.eligibility),
        },
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
