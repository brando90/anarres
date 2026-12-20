#!/usr/bin/env python3
"""Evaluate richer prefix-outcome predictors on released agent trajectories.

The implementation follows the transferable parts of EarlyEval: every observed
prefix becomes a training example, each trajectory receives equal total weight,
text transforms are fitted inside the training fold, and calibration uses a
separate task-disjoint validation split. It deliberately omits reference
solutions so the same contract can be used outside software engineering. The
task-supported regime is a transparent support baseline, not a Precog-RM
reproduction.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import trace_study

ERROR_PATTERNS = {
    "traceback": re.compile(r"traceback", re.I),
    "assertion": re.compile(r"assert(?:ion)?error|assertion failed", re.I),
    "type": re.compile(r"typeerror", re.I),
    "value": re.compile(r"valueerror", re.I),
    "syntax": re.compile(r"syntaxerror", re.I),
    "import": re.compile(r"(?:import|module)error|no module named", re.I),
    "missing_file": re.compile(r"no such file|filenotfound", re.I),
    "timeout": re.compile(r"timed? out|timeout", re.I),
    "permission": re.compile(r"permission denied|permissionerror", re.I),
}
TEST_FAIL = re.compile(r"\b(?:failed|failure|errors?)\b", re.I)
TEST_PASS = re.compile(r"\b(?:passed|all tests pass|ok)\b", re.I)

TEXT_FIELDS = (
    "task_text",
    "prefix_action_text",
    "prefix_feedback_text",
    "last_action_text",
    "last_feedback_text",
)


def _read_tasks(path: Path) -> dict[str, str]:
    tasks = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(task["task_id"]): " ".join(
            [
                str(task.get("category") or ""),
                str(task.get("task_type") or ""),
                *[str(item) for item in task.get("core_requirements_summary") or []],
            ]
        ).strip()
        for task in tasks
    }


def _streak(values: list[str], target: str) -> int:
    result = 0
    for value in reversed(values):
        if value != target:
            break
        result += 1
    return result


def _last_distance(values: list[bool]) -> float:
    for distance, value in enumerate(reversed(values)):
        if value:
            return float(distance)
    return -1.0


def _first_position(values: list[bool]) -> float:
    for index, value in enumerate(values, start=1):
        if value:
            return float(index)
    return -1.0


def build_prefix_row(run: dict[str, Any], task_text: str, step_count: int) -> dict[str, Any]:
    """Build one prefix row without using future steps as model inputs."""
    base = trace_study.prefix_record(
        run,
        step_count / len(run["steps"]),
        exact_step_count=step_count,
    )
    steps = run["steps"][:step_count]
    commands = [trace_study.sanitize_text(step["command"])[0] for step in steps]
    raw_feedback = [step["observation"] for step in steps]
    feedback = [trace_study.sanitize_text(text)[0] for text in raw_feedback]
    actions = [trace_study.canonical_action(command) for command in commands]
    activities = [trace_study.semantic_activity(action) for action in actions]
    errors = [
        bool(trace_study.ERROR_MARKER.search(text) or TEST_FAIL.search(text))
        for text in raw_feedback
    ]
    edits = [activity == "edit" for activity in activities]
    tests = [activity == "test" for activity in activities]
    reads = [activity in {"read", "search"} for activity in activities]
    submits = [action in {"submit", "final", "finish"} for action in actions]
    test_failures = [bool(TEST_FAIL.search(text)) for text in raw_feedback]
    test_passes = [bool(TEST_PASS.search(text)) for text in raw_feedback]
    action_counts = Counter(actions)
    numeric = {key: float(value) for key, value in base["features"].items()}
    numeric.update(
        {
            "observed_steps": float(step_count),
            "action_count": float(sum(action != "none" for action in actions)),
            "distinct_actions": float(len(action_counts)),
            "command_chars": float(sum(map(len, commands))),
            "feedback_chars": float(sum(map(len, raw_feedback))),
            "last_command_chars": float(len(commands[-1])),
            "last_feedback_chars": float(len(raw_feedback[-1])),
            "first_edit_step": _first_position(edits),
            "first_test_step": _first_position(tests),
            "first_error_step": _first_position(errors),
            "first_read_step": _first_position(reads),
            "steps_since_edit": _last_distance(edits),
            "steps_since_test": _last_distance(tests),
            "steps_since_error": _last_distance(errors),
            "steps_since_read": _last_distance(reads),
            "read_to_edit_ratio": sum(reads) / max(1, sum(edits)),
            "edit_to_test_ratio": sum(edits) / max(1, sum(tests)),
            "feedback_chars_per_action": sum(map(len, raw_feedback)) / max(1, len(actions)),
            "long_no_edit_streak": float(
                _streak(activities, "read") + _streak(activities, "search")
            ),
            "last_step_error": float(errors[-1]),
            "last_step_test_failure": float(test_failures[-1]),
            "last_step_test_pass": float(test_passes[-1]),
            "error_seen": float(any(errors)),
            "test_failure_seen": float(any(test_failures)),
            "test_pass_seen": float(any(test_passes)),
            "repeated_last_action": float(step_count > 1 and actions[-1] == actions[-2]),
            "submit_without_test": float(any(submits) and not any(tests)),
        }
    )
    for name, pattern in ERROR_PATTERNS.items():
        matches = [bool(pattern.search(text)) for text in raw_feedback]
        numeric[f"{name}_seen"] = float(any(matches))
        numeric[f"steps_since_{name}"] = _last_distance(matches)
    return {
        "run_id": run["run_id"],
        "task_id": run["task_id"],
        "scaffold": run["scaffold"],
        "model": run["model"],
        "outcome": int(run["outcome"]),
        "prefix_step_count": step_count,
        "total_step_count": len(run["steps"]),
        "numeric": numeric,
        "task_text": task_text,
        "prefix_action_text": "\n".join(commands),
        "prefix_feedback_text": "\n".join(feedback),
        "last_action_text": commands[-1],
        "last_feedback_text": feedback[-1],
    }


def build_run_rows(run: dict[str, Any], task_text: str) -> list[dict[str, Any]]:
    """Build every prefix while sanitizing each native step only once."""
    steps = run["steps"]
    commands: list[str] = []
    feedback: list[str] = []
    raw_feedback: list[str] = []
    outcome_markers: list[int] = []
    for step in steps:
        command, command_markers = trace_study.sanitize_text(step["command"])
        analysis, analysis_markers = trace_study.sanitize_text(step["analysis"])
        observation, observation_markers = trace_study.sanitize_text(step["observation"])
        commands.append(command)
        feedback.append(observation)
        raw_feedback.append(step["observation"])
        outcome_markers.append(command_markers + analysis_markers + observation_markers)
    actions = [trace_study.canonical_action(command) for command in commands]
    activities = [trace_study.semantic_activity(action) for action in actions]
    base_errors = [bool(trace_study.ERROR_MARKER.search(text)) for text in raw_feedback]
    errors = [
        bool(trace_study.ERROR_MARKER.search(text) or TEST_FAIL.search(text))
        for text in raw_feedback
    ]
    edits = [activity == "edit" for activity in activities]
    tests = [activity == "test" for activity in activities]
    reads = [activity in {"read", "search"} for activity in activities]
    submits = [action in {"submit", "final", "finish"} for action in actions]
    test_failures = [bool(TEST_FAIL.search(text)) for text in raw_feedback]
    test_passes = [bool(TEST_PASS.search(text)) for text in raw_feedback]
    typed_errors = {
        name: [bool(pattern.search(text)) for text in raw_feedback]
        for name, pattern in ERROR_PATTERNS.items()
    }
    result: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    transition_counts: Counter[tuple[str, str]] = Counter()
    activity_counts: Counter[str] = Counter()
    state_outputs: dict[str, list[int]] = {state: [] for state in trace_study.ACTIVITY_STATES}
    prefix_actions = ""
    prefix_feedback = ""
    command_chars = analysis_chars = feedback_chars = marker_count = 0
    nonempty_count = error_count = immediate_repeats = two_cycles = 0
    error_then_change = error_then_repeat = 0
    for index, step in enumerate(steps):
        step_count = index + 1
        action = actions[index]
        activity = activities[index]
        action_counts[action] += 1
        activity_counts[activity] += 1
        state_outputs[activity].append(len(raw_feedback[index]))
        command_chars += len(step["command"])
        analysis_chars += len(step["analysis"])
        feedback_chars += len(step["observation"])
        marker_count += outcome_markers[index]
        nonempty_count += bool(step["observation"].strip())
        error_count += base_errors[index]
        if index:
            transition_counts[(activities[index - 1], activity)] += 1
            immediate_repeats += actions[index - 1] == action
            if errors[index - 1]:
                error_then_change += actions[index - 1] != action
                error_then_repeat += actions[index - 1] == action
        if index >= 2:
            two_cycles += actions[index - 2] == action and actions[index - 1] != action
        prefix_actions = (
            f"{prefix_actions}\n{commands[index]}" if prefix_actions else commands[index]
        )
        prefix_feedback = (
            f"{prefix_feedback}\n{feedback[index]}" if prefix_feedback else feedback[index]
        )
        midpoint = max(1, math.ceil(step_count / 2))
        early = activities[:midpoint]
        late = activities[midpoint:step_count]
        early_loops = sum(a == b for a, b in zip(early, early[1:], strict=False))
        late_loops = sum(a == b for a, b in zip(late, late[1:], strict=False))
        numeric = {
            "command_chars_per_step": command_chars / step_count,
            "analysis_chars_per_step": analysis_chars / step_count,
            "output_chars_per_step": feedback_chars / step_count,
            "nonempty_output_rate": nonempty_count / step_count,
            "error_output_rate": error_count / step_count,
            "outcome_marker_rate": marker_count / step_count,
            "distinct_action_rate": len(action_counts) / step_count,
            "immediate_repeat_rate": immediate_repeats / max(1, step_count - 1),
            "two_cycle_rate": two_cycles / max(1, step_count - 2),
            "max_action_share": max(action_counts.values()) / step_count,
            "inspection_rate": sum(a in trace_study.INSPECT_ACTIONS for a in actions[:step_count])
            / step_count,
            "edit_rate": sum(edits[:step_count]) / step_count,
            "verification_rate": sum(a in trace_study.VERIFY_ACTIONS for a in actions[:step_count])
            / step_count,
            "verification_after_edit": float(
                any(edits[:step_count])
                and any(
                    tests[position]
                    for position in range(step_count)
                    if position > edits.index(True)
                )
            ),
            "error_then_change_rate": error_then_change / max(1, sum(errors[:index])),
            "error_then_repeat_rate": error_then_repeat / max(1, sum(errors[:index])),
            "fsm_unique_state_rate": len(activity_counts) / step_count,
            "fsm_activity_entropy": trace_study.entropy(activities[:step_count]),
            "fsm_early_activity_entropy": trace_study.entropy(early),
            "fsm_late_activity_entropy": trace_study.entropy(late),
            "fsm_self_loop_rate": sum(a == b for a, b in transition_counts.elements())
            / max(1, step_count - 1),
            "fsm_self_loop_drift": late_loops / max(1, len(late) - 1)
            - early_loops / max(1, len(early) - 1),
            "fsm_transition_diversity_rate": len(transition_counts) / max(1, step_count - 1),
            "observed_steps": float(step_count),
            "action_count": float(sum(a != "none" for a in actions[:step_count])),
            "distinct_actions": float(len(action_counts)),
            "command_chars": float(command_chars),
            "feedback_chars": float(feedback_chars),
            "last_command_chars": float(len(commands[index])),
            "last_feedback_chars": float(len(feedback[index])),
            "first_edit_step": _first_position(edits[:step_count]),
            "first_test_step": _first_position(tests[:step_count]),
            "first_error_step": _first_position(errors[:step_count]),
            "first_read_step": _first_position(reads[:step_count]),
            "steps_since_edit": _last_distance(edits[:step_count]),
            "steps_since_test": _last_distance(tests[:step_count]),
            "steps_since_error": _last_distance(errors[:step_count]),
            "steps_since_read": _last_distance(reads[:step_count]),
            "read_to_edit_ratio": sum(reads[:step_count]) / max(1, sum(edits[:step_count])),
            "edit_to_test_ratio": sum(edits[:step_count]) / max(1, sum(tests[:step_count])),
            "feedback_chars_per_action": feedback_chars / step_count,
            "long_no_edit_streak": float(
                _streak(activities[:step_count], "read")
                + _streak(activities[:step_count], "search")
            ),
            "last_step_error": float(errors[index]),
            "last_step_test_failure": float(test_failures[index]),
            "last_step_test_pass": float(test_passes[index]),
            "error_seen": float(any(errors[:step_count])),
            "test_failure_seen": float(any(test_failures[:step_count])),
            "test_pass_seen": float(any(test_passes[:step_count])),
            "repeated_last_action": float(index > 0 and actions[index] == actions[index - 1]),
            "submit_without_test": float(any(submits[:step_count]) and not any(tests[:step_count])),
        }
        for state in trace_study.ACTIVITY_STATES:
            positions = [i for i, value in enumerate(activities[:step_count]) if value == state]
            outputs = state_outputs[state]
            numeric[f"fsm_visit_rate:{state}"] = len(positions) / step_count
            numeric[f"fsm_error_rate:{state}"] = (
                sum(base_errors[position] for position in positions) / len(positions)
                if positions
                else 0.0
            )
            numeric[f"fsm_mean_output_chars:{state}"] = (
                sum(outputs) / len(outputs) if outputs else 0.0
            )
            numeric[f"fsm_max_output_chars:{state}"] = float(max(outputs, default=0))
            numeric[f"fsm_terminal:{state}"] = float(activity == state)
        for name, matches in typed_errors.items():
            numeric[f"{name}_seen"] = float(any(matches[:step_count]))
            numeric[f"steps_since_{name}"] = _last_distance(matches[:step_count])
        result.append(
            {
                "run_id": run["run_id"],
                "task_id": run["task_id"],
                "scaffold": run["scaffold"],
                "model": run["model"],
                "outcome": int(run["outcome"]),
                "prefix_step_count": step_count,
                "total_step_count": len(steps),
                "numeric": numeric,
                "task_text": task_text,
                "prefix_action_text": prefix_actions,
                "prefix_feedback_text": prefix_feedback,
                "last_action_text": commands[index],
                "last_feedback_text": feedback[index],
            }
        )
    return result


def build_rows(
    source_root: Path,
    annotations: Path,
    tasks: Path,
) -> list[dict[str, Any]]:
    outcomes = trace_study.load_annotation_outcomes(annotations)
    task_text = _read_tasks(tasks)
    rows: list[dict[str, Any]] = []
    for run_dir in trace_study.discover_runs(source_root):
        run = trace_study.load_run(run_dir, outcomes)
        if run["outcome"] is None:
            continue
        rows.extend(build_run_rows(run, task_text.get(run["task_id"], "")))
    return rows


def _splitter(rows: list[dict[str, Any]], split: str):
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

    if split == "task":
        groups = [row["task_id"] for row in rows]
        return GroupKFold(n_splits=5).split(rows, groups=groups)
    if split not in {"model", "scaffold"}:
        raise ValueError(f"unsupported split: {split}")
    groups = [row[split] for row in rows]
    return LeaveOneGroupOut().split(rows, groups=groups)


def _validation_indices(
    rows: list[dict[str, Any]], train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import GroupShuffleSplit

    groups = np.asarray([rows[index]["task_id"] for index in train])
    labels = np.asarray([rows[index]["outcome"] for index in train])
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    fit_local, valid_local = next(inner.split(train, labels, groups))
    return train[fit_local], train[valid_local]


def _numeric_matrix(
    rows: list[dict[str, Any]], indices: np.ndarray, names: list[str]
) -> np.ndarray:
    return np.asarray(
        [[float(rows[index]["numeric"].get(name, 0.0)) for name in names] for index in indices],
        dtype=np.float32,
    )


def _text_matrices(
    rows: list[dict[str, Any]],
    fit: np.ndarray,
    valid: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    fit_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    names: list[str] = []
    dimensions = {
        "task_text": 32,
        "prefix_action_text": 64,
        "prefix_feedback_text": 64,
        "last_action_text": 32,
        "last_feedback_text": 32,
    }
    for field in TEXT_FIELDS:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_features=30_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        fit_sparse = vectorizer.fit_transform([rows[index][field] for index in fit])
        valid_sparse = vectorizer.transform([rows[index][field] for index in valid])
        test_sparse = vectorizer.transform([rows[index][field] for index in test])
        components = min(dimensions[field], fit_sparse.shape[1] - 1, fit_sparse.shape[0] - 1)
        if components < 2:
            continue
        reducer = TruncatedSVD(n_components=components, random_state=42)
        fit_parts.append(reducer.fit_transform(fit_sparse).astype(np.float32))
        valid_parts.append(reducer.transform(valid_sparse).astype(np.float32))
        test_parts.append(reducer.transform(test_sparse).astype(np.float32))
        names.extend(f"{field}:svd:{index}" for index in range(components))
    return (
        np.hstack(fit_parts) if fit_parts else np.empty((len(fit), 0), dtype=np.float32),
        np.hstack(valid_parts) if valid_parts else np.empty((len(valid), 0), dtype=np.float32),
        np.hstack(test_parts) if test_parts else np.empty((len(test), 0), dtype=np.float32),
        names,
    )


def _calibrate(raw_valid: np.ndarray, y_valid: np.ndarray, raw_test: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    clipped_valid = np.clip(raw_valid, 1e-6, 1 - 1e-6)
    clipped_test = np.clip(raw_test, 1e-6, 1 - 1e-6)
    valid_logits = np.log(clipped_valid / (1 - clipped_valid)).reshape(-1, 1)
    test_logits = np.log(clipped_test / (1 - clipped_test)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, max_iter=2000, random_state=42)
    calibrator.fit(valid_logits, y_valid)
    return calibrator.predict_proba(test_logits)[:, 1]


def _metrics(truth: list[int], probabilities: list[float]) -> dict[str, float]:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    return {
        "log_loss": float(log_loss(truth, probabilities, labels=[0, 1])),
        "brier": float(brier_score_loss(truth, probabilities)),
        "roc_auc": float(roc_auc_score(truth, probabilities)),
    }


def evaluate(rows: list[dict[str, Any]], split: str, landmark: int) -> dict[str, Any]:
    import lightgbm as lgb

    conditions = ("surface", "behavior", "behavior_text")
    surface_names = sorted(trace_study.SURFACE_FEATURES)
    behavior_names = sorted({name for row in rows for name in row["numeric"]})
    truth: list[int] = []
    predictions = {name: [] for name in ("prevalence", *conditions)}
    fold_summaries = []
    for fold, (train, test_all) in enumerate(_splitter(rows, split), start=1):
        test = np.asarray(
            [index for index in test_all if rows[index]["prefix_step_count"] == landmark],
            dtype=int,
        )
        if not len(test):
            continue
        fit, valid_all = _validation_indices(rows, np.asarray(train, dtype=int))
        valid = np.asarray(
            [index for index in valid_all if rows[index]["prefix_step_count"] == landmark],
            dtype=int,
        )
        if not len(valid):
            continue
        y_fit = np.asarray([rows[index]["outcome"] for index in fit], dtype=int)
        y_valid = np.asarray([rows[index]["outcome"] for index in valid], dtype=int)
        y_test = np.asarray([rows[index]["outcome"] for index in test], dtype=int)
        weights = np.asarray([1.0 / rows[index]["total_step_count"] for index in fit])
        prevalence = float(np.average(y_fit, weights=weights))
        truth.extend(y_test.tolist())
        predictions["prevalence"].extend([prevalence] * len(test))
        text_cache = None
        for condition in conditions:
            names = surface_names if condition == "surface" else behavior_names
            x_fit = _numeric_matrix(rows, fit, names)
            x_valid = _numeric_matrix(rows, valid, names)
            x_test = _numeric_matrix(rows, test, names)
            feature_names = list(names)
            if condition == "behavior_text":
                if text_cache is None:
                    text_cache = _text_matrices(rows, fit, valid, test)
                fit_text, valid_text, test_text, text_names = text_cache
                x_fit = np.hstack([x_fit, fit_text])
                x_valid = np.hstack([x_valid, valid_text])
                x_test = np.hstack([x_test, test_text])
                feature_names.extend(text_names)
            model = lgb.LGBMClassifier(
                objective="binary",
                learning_rate=0.03,
                num_leaves=31,
                max_depth=6,
                min_child_samples=200,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_alpha=0.5,
                reg_lambda=10.0,
                min_split_gain=0.01,
                n_estimators=2000,
                random_state=42,
                n_jobs=4,
                verbosity=-1,
            )
            model.fit(
                x_fit,
                y_fit,
                sample_weight=weights,
                eval_set=[(x_valid, y_valid)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            raw_valid = model.predict_proba(x_valid)[:, 1]
            raw_test = model.predict_proba(x_test)[:, 1]
            calibrated = _calibrate(raw_valid, y_valid, raw_test)
            predictions[condition].extend(calibrated.tolist())
            if condition == "behavior_text":
                importance = sorted(
                    zip(feature_names, model.feature_importances_, strict=True),
                    key=lambda item: item[1],
                    reverse=True,
                )[:10]
                fold_summaries.append(
                    {
                        "fold": fold,
                        "test_groups": sorted(
                            {
                                str(rows[index]["task_id" if split == "task" else split])
                                for index in test
                            }
                        ),
                        "test_count": len(test),
                        "best_iteration": int(model.best_iteration_),
                        "top_features": [[name, int(value)] for name, value in importance],
                    }
                )
    results = {name: _metrics(truth, values) for name, values in predictions.items()}
    baseline = results["prevalence"]["log_loss"]
    for name in conditions:
        results[name]["log_loss_reduction_vs_prevalence"] = baseline - results[name]["log_loss"]
    return {
        "split": split,
        "landmark_step": landmark,
        "test_record_count": len(truth),
        "conditions": {
            "prevalence": "training-fold weighted outcome rate",
            "surface": "EarlyEval LightGBM with the original Anarres surface measurements",
            "behavior": "EarlyEval LightGBM with richer observable process measurements",
            "behavior_text": "behavior plus fold-local TF-IDF and SVD text blocks",
        },
        "metrics": results,
        "folds": fold_summaries,
    }


def _support_text_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    """Fit an outcome-blind text representation for the within-task support test."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    parts: list[np.ndarray] = []
    names: list[str] = []
    for field in ("prefix_action_text", "prefix_feedback_text"):
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=30_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        sparse = vectorizer.fit_transform([row[field] for row in rows])
        components = min(64, sparse.shape[0] - 1, sparse.shape[1] - 1)
        if components < 2:
            continue
        reducer = TruncatedSVD(n_components=components, random_state=42)
        parts.append(reducer.fit_transform(sparse).astype(np.float32))
        names.extend(f"{field}:svd:{index}" for index in range(components))
    return np.hstack(parts), names


def evaluate_task_support(rows: list[dict[str, Any]], landmark: int) -> dict[str, Any]:
    """Measure within-task separability under the Precog-RM support protocol."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, normalize
    from sklearn.svm import SVC

    active = [row for row in rows if row["prefix_step_count"] == landmark]
    behavior_names = sorted({name for row in active for name in row["numeric"]})
    behavior = _numeric_matrix(active, np.arange(len(active)), behavior_names)
    text, text_names = _support_text_matrix(active)
    matrices = {
        "behavior": behavior,
        "behavior_text": np.hstack([behavior, text]),
    }
    task_indices: dict[str, list[int]] = {}
    for index, row in enumerate(active):
        task_indices.setdefault(str(row["task_id"]), []).append(index)
    results: dict[str, Any] = {}
    for condition, matrix in matrices.items():
        task_results = []
        for task_id, indices in sorted(task_indices.items()):
            labels = np.asarray([active[index]["outcome"] for index in indices], dtype=int)
            class_counts = np.bincount(labels, minlength=2)
            if min(class_counts) < 3:
                continue
            local = matrix[indices]
            folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            truth: list[int] = []
            rbf_scores: list[float] = []
            centroid_scores: list[float] = []
            for train, test in folds.split(local, labels):
                model = make_pipeline(
                    StandardScaler(),
                    SVC(C=1.0, kernel="rbf", gamma="scale"),
                )
                model.fit(local[train], labels[train])
                rbf_scores.extend(float(value) for value in model.decision_function(local[test]))
                train_scaled = normalize(local[train])
                test_scaled = normalize(local[test])
                fail = train_scaled[labels[train] == 0].mean(axis=0)
                success = train_scaled[labels[train] == 1].mean(axis=0)
                centroid_scores.extend((test_scaled @ (success - fail)).tolist())
                truth.extend(labels[test].tolist())
            task_results.append(
                {
                    "task_id": task_id,
                    "rollout_count": len(indices),
                    "failure_count": int(class_counts[0]),
                    "success_count": int(class_counts[1]),
                    "rbf_svm_roc_auc": float(roc_auc_score(truth, rbf_scores)),
                    "nearest_centroid_roc_auc": float(roc_auc_score(truth, centroid_scores)),
                }
            )
        results[condition] = {
            "eligible_task_count": len(task_results),
            "mean_rbf_svm_roc_auc": float(
                np.mean([row["rbf_svm_roc_auc"] for row in task_results])
            ),
            "mean_nearest_centroid_roc_auc": float(
                np.mean([row["nearest_centroid_roc_auc"] for row in task_results])
            ),
            "tasks": task_results,
        }
    return {
        "regime": "within_task_labeled_support",
        "landmark_step": landmark,
        "active_trajectory_count": len(active),
        "eligibility_rule": "at least three successful and three failed rollouts per task",
        "support_protocol": "stratified three-fold evaluation within each task",
        "representation_note": (
            "Text transforms are fitted without outcomes across active development prefixes. "
            "All outcome-dependent classifiers are fit inside each task fold."
        ),
        "text_feature_count": len(text_names),
        "conditions": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--split", choices=("task", "model", "scaffold"), default="task")
    parser.add_argument(
        "--regime",
        choices=("zero-shot", "task-support"),
        default="zero-shot",
    )
    parser.add_argument("--landmark-step", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = build_rows(args.source_root, args.annotations, args.tasks)
    evaluation = (
        evaluate(rows, args.split, args.landmark_step)
        if args.regime == "zero-shot"
        else evaluate_task_support(rows, args.landmark_step)
    )
    payload = {
        "schema_version": 1,
        "study_id": "agent_trace_prefix_outcome_predictor_v2",
        "evidence_tier": "exploratory_development",
        "training_example_rule": "all observed prefixes with equal total weight per trajectory",
        "row_count": len(rows),
        "trajectory_count": len({row["run_id"] for row in rows}),
        "regime_contract": (
            "The zero-shot regime withholds complete tasks. The task-support regime "
            "uses labeled attempts only inside each task and must not be interpreted "
            "as new-task transfer."
        ),
        **evaluation,
        "claim_boundary": (
            "The source, features, and model family were selected after outcomes were public. "
            "This result compares development baselines and is not prospective evidence."
        ),
    }
    trace_study.write_json(args.output, payload)


if __name__ == "__main__":
    main()
