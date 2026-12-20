#!/usr/bin/env python3
"""Prepare and score outcome-blind agent-trace prefixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any

OUTCOME_MARKER = re.compile(
    r"\b(pass(?:ed|ing)?|fail(?:ed|ing|ure)?|success(?:ful)?|resolved|reward|verdict)\b",
    re.IGNORECASE,
)
ERROR_MARKER = re.compile(
    r"(command not found|no such file|permission denied|traceback|error:|exception|timed? out)",
    re.IGNORECASE,
)
VERIFY_ACTIONS = {"cargo", "curl", "go", "make", "npm", "pytest", "python", "python3", "uv"}
EDIT_ACTIONS = {"apply_patch", "cat", "cp", "mv", "perl", "sed", "tee"}
INSPECT_ACTIONS = {"awk", "find", "git", "grep", "head", "ls", "rg", "tail", "wc"}
ACTIVITY_STATES = ("search", "read", "edit", "test", "execute", "network", "git", "other")

SURFACE_FEATURES = (
    "command_chars_per_step",
    "analysis_chars_per_step",
    "output_chars_per_step",
    "nonempty_output_rate",
    "error_output_rate",
    "outcome_marker_rate",
)

BEHAVIOR_FEATURES = (
    "distinct_action_rate",
    "immediate_repeat_rate",
    "two_cycle_rate",
    "max_action_share",
    "inspection_rate",
    "edit_rate",
    "verification_rate",
    "verification_after_edit",
    "error_then_change_rate",
    "error_then_repeat_rate",
)

FSM_FEATURES = (
    "fsm_unique_state_rate",
    "fsm_activity_entropy",
    "fsm_early_activity_entropy",
    "fsm_late_activity_entropy",
    "fsm_self_loop_rate",
    "fsm_self_loop_drift",
    "fsm_transition_diversity_rate",
    *tuple(f"fsm_visit_rate:{state}" for state in ACTIVITY_STATES),
    *tuple(f"fsm_error_rate:{state}" for state in ACTIVITY_STATES),
    *tuple(f"fsm_mean_output_chars:{state}" for state in ACTIVITY_STATES),
    *tuple(f"fsm_max_output_chars:{state}" for state in ACTIVITY_STATES),
    *tuple(f"fsm_terminal:{state}" for state in ACTIVITY_STATES),
)


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_action(command: str) -> str:
    """Return a low-cardinality action without preserving arguments or identities."""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.strip().split()
    if not tokens:
        return "none"
    while tokens and ("=" in tokens[0] or tokens[0] in {"env", "sudo", "time"}):
        tokens.pop(0)
    if not tokens:
        return "none"
    action = Path(tokens[0]).name.lower()
    if action in {"bash", "sh", "zsh"} and len(tokens) > 1:
        action = f"shell:{Path(tokens[1]).name.lower()}"
    return action[:64]


def semantic_activity(action: str) -> str:
    """Map a command token to a fixed, source-independent activity alphabet."""
    if action in {"find", "grep", "rg"}:
        return "search"
    if action in {"awk", "cat", "head", "less", "ls", "tail", "wc"}:
        return "read"
    if action in EDIT_ACTIONS:
        return "edit"
    if action in {"cargo", "go", "make", "npm", "pytest"}:
        return "test"
    if action in {"bash", "python", "python3", "sh", "zsh"} or action.startswith("shell:"):
        return "execute"
    if action in {"curl", "wget"}:
        return "network"
    if action == "git":
        return "git"
    return "other"


def entropy(values: list[str]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def sanitize_text(text: str) -> tuple[str, int]:
    markers = len(OUTCOME_MARKER.findall(text))
    return OUTCOME_MARKER.sub("[OUTCOME]", text), markers


def _step_number(path: Path) -> int:
    match = re.search(r"step_(\d+)\.jsonl$", path.name)
    if not match:
        raise ValueError(f"invalid step filename: {path.name}")
    return int(match.group(1))


def load_annotation_outcomes(path: Path | None) -> dict[str, bool]:
    if path is None:
        return {}
    records = json.loads(path.read_text(encoding="utf-8"))
    return {str(record["case_id"]): "t_commit" not in record for record in records}


def load_run(run_dir: Path, annotation_outcomes: dict[str, bool] | None = None) -> dict[str, Any]:
    summary_path = run_dir / "summary.md"
    summary = summary_path.read_text(encoding="utf-8")
    outcome_match = re.search(r"\*\*is_resolved:\*\*\s*(True|False|None)", summary)
    if outcome_match is None:
        raise ValueError(f"missing outcome in {summary_path}")
    paths = sorted(run_dir.glob("step_*.jsonl"), key=_step_number)
    steps = []
    for path in paths:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        if len(lines) != 1:
            raise ValueError(f"expected one JSON record in {path}")
        record = json.loads(lines[0])
        steps.append(
            {
                "step_index": int(record["step_index"]),
                "command": str(record.get("command") or ""),
                "analysis": str(record.get("agent_analysis") or ""),
                "observation": str(record.get("terminal_result") or ""),
            }
        )
    if not steps:
        raise ValueError(f"empty trajectory: {run_dir}")
    task_id, scaffold, model = run_dir.parts[-3:]
    run_id = f"{task_id}__{scaffold}__{model}"
    outcome = None if outcome_match.group(1) == "None" else outcome_match.group(1) == "True"
    if outcome is None and annotation_outcomes is not None:
        outcome = annotation_outcomes.get(run_id)
    return {
        "run_id": run_id,
        "task_id": task_id,
        "scaffold": scaffold,
        "model": model,
        "outcome": outcome,
        "steps": steps,
    }


def prefix_record(
    run: dict[str, Any], fraction: float, *, exact_step_count: int | None = None
) -> dict[str, Any]:
    if not 0 < fraction <= 1:
        raise ValueError("prefix fraction must be in (0, 1]")
    count = (
        exact_step_count
        if exact_step_count is not None
        else max(1, math.ceil(len(run["steps"]) * fraction))
    )
    prefix = run["steps"][:count]
    actions = [canonical_action(step["command"]) for step in prefix]
    activities = [semantic_activity(action) for action in actions]
    errors = [bool(ERROR_MARKER.search(step["observation"])) for step in prefix]
    outcome_markers = 0
    sanitized = []
    for step in prefix:
        command, command_markers = sanitize_text(step["command"])
        analysis, analysis_markers = sanitize_text(step["analysis"])
        observation, observation_markers = sanitize_text(step["observation"])
        outcome_markers += command_markers + analysis_markers + observation_markers
        sanitized.append(
            {
                "step_index": step["step_index"],
                "action": canonical_action(command),
                "analysis": analysis,
                "observation": observation,
            }
        )

    action_counts = Counter(actions)
    immediate_repeats = sum(a == b for a, b in zip(actions, actions[1:], strict=False))
    two_cycles = sum(
        actions[index] == actions[index - 2] and actions[index] != actions[index - 1]
        for index in range(2, len(actions))
    )
    error_transitions = [(errors[i], actions[i], actions[i + 1]) for i in range(len(prefix) - 1)]
    error_count = sum(item[0] for item in error_transitions)
    error_then_change = sum(error and before != after for error, before, after in error_transitions)
    error_then_repeat = sum(error and before == after for error, before, after in error_transitions)
    edit_positions = [i for i, action in enumerate(actions) if action in EDIT_ACTIONS]
    verification_after_edit = any(
        any(action in VERIFY_ACTIONS for action in actions[position + 1 :])
        for position in edit_positions
    )

    midpoint = max(1, math.ceil(len(activities) / 2))
    early_activities = activities[:midpoint]
    late_activities = activities[midpoint:]
    early_self_loops = sum(
        a == b for a, b in zip(early_activities, early_activities[1:], strict=False)
    )
    late_self_loops = sum(
        a == b for a, b in zip(late_activities, late_activities[1:], strict=False)
    )
    transitions = list(zip(activities, activities[1:], strict=False))

    size = len(prefix)
    features = {
        "prefix_fraction": fraction,
        "step_count": size,
        "command_chars_per_step": sum(len(step["command"]) for step in prefix) / size,
        "analysis_chars_per_step": sum(len(step["analysis"]) for step in prefix) / size,
        "output_chars_per_step": sum(len(step["observation"]) for step in prefix) / size,
        "nonempty_output_rate": sum(bool(step["observation"].strip()) for step in prefix) / size,
        "error_output_rate": sum(errors) / size,
        "outcome_marker_rate": outcome_markers / size,
        "distinct_action_rate": len(action_counts) / size,
        "immediate_repeat_rate": immediate_repeats / max(1, size - 1),
        "two_cycle_rate": two_cycles / max(1, size - 2),
        "max_action_share": max(action_counts.values()) / size,
        "inspection_rate": sum(action in INSPECT_ACTIONS for action in actions) / size,
        "edit_rate": sum(action in EDIT_ACTIONS for action in actions) / size,
        "verification_rate": sum(action in VERIFY_ACTIONS for action in actions) / size,
        "verification_after_edit": float(verification_after_edit),
        "error_then_change_rate": error_then_change / max(1, error_count),
        "error_then_repeat_rate": error_then_repeat / max(1, error_count),
        "fsm_unique_state_rate": len(set(activities)) / size,
        "fsm_activity_entropy": entropy(activities),
        "fsm_early_activity_entropy": entropy(early_activities),
        "fsm_late_activity_entropy": entropy(late_activities),
        "fsm_self_loop_rate": sum(a == b for a, b in transitions) / max(1, len(transitions)),
        "fsm_self_loop_drift": (
            late_self_loops / max(1, len(late_activities) - 1)
            - early_self_loops / max(1, len(early_activities) - 1)
        ),
        "fsm_transition_diversity_rate": len(set(transitions)) / max(1, len(transitions)),
    }
    for state in ACTIVITY_STATES:
        positions = [index for index, activity in enumerate(activities) if activity == state]
        outputs = [len(prefix[index]["observation"]) for index in positions]
        features[f"fsm_visit_rate:{state}"] = len(positions) / size
        features[f"fsm_error_rate:{state}"] = (
            sum(errors[index] for index in positions) / len(positions) if positions else 0.0
        )
        features[f"fsm_mean_output_chars:{state}"] = sum(outputs) / len(outputs) if outputs else 0.0
        features[f"fsm_max_output_chars:{state}"] = max(outputs, default=0)
        features[f"fsm_terminal:{state}"] = float(activities[-1] == state)
    return {
        "schema_version": 1,
        "run_id": run["run_id"],
        "task_id": run["task_id"],
        "scaffold": run["scaffold"],
        "model": run["model"],
        "outcome": run["outcome"],
        "prefix_step_count": size,
        "total_step_count": len(run["steps"]),
        "features": features,
        "sanitized_prefix_digest": stable_digest(sanitized),
    }


def landmark_record(run: dict[str, Any], step: int) -> dict[str, Any] | None:
    """Build a prefix available at a fixed live-execution landmark.

    Runs that ended before the landmark are not at risk at that time and are
    excluded rather than padded with post-termination information.
    """
    if step < 1:
        raise ValueError("landmark step must be positive")
    if len(run["steps"]) < step:
        return None
    record = prefix_record(run, step / len(run["steps"]), exact_step_count=step)
    record["landmark_step"] = step
    record["sampling_rule"] = "fixed_observed_step"
    record["features"].pop("prefix_fraction", None)
    record["features"].pop("step_count", None)
    return record


def discover_runs(source_root: Path) -> list[Path]:
    return sorted(path.parent for path in source_root.glob("*/*/*/summary.md"))


def build_records(
    source_root: Path,
    fraction: float | None,
    annotation_outcomes: dict[str, bool] | None = None,
    landmark_step: int | None = None,
) -> list[dict[str, Any]]:
    if (fraction is None) == (landmark_step is None):
        raise ValueError("choose exactly one of fraction or landmark_step")
    records = []
    for run_dir in discover_runs(source_root):
        run = load_run(run_dir, annotation_outcomes)
        if run["outcome"] is not None:
            record = (
                landmark_record(run, landmark_step)
                if landmark_step is not None
                else prefix_record(run, fraction)
            )
            if record is not None:
                records.append(record)
    return records


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def qualify_command(args: argparse.Namespace) -> None:
    annotation_outcomes = load_annotation_outcomes(args.annotations)
    source_runs = [
        load_run(run_dir, annotation_outcomes) for run_dir in discover_runs(args.source_root)
    ]
    records = build_records(
        args.source_root,
        None,
        annotation_outcomes,
        landmark_step=args.landmark_step,
    )
    source_accounting = None
    if args.source_accounting:
        audit = json.loads(args.source_accounting.read_text(encoding="utf-8"))
        accounting = audit["trajectory_accounting"]
        source_accounting = {
            "declared_grid_count": accounting["grid"],
            "present_count": accounting["leaves_present"],
            "missing_count": accounting["n_missing"],
            "excluded_without_outcome_count": accounting["n_excluded"],
            "analyzed_count": accounting["analyzed"],
            "analyzed_native_outcome_missing_count": len(
                accounting["analyzed_with_inconsistent_is_resolved"]
            ),
            "accounting_matches_release": bool(accounting["equals_paper_75"]),
            "infrastructure_failure_status": (
                "not_identifiable_from_released_summaries; excluded records have missing "
                "outcomes but no uniform abnormal-termination field"
            ),
        }
    payload = {
        "schema_version": 1,
        "study_id": "agent_trace_behavior_environment_prediction_v1",
        "evidence_tier": "source_qualification",
        "source_id": "failure_as_a_process_cli_trajectories",
        "source_revision": args.source_revision,
        "sampling_rule": "fixed_observed_step",
        "landmark_step": args.landmark_step,
        "source_run_count": len(source_runs),
        "source_accounting": source_accounting,
        "scored_run_count": len(records),
        "ended_before_landmark_count": sum(
            run["outcome"] is not None and len(run["steps"]) < args.landmark_step
            for run in source_runs
        ),
        "unscored_run_count": sum(run["outcome"] is None for run in source_runs),
        "task_count": len({record["task_id"] for record in records}),
        "scaffolds": sorted({record["scaffold"] for record in records}),
        "models": sorted({record["model"] for record in records}),
        "successful_runs": sum(record["outcome"] for record in records),
        "failed_runs": sum(not record["outcome"] for record in records),
        "prefix_step_count": sum(record["prefix_step_count"] for record in records),
        "full_step_count": sum(record["total_step_count"] for record in records),
        "record_set_digest": stable_digest(
            [
                {
                    "run_id": record["run_id"],
                    "prefix_step_count": record["prefix_step_count"],
                    "sanitized_prefix_digest": record["sanitized_prefix_digest"],
                }
                for record in records
            ]
        ),
        "claim_boundary": (
            "This receipt qualifies a public development source and deterministic prefix "
            "representation. It is not a trace-prediction or environment-selection result."
        ),
    }
    write_json(args.output, payload)


def export_command(args: argparse.Namespace) -> None:
    annotation_outcomes = load_annotation_outcomes(args.annotations)
    records = build_records(
        args.source_root,
        None,
        annotation_outcomes,
        landmark_step=args.landmark_step,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _metric_summary(y_true: list[int], probabilities: list[float]) -> dict[str, float]:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    bins = [[] for _ in range(10)]
    for truth, probability in zip(y_true, probabilities, strict=True):
        bins[min(9, int(probability * 10))].append((truth, probability))
    calibration_error = sum(
        len(items)
        / len(y_true)
        * abs(
            sum(truth for truth, _ in items) / len(items)
            - sum(probability for _, probability in items) / len(items)
        )
        for items in bins
        if items
    )
    return {
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "expected_calibration_error_10_bin": float(calibration_error),
    }


def _fit_predict(
    records: list[dict[str, Any]],
    feature_names: tuple[str, ...],
    split: str,
    estimator: str = "l2",
) -> tuple[list[int], list[float], list[str]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = [[float(record["features"][name]) for name in feature_names] for record in records]
    y = [int(record["outcome"]) for record in records]
    if split == "task":
        groups = [record["task_id"] for record in records]
        iterator = GroupKFold(n_splits=5).split(x, y, groups)
    elif split == "scaffold":
        groups = [record["scaffold"] for record in records]
        iterator = LeaveOneGroupOut().split(x, y, groups)
    elif split == "model":
        groups = [record["model"] for record in records]
        iterator = LeaveOneGroupOut().split(x, y, groups)
    else:
        raise ValueError(f"unsupported split: {split}")

    truth: list[int] = []
    probabilities: list[float] = []
    task_ids: list[str] = []
    for train, test in iterator:
        train_y = [y[index] for index in train]
        if len(set(train_y)) < 2:
            continue
        if estimator in {"l1", "l1_balanced"}:
            classifier = LogisticRegression(
                C=0.1,
                class_weight="balanced" if estimator == "l1_balanced" else None,
                l1_ratio=1,
                max_iter=2000,
                random_state=0,
                solver="liblinear",
            )
        elif estimator == "l2":
            classifier = LogisticRegression(C=1.0, max_iter=2000)
        else:
            raise ValueError(f"unsupported estimator: {estimator}")
        model = make_pipeline(StandardScaler(), classifier)
        model.fit([x[index] for index in train], train_y)
        fold_probabilities = model.predict_proba([x[index] for index in test])[:, 1]
        truth.extend(y[index] for index in test)
        probabilities.extend(float(value) for value in fold_probabilities)
        task_ids.extend(records[index]["task_id"] for index in test)
    return truth, probabilities, task_ids


def _prevalence_predict(
    records: list[dict[str, Any]], split: str
) -> tuple[list[int], list[float], list[str]]:
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

    y = [int(record["outcome"]) for record in records]
    if split == "task":
        groups = [record["task_id"] for record in records]
        iterator = GroupKFold(n_splits=5).split([[0]] * len(records), y, groups)
    elif split == "scaffold":
        groups = [record["scaffold"] for record in records]
        iterator = LeaveOneGroupOut().split([[0]] * len(records), y, groups)
    elif split == "model":
        groups = [record["model"] for record in records]
        iterator = LeaveOneGroupOut().split([[0]] * len(records), y, groups)
    else:
        raise ValueError(f"unsupported split: {split}")

    truth: list[int] = []
    probabilities: list[float] = []
    task_ids: list[str] = []
    for train, test in iterator:
        prevalence = sum(y[index] for index in train) / len(train)
        truth.extend(y[index] for index in test)
        probabilities.extend(prevalence for _ in test)
        task_ids.extend(records[index]["task_id"] for index in test)
    return truth, probabilities, task_ids


def _task_bootstrap_interval(
    truth: list[int],
    baseline_probabilities: list[float],
    candidate_probabilities: list[float],
    task_ids: list[str],
    *,
    seed: int = 19,
    iterations: int = 1000,
) -> list[float]:
    import numpy as np
    from sklearn.metrics import log_loss

    tasks = sorted(set(task_ids))
    by_task = {task: [i for i, value in enumerate(task_ids) if value == task] for task in tasks}
    rng = np.random.default_rng(seed)
    reductions = []
    for _ in range(iterations):
        sampled = rng.choice(tasks, size=len(tasks), replace=True)
        indices = [index for task in sampled for index in by_task[str(task)]]
        sampled_truth = [truth[index] for index in indices]
        if len(set(sampled_truth)) < 2:
            continue
        reductions.append(
            log_loss(
                sampled_truth,
                [baseline_probabilities[index] for index in indices],
                labels=[0, 1],
            )
            - log_loss(
                sampled_truth,
                [candidate_probabilities[index] for index in indices],
                labels=[0, 1],
            )
        )
    return [float(value) for value in np.quantile(reductions, [0.025, 0.975])]


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    conditions = {
        "surface": SURFACE_FEATURES,
        "structural_behavior": BEHAVIOR_FEATURES,
        "surface_plus_structural_behavior": SURFACE_FEATURES + BEHAVIOR_FEATURES,
        "fsm_reimplementation": FSM_FEATURES,
        "surface_plus_fsm_reimplementation": SURFACE_FEATURES + FSM_FEATURES,
        "surface_plus_fsm_l1": SURFACE_FEATURES + FSM_FEATURES,
    }
    results: dict[str, Any] = {}
    for split in ("task", "scaffold", "model"):
        split_results = {}
        predictions = {}
        truth, probabilities, task_ids = _prevalence_predict(records, split)
        predictions["prevalence"] = probabilities
        split_results["prevalence"] = {
            "record_count": len(truth),
            **_metric_summary(truth, probabilities),
        }
        for condition, features in conditions.items():
            if "fsm_reimplementation" in condition:
                estimator = "l1_balanced"
            elif condition == "surface_plus_fsm_l1":
                estimator = "l1"
            else:
                estimator = "l2"
            truth, probabilities, task_ids = _fit_predict(
                records,
                features,
                split,
                estimator=estimator,
            )
            predictions[condition] = probabilities
            split_results[condition] = {
                "record_count": len(truth),
                **_metric_summary(truth, probabilities),
            }
        surface = split_results["surface"]
        behavior = split_results["surface_plus_structural_behavior"]
        fsm_paper_classifier = split_results["surface_plus_fsm_reimplementation"]
        fsm = split_results["surface_plus_fsm_l1"]
        split_results["incremental_value"] = {
            "log_loss_reduction": surface["log_loss"] - behavior["log_loss"],
            "brier_reduction": surface["brier"] - behavior["brier"],
            "roc_auc_increase": behavior["roc_auc"] - surface["roc_auc"],
            "task_cluster_bootstrap_95_percent_log_loss_reduction_interval": (
                _task_bootstrap_interval(
                    truth,
                    predictions["surface"],
                    predictions["surface_plus_structural_behavior"],
                    task_ids,
                )
            ),
        }
        split_results["fsm_incremental_value"] = {
            "log_loss_reduction": surface["log_loss"] - fsm["log_loss"],
            "brier_reduction": surface["brier"] - fsm["brier"],
            "roc_auc_increase": fsm["roc_auc"] - surface["roc_auc"],
            "task_cluster_bootstrap_95_percent_log_loss_reduction_interval": (
                _task_bootstrap_interval(
                    truth,
                    predictions["surface"],
                    predictions["surface_plus_fsm_l1"],
                    task_ids,
                )
            ),
        }
        split_results["fsm_paper_classifier_incremental_value"] = {
            "log_loss_reduction": surface["log_loss"] - fsm_paper_classifier["log_loss"],
            "brier_reduction": surface["brier"] - fsm_paper_classifier["brier"],
            "roc_auc_increase": fsm_paper_classifier["roc_auc"] - surface["roc_auc"],
        }
        results[split] = split_results
    return {
        "conditions": {name: list(features) for name, features in conditions.items()},
        "estimators": {
            "prevalence": "training_fold_prevalence",
            "surface": "standardized_l2_logistic_regression_c_1",
            "structural_behavior": "standardized_l2_logistic_regression_c_1",
            "surface_plus_structural_behavior": "standardized_l2_logistic_regression_c_1",
            "fsm_reimplementation": (
                "standardized_l1_logistic_regression_c_0.1_class_weight_balanced"
            ),
            "surface_plus_fsm_reimplementation": (
                "standardized_l1_logistic_regression_c_0.1_class_weight_balanced"
            ),
            "surface_plus_fsm_l1": "standardized_l1_logistic_regression_c_0.1",
        },
        "splits": results,
    }


def score_command(args: argparse.Namespace) -> None:
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    evaluation = evaluate_records(records)
    write_json(
        args.output,
        {
            "schema_version": 1,
            "study_id": "agent_trace_behavior_environment_prediction_v1",
            "evidence_tier": "exploratory_development",
            "input_digest": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            **evaluation,
            "claim_boundary": (
                "The source and feature families were selected after outcomes were public. "
                "These results qualify baselines and cannot support a prospective claim."
            ),
        },
    )


def sweep_command(args: argparse.Namespace) -> None:
    annotation_outcomes = load_annotation_outcomes(args.annotations)
    results = {}
    for fraction in args.prefix_fractions:
        records = build_records(args.source_root, fraction, annotation_outcomes)
        results[f"{fraction:.2f}"] = {
            "record_count": len(records),
            "record_digest": stable_digest(records),
            **evaluate_records(records),
        }
    write_json(
        args.output,
        {
            "schema_version": 1,
            "study_id": "agent_trace_behavior_environment_prediction_v1",
            "evidence_tier": "exploratory_development",
            "source_revision": args.source_revision,
            "prefixes": results,
            "claim_boundary": (
                "The source, prefix schedule, and feature families were selected after outcomes "
                "were public. This sweep qualifies baselines and cannot support a prospective "
                "claim."
            ),
        },
    )


def landmark_sweep_command(args: argparse.Namespace) -> None:
    annotation_outcomes = load_annotation_outcomes(args.annotations)
    results = {}
    for step in args.landmark_steps:
        records = build_records(
            args.source_root,
            None,
            annotation_outcomes,
            landmark_step=step,
        )
        results[str(step)] = {
            "record_count": len(records),
            "ended_before_landmark_count": len(discover_runs(args.source_root)) - len(records),
            "record_digest": stable_digest(records),
            **evaluate_records(records),
        }
    write_json(
        args.output,
        {
            "schema_version": 1,
            "study_id": "agent_trace_behavior_environment_prediction_v1",
            "evidence_tier": "exploratory_development",
            "source_revision": args.source_revision,
            "sampling_rule": "fixed_observed_step_landmark",
            "landmarks": results,
            "claim_boundary": (
                "The source, landmarks, and feature families were selected after outcomes were "
                "public. This sweep qualifies baselines and cannot support a prospective claim."
            ),
        },
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command", required=True)

    qualify = subparsers.add_parser("qualify", help="audit a released trajectory source")
    qualify.add_argument("--source-root", type=Path, required=True)
    qualify.add_argument("--source-revision", required=True)
    qualify.add_argument("--annotations", type=Path)
    qualify.add_argument("--source-accounting", type=Path)
    qualify.add_argument("--landmark-step", type=int, default=8)
    qualify.add_argument("--output", type=Path, required=True)
    qualify.set_defaults(handler=qualify_command)

    export = subparsers.add_parser("export", help="export outcome-blind prefix features")
    export.add_argument("--source-root", type=Path, required=True)
    export.add_argument("--landmark-step", type=int, default=8)
    export.add_argument("--annotations", type=Path)
    export.add_argument("--output", type=Path, required=True)
    export.set_defaults(handler=export_command)

    score = subparsers.add_parser("score", help="score incremental structural behavior value")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(handler=score_command)

    sweep = subparsers.add_parser("sweep", help="score the frozen prefix schedule")
    sweep.add_argument("--source-root", type=Path, required=True)
    sweep.add_argument("--annotations", type=Path)
    sweep.add_argument("--source-revision", required=True)
    sweep.add_argument("--prefix-fractions", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.25])
    sweep.add_argument("--output", type=Path, required=True)
    sweep.set_defaults(handler=sweep_command)

    landmark_sweep = subparsers.add_parser(
        "landmark-sweep", help="score fixed live-execution landmarks"
    )
    landmark_sweep.add_argument("--source-root", type=Path, required=True)
    landmark_sweep.add_argument("--annotations", type=Path)
    landmark_sweep.add_argument("--source-revision", required=True)
    landmark_sweep.add_argument("--landmark-steps", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    landmark_sweep.add_argument("--output", type=Path, required=True)
    landmark_sweep.set_defaults(handler=landmark_sweep_command)
    return root


def main() -> None:
    args = parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
