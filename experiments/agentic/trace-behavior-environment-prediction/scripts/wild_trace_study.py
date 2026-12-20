#!/usr/bin/env python3
"""Export and score fixed-landmark prefixes from the qualified Wild-Trajectory panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualify_wild_trajectory import inspect_row, iter_parquet_rows  # noqa: E402

ERROR_MARKER = re.compile(
    r"(command not found|no such file|permission denied|traceback|error:|exception|timed? out)",
    re.IGNORECASE,
)
OUTCOME_MARKER = re.compile(
    r"\b(pass(?:ed|ing)?|fail(?:ed|ing|ure)?|success(?:ful)?|resolved|reward|verdict)\b",
    re.IGNORECASE,
)
ACTIVITIES = (
    "search",
    "read",
    "write",
    "test",
    "execute",
    "navigate",
    "communicate",
    "other",
)
SURFACE_FEATURES = (
    "message_chars_per_step",
    "reasoning_chars_per_step",
    "observation_chars_per_step",
    "tool_calls_per_step",
    "nonempty_observation_rate",
    "error_observation_rate",
    "outcome_marker_rate",
)
STRUCTURAL_FEATURES = (
    "distinct_activity_rate",
    "immediate_repeat_rate",
    "two_cycle_rate",
    "activity_entropy",
    "self_loop_rate",
    "transition_diversity_rate",
    "error_then_change_rate",
    "error_then_repeat_rate",
    "multi_tool_step_rate",
    "reasoning_step_rate",
    "message_step_rate",
    *tuple(f"activity_rate:{activity}" for activity in ACTIVITIES),
)
ABD_GROUPS = (
    "Grounding",
    "Retrieval",
    "Reasoning",
    "Planning",
    "Evaluate",
    "Deciding",
    "Executing",
    "Reflection",
    "Learning",
    "Memory",
)
ABD_FEATURES = (
    *tuple(f"abd_group_rate:{group}" for group in ABD_GROUPS),
    "abd_span_density",
    "abd_group_entropy",
    *tuple(f"abd_transition:{before}>{after}" for before in ABD_GROUPS for after in ABD_GROUPS),
    "abd_self_loop_rate",
    "abd_step_jaccard",
)


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def wild(value: dict[str, Any] | None) -> dict[str, Any]:
    return ((value or {}).get("extra") or {}).get("wild") or {}


def annotatable_agent_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for step in steps:
        if step.get("source") != "agent" or wild(step).get("is_demo"):
            continue
        if not (
            str(step.get("reasoning_content") or "").strip()
            or str(step.get("message") or "").strip()
            or step.get("tool_calls")
        ):
            continue
        result.append(step)
    return result


def observation_text(step: dict[str, Any]) -> tuple[str, bool]:
    parts = []
    flagged_error = False
    for result in (step.get("observation") or {}).get("results") or []:
        if not isinstance(result, dict) or wild(result).get("is_demo"):
            continue
        content = result.get("content") or ""
        parts.append(content if isinstance(content, str) else json.dumps(content, sort_keys=True))
        flagged_error = flagged_error or bool(wild(result).get("error"))
    text = "\n".join(parts)
    return text, flagged_error or bool(ERROR_MARKER.search(text))


def tool_activity(function_name: Any) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", str(function_name or "").lower()).strip("_")
    tokens = set(name.split("_"))
    if tokens & {"search", "query", "find", "grep", "lookup"}:
        return "search"
    if tokens & {"read", "get", "list", "inspect", "view", "fetch", "status"}:
        return "read"
    if tokens & {
        "write",
        "create",
        "update",
        "edit",
        "editor",
        "replace",
        "patch",
        "delete",
        "remove",
        "upload",
    }:
        return "write"
    if tokens & {"test", "tests", "check", "verify", "validate", "lint"}:
        return "test"
    if tokens & {"run", "execute", "exec", "terminal", "shell", "bash", "python", "command"}:
        return "execute"
    if tokens & {"browse", "browser", "navigate", "click", "scroll", "goto", "open"}:
        return "navigate"
    if tokens & {"send", "submit", "message", "reply", "email", "comment"}:
        return "communicate"
    return "other"


def entropy(values: list[str]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def prefix_features(steps: list[dict[str, Any]], landmark: int) -> dict[str, float]:
    prefix = annotatable_agent_steps(steps)[:landmark]
    if len(prefix) != landmark:
        raise ValueError("trajectory does not reach the requested landmark")

    messages = [str(step.get("message") or "") for step in prefix]
    reasoning = [str(step.get("reasoning_content") or "") for step in prefix]
    observations = [observation_text(step) for step in prefix]
    tool_calls = [step.get("tool_calls") or [] for step in prefix]
    activities = [
        tool_activity(call.get("function_name"))
        for calls in tool_calls
        for call in calls
        if isinstance(call, dict)
    ]
    if not activities:
        activities = ["other"]

    errors = [error for _, error in observations]
    step_activities = [
        tool_activity(calls[0].get("function_name"))
        if calls and isinstance(calls[0], dict)
        else "other"
        for calls in tool_calls
    ]
    transitions = list(zip(step_activities, step_activities[1:], strict=False))
    error_transitions = [
        (errors[index], step_activities[index], step_activities[index + 1])
        for index in range(landmark - 1)
    ]
    error_count = sum(error for error, _, _ in error_transitions)
    visible_text = "\n".join(messages + reasoning + [text for text, _ in observations])

    features = {
        "message_chars_per_step": sum(map(len, messages)) / landmark,
        "reasoning_chars_per_step": sum(map(len, reasoning)) / landmark,
        "observation_chars_per_step": sum(len(text) for text, _ in observations) / landmark,
        "tool_calls_per_step": sum(map(len, tool_calls)) / landmark,
        "nonempty_observation_rate": sum(bool(text.strip()) for text, _ in observations) / landmark,
        "error_observation_rate": sum(errors) / landmark,
        "outcome_marker_rate": len(OUTCOME_MARKER.findall(visible_text)) / landmark,
        "distinct_activity_rate": len(set(step_activities)) / landmark,
        "immediate_repeat_rate": sum(a == b for a, b in transitions) / max(1, len(transitions)),
        "two_cycle_rate": sum(
            step_activities[index] == step_activities[index - 2]
            and step_activities[index] != step_activities[index - 1]
            for index in range(2, landmark)
        )
        / max(1, landmark - 2),
        "activity_entropy": entropy(step_activities),
        "self_loop_rate": sum(a == b for a, b in transitions) / max(1, len(transitions)),
        "transition_diversity_rate": len(set(transitions)) / max(1, len(transitions)),
        "error_then_change_rate": sum(
            error and before != after for error, before, after in error_transitions
        )
        / max(1, error_count),
        "error_then_repeat_rate": sum(
            error and before == after for error, before, after in error_transitions
        )
        / max(1, error_count),
        "multi_tool_step_rate": sum(len(calls) > 1 for calls in tool_calls) / landmark,
        "reasoning_step_rate": sum(bool(text.strip()) for text in reasoning) / landmark,
        "message_step_rate": sum(bool(text.strip()) for text in messages) / landmark,
    }
    for activity in ACTIVITIES:
        features[f"activity_rate:{activity}"] = step_activities.count(activity) / landmark
    return features


def export_records(paths: list[Path], landmark: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seen_ids: set[str] = set()
    records = []
    accounting: Counter[str] = Counter()
    for row in iter_parquet_rows(paths):
        qualification = inspect_row(row, seen_ids)
        if qualification["exclusion_reason"]:
            accounting[f"excluded_{qualification['exclusion_reason']}"] += 1
            continue
        extra = json.loads(row["extra"])["wild"]
        steps = json.loads(row["steps"])
        agent_steps = annotatable_agent_steps(steps)
        if len(agent_steps) < landmark:
            accounting["ended_before_landmark"] += 1
            continue
        score = float(extra["outcome"]["score_norm"])
        task = extra["task"]
        record = {
            "schema_version": 1,
            "trajectory_id": row["trajectory_id"],
            "source": qualification["source"],
            "task_type": qualification["task_type"],
            "task_id": task.get("task_id") or task.get("id") or task.get("task_name"),
            "model": qualification["model"],
            "harness": qualification["harness"],
            "landmark_step": landmark,
            "outcome": score,
            "outcome_kind": "binary" if score in (0.0, 1.0) else "continuous",
            "features": prefix_features(steps, landmark),
        }
        record["prefix_digest"] = stable_digest(
            {
                "trajectory_id": record["trajectory_id"],
                "landmark_step": landmark,
                "features": record["features"],
            }
        )
        records.append(record)
        accounting[f"exported_{record['outcome_kind']}"] += 1
    return records, dict(sorted(accounting.items()))


def _splits(records: list[dict[str, Any]], group_field: str) -> Iterable[tuple[Any, Any]]:
    from sklearn.model_selection import LeaveOneGroupOut

    groups = [record[group_field] for record in records]
    yield from LeaveOneGroupOut().split([[0]] * len(records), groups=groups)


def _classification_metrics(truth: list[int], predictions: list[float]) -> dict[str, Any]:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    result = {
        "log_loss": float(log_loss(truth, predictions, labels=[0, 1])),
        "brier": float(brier_score_loss(truth, predictions)),
    }
    result["roc_auc"] = float(roc_auc_score(truth, predictions)) if len(set(truth)) == 2 else None
    return result


def _regression_metrics(truth: list[float], predictions: list[float]) -> dict[str, Any]:
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    correlation = spearmanr(truth, predictions).statistic
    return {
        "mean_squared_error": float(mean_squared_error(truth, predictions)),
        "mean_absolute_error": float(mean_absolute_error(truth, predictions)),
        "spearman": float(correlation) if not math.isnan(correlation) else None,
    }


def evaluate_condition(
    records: list[dict[str, Any]],
    group_field: str,
    feature_names: tuple[str, ...] | None,
    outcome_kind: str,
) -> tuple[list[float], list[float], list[str]]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    truth: list[float] = []
    predictions: list[float] = []
    groups: list[str] = []
    for train, test in _splits(records, group_field):
        train_y = [float(records[index]["outcome"]) for index in train]
        test_y = [float(records[index]["outcome"]) for index in test]
        if feature_names is None:
            fold_predictions = [sum(train_y) / len(train_y)] * len(test)
        else:
            train_x = [
                [float(records[index]["features"][name]) for name in feature_names]
                for index in train
            ]
            test_x = [
                [float(records[index]["features"][name]) for name in feature_names]
                for index in test
            ]
            if outcome_kind == "binary":
                if len(set(train_y)) < 2:
                    continue
                if any(name.startswith("abd_") for name in feature_names):
                    estimator = LogisticRegression(
                        C=0.1,
                        l1_ratio=1,
                        max_iter=2000,
                        random_state=0,
                        solver="liblinear",
                    )
                else:
                    estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=0)
                model = make_pipeline(StandardScaler(), estimator)
                model.fit(train_x, [int(value) for value in train_y])
                fold_predictions = model.predict_proba(test_x)[:, 1]
            else:
                model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                model.fit(train_x, train_y)
                fold_predictions = np.clip(model.predict(test_x), 0.0, 1.0)
        truth.extend(test_y)
        predictions.extend(float(value) for value in fold_predictions)
        groups.extend(str(records[index][group_field]) for index in test)
    return truth, predictions, groups


def bootstrap_reduction(
    truth: list[float],
    baseline: list[float],
    candidate: list[float],
    groups: list[str],
    outcome_kind: str,
    *,
    iterations: int = 1000,
    seed: int = 37,
) -> list[float]:
    import numpy as np
    from sklearn.metrics import log_loss, mean_squared_error

    unique = sorted(set(groups))
    by_group = {group: [i for i, value in enumerate(groups) if value == group] for group in unique}
    rng = np.random.default_rng(seed)
    reductions = []
    for _ in range(iterations):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = [index for group in sampled for index in by_group[str(group)]]
        sampled_truth = [truth[index] for index in indices]
        if outcome_kind == "binary" and len(set(sampled_truth)) < 2:
            continue
        metric = log_loss if outcome_kind == "binary" else mean_squared_error
        kwargs = {"labels": [0, 1]} if outcome_kind == "binary" else {}
        reductions.append(
            metric(sampled_truth, [baseline[index] for index in indices], **kwargs)
            - metric(sampled_truth, [candidate[index] for index in indices], **kwargs)
        )
    return [float(value) for value in np.quantile(reductions, [0.025, 0.975])]


def score_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    conditions = {
        "fold_mean": None,
        "surface": SURFACE_FEATURES,
        "surface_plus_structural": SURFACE_FEATURES + STRUCTURAL_FEATURES,
    }
    has_abd = bool(records) and all(name in records[0]["features"] for name in ABD_FEATURES)
    if has_abd:
        conditions["surface_plus_abd_functional"] = SURFACE_FEATURES + ABD_FEATURES
        conditions["surface_plus_structural_plus_abd_functional"] = (
            SURFACE_FEATURES + STRUCTURAL_FEATURES + ABD_FEATURES
        )
    result: dict[str, Any] = {}
    for outcome_kind in ("binary", "continuous"):
        subset = [record for record in records if record["outcome_kind"] == outcome_kind]
        outcome_result = {}
        for group_field in ("source", "task_type", "model", "harness"):
            if len({record[group_field] for record in subset}) < 2:
                continue
            condition_result = {}
            prediction_cache = {}
            truth_cache = None
            groups_cache = None
            for condition, features in conditions.items():
                truth, predictions, groups = evaluate_condition(
                    subset, group_field, features, outcome_kind
                )
                truth_cache, groups_cache = truth, groups
                prediction_cache[condition] = predictions
                metrics = (
                    _classification_metrics([int(value) for value in truth], predictions)
                    if outcome_kind == "binary"
                    else _regression_metrics(truth, predictions)
                )
                condition_result[condition] = {"record_count": len(truth), **metrics}
            condition_result["incremental_value"] = {
                "surface_reduction_over_fold_mean": (
                    condition_result["fold_mean"]["log_loss"]
                    - condition_result["surface"]["log_loss"]
                    if outcome_kind == "binary"
                    else condition_result["fold_mean"]["mean_squared_error"]
                    - condition_result["surface"]["mean_squared_error"]
                ),
                "structural_reduction_over_surface": (
                    condition_result["surface"]["log_loss"]
                    - condition_result["surface_plus_structural"]["log_loss"]
                    if outcome_kind == "binary"
                    else condition_result["surface"]["mean_squared_error"]
                    - condition_result["surface_plus_structural"]["mean_squared_error"]
                ),
                "group_bootstrap_95_percent_structural_reduction_interval": (
                    bootstrap_reduction(
                        truth_cache,
                        prediction_cache["surface"],
                        prediction_cache["surface_plus_structural"],
                        groups_cache,
                        outcome_kind,
                    )
                ),
            }
            if has_abd:
                metric_name = "log_loss" if outcome_kind == "binary" else "mean_squared_error"
                condition_result["incremental_value"].update(
                    {
                        "abd_reduction_over_surface": (
                            condition_result["surface"][metric_name]
                            - condition_result["surface_plus_abd_functional"][metric_name]
                        ),
                        "abd_plus_structural_reduction_over_surface": (
                            condition_result["surface"][metric_name]
                            - condition_result["surface_plus_structural_plus_abd_functional"][
                                metric_name
                            ]
                        ),
                        "group_bootstrap_95_percent_abd_reduction_interval": (
                            bootstrap_reduction(
                                truth_cache,
                                prediction_cache["surface"],
                                prediction_cache["surface_plus_abd_functional"],
                                groups_cache,
                                outcome_kind,
                            )
                        ),
                        "group_bootstrap_95_percent_abd_plus_structural_reduction_interval": (
                            bootstrap_reduction(
                                truth_cache,
                                prediction_cache["surface"],
                                prediction_cache["surface_plus_structural_plus_abd_functional"],
                                groups_cache,
                                outcome_kind,
                            )
                        ),
                    }
                )
            outcome_result[group_field] = condition_result
        result[outcome_kind] = {"record_count": len(subset), "splits": outcome_result}
    return result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export")
    export.add_argument("paths", nargs="+", type=Path)
    export.add_argument("--landmark-step", type=int, default=8)
    export.add_argument("--output", required=True, type=Path)
    export.add_argument("--receipt", required=True, type=Path)

    score = subparsers.add_parser("score")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "export":
        records, accounting = export_records(sorted(args.paths), args.landmark_step)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )
        write_json(
            args.receipt,
            {
                "schema_version": 1,
                "study_id": "agent_trace_behavior_environment_prediction_v1",
                "evidence_tier": "cross_source_prefix_export",
                "landmark_step": args.landmark_step,
                "record_count": len(records),
                "accounting": accounting,
                "record_digest": stable_digest(records),
                "claim_boundary": (
                    "This receipt establishes deterministic fixed-landmark extraction. It does "
                    "not establish outcome transfer or post-training effect prediction."
                ),
            },
        )
    else:
        records = [json.loads(line) for line in args.input.read_text().splitlines() if line]
        write_json(
            args.output,
            {
                "schema_version": 1,
                "study_id": "agent_trace_behavior_environment_prediction_v1",
                "evidence_tier": "exploratory_cross_source_development",
                "input_digest": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                "conditions": {
                    "surface": list(SURFACE_FEATURES),
                    "structural": list(STRUCTURAL_FEATURES),
                    "abd_functional": (
                        list(ABD_FEATURES)
                        if records and all(name in records[0]["features"] for name in ABD_FEATURES)
                        else []
                    ),
                },
                **score_records(records),
                "claim_boundary": (
                    "The source and representations were selected after outcomes were public. "
                    "The result tests transfer baselines and is not prospective evidence."
                ),
            },
        )


if __name__ == "__main__":
    main()
