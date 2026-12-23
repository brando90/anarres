#!/usr/bin/env python3
"""Cross-source, cross-harness, and proper-score decoupling audit of released trace evidence."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVIDENCE_DIR = HERE.parent / "evidence"
RESULTS_DIR = HERE / "results"
PROTOCOL_PATH = HERE / "PROTOCOL.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(name: str) -> dict[str, Any]:
    return json.loads((EVIDENCE_DIR / name).read_text())


def audit_cross_source_decoupling(
    csb: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Quantify ROC-AUC vs proper-score (log loss / Brier) decoupling across all holdout axes."""
    splits = csb["binary"]["splits"]
    rows: list[dict[str, Any]] = []
    passing_axes = 0
    decoupled_axes = 0

    for axis, data in sorted(splits.items()):
        fm = data["fold_mean"]
        surf = data["surface"]
        full = data["surface_plus_structural_plus_abd_functional"]
        inc = data["incremental_value"]
        ci = inc["group_bootstrap_95_percent_abd_plus_structural_reduction_interval"]
        ll_gain_vs_surface = float(surf["log_loss"] - full["log_loss"])
        ll_gain_vs_fold_mean = float(fm["log_loss"] - full["log_loss"])
        auc_gain_vs_surface = float(full["roc_auc"] - surf["roc_auc"])
        brier_gain_vs_surface = float(surf["brier"] - full["brier"])
        strictly_improves_ll = bool(ci[0] > 0.0)
        decoupled = bool(auc_gain_vs_surface > 0.02 and ll_gain_vs_surface < 0.0)
        passing_axes += int(strictly_improves_ll)
        decoupled_axes += int(decoupled)
        rows.append(
            {
                "holdout_axis": axis,
                "record_count": int(full["record_count"]),
                "fold_mean_log_loss": float(fm["log_loss"]),
                "surface_log_loss": float(surf["log_loss"]),
                "full_behavior_log_loss": float(full["log_loss"]),
                "ll_reduction_over_surface": ll_gain_vs_surface,
                "ll_reduction_ci_95_lo": float(ci[0]),
                "ll_reduction_ci_95_hi": float(ci[1]),
                "ll_reduction_over_fold_mean": ll_gain_vs_fold_mean,
                "brier_reduction_over_surface": brier_gain_vs_surface,
                "surface_roc_auc": float(surf["roc_auc"]),
                "full_behavior_roc_auc": float(full["roc_auc"]),
                "roc_auc_gain_over_surface": auc_gain_vs_surface,
                "strictly_passes_ll_ci": strictly_improves_ll,
                "auc_up_but_logloss_worse_decoupled": decoupled,
            }
        )

    summary = {
        "record_count": int(csb["binary"]["record_count"]),
        "axes_evaluated": len(rows),
        "axes_strictly_passing_ll_ci": passing_axes,
        "axes_with_auc_logloss_decoupling": decoupled_axes,
        "cross_split_gate_passed": passing_axes >= 3,
    }
    return rows, summary


def audit_prefix_attrition(v2: dict[str, Any]) -> dict[str, Any]:
    """Quantify survivor attrition and new-task proper-score failure in Failure-as-a-Process."""
    nt = v2["new_task_prediction"]
    conds = nt["conditions"]
    base_ll = float(conds["training_fold_outcome_rate"]["log_loss"])
    learned_best_ll = min(
        float(conds[c]["log_loss"]) for c in ("surface", "behavior", "behavior_and_text")
    )
    ts = v2["task_supported_prediction"]
    first_n = int(ts[0]["active_trajectory_count"])
    last_n = int(ts[-1]["active_trajectory_count"])
    attrition_frac = float((first_n - last_n) / first_n) if first_n > 0 else 0.0
    return {
        "total_trajectories": int(v2["source"]["trajectory_count"]),
        "new_task_landmark_step": int(nt["landmark_step"]),
        "new_task_active_trajectories": int(nt["active_trajectory_count"]),
        "fold_rate_log_loss": base_ll,
        "best_learned_log_loss": learned_best_ll,
        "best_learned_ll_gain_over_rate": base_ll - learned_best_ll,
        "beats_fold_rate_on_proper_score": learned_best_ll < base_ll,
        "landmark_steps": [int(x["landmark_step"]) for x in ts],
        "active_counts": [int(x["active_trajectory_count"]) for x in ts],
        "survivor_attrition_4_to_16": attrition_frac,
        "task_supported_behavior_aucs": [float(x["behavior_mean_roc_auc"]) for x in ts],
        "monotonic_auc_with_steps": all(
            ts[i]["behavior_mean_roc_auc"] <= ts[i + 1]["behavior_mean_roc_auc"]
            for i in range(len(ts) - 1)
        ),
    }


def audit_environment_bridge(bridge: dict[str, Any]) -> dict[str, Any]:
    """Verify step-0 trace density and independent-decision count in the environment bridge."""
    cands = bridge["candidates"]
    total_records = sum(int(c["records"]) for c in cands)
    nonzero_loop = sum(
        int(
            round(
                float(c["additional_public_trace_measurements"]["loop_span_positive_fraction"])
                * int(c["records"])
            )
        )
        for c in cands
    )
    return {
        "independent_training_decisions": int(bridge["independent_training_decisions"]),
        "trained_candidates": int(bridge["trained_candidates"]),
        "step0_records": total_records,
        "step0_nonzero_loop_records": nonzero_loop,
        "step0_nonzero_loop_fraction": float(nonzero_loop / total_records)
        if total_records
        else 0.0,
        "qualified_for_surrogate": bool(bridge["incremental_trace_test"]["qualified"]),
        "environment_bridge_gate_passed": (
            int(bridge["independent_training_decisions"]) >= 2
            and (nonzero_loop / max(1, total_records)) >= 0.10
        ),
    }


def run_all() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    input_names = [
        "CROSS_SOURCE_BEHAVIOR_BASELINE.json",
        "CROSS_SOURCE_DEVELOPMENT_BASELINE.json",
        "DEVELOPMENT_LANDMARK_SWEEP.json",
        "DEVELOPMENT_PREFIX_SWEEP.json",
        "PREFIX_OUTCOME_PREDICTOR_V2.json",
        "ENVIRONMENT_BRIDGE_AUDIT.json",
    ]
    hashes = {name: sha256_file(EVIDENCE_DIR / name) for name in input_names}
    csb = load_json("CROSS_SOURCE_BEHAVIOR_BASELINE.json")
    v2 = load_json("PREFIX_OUTCOME_PREDICTOR_V2.json")
    bridge = load_json("ENVIRONMENT_BRIDGE_AUDIT.json")

    axis_rows, cs_summary = audit_cross_source_decoupling(csb)
    prefix_summary = audit_prefix_attrition(v2)
    bridge_summary = audit_environment_bridge(bridge)

    qualified = bool(
        cs_summary["cross_split_gate_passed"] and bridge_summary["environment_bridge_gate_passed"]
    )
    if qualified:
        verdict = (
            f"QUALIFIED FOR SURROGATE REVIEW: {cs_summary['axes_strictly_passing_ll_ci']}/"
            f"{cs_summary['axes_evaluated']} holdout axes pass log-loss CI and "
            f"{bridge_summary['independent_training_decisions']} independent decisions pass."
        )
    else:
        verdict = (
            "DO NOT ADD TRACE FEATURES TO THE CROSS-DOMAIN SURROGATE YET: "
            f"behavioral features pass the 95% log-loss CI on only "
            f"{cs_summary['axes_strictly_passing_ll_ci']}/{cs_summary['axes_evaluated']} "
            f"Wild-Trajectory holdout axes (with ROC-AUC vs log-loss divergence on "
            f"{cs_summary['axes_with_auc_logloss_decoupling']}/{cs_summary['axes_evaluated']} "
            f"axes); Failure-as-a-Process step-8 log loss is "
            f"{prefix_summary['best_learned_log_loss']:.4f} vs fold base rate "
            f"{prefix_summary['fold_rate_log_loss']:.4f}; and the public environment bridge has "
            f"{bridge_summary['independent_training_decisions']} training decision and "
            f"{bridge_summary['step0_nonzero_loop_records']}/{bridge_summary['step0_records']} "
            f"({100.0 * bridge_summary['step0_nonzero_loop_fraction']:.2f}%) nonzero loop spans."
        )

    summary = {
        "artifact": "anarres_trace_cross_source_prefix_audit_v1",
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "input_sha256": hashes,
        "cross_source_decoupling": cs_summary,
        "axis_table": axis_rows,
        "prefix_attrition_audit": prefix_summary,
        "environment_bridge_audit": bridge_summary,
        "overall_surrogate_advancement": {
            "qualified_for_surrogate_inclusion": qualified,
            "verdict": verdict,
        },
    }

    (RESULTS_DIR / "trace_cross_source_audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    with (RESULTS_DIR / "cross_source_axis_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(axis_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(axis_rows)
    return summary


if __name__ == "__main__":
    out = run_all()
    print(
        json.dumps(
            {
                "cross_source": out["cross_source_decoupling"],
                "prefix_attrition": out["prefix_attrition_audit"],
                "bridge": out["environment_bridge_audit"],
                "verdict": out["overall_surrogate_advancement"]["verdict"],
            },
            indent=2,
        )
    )
