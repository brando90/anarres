#!/usr/bin/env python3
"""Inspect the claim-bearing mathematics release without rerunning training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "results" / "evidence_ledger.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_manifest() -> dict[str, str]:
    records: dict[str, str] = {}
    for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
        digest_value, relative = line.split("  ", 1)
        records[relative] = digest_value
    return records


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_paths(ledger: dict[str, Any]) -> set[str]:
    paths = {
        ledger["authoritative_record"]["integrity_audit"],
        "results/evidence_ledger.json",
        "scripts/inspect_release.py",
    }
    for claim in ledger["claims"]:
        paths.update(claim["artifacts"])
    return paths


def validate_ledger(ledger: dict[str, Any]) -> None:
    require(
        ledger.get("schema") == "mathematics-environment-utility-evidence-ledger-v1",
        "unexpected evidence-ledger schema",
    )
    require(len(ledger.get("claims", [])) == 5, "expected five scoped claims")
    claim_ids = [claim["claim_id"] for claim in ledger["claims"]]
    require(len(claim_ids) == len(set(claim_ids)), "claim ids must be unique")
    require(
        ledger["flagship_decision"]["evidence_tier"] == "prospective",
        "the 14B flagship decision must remain prospective",
    )
    require(
        ledger["authoritative_record"]["manifest"] == "MANIFEST.sha256",
        "unexpected authoritative manifest",
    )

    manifest = load_manifest()
    for relative in sorted(artifact_paths(ledger)):
        path = ROOT / relative
        require(path.is_file(), f"missing evidence artifact: {relative}")
        require(relative in manifest, f"artifact is absent from MANIFEST.sha256: {relative}")
        require(digest(path) == manifest[relative], f"artifact hash mismatch: {relative}")


def read_decisions() -> list[dict[str, Any]]:
    path = ROOT / "results" / "sensitivity" / "14b_decision_margin_audit.csv"
    decisions: list[dict[str, Any]] = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            predicted = row["rho_H_decision"]
            observed_best = row["observed_best"]
            observed = {cell: float(row[f"utility_{cell}_pp"]) for cell in ("HH", "HL", "LH", "LL")}
            regret = observed[observed_best] - observed[predicted]
            decisions.append(
                {
                    "budget_tokens": int(row["budget_tokens"]),
                    "predicted": predicted,
                    "observed_best": observed_best,
                    "regret_pp": regret,
                    "seed_winners": [row["seed9001_best"], row["seed9002_best"]],
                }
            )
    return decisions


def read_coordinates() -> list[dict[str, Any]]:
    path = ROOT / "results" / "sensitivity" / "prerl_coordinate_table.csv"
    with path.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["scale"] == "14b"]
    return [
        {
            "cell": row["cell"],
            "rho_per_million_tokens": float(row["rho"]),
            "effective_coverage": float(row["H"]),
            "probe_generated_action_tokens": int(float(row["probe_generated_tokens"])),
        }
        for row in rows
    ]


def read_uniform_transfer() -> list[dict[str, Any]]:
    path = ROOT / "results" / "independent_candidate" / "14b_uniform_candidate_stress_test.csv"
    with path.open() as handle:
        return [
            {
                "budget_tokens": int(row["budget_tokens"]),
                "forecast_utility_pp": float(row["uniform_forecast_utility_pp"]),
                "observed_utility_pp": float(row["uniform_observed_utility_pp"]),
                "uniform_minus_hl_pp": float(row["uniform_minus_HL_pp"]),
            }
            for row in csv.DictReader(handle)
        ]


def build_report() -> dict[str, Any]:
    ledger = load_json(LEDGER_PATH)
    validate_ledger(ledger)

    scores = load_json(ROOT / "results" / "prospective" / "summary_scores.json")
    fourteen_b = scores["fourteen_b"]
    expected = ledger["decision_evaluation"]
    require(fourteen_b["curve_rmse"] == expected["curve_rmse_pp"], "14B curve RMSE drifted")
    require(
        fourteen_b["pairwise_rank_accuracy_percent"] == expected["pairwise_rank_accuracy_percent"],
        "14B pairwise rank accuracy drifted",
    )
    require(
        fourteen_b["best_cell_wins"] == expected["best_candidate_decisions"],
        "14B best-candidate count drifted",
    )
    require(
        fourteen_b["cell_budget_coverage"] == expected["empirical_envelope_coverage"],
        "14B empirical-envelope coverage drifted",
    )

    decisions = read_decisions()
    mean_regret = sum(row["regret_pp"] for row in decisions) / len(decisions)
    require(
        round(mean_regret, 2) == expected["mean_allocation_regret_pp"],
        "14B mean allocation regret drifted",
    )

    coordinates = read_coordinates()
    require(len(coordinates) == 4, "expected four 14B candidate measurements")
    measurement_tokens = sum(row["probe_generated_action_tokens"] for row in coordinates)
    require(
        measurement_tokens == expected["stage_d_probe_generated_action_tokens"],
        "14B Stage-D token accounting drifted",
    )

    uniform_transfer = read_uniform_transfer()
    require(len(uniform_transfer) == 3, "expected three uniform-mixture budgets")
    require(
        all(
            row["forecast_utility_pp"] < 0 < row["observed_utility_pp"] for row in uniform_transfer
        ),
        "uniform-mixture transfer boundary changed",
    )

    return {
        "schema": "mathematics-environment-utility-release-report-v1",
        "study_id": ledger["study_id"],
        "title": ledger["title"],
        "decision_question": ledger["decision_question"],
        "decision": ledger["flagship_decision"],
        "prediction": {
            "curve_rmse_pp": fourteen_b["curve_rmse"],
            "pairwise_rank_accuracy_percent": fourteen_b["pairwise_rank_accuracy_percent"],
            "best_candidate_decisions": fourteen_b["best_cell_wins"],
            "mean_allocation_regret_pp": mean_regret,
            "empirical_envelope_coverage": fourteen_b["cell_budget_coverage"],
        },
        "candidate_measurements": coordinates,
        "measurement_cost": {
            "stage_d_probe_generated_action_tokens": measurement_tokens,
            "scope": expected["measurement_cost_scope"],
        },
        "budget_decisions": decisions,
        "composition_transfer": uniform_transfer,
        "claims": ledger["claims"],
        "scope": ledger["scope"],
    }


def human_report(report: dict[str, Any]) -> str:
    prediction = report["prediction"]
    lines = [
        report["title"],
        "=" * len(report["title"]),
        report["decision_question"],
        "",
        "Prospective 14B prediction",
        f"  Curve RMSE                 {prediction['curve_rmse_pp']:.2f} pp",
        f"  Pairwise rank accuracy     {prediction['pairwise_rank_accuracy_percent']:.1f}%",
        f"  Best-candidate decisions   {prediction['best_candidate_decisions']}",
        f"  Mean allocation regret     {prediction['mean_allocation_regret_pp']:.2f} pp",
        f"  Empirical envelope         {prediction['empirical_envelope_coverage']}",
        "",
        "Pre-RL candidate measurements",
        "  CELL    SIGNAL / 1M    COVERAGE    PROBE TOKENS",
    ]
    for row in report["candidate_measurements"]:
        lines.append(
            f"  {row['cell']:<4}    {row['rho_per_million_tokens']:>10.2f}"
            f"    {row['effective_coverage']:>8.3f}"
            f"    {row['probe_generated_action_tokens']:>12,}"
        )
    lines.extend(
        [
            f"  Total                              "
            f"{report['measurement_cost']['stage_d_probe_generated_action_tokens']:>12,}",
            "",
            "Allocation decisions",
            "  BUDGET       PREDICTED    OBSERVED    REGRET    SEED WINNERS",
        ]
    )
    for row in report["budget_decisions"]:
        seeds = "/".join(row["seed_winners"])
        lines.append(
            f"  {row['budget_tokens'] / 1_000_000:>4.0f}M"
            f"         {row['predicted']:^9}    {row['observed_best']:^8}"
            f"    {row['regret_pp']:>5.2f} pp    {seeds}"
        )
    lines.extend(["", "Claim boundary"])
    labels = {
        "supported_within_scope": "SUPPORTED",
        "not_established": "NOT ESTABLISHED",
        "failed_transfer": "FAILED TRANSFER",
        "accounting_boundary": "COST BOUNDARY",
    }
    for claim in report["claims"]:
        lines.append(f"  {labels[claim['status']]:<17} {claim['statement']}")
    lines.extend(
        [
            "",
            "The originating study remains authoritative. This report verifies and",
            "indexes released evidence; it does not refit the model or rerun training.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the verified report as JSON.")
    args = parser.parse_args()
    report = build_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(human_report(report))


if __name__ == "__main__":
    main()
