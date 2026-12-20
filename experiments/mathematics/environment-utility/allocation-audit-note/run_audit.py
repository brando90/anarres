#!/usr/bin/env python3
"""CPU-only sublinear prompt-group audit of the released 14B allocation rule."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

NOTE_ROOT = Path(__file__).resolve().parent
STUDY_ROOT = NOTE_ROOT.parent
RESULTS_PATH = NOTE_ROOT / "results" / "audit_summary.json"

CELLS = ("HH", "HL", "LH", "LL")
CELL_NAMES = (
    "high_mixed_high_adm",
    "high_mixed_low_adm",
    "low_mixed_high_adm",
    "low_mixed_low_adm",
)
BUDGETS = (8_000_000, 16_000_000, 24_000_000)
GROUP_SIZE = 8
PANEL_SIZE = 256
SEED = 20261214
DRAWS = 10_000
GRID = (16, 32, 48, 64, 128, 256)
REGRET_TOLERANCE_PP = 1.0
FORECAST_TOLERANCE = 1e-6


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def group_mass_and_tokens(rows: list[dict]) -> tuple[int, int]:
    """Return seven times leave-one-out admitted mass, plus generated tokens."""
    require(sorted(int(row["sample_index"]) for row in rows) == list(range(GROUP_SIZE)), "broken group")
    successes = sum(bool(row["math_correct"]) for row in rows)
    mass7 = 0
    tokens = 0
    for row in rows:
        tokens += int(row["num_tokens"])
        if not bool(row["truncated"]):
            mass7 += abs(GROUP_SIZE * int(bool(row["math_correct"])) - successes)
    require(tokens > 0, "group has no generated tokens")
    return mass7, tokens


def coordinates(groups: list[tuple[int, int]], sample_size: int) -> tuple[float, float] | None:
    chosen = groups[:sample_size]
    mass7 = sum(mass for mass, _ in chosen)
    mass7_sq = sum(mass * mass for mass, _ in chosen)
    tokens = sum(token_count for _, token_count in chosen)
    if mass7 <= 0 or tokens <= 0 or mass7_sq <= 0:
        return None
    rho = 1_000_000 * mass7 / (7 * tokens)
    coverage = (mass7 * mass7) / (sample_size * mass7_sq)
    return rho, coverage


def ranking_score(forecast: dict, rho: float, coverage: float) -> float:
    density = forecast["standardizers"]["log_joint_signal_density"]
    coverage_std = forecast["standardizers"]["signal_coverage"]
    coef_rho, coef_h = forecast["coefficients"][3:]
    z_rho = (math.log(rho) - density["mean"]) / density["sd"]
    z_h = (coverage - coverage_std["mean"]) / coverage_std["sd"]
    return coef_rho * z_rho + coef_h * z_h


def predicted_utilities(forecast: dict, rho: float, coverage: float) -> list[float]:
    intercept, scale_coef, budget_coef = forecast["coefficients"][:3]
    score = ranking_score(forecast, rho, coverage)
    utilities = []
    for budget in BUDGETS:
        factor = budget / (budget + forecast["budget_reference_tokens"])
        fraction = (
            intercept
            + scale_coef * forecast["x_scale_14b"]
            + factor * (budget_coef + score)
        )
        utilities.append(100 * fraction)
    return utilities


def choose_cell(forecast: dict, panels: list[list[tuple[int, int]]], sample_size: int) -> int:
    scores = []
    for groups in panels:
        coords = coordinates(groups, sample_size)
        scores.append(float("-inf") if coords is None else ranking_score(forecast, *coords))
    if all(score == float("-inf") for score in scores):
        return CELLS.index("HL")
    return max(range(len(CELLS)), key=lambda index: (scores[index], -index))


def allocation_regret(observed: list[list[float]], winner: int) -> list[float]:
    return [max(row) - row[winner] for row in observed]


def load_panels(study_root: Path = STUDY_ROOT) -> list[list[tuple[int, int]]]:
    panels = []
    seen: set[str] = set()
    for name in CELL_NAMES:
        payload = load_json(study_root / "data" / "prerl_measurements" / "14b" / f"{name}.json")
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in payload["detail"]:
            grouped[row["example_id"]].append(row)
        require(len(grouped) == PANEL_SIZE, f"{name}: expected {PANEL_SIZE} prompt groups")
        require(seen.isdisjoint(grouped), f"{name}: prompt groups overlap another 14B cell")
        seen.update(grouped)
        panels.append([group_mass_and_tokens(grouped[prompt_id]) for prompt_id in sorted(grouped)])
    return panels


def load_observed(study_root: Path = STUDY_ROOT) -> list[list[float]]:
    path = study_root / "results" / "sensitivity" / "14b_decision_margin_audit.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(tuple(int(row["budget_tokens"]) for row in rows) == BUDGETS, "budget grid drifted")
    return [[float(row[f"utility_{cell}_pp"]) for cell in CELLS] for row in rows]


def load_forecast(study_root: Path = STUDY_ROOT) -> dict:
    forecast = load_json(study_root / "results" / "prospective" / "14b_final_frozen_forecast.json")
    require(forecast["uses_14b_rl_or_heldout_evaluation"] is False, "forecast freeze drifted")
    require(forecast["model"] == "joint_signal_density_coverage", "unexpected predictor")
    return forecast


def evaluation_ids(study_root: Path = STUDY_ROOT) -> list[str]:
    ids = []
    for path in sorted((study_root / "data" / "heldout_eval").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                ids.append(row.get("example_id") or row.get("prompt_id"))
    return ids


def training_ids_14b(study_root: Path = STUDY_ROOT) -> set[str]:
    ids: set[str] = set()
    for name in CELL_NAMES:
        path = study_root / "data" / "training_cells" / f"14b_{name}_v4_256.jsonl"
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                ids.add(row.get("example_id") or row.get("prompt_id"))
    return ids


def verify_release(study_root: Path = STUDY_ROOT) -> dict:
    panels = load_panels(study_root)
    forecast = load_forecast(study_root)
    observed = load_observed(study_root)
    heldout = evaluation_ids(study_root)
    train = training_ids_14b(study_root)
    require(len(heldout) == len(set(heldout)) == 1000, "held-out panel drifted")
    require(train.isdisjoint(heldout), "14B training prompts overlap the evaluation panel")

    released = {}
    with (study_root / "results" / "sensitivity" / "prerl_coordinate_table.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["scale"] == "14b":
                released[row["cell"]] = row

    reconstructed = []
    max_rho_delta = 0.0
    max_h_delta = 0.0
    max_forecast_delta = 0.0
    for cell, groups in zip(CELLS, panels):
        coords = coordinates(groups, PANEL_SIZE)
        require(coords is not None, f"{cell}: full panel has zero signal")
        rho, coverage = coords
        tokens = sum(token_count for _, token_count in groups)
        ref = released[cell]
        max_rho_delta = max(max_rho_delta, abs(rho - float(ref["rho"])))
        max_h_delta = max(max_h_delta, abs(coverage - float(ref["H"])))
        require(tokens == int(float(ref["probe_generated_tokens"])), f"{cell}: token count drifted")
        predicted = predicted_utilities(forecast, rho, coverage)
        for budget, utility in zip(BUDGETS, predicted):
            expected = next(
                item["predicted_utility_pp"]
                for item in forecast["predictions"]
                if item["cell"] == cell and item["generated_action_tokens"] == budget
            )
            max_forecast_delta = max(max_forecast_delta, abs(utility - expected))
        reconstructed.append(
            {
                "cell": cell,
                "rho": rho,
                "H": coverage,
                "probe_generated_tokens": tokens,
            }
        )

    require(max_rho_delta < FORECAST_TOLERANCE, "reconstructed rho drifted from the release")
    require(max_h_delta < FORECAST_TOLERANCE, "reconstructed H drifted from the release")
    require(max_forecast_delta < FORECAST_TOLERANCE, "reconstructed forecast drifted from the release")

    winner = choose_cell(forecast, panels, PANEL_SIZE)
    regrets = allocation_regret(observed, winner)
    return {
        "heldout_prompts": len(heldout),
        "training_eval_overlap": 0,
        "full_panel_choice": CELLS[winner],
        "full_panel_regret_pp": regrets,
        "full_panel_mean_regret_pp": sum(regrets) / len(regrets),
        "max_rho_delta": max_rho_delta,
        "max_H_delta": max_h_delta,
        "max_forecast_delta_pp": max_forecast_delta,
        "candidate_measurements": reconstructed,
        "full_probe_generated_tokens": sum(item["probe_generated_tokens"] for item in reconstructed),
    }


def permute_panels(
    panels: list[list[tuple[int, int]]], rng: random.Random
) -> list[list[tuple[int, int]]]:
    shuffled = []
    for groups in panels:
        order = list(range(len(groups)))
        rng.shuffle(order)
        shuffled.append([groups[index] for index in order])
    return shuffled


def run_draws(
    panels: list[list[tuple[int, int]]],
    forecast: dict,
    observed: list[list[float]],
    *,
    draws: int = DRAWS,
    seed: int = SEED,
    grid: tuple[int, ...] = GRID,
) -> list[dict]:
    full_winner = choose_cell(forecast, panels, PANEL_SIZE)
    full_tokens = sum(token_count for groups in panels for _, token_count in groups)
    rng = random.Random(seed)
    totals = {
        sample_size: {
            "successes": 0,
            "matches_full_choice": 0,
            "mean_regret_sum": 0.0,
            "worst_regret_sum": 0.0,
            "token_sum": 0,
        }
        for sample_size in grid
    }
    for _ in range(draws):
        shuffled = permute_panels(panels, rng)
        for sample_size in grid:
            winner = choose_cell(forecast, shuffled, sample_size)
            regrets = allocation_regret(observed, winner)
            worst = max(regrets)
            sampled_tokens = sum(
                token_count for groups in shuffled for _, token_count in groups[:sample_size]
            )
            bucket = totals[sample_size]
            bucket["successes"] += int(worst <= REGRET_TOLERANCE_PP)
            bucket["matches_full_choice"] += int(winner == full_winner)
            bucket["mean_regret_sum"] += sum(regrets) / len(regrets)
            bucket["worst_regret_sum"] += worst
            bucket["token_sum"] += sampled_tokens

    rows = []
    for sample_size in grid:
        bucket = totals[sample_size]
        rows.append(
            {
                "groups_per_cell": sample_size,
                "panel_fraction": sample_size / PANEL_SIZE,
                "draws": draws,
                "successes_within_1pp": bucket["successes"],
                "success_rate": bucket["successes"] / draws,
                "matches_full_choice": bucket["matches_full_choice"],
                "mean_allocation_regret_pp": bucket["mean_regret_sum"] / draws,
                "mean_worst_budget_regret_pp": bucket["worst_regret_sum"] / draws,
                "mean_probe_token_fraction": (bucket["token_sum"] / draws) / full_tokens,
            }
        )
    return rows


def build_summary(
    study_root: Path = STUDY_ROOT,
    *,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict:
    release = verify_release(study_root)
    panels = load_panels(study_root)
    forecast = load_forecast(study_root)
    observed = load_observed(study_root)
    curve = run_draws(panels, forecast, observed, draws=draws, seed=seed)
    primary = next(row for row in curve if row["groups_per_cell"] == 48)
    return {
        "schema": "mathematics-allocation-audit-note-v1",
        "evidence_tier": "retrospective",
        "study_root": "experiments/mathematics/environment-utility",
        "seed": seed,
        "draws": draws,
        "regret_tolerance_pp": REGRET_TOLERANCE_PP,
        "sampling": "independent prompt-group permutations within each 14B cell, nested prefixes",
        "release_check": release,
        "curve": curve,
        "primary_48_of_256": primary,
        "external_reference": {
            "source": "brando90/sublinear-scalable-oversight experiment 06, 14 Dec 2026",
            "url": (
                "https://github.com/brando90/sublinear-scalable-oversight/blob/main/"
                "experiments/06_sublinear_audit_of_anarres_environment_utility_start_14Dec2026/results.md"
            ),
            "claim": (
                "Probing 48 of 256 prompt groups per environment kept allocation regret "
                "within 1 percentage point at all three budgets in 9,840 of 10,000 test draws."
            ),
            "successes": 9840,
            "draws": 10000,
            "success_rate": 0.984,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    summary = build_summary(draws=args.draws, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    primary = summary["primary_48_of_256"]
    print(f"wrote {args.output}")
    print(
        "full-panel choice "
        f"{summary['release_check']['full_panel_choice']} "
        f"mean regret {summary['release_check']['full_panel_mean_regret_pp']:.4f} pp"
    )
    print(
        f"48/256: {primary['successes_within_1pp']}/{primary['draws']} draws "
        f"({100 * primary['success_rate']:.2f}%) within {REGRET_TOLERANCE_PP:.0f} pp; "
        f"mean regret {primary['mean_allocation_regret_pp']:.4f} pp"
    )


if __name__ == "__main__":
    main()
