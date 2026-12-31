"""Offline sample-size planning for the registered five-comparator math design."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from functools import cache
from pathlib import Path

COMPARATORS = (
    "baseline_closest_to_50pct",
    "heuristic_always_easiest",
    "heuristic_always_uniform",
    "random_uniform",
    "baseline_max_H",
)
RANDOM, COVERAGE = COMPARATORS[-2:]
ALPHA = Fraction(1, 20)
STRICT_ALPHA = ALPHA / len(COMPARATORS)
TARGET_POWER = 0.80
ACTIVE_MAGNITUDE = Fraction(1, 3)
MAX_N = 512

# Qualified counts and per-cohort allocation from the dated natural-math protocol.
# Wave 4 reproduced the first six cohorts and reserved eight additional cohorts.
QUALIFIED_MATH_L12_TRAIN = 1563
MATH_L12_PER_COHORT = 64 + 21
USED_COHORT_IDS = tuple(f"cohort_{i}" for i in range(14))
WAVE4_IDS = USED_COHORT_IDS[6:]
WAVE4_COVERAGE_ACTIVE = {"cohort_6", "cohort_7", "cohort_9", "cohort_13"}


def attainable_bounds(n: int, counts: dict[str, int]) -> dict:
    if type(n) is not int or not 1 <= n <= MAX_N:
        raise ValueError(f"cohort count must be an integer in [1, {MAX_N}]")
    if set(counts) != set(COMPARATORS) or any(
        type(d) is not int or not 0 <= d <= n for d in counts.values()
    ):
        raise ValueError("supply a valid informative-cohort count for every registered comparator")
    if counts[RANDOM] != n:
        raise ValueError("random expectation is distinct on every cohort")

    raw = {name: Fraction(1, 2 ** counts[name]) for name in COMPARATORS}
    adjusted = {}
    running = Fraction(0)
    for rank, name in enumerate(sorted(raw, key=raw.__getitem__)):
        running = min(Fraction(1), max(running, (len(raw) - rank) * raw[name]))
        adjusted[name] = running

    return {
        "cohorts": n,
        "comparisons": {
            name: {
                "informative_cohorts": counts[name],
                "raw_minimum": float(raw[name]),
                "holm_minimum": float(adjusted[name]),
            }
            for name in COMPARATORS
        },
        "largest_holm_minimum": float(running),
        "feasible": running <= ALPHA,
    }


def fixed_roster_bounds(roster: list[str], disagreements: dict[str, dict[str, bool]]) -> dict:
    if (
        not isinstance(roster, list)
        or not roster
        or any(not isinstance(cid, str) or not cid or cid != cid.strip() for cid in roster)
        or len(set(roster)) != len(roster)
    ):
        raise ValueError("the frozen roster must contain distinct, nonempty cohort IDs")
    if not isinstance(disagreements, dict) or set(roster) != set(disagreements):
        raise ValueError("the disagreement receipt must match the complete frozen roster")
    for cid, row in disagreements.items():
        if (
            not isinstance(row, dict)
            or set(row) != set(COMPARATORS)
            or any(type(flag) is not bool for flag in row.values())
            or not row[RANDOM]
        ):
            raise ValueError(f"{cid}: require all five boolean flags and random expectation true")

    counts = {name: sum(disagreements[cid][name] for cid in roster) for name in COMPARATORS}
    report = attainable_bounds(len(roster), counts)
    report["cohort_ids"] = roster
    for name in COMPARATORS:
        report["comparisons"][name]["informative_ids"] = [
            cid for cid in roster if disagreements[cid][name]
        ]
    return report


def wave4_receipt() -> dict:
    flags = {
        cid: {name: name != COVERAGE or cid in WAVE4_COVERAGE_ACTIVE for name in COMPARATORS}
        for cid in WAVE4_IDS
    }
    bounds = fixed_roster_bounds(list(WAVE4_IDS), flags)
    return {
        "evidence": "released 12-30-2026 Wave 4 probe disagreement receipt",
        "bounds": bounds,
        "all_reject_power": [0.0, 0.0],
    }


@cache
def critical_wins(d: int, threshold: Fraction) -> int:
    """Minimum wins passing the inclusive fair-binomial tail, or d + 1."""
    limit = ((1 << d) * threshold.numerator) // threshold.denominator
    mass, tail = 1, 0
    for wins in range(d, -1, -1):
        tail += mass
        if tail > limit:
            return wins + 1
        mass = mass * wins // (d - wins + 1)
    return 0


def binomial_masses(n: int, p: float) -> list[float]:
    if p == 0 or p == 1:
        masses = [0.0] * (n + 1)
        masses[n if p == 1 else 0] = 1.0
        return masses

    # Scale from a mode and normalize to avoid underflow at the endpoints.
    mode = min(n, int((n + 1) * p))
    odds = p / (1 - p)
    masses = [0.0] * (n + 1)
    masses[mode] = 1.0
    for k in range(mode, n):
        masses[k + 1] = masses[k] * (n - k) / (k + 1) * odds
    for k in range(mode, 0, -1):
        masses[k - 1] = masses[k] * k / (n - k + 1) / odds
    total = math.fsum(masses)
    return [mass / total for mass in masses]


@cache
def conditional_rejection(d: int, positive: float, threshold: Fraction) -> float:
    wins = critical_wins(d, threshold)
    return math.fsum(binomial_masses(d, positive)[wins:]) if wins <= d else 0.0


@cache
def marginal_rejection(n: int, rate: float, positive: float) -> tuple[float, float]:
    active = list(enumerate(binomial_masses(n, rate)))
    return tuple(
        min(
            1.0,
            math.fsum(
                mass * conditional_rejection(d, positive, level) for d, mass in active if mass
            ),
        )
        for level in (STRICT_ALPHA, ALPHA)
    )


def cohort_power(n: int, rates: dict[str, Fraction], positives: dict[str, float]) -> dict:
    plug_in_counts = {name: math.floor(n * rates[name]) for name in COMPARATORS}
    ideal = attainable_bounds(n, dict.fromkeys(COMPARATORS, n))
    count_scenario = attainable_bounds(n, plug_in_counts)
    chances = {}
    for name in COMPARATORS:
        rate, positive = float(rates[name]), positives[name]
        strict, nominal = marginal_rejection(n, rate, positive)
        chances[name] = {
            "disagreement_rate": rate,
            "positive_given_disagreement": positive,
            "raw_rejection_at_0.01": strict,
            "raw_rejection_at_0.05": nominal,
        }

    lower = max(0.0, 1 - math.fsum(1 - row["raw_rejection_at_0.01"] for row in chances.values()))
    upper = min(row["raw_rejection_at_0.05"] for row in chances.values())
    return {
        "cohorts": n,
        "best_case_attainable": ideal,
        "floor_n_times_q_scenario": count_scenario,
        "marginal_power": chances,
        "holm_all_reject_power_bounds": [lower, upper],
    }


def scenario(rates: dict[str, Fraction], delta: Fraction, n: int | None) -> dict:
    outside_support = {
        name: float(rate * ACTIVE_MAGNITUDE)
        for name, rate in rates.items()
        if delta > rate * ACTIVE_MAGNITUDE
    }
    if outside_support:
        return {
            "status": "alternative_outside_model_support",
            "reduction": float(delta),
            "disagreement_rates": {name: float(rate) for name, rate in rates.items()},
            "maximum_reduction_by_limiting_comparator": outside_support,
        }
    positives = {
        name: float((1 + delta / (rate * ACTIVE_MAGNITUDE)) / 2) for name, rate in rates.items()
    }
    if n is not None:
        return {"status": "fixed_n", **cohort_power(n, rates, positives)}

    for count in range(8, MAX_N + 1):
        report = cohort_power(count, rates, positives)
        if report["holm_all_reject_power_bounds"][0] >= TARGET_POWER:
            return {"status": "planning_target_met", **report}
    return {"status": "planning_target_unreached_in_search_range", **report}


def plan(overrides: list[str], delta: Fraction, n: int | None) -> dict:
    if not 0 < delta <= 1:
        raise ValueError("mean regret reduction must be in (0, 1]")
    if n is not None and not 1 <= n <= MAX_N:
        raise ValueError(f"cohort count must be in [1, {MAX_N}]")
    historical = wave4_receipt()
    rates = {
        name: Fraction(row["informative_cohorts"], len(WAVE4_IDS))
        for name, row in historical["bounds"]["comparisons"].items()
    }
    assigned = set()
    for override in overrides:
        name, sep, value = override.partition("=")
        if not sep or name not in COMPARATORS or name in assigned:
            raise ValueError(f"expected a unique registered COMPARATOR=RATE, got {override!r}")
        rate = Fraction(value)
        if not 0 <= rate <= 1 or (name == RANDOM and rate != 1):
            raise ValueError(f"{name}: disagreement rate must be in [0, 1], with random fixed at 1")
        rates[name] = rate
        assigned.add(name)

    total_cap = QUALIFIED_MATH_L12_TRAIN // MATH_L12_PER_COHORT
    fresh_cap = total_cap - len(USED_COHORT_IDS)
    design = scenario(rates, delta, n)
    cap_bounds = attainable_bounds(fresh_cap, dict.fromkeys(COMPARATORS, fresh_cap))
    return {
        "evidence": "synthetic planning and dated aggregate receipts",
        "mean_normalized_regret_reduction": float(delta),
        "absolute_contrast_given_disagreement": float(ACTIVE_MAGNITUDE),
        "target_all_reject_power": TARGET_POWER,
        "primary_familywise_alpha": float(ALPHA),
        "sample_size_search_range": [8, MAX_N],
        "wave4": historical,
        "unchanged_source_capacity": {
            "status": "infeasible",
            "qualified_math_l1_2_train": QUALIFIED_MATH_L12_TRAIN,
            "required_math_l1_2_train_per_cohort": MATH_L12_PER_COHORT,
            "previously_allocated_cohort_ids": USED_COHORT_IDS,
            "total_cohort_upper_bound": total_cap,
            "fresh_cohort_upper_bound": fresh_cap,
            "best_case_at_fresh_capacity": cap_bounds,
            "all_reject_power": [0.0, 0.0],
        },
        "hypothetical_design": design,
    }


def read_json(path: Path):
    def unique_object(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError(f"{path}: duplicate JSON key")
        return values

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planner = commands.add_parser("plan", help="calculate sample size and report source capacity")
    planner.add_argument("--regret-reduction", default="0.10")
    planner.add_argument("--cohorts", type=int, help="evaluate a specified N instead of searching")
    planner.add_argument(
        "--disagreement-rate", metavar="COMPARATOR=RATE", action="append", default=[]
    )
    commands.add_parser("receipt", help="reproduce the eight-cohort Wave 4 attainable bounds")
    gate = commands.add_parser(
        "gate", help="check the attainable bounds for an entire frozen roster"
    )
    gate.add_argument("roster", type=Path)
    gate.add_argument("disagreements", type=Path)

    args = parser.parse_args()
    exit_code = 0
    try:
        if args.command == "plan":
            report = plan(args.disagreement_rate, Fraction(args.regret_reduction), args.cohorts)
        elif args.command == "receipt":
            report = wave4_receipt()
        else:
            report = fixed_roster_bounds(read_json(args.roster), read_json(args.disagreements))
            if set(report["cohort_ids"]).intersection(USED_COHORT_IDS):
                raise ValueError("a prospective roster must exclude previously allocated cohorts")
            exit_code = 0 if report["feasible"] else 1
    except (OSError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))

    print(json.dumps(report, indent=2, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
