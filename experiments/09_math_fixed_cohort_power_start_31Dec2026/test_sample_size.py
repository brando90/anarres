import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from sample_size import (
    ALPHA,
    COMPARATORS,
    COVERAGE,
    RANDOM,
    STRICT_ALPHA,
    attainable_bounds,
    binomial_masses,
    conditional_rejection,
    critical_wins,
    fixed_roster_bounds,
    marginal_rejection,
    plan,
)

SCRIPT = Path(__file__).with_name("sample_size.py")


class AttainabilityTests(unittest.TestCase):
    def test_holm_minima_match_simultaneously_attainable_witness(self):
        weights = dict(
            zip(
                COMPARATORS,
                [
                    [4, 8, 4, 12, 4, 8, 4, 4],
                    [4, 8, 4, 12, 4, 0, 4, 4],
                    [4, 8, 4, 12, 0, 0, 0, 0],
                    [9] * 8,
                    [4, 8, 4, 12, 4, 0, 0, 0],
                ],
                strict=True,
            )
        )
        counts = {name: sum(value > 0 for value in row) for name, row in weights.items()}
        result = attainable_bounds(8, counts)
        for name, row in weights.items():
            enumeration = sum(
                sum(sign * value for sign, value in zip(signs, row, strict=True)) >= sum(row)
                for signs in itertools.product((-1, 1), repeat=8)
            )
            self.assertEqual(result["comparisons"][name]["raw_minimum"], enumeration / 256)
        self.assertEqual(
            [result["comparisons"][name]["holm_minimum"] for name in COMPARATORS],
            [5 / 256, 6 / 256, 1 / 16, 5 / 256, 1 / 16],
        )
        self.assertFalse(result["feasible"])

    def test_perfect_disagreement_requires_seven_cohorts(self):
        for n, expected in [(4, False), (6, False), (7, True)]:
            with self.subTest(cohorts=n):
                bounds = attainable_bounds(n, dict.fromkeys(COMPARATORS, n))
                self.assertEqual(bounds["largest_holm_minimum"], 5 / 2**n)
                self.assertIs(bounds["feasible"], expected)

    def test_fixed_roster_retains_agreement_only_cohort(self):
        roster = ["synthetic-1", "synthetic-2"]
        receipt = {
            roster[0]: dict.fromkeys(COMPARATORS, True),
            roster[1]: {name: name == RANDOM for name in COMPARATORS},
        }
        result = fixed_roster_bounds(roster, receipt)
        self.assertEqual(result["cohort_ids"], roster)
        self.assertEqual(result["comparisons"][COVERAGE]["informative_ids"], roster[:1])
        self.assertEqual(result["comparisons"][RANDOM]["informative_ids"], roster)

    def test_fixed_roster_rejects_missing_extra_and_duplicate_cohorts(self):
        row = dict.fromkeys(COMPARATORS, True)
        for roster, receipt in [
            (["a", "b"], {"a": row}),
            (["a"], {"a": row, "b": row}),
            (["a", "a"], {"a": row}),
            ([""], {"": row}),
        ]:
            with self.subTest(roster=roster, keys=list(receipt)), self.assertRaises(ValueError):
                fixed_roster_bounds(roster, receipt)

    def test_fixed_roster_rejects_incomplete_or_invalid_comparator_flags(self):
        row = dict.fromkeys(COMPARATORS, True)
        for flags in [
            {name: True for name in COMPARATORS if name != COVERAGE},
            {**row, COVERAGE: 1},
            {**row, RANDOM: False},
        ]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                fixed_roster_bounds(["a"], {"a": flags})


class PowerTests(unittest.TestCase):
    def test_critical_wins_matches_exhaustive_signs_including_ties(self):
        for d in range(11):
            counts = [sum(bits) for bits in itertools.product((0, 1), repeat=d)]
            for level in (STRICT_ALPHA, ALPHA, Fraction(1, 16)):
                with self.subTest(d=d, level=level):
                    expected = next(
                        (
                            wins
                            for wins in range(d + 1)
                            if Fraction(sum(w >= wins for w in counts), len(counts)) <= level
                        ),
                        d + 1,
                    )
                    self.assertEqual(critical_wins(d, level), expected)

    def test_conditional_power_matches_exact_binomial_example(self):
        self.assertEqual(conditional_rejection(6, 0.75, STRICT_ALPHA), 0)
        self.assertAlmostEqual(conditional_rejection(5, 0.75, ALPHA), 0.75**5)
        self.assertAlmostEqual(conditional_rejection(7, 0.75, STRICT_ALPHA), 0.75**7)
        self.assertEqual(conditional_rejection(12, 0, ALPHA), 0)
        self.assertEqual(conditional_rejection(12, 1, ALPHA), 1)

    def test_preprobe_power_integrates_disagreement_and_inclusive_ties(self):
        # With n=7, only seven positive signs can reach 0.01. At 0.05,
        # the test can reject with five to seven informative cohorts, all positive.
        q, p = 0.5, 0.75
        strict, nominal = marginal_rejection(7, q, p)
        self.assertAlmostEqual(strict, (q * p) ** 7)
        self.assertAlmostEqual(
            nominal, 21 * (q * p) ** 5 * 0.5**2 + 7 * (q * p) ** 6 * 0.5 + (q * p) ** 7
        )

    def test_extreme_binomials_normalize(self):
        for p in (0, 1e-7, 0.01, 0.5, 0.99, 1 - 1e-7, 1):
            with self.subTest(p=p):
                pmf = binomial_masses(512, p)
                self.assertAlmostEqual(sum(pmf), 1.0)
                self.assertAlmostEqual(sum(k * mass for k, mass in enumerate(pmf)), 512 * p)

    def test_search_finds_first_n_passing_the_power_lower_bound(self):
        result = plan([], Fraction("0.10"), None)["hypothetical_design"]
        self.assertEqual(result["status"], "planning_target_met")
        self.assertEqual(result["cohorts"], 174)
        lo, hi = result["holm_all_reject_power_bounds"]
        self.assertAlmostEqual(lo, 0.8108278402206501)
        self.assertAlmostEqual(hi, 0.9890407667990834)
        self.assertLess(
            plan([], Fraction("0.10"), 173)["hypothetical_design"]["holm_all_reject_power_bounds"][
                0
            ],
            0.80,
        )

    def test_impossible_regret_reduction_and_exact_support_boundary(self):
        bad = plan([f"{COVERAGE}=0.25"], Fraction("0.10"), 100)["hypothetical_design"]
        self.assertEqual(bad["status"], "alternative_outside_model_support")
        self.assertAlmostEqual(bad["maximum_reduction_by_limiting_comparator"][COVERAGE], 1 / 12)
        edge = plan([f"{COVERAGE}=0.30"], Fraction("0.10"), 100)["hypothetical_design"]
        self.assertEqual(edge["marginal_power"][COVERAGE]["positive_given_disagreement"], 1)
        self.assertEqual(
            edge["floor_n_times_q_scenario"]["comparisons"][COVERAGE]["informative_cohorts"],
            30,
        )

    def test_capacity_bound_blocks_even_the_perfect_four_cohort_case(self):
        report = plan([], Fraction("0.10"), 4)
        self.assertEqual(report["unchanged_source_capacity"]["fresh_cohort_upper_bound"], 4)
        self.assertEqual(report["unchanged_source_capacity"]["status"], "infeasible")
        self.assertEqual(report["hypothetical_design"]["holm_all_reject_power_bounds"], [0, 0])
        self.assertEqual(
            report["hypothetical_design"]["best_case_attainable"]["largest_holm_minimum"],
            0.3125,
        )


class CommandTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_gate_returns_distinct_feasible_infeasible_and_invalid_statuses(self):
        with tempfile.TemporaryDirectory() as folder:
            roster_path = Path(folder, "roster.json")
            receipt_path = Path(folder, "receipt.json")
            for n, status in [(4, 1), (7, 0)]:
                with self.subTest(n=n):
                    roster = [f"synthetic-{i}" for i in range(n)]
                    receipt = {cid: dict.fromkeys(COMPARATORS, True) for cid in roster}
                    roster_path.write_text(json.dumps(roster))
                    receipt_path.write_text(json.dumps(receipt))
                    result = self.run_cli("gate", str(roster_path), str(receipt_path))
                    self.assertEqual(result.returncode, status, result.stderr)
                    self.assertEqual(json.loads(result.stdout)["cohort_ids"], roster)

            receipt_path.write_text('{"synthetic-0": {}, "synthetic-0": {}}')
            result = self.run_cli("gate", str(roster_path), str(receipt_path))
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate JSON key", result.stderr)

    def test_cli_gate_rejects_previous_cohorts(self):
        with tempfile.TemporaryDirectory() as folder:
            roster_path = Path(folder, "roster.json")
            receipt_path = Path(folder, "receipt.json")
            roster_path.write_text('["cohort_13"]')
            receipt_path.write_text(json.dumps({"cohort_13": dict.fromkeys(COMPARATORS, True)}))
            result = self.run_cli("gate", str(roster_path), str(receipt_path))
            self.assertEqual(result.returncode, 2)
            self.assertIn("exclude previously allocated cohorts", result.stderr)

    def test_cli_plan_rejects_invalid_or_repeated_disagreement_rates(self):
        for overrides in [
            [f"{COVERAGE}=nan"],
            [f"{COVERAGE}=1/0"],
            [f"{RANDOM}=0.5"],
            [f"{COVERAGE}=0.5", f"{COVERAGE}=0.75"],
            ["unknown=0.5"],
        ]:
            with self.subTest(overrides=overrides):
                args = [word for value in overrides for word in ("--disagreement-rate", value)]
                result = self.run_cli("plan", *args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)

    def test_cli_plan_rejects_invalid_effect_sizes(self):
        for value in ("nan", "1/0", "0", "1.1"):
            with self.subTest(value=value):
                result = self.run_cli("plan", "--regret-reduction", value)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
