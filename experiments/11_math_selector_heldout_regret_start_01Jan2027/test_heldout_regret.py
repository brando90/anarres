"""Regression checks for the split replay and paired regret estimands."""

import unittest
from fractions import Fraction
from importlib import import_module
from unittest.mock import patch

study = import_module("experiments.11_math_selector_heldout_regret_start_01Jan2027.heldout_regret")


def make_half(densities, coverage_quarters, tokens):
    scores = tuple(
        (Fraction(density), Fraction(coverage, 4))
        for density, coverage in zip(densities, coverage_quarters, strict=True)
    )
    picks = (densities.index(max(densities)), coverage_quarters.index(max(coverage_quarters)))
    return study.Half(scores, picks, tokens)


class RegretTests(unittest.TestCase):
    def setUp(self):
        self.left = make_half((10, 5, 2, 7), (1, 4, 2, 3), 42)
        self.right = make_half((1, 9, 3, 3), (2, 1, 4, 3), 58)

    def test_direction_uses_selection_picks_and_evaluation_oracles(self):
        self.assertEqual(
            study.directed_regrets(self.left.picks, self.right),
            ((8, 0, 5), (50, 75, Fraction(75, 2))),
        )
        self.assertEqual(
            study.directed_regrets(self.right.picks, self.left),
            ((5, 8, 4), (0, 50, Fraction(75, 2))),
        )

    def test_cohort_means_include_both_directions(self):
        totals = study.CohortTotals()
        totals.record(self.left, self.right)
        self.assertEqual(
            totals.mean_regrets(),
            {
                "density": {"density": 6.5, "coverage": 4.0, "uniform": 4.5},
                "effective_coverage": {"density": 25.0, "coverage": 62.5, "uniform": 37.5},
            },
        )
        self.assertEqual((totals.pairs, totals.tokens, totals.absolute_token_gap), (1, 100, 16))
        self.assertEqual((totals.density_agreement, totals.coverage_agreement), (0, 0))
        self.assertEqual(totals.selector_disagreement, 2)

    def test_equal_scores_give_zero_regret_and_use_first_pick(self):
        candidate = ((4, 16),) * 16
        partition = (tuple(range(8)), tuple(range(8, 16)))
        evaluation = study.Half.from_groups((candidate,) * 4, (partition,) * 4, 1)
        self.assertEqual(evaluation.picks, (0, 0))
        self.assertEqual(study.directed_regrets((2, 3), evaluation), ((0, 0, 0), (0, 0, 0)))

    def test_zero_mass_oracles_give_zero_regret(self):
        evaluation = make_half((0,) * 4, (0,) * 4, 65)
        self.assertEqual(
            study.directed_regrets(self.left.picks, evaluation), ((0, 0, 0), (0, 0, 0))
        )

    def test_uniform_is_the_exact_mean_of_four_candidate_regrets(self):
        regret = [
            study.directed_regrets((i, i), self.right) for i in range(len(study.replay.CANDIDATES))
        ]
        for metric in range(len(study.METRICS)):
            self.assertEqual(sum(row[metric][0] for row in regret) / 4, regret[0][metric][2])


class ReplayTests(unittest.TestCase):
    def test_partitions_match_prior_replay_across_cohorts_models_and_draws(self):
        question = ((1, 1), (1, 1), (1, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1))
        panel = ((question,) * 16,) * 4
        cohorts = ((panel, panel, panel), (panel, panel, panel))
        with patch.object(
            study.replay, "candidate_halves", wraps=study.replay.candidate_halves
        ) as reference:
            study.replay.measure(cohorts, 2, study.replay.SPLIT_SEED)
        schedule = list(study.question_partitions(2, 2, study.replay.SPLIT_SEED))
        self.assertEqual([cohort for cohort, _ in schedule], [0, 1, 0, 1])
        expected = [
            partition for _, partitions in schedule for _ in range(3) for partition in partitions
        ]
        self.assertEqual([call.args[2] for call in reference.call_args_list], expected)

    def test_measure_scores_all_models_in_each_cohort(self):
        active = ((1, 1), (0, 2)) * 4
        inactive = ((1, 1),) * 8
        panel = ((active,) * 16, (inactive,) * 16, (active,) * 16, (inactive,) * 16)
        cohorts = ((panel, panel, panel), (panel, panel, panel))
        totals = study.measure(cohorts, 3, study.replay.SPLIT_SEED)
        for cohort in totals:
            self.assertEqual(cohort.pairs, 9)
            self.assertEqual(cohort.mean_regrets()["effective_coverage"]["uniform"], 50.0)


class InferenceTests(unittest.TestCase):
    def test_bootstrap_preserves_paired_cohort_differences_for_all_contrasts(self):
        means = {
            name: {
                metric: {"density": value, "coverage": value + 1, "uniform": value + 5}
                for metric in study.METRICS
            }
            for name, value in (("cohort_a", 3.0), ("cohort_b", 9.0))
        }
        estimates = study.describe(means, [(0, 0), (0, 1), (1, 1)])
        for metric in study.METRICS:
            results = estimates[metric]
            self.assertEqual(results["policies"]["density"]["ci95"], [3.15, 8.85])
            for contrast, expected in (
                ("density_minus_coverage", -1.0),
                ("density_minus_uniform", -5.0),
                ("coverage_minus_uniform", -4.0),
            ):
                self.assertEqual(
                    results["contrasts"][contrast],
                    {"mean": expected, "ci95": [expected, expected]},
                )

    def test_dominance_requires_strict_density_gain_and_no_coverage_increase(self):
        self.assertEqual(study.decision([-2, -1], [-1, 0]), "density_dominant")
        self.assertEqual(study.decision([-2, 0], [-1, 0]), "dominance_not_established")
        self.assertEqual(study.decision([-2, -1], [-1, 1]), "dominance_not_established")
        self.assertEqual(study.decision([-2, -1], [0, 1]), "dominance_not_established")

    def test_tradeoff_requires_two_intervals_clear_of_zero(self):
        self.assertEqual(study.decision([-2, -1], [1, 2]), "trade_off")
        self.assertEqual(study.decision([-2, 0], [1, 2]), "dominance_not_established")


if __name__ == "__main__":
    unittest.main()
