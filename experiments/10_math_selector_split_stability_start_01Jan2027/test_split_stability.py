"""Deterministic checks using synthetic scored probes."""

import random
import unittest
from fractions import Fraction

import split_stability as study


def panel_document():
    model = next(iter(study.MODELS))
    cohort = study.COHORTS[0]
    return {
        "model": model,
        "cohort": cohort,
        "revision": study.MODELS[model],
        "manifest": study.MANIFEST_SHA256,
        "batch": 128,
        "environments": {
            name: {
                "seed": 20261290 + index,
                "items": [
                    [f"synthetic-{index}-{question}", "01001101", [3] * 8] for question in range(16)
                ],
            }
            for index, name in enumerate(study.CANDIDATES)
        },
    }


def parse(document):
    return study.parse_panel(document, next(iter(study.MODELS)), study.COHORTS[0])


class PanelTests(unittest.TestCase):
    def test_reads_scored_attempt_pairs_in_frozen_order(self):
        panel, ids = parse(panel_document())
        self.assertEqual(len(panel), 4)
        self.assertEqual(len(panel[0]), 16)
        self.assertEqual(len(panel[0][0]), 8)
        self.assertEqual(panel[0][0][0], (0, 3))
        self.assertEqual(panel[0][0][1], (1, 3))
        self.assertEqual(ids[-1][-1], "synthetic-3-15")

    def test_rejects_wrong_revision_and_candidate_roster(self):
        for field, value in (("revision", "unfrozen"), ("environments", {})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "provenance"):
                parse({**panel_document(), field: value})

    def test_rejects_wrong_generation_seed(self):
        document = panel_document()
        document["environments"][study.CANDIDATES[0]]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "seed mismatch"):
            parse(document)

    def test_rejects_incomplete_candidates(self):
        document = panel_document()
        document["environments"][study.CANDIDATES[0]]["items"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete candidate"):
            parse(document)

    def test_rejects_invalid_attempt_records(self):
        examples = (
            ("0100110", [3] * 8),
            ("0100110x", [3] * 8),
            ("01001101", [3] * 7),
            ("01001101", [3] * 7 + [0]),
            ("01001101", [3] * 7 + [385]),
            ("01001101", [3] * 7 + [True]),
        )
        for bits, tokens in examples:
            with self.subTest(bits=bits, tokens=tokens):
                document = panel_document()
                row = document["environments"][study.CANDIDATES[0]]["items"][0]
                row[1:] = [bits, tokens]
                with self.assertRaisesRegex(ValueError, "invalid scored-attempt"):
                    parse(document)


class SelectionTests(unittest.TestCase):
    def test_exact_scores_and_distinct_selectors(self):
        concentrated = study.Moments.from_groups(((4, 16), (0, 16)), 8)
        spread = study.Moments.from_groups(((1, 32), (7, 32)), 8)
        self.assertEqual(
            concentrated.scores(8, corrected=True), (Fraction(1_000_000, 7), Fraction(1, 2))
        )
        self.assertEqual(spread.scores(8, corrected=True), (Fraction(62_500), Fraction(1)))
        self.assertEqual(study.choose((concentrated, spread), 8), (0, 1))

    def test_ties_use_frozen_first_candidate(self):
        a = study.Moments.from_groups(((1, 7), (7, 7)), 8)
        b = study.Moments.from_groups(((2, 12), (6, 12)), 8)
        self.assertEqual(a.scores(8, corrected=True), b.scores(8, corrected=True))
        self.assertEqual(study.choose((a, b), 8), (0, 0))

    def test_zero_mass_coverage_is_zero(self):
        cell = study.Moments.from_groups(((0, 3), (4, 4)), 4)
        self.assertEqual(cell.scores(4, corrected=True), (0, 0))
        self.assertEqual(study.choose((cell, cell), 4), (0, 0))

    def test_group_size_factor_for_both_designs(self):
        for size in (4, 8):
            with self.subTest(size=size):
                cell = study.Moments.from_groups(((1, 20), (size // 2, 23), (size, 17)), size)
                rho, coverage = cell.scores(size, corrected=True)
                plugin_rho, plugin_coverage = cell.scores(size, corrected=False)
                self.assertEqual(plugin_rho, rho * Fraction(size - 1, size))
                self.assertEqual(coverage, plugin_coverage)
        result = study.correction_check()
        self.assertEqual(result["success_counts_checked"] * result["subsets_per_count"], 630)
        self.assertEqual(
            result["example_k8_4"],
            {
                "corrected_per_attempt_g4_mean": "4/7",
                "corrected_per_attempt_g8": "4/7",
                "plugin_per_attempt_g4_mean": "3/7",
                "plugin_per_attempt_g8": "1/2",
            },
        )


class SplitTests(unittest.TestCase):
    def test_reference_float_sum_order(self):
        # Eight additions of 0.1 differ by one ULP with compensated summation.
        result = study.estimate([0.1] * 8, [tuple(range(8))])
        self.assertEqual(result["ci95"], [0.09999999999999999] * 2)

    def test_balanced_partitions_are_disjoint_and_reproducible(self):
        rng = random.Random(87)
        replay = random.Random(87)
        for size in (8, 16) * 20:
            left, right = study.balanced_partition(rng, size)
            self.assertEqual((left, right), study.balanced_partition(replay, size))
            self.assertEqual(len(left), len(right))
            self.assertEqual(sorted(left + right), list(range(size)))

    def test_half_scores_match_direct_indexing(self):
        candidate = tuple(
            tuple(((i + 2 * j) % 3 == 0, 8 * i + j + 1) for j in range(8)) for i in range(16)
        )
        full = tuple(map(study.group, candidate))
        rng = random.Random(23)
        questions = study.balanced_partition(rng, 16)
        attempts = tuple(study.balanced_partition(rng, 8) for _ in candidate)
        q, a = study.candidate_halves(candidate, full, questions, attempts)
        for side in (0, 1):
            q_rows = tuple(full[i] for i in questions[side])
            a_rows = tuple(
                study.group(tuple(question[i] for i in halves[side]))
                for question, halves in zip(candidate, attempts, strict=True)
            )
            self.assertEqual(q[side], study.Moments.from_groups(q_rows, 8))
            self.assertEqual(a[side], study.Moments.from_groups(a_rows, 4))
            self.assertEqual(q[side].question_count * 8, a[side].question_count * 4)
        self.assertEqual(sum(cell.tokens for cell in q), sum(t for _, t in full))
        self.assertEqual(sum(cell.tokens for cell in q), sum(cell.tokens for cell in a))

    def test_models_share_splits(self):
        panel = tuple(
            tuple(
                tuple(((i + 2 * j + e) % (e + 2) == 0, 2 * i + j + e + 1) for j in range(8))
                for i in range(16)
            )
            for e in range(4)
        )
        draws = 20
        one = study.measure(((panel,),), draws, 31)
        three = study.measure(((panel, panel, panel),), draws, 31)
        for design in study.DESIGNS:
            single, triple = one[design][0], three[design][0]
            self.assertEqual(triple.pairs, 3 * draws)
            self.assertEqual(single.rates(), triple.rates())
            self.assertEqual(
                (single.min_tokens, single.max_tokens), (triple.min_tokens, triple.max_tokens)
            )

    def test_counts_include_both_halves_and_their_own_costs(self):
        common = study.Moments.from_groups(((0, 64), (0, 64)), 4)
        concentrated = study.Moments.from_groups(((2, 8), (0, 8)), 4)
        spread = study.Moments.from_groups(((1, 30), (1, 30)), 4)
        counts = study.SplitCounts()
        counts.record(((concentrated, spread), (common, concentrated)), 4)
        self.assertEqual(
            counts.rates(),
            {
                "density_agreement": 0,
                "coverage_agreement": 1,
                "density_minus_coverage_agreement": -1,
                "selector_disagreement": 0.5,
                "tokens_per_half": 110,
                "absolute_token_gap": 68,
            },
        )
        self.assertEqual((counts.min_tokens, counts.max_tokens), (76, 144))
        self.assertEqual((counts.density_changes, counts.coverage_changes), (0, 0))

    def test_paired_bootstrap_resamples_cohort_contrasts(self):
        draws = [(0, 0), (0, 1), (1, 1)]
        density, coverage = [0.5, 0.75], [0.25, 0.5]
        contrasts = [d - c for d, c in zip(density, coverage, strict=True)]
        self.assertEqual(study.estimate(contrasts, draws), {"mean": 0.25, "ci95": [0.25, 0.25]})
        self.assertEqual(
            study.estimate(density, draws), {"mean": 0.625, "ci95": [0.50625, 0.74375]}
        )

    def test_percentile_supports_single_draw(self):
        self.assertEqual(study.percentile([3.0], 0.975), 3.0)


if __name__ == "__main__":
    unittest.main()
