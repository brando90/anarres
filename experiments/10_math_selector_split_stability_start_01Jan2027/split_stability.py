"""Replay Experiment 08's published probes at two equal-attempt budgets."""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "e209ecfd1a3a7c46241a4edc813a13cbee867567"
STUDY = "experiments/08_math_selector_feasibility_start_30Dec2026"
MANIFEST_SHA256 = "7448a53c2e105dcc1f93b9bdb48391778ffd58c3f09cb1393f05185232264f34"
MODELS = {
    "qwen25_1p5b_instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "smollm2_1p7b_instruct": "31b70e2e869a7173562077fd711b654946d38674",
    "granite33_2b_instruct": "707f574c62054322f6b5b04b6d075f0a8f05e0f0",
}
COHORTS = tuple(f"cohort_{i}" for i in range(6, 14))
CANDIDATES = ("E_gsm8k_short", "E_math_l1_2", "E_math_l4_5", "E_uniform_mix")
SELECTORS = ("anarres_rho", "baseline_max_H")
DESIGNS = {"questions": 8, "attempts": 4}
QUESTIONS, ATTEMPTS, TOKEN_CAP = 16, 8, 384
SPLITS, SPLIT_SEED = 2048, 20270101
BOOTSTRAPS, BOOTSTRAP_SEED = 10_000, 20270102

Group = tuple[int, int]  # Success count and generated tokens.
Question = tuple[Group, ...]  # One pair per scored attempt.
Panel = tuple[tuple[Question, ...], ...]  # Candidates and questions in frozen order.
Partition = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Moments:
    tokens: int
    mass_sum: int
    squared_mass_sum: int
    question_count: int

    @classmethod
    def from_groups(cls, groups: tuple[Group, ...], size: int) -> Moments:
        # Store integer numerators of the masses. The common denominator
        # depends on group size and is applied when scoring.
        masses = [2 * k * (size - k) for k, _ in groups]
        return cls(sum(t for _, t in groups), sum(masses), sum(m * m for m in masses), len(groups))

    def scores(self, size: int, *, corrected: bool) -> tuple[Fraction, Fraction]:
        denominator = size - int(corrected)
        rho = Fraction(1_000_000 * self.mass_sum, denominator * self.tokens)
        coverage = (
            Fraction(self.mass_sum**2, self.squared_mass_sum * self.question_count)
            if self.squared_mass_sum
            else Fraction(0)
        )
        return rho, coverage


def choose(
    candidates: tuple[Moments, ...], size: int, *, corrected: bool = True
) -> tuple[int, int]:
    density, coverage = zip(
        *(cell.scores(size, corrected=corrected) for cell in candidates), strict=True
    )
    order = range(len(candidates))
    return max(order, key=density.__getitem__), max(order, key=coverage.__getitem__)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_source(path: str) -> bytes:
    result = subprocess.run(
        ["git", "--no-pager", "show", f"{SOURCE}:{STUDY}/{path}"],
        cwd=ROOT,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        capture_output=True,
        check=False,
    )
    require(result.returncode == 0, f"missing local pinned Git object for {STUDY}/{path}")
    return result.stdout


def parse_panel(data: dict, model: str, cohort: str) -> tuple[Panel, tuple[tuple[str, ...], ...]]:
    require(
        data["model"] == model
        and data["revision"] == MODELS[model]
        and data["cohort"] == cohort
        and data["manifest"] == MANIFEST_SHA256
        and data["batch"] in (32, 128)
        and set(data["environments"]) == set(CANDIDATES),
        "panel provenance or candidate roster mismatch",
    )
    model_index = tuple(MODELS).index(model)
    cohort_number = int(cohort.removeprefix("cohort_"))
    panel, question_ids = [], []
    for index, name in enumerate(CANDIDATES):
        cell = data["environments"][name]
        require(
            cell["seed"] == 20261230 + 1000 * model_index + 10 * cohort_number + index,
            "panel generation seed mismatch",
        )
        require(len(cell["items"]) == QUESTIONS, "incomplete candidate")
        rows, ids = [], []
        for question_id, bits, lengths in cell["items"]:
            require(
                isinstance(question_id, str)
                and bool(question_id)
                and isinstance(bits, str)
                and len(bits) == len(lengths) == ATTEMPTS
                and set(bits) <= {"0", "1"}
                and all(type(t) is int and 1 <= t <= TOKEN_CAP for t in lengths),
                "invalid scored-attempt record",
            )
            ids.append(question_id)
            rows.append(tuple(zip(map(int, bits), lengths, strict=True)))
        question_ids.append(tuple(ids))
        panel.append(tuple(rows))
    return tuple(panel), tuple(question_ids)


def group(question: Question) -> Group:
    return sum(k for k, _ in question), sum(t for _, t in question)


def load_panels() -> tuple[tuple[tuple[Panel, ...], ...], dict]:
    released = json.loads(read_source("summary.json"))
    expected_keys = {(model, cohort) for model in MODELS for cohort in COHORTS}
    receipts = {(row["model"], row["cohort"]): row for row in released["panels"]}
    require(
        set(receipts) == expected_keys and len(released["panels"]) == len(expected_keys),
        "released panel roster mismatch",
    )
    full_tokens, full_disagreements, active_cohorts = 0, 0, 0
    cohorts, seen_ids = [], set()
    for cohort in COHORTS:
        panels, disagree = [], 0
        reference_ids = None
        for model in MODELS:
            receipt = receipts[model, cohort]
            raw = read_source(f"observations/{model}_{cohort}.json")
            require(sha256(raw).hexdigest() == receipt["sha256"], "released panel digest mismatch")
            try:
                panel, question_ids = parse_panel(json.loads(raw), model, cohort)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"invalid scored panel for {cohort}") from exc
            if reference_ids is None:
                all_ids = [identifier for ids in question_ids for identifier in ids]
                require(
                    len(all_ids) == len(set(all_ids)) and seen_ids.isdisjoint(all_ids),
                    "probe questions overlap across candidates or cohorts",
                )
                seen_ids.update(all_ids)
                reference_ids = question_ids
            require(question_ids == reference_ids, "models differ in question order or membership")
            full = tuple(
                Moments.from_groups(tuple(map(group, candidate)), ATTEMPTS) for candidate in panel
            )
            scores = choose(full, ATTEMPTS)
            picks = dict(zip(SELECTORS, (CANDIDATES[i] for i in scores), strict=True))
            tokens = sum(cell.tokens for cell in full)
            require(
                picks == {name: receipt["picks"][name] for name in SELECTORS}
                and tokens == receipt["tokens"],
                "full-panel replay differs from the released choices or tokens",
            )
            full_tokens += tokens
            disagree += scores[0] != scores[1]
            panels.append(panel)
        full_disagreements += disagree
        active_cohorts += bool(disagree)
        cohorts.append(tuple(panels))
    coverage_receipt = released["fresh"]["comparisons"][SELECTORS[1]]
    require(
        full_tokens == released["secondary"]["tokens"]
        and full_disagreements == coverage_receipt["distinct_panels"]
        and active_cohorts == coverage_receipt["D"],
        "aggregate replay differs from the released summary",
    )
    return tuple(cohorts), {
        "unique_probed_questions": len(seen_ids),
        "unique_saved_attempts": len(expected_keys) * len(CANDIDATES) * QUESTIONS * ATTEMPTS,
        "total_unique_generated_tokens": full_tokens,
        "full_panel_disagreements": full_disagreements,
        "cohorts_with_full_panel_disagreements": active_cohorts,
        "panels_verified": len(expected_keys),
    }


def balanced_partition(rng: random.Random, count: int) -> Partition:
    first = set(rng.sample(range(count), count // 2))
    return tuple(sorted(first)), tuple(index for index in range(count) if index not in first)


def candidate_halves(
    candidate: tuple[Question, ...],
    full: tuple[Group, ...],
    question_split: Partition,
    attempt_splits: tuple[Partition, ...],
) -> tuple[tuple[Moments, Moments], tuple[Moments, Moments]]:
    questions = tuple(tuple(full[i] for i in half) for half in question_split)
    attempts_a, attempts_b = [], []
    for question, (total_k, total_t), (left, _) in zip(
        candidate, full, attempt_splits, strict=True
    ):
        saved = [question[i] for i in left]
        k = sum(bit for bit, _ in saved)
        tokens = sum(t for _, t in saved)
        attempts_a.append((k, tokens))
        attempts_b.append((total_k - k, total_t - tokens))
    return (
        (Moments.from_groups(questions[0], 8), Moments.from_groups(questions[1], 8)),
        (Moments.from_groups(tuple(attempts_a), 4), Moments.from_groups(tuple(attempts_b), 4)),
    )


@dataclass
class SplitCounts:
    pairs: int = 0
    density_agreement: int = 0
    coverage_agreement: int = 0
    selector_disagreement: int = 0
    density_changes: int = 0
    coverage_changes: int = 0
    tokens: int = 0
    min_tokens: int = TOKEN_CAP * len(CANDIDATES) * QUESTIONS * ATTEMPTS
    max_tokens: int = 0
    absolute_token_gap: int = 0

    def record(self, halves: tuple[tuple[Moments, ...], ...], size: int) -> None:
        left, right = halves
        pick_a, pick_b = choose(left, size), choose(right, size)
        plug_a = choose(left, size, corrected=False)
        plug_b = choose(right, size, corrected=False)
        tokens_a, tokens_b = (sum(cell.tokens for cell in half) for half in halves)

        self.pairs += 1
        self.density_agreement += pick_a[0] == pick_b[0]
        self.coverage_agreement += pick_a[1] == pick_b[1]
        self.selector_disagreement += (pick_a[0] != pick_a[1]) + (pick_b[0] != pick_b[1])
        self.density_changes += (pick_a[0] != plug_a[0]) + (pick_b[0] != plug_b[0])
        self.coverage_changes += (pick_a[1] != plug_a[1]) + (pick_b[1] != plug_b[1])
        self.tokens += tokens_a + tokens_b
        self.min_tokens = min(self.min_tokens, tokens_a, tokens_b)
        self.max_tokens = max(self.max_tokens, tokens_a, tokens_b)
        self.absolute_token_gap += abs(tokens_a - tokens_b)

    def rates(self) -> dict[str, float]:
        return {
            "density_agreement": self.density_agreement / self.pairs,
            "coverage_agreement": self.coverage_agreement / self.pairs,
            "density_minus_coverage_agreement": (
                (self.density_agreement - self.coverage_agreement) / self.pairs
            ),
            "selector_disagreement": self.selector_disagreement / (2 * self.pairs),
            "tokens_per_half": self.tokens / (2 * self.pairs),
            "absolute_token_gap": self.absolute_token_gap / self.pairs,
        }


def measure(
    cohorts: tuple[tuple[Panel, ...], ...], draws: int, seed: int
) -> dict[str, list[SplitCounts]]:
    totals = {design: [SplitCounts() for _ in cohorts] for design in DESIGNS}
    full = [
        [tuple(tuple(map(group, candidate)) for candidate in panel) for panel in models]
        for models in cohorts
    ]
    rng = random.Random(seed)
    for _ in range(draws):
        for ci, models in enumerate(cohorts):
            # Sample before the model loop so all models use the same positions.
            partitions = [
                (
                    balanced_partition(rng, QUESTIONS),
                    tuple(balanced_partition(rng, ATTEMPTS) for _ in range(QUESTIONS)),
                )
                for _ in CANDIDATES
            ]
            for panel, panel_full in zip(models, full[ci], strict=True):
                by_candidate = [
                    candidate_halves(candidate, candidate_full, *splits)
                    for candidate, candidate_full, splits in zip(
                        panel, panel_full, partitions, strict=True
                    )
                ]
                for index, (design, size) in enumerate(DESIGNS.items()):
                    halves = tuple(zip(*(cells[index] for cells in by_candidate), strict=True))
                    totals[design][ci].record(halves, size)
    return totals


def percentile(ordered: list[float], p: float) -> float:
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def estimate(values: list[float], draws: list[tuple[int, ...]]) -> dict:
    # Keep the original Python 3.11 accumulation order. Python 3.12 changed
    # the built-in float sum, shifting the last digits of the saved intervals.
    def draw_mean(indices: tuple[int, ...]) -> float:
        total = 0.0
        for i in indices:
            total += values[i]
        return total / len(indices)

    sampled = sorted(draw_mean(indices) for indices in draws)
    return {"mean": mean(values), "ci95": [percentile(sampled, p) for p in (0.025, 0.975)]}


def describe(totals: dict[str, list[SplitCounts]]) -> dict:
    rates = {design: [block.rates() for block in blocks] for design, blocks in totals.items()}
    n = len(rates["questions"])
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [tuple(rng.randrange(n) for _ in range(n)) for _ in range(BOOTSTRAPS)]
    result = {}
    for design, blocks in totals.items():
        cohort_rates = rates[design]
        pairs = sum(block.pairs for block in blocks)
        counts = {
            name: sum(getattr(block, name) for block in blocks)
            for name in (
                "density_agreement",
                "coverage_agreement",
                "selector_disagreement",
                "density_changes",
                "coverage_changes",
            )
        }
        result[design] = {
            "pair_count": pairs,
            "half_count": 2 * pairs,
            "counts": counts,
            "half_token_range": [
                min(block.min_tokens for block in blocks),
                max(block.max_tokens for block in blocks),
            ],
            "metrics": {
                name: estimate([rate[name] for rate in cohort_rates], draws)
                for name in cohort_rates[0]
            },
            "cohort_means": dict(zip(COHORTS, cohort_rates, strict=True)),
        }
    result["questions_minus_attempts"] = {
        name: estimate(
            [q[name] - a[name] for q, a in zip(rates["questions"], rates["attempts"], strict=True)],
            draws,
        )
        for name in rates["questions"][0]
    }
    return result


def correction_check() -> dict:
    subsets = tuple(itertools.combinations(range(8), 4))
    ratios = {}
    for successes in range(9):
        counts = [sum(index < successes for index in half) for half in subsets]
        four = mean(Fraction(2 * k * (4 - k), 4 * 3) for k in counts)
        eight = Fraction(2 * successes * (8 - successes), 8 * 7)
        plugin_four = mean(Fraction(2 * k * (4 - k), 4 * 4) for k in counts)
        plugin_eight = Fraction(2 * successes * (8 - successes), 8 * 8)
        require(four == eight, "corrected mass per attempt changed in expectation")
        require(
            plugin_four == Fraction(3, 4) * four and plugin_eight == Fraction(7, 8) * eight,
            "plug-in scaling mismatch",
        )
        if successes == 4:
            ratios = {
                "corrected_per_attempt_g4_mean": str(four),
                "corrected_per_attempt_g8": str(eight),
                "plugin_per_attempt_g4_mean": str(plugin_four),
                "plugin_per_attempt_g8": str(plugin_eight),
            }
    return {"success_counts_checked": 9, "subsets_per_count": len(subsets), "example_k8_4": ratios}


def analyze() -> dict:
    cohorts, provenance = load_panels()
    correction = correction_check()
    totals = measure(cohorts, SPLITS, SPLIT_SEED)
    for blocks in totals.values():
        require(
            sum(block.tokens for block in blocks)
            == SPLITS * provenance["total_unique_generated_tokens"]
            and sum(block.pairs for block in blocks) == SPLITS * provenance["panels_verified"],
            "splits failed to partition the released panel totals",
        )
        require(
            all(block.density_changes == block.coverage_changes == 0 for block in blocks),
            "common group-size factor changed a choice",
        )
    return {
        "source_revision": SOURCE,
        "released_panel_checks": provenance,
        "cohorts": len(cohorts),
        "models_per_cohort": len(MODELS),
        "splits_per_panel": SPLITS,
        "split_seed": SPLIT_SEED,
        "bootstrap_draws": BOOTSTRAPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "attempts_per_half": len(CANDIDATES) * QUESTIONS * ATTEMPTS // 2,
        "group_size_check": correction,
        "split_results": describe(totals),
    }


def main() -> int:
    try:
        result = analyze()
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Split analysis failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
