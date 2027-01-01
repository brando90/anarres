"""Measure bidirectional held-out regret on Experiment 10's question splits."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from importlib import import_module
from pathlib import Path

REPLAY_REVISION = "c2886b87052c7583007c183c06d869db64548e17"
REPLAY_PATH = "experiments/10_math_selector_split_stability_start_01Jan2027"
replay = import_module(f"{REPLAY_PATH.replace('/', '.')}.split_stability")

METRICS = ("density", "effective_coverage")
POLICIES = ("density", "coverage", "uniform")
CONTRASTS = (("density", "coverage"), ("density", "uniform"), ("coverage", "uniform"))

Score = tuple[Fraction, Fraction]
Picks = tuple[int, int]
GroupedPanel = tuple[tuple[replay.Group, ...], ...]
Partitions = tuple[replay.Partition, ...]


@dataclass(frozen=True)
class Half:
    scores: tuple[Score, ...]
    picks: Picks
    tokens: int

    @classmethod
    def from_groups(cls, panel: GroupedPanel, partitions: Partitions, side: int) -> Half:
        cells = tuple(
            replay.Moments.from_groups(
                tuple(candidate[i] for i in partition[side]), replay.ATTEMPTS
            )
            for candidate, partition in zip(panel, partitions, strict=True)
        )
        return cls(
            tuple(cell.scores(replay.ATTEMPTS, corrected=True) for cell in cells),
            replay.choose(cells, replay.ATTEMPTS),
            sum(cell.tokens for cell in cells),
        )


def directed_regrets(picks: Picks, evaluation: Half) -> tuple[tuple[Fraction, ...], ...]:
    regrets = []
    for scores, unit in zip(zip(*evaluation.scores, strict=True), (1, 100), strict=True):
        oracle = max(scores)
        uniform_score = sum(scores) / len(scores)
        selected = tuple(unit * (oracle - scores[i]) for i in picks)
        regrets.append((*selected, unit * (oracle - uniform_score)))
    return tuple(regrets)


def question_partitions(
    draws: int, cohort_count: int, seed: int
) -> Iterator[tuple[int, Partitions]]:
    rng = random.Random(seed)
    for _ in range(draws):
        for cohort in range(cohort_count):
            partitions = []
            for _ in replay.CANDIDATES:
                partitions.append(replay.balanced_partition(rng, replay.QUESTIONS))
                # Experiment 10 interleaves these draws before the next question partition.
                for _ in range(replay.QUESTIONS):
                    replay.balanced_partition(rng, replay.ATTEMPTS)
            yield cohort, tuple(partitions)


@dataclass
class CohortTotals:
    pairs: int = 0
    density_agreement: int = 0
    coverage_agreement: int = 0
    selector_disagreement: int = 0
    tokens: int = 0
    absolute_token_gap: int = 0
    regret_sums: list[list[float]] = field(
        default_factory=lambda: [[0.0 for _ in POLICIES] for _ in METRICS]
    )

    def record(self, left: Half, right: Half) -> None:
        self.pairs += 1
        self.density_agreement += left.picks[0] == right.picks[0]
        self.coverage_agreement += left.picks[1] == right.picks[1]
        self.selector_disagreement += (left.picks[0] != left.picks[1]) + (
            right.picks[0] != right.picks[1]
        )
        self.tokens += left.tokens + right.tokens
        self.absolute_token_gap += abs(left.tokens - right.tokens)
        for selection, evaluation in ((left, right), (right, left)):
            for sums, regrets in zip(
                self.regret_sums, directed_regrets(selection.picks, evaluation), strict=True
            ):
                for i, regret in enumerate(regrets):
                    sums[i] += float(regret)

    def mean_regrets(self) -> dict[str, dict[str, float]]:
        return {
            metric: {
                policy: total / (2 * self.pairs)
                for policy, total in zip(POLICIES, sums, strict=True)
            }
            for metric, sums in zip(METRICS, self.regret_sums, strict=True)
        }


def measure(
    cohorts: tuple[tuple[replay.Panel, ...], ...], draws: int, seed: int
) -> list[CohortTotals]:
    groups = [
        [tuple(tuple(map(replay.group, candidate)) for candidate in panel) for panel in models]
        for models in cohorts
    ]
    totals = [CohortTotals() for _ in cohorts]
    for cohort, partitions in question_partitions(draws, len(cohorts), seed):
        for model in groups[cohort]:
            totals[cohort].record(
                Half.from_groups(model, partitions, 0),
                Half.from_groups(model, partitions, 1),
            )
    return totals


def decision(density_ci: list[float], coverage_ci: list[float]) -> str:
    if density_ci[1] < 0 and coverage_ci[1] <= 0:
        return "density_dominant"
    if density_ci[1] < 0 and coverage_ci[0] > 0:
        return "trade_off"
    return "dominance_not_established"


def describe(cohorts: dict[str, dict], draws: list[tuple[int, ...]]) -> dict:
    results = {}
    for metric in METRICS:
        values = [cohort[metric] for cohort in cohorts.values()]
        results[metric] = {
            "policies": {
                policy: replay.estimate([row[policy] for row in values], draws)
                for policy in POLICIES
            },
            "contrasts": {
                f"{first}_minus_{second}": replay.estimate(
                    [row[first] - row[second] for row in values], draws
                )
                for first, second in CONTRASTS
            },
        }
    return results


def verify_replay(totals: list[CohortTotals], reference: dict, provenance: dict) -> dict:
    question_split = reference["split_results"]["questions"]
    counts = {
        name: sum(getattr(cohort, name) for cohort in totals)
        for name in ("density_agreement", "coverage_agreement", "selector_disagreement")
    }
    pairs = sum(cohort.pairs for cohort in totals)
    tokens = sum(cohort.tokens for cohort in totals)
    replay.require(
        reference["released_panel_checks"] == provenance
        and reference["splits_per_panel"] == replay.SPLITS
        and reference["split_seed"] == replay.SPLIT_SEED
        and pairs == question_split["pair_count"] == replay.SPLITS * provenance["panels_verified"]
        and 2 * pairs == question_split["half_count"]
        and tokens == replay.SPLITS * provenance["total_unique_generated_tokens"]
        and all(count == question_split["counts"][name] for name, count in counts.items()),
        "question split counts, agreements or tokens differ from Experiment 10",
    )
    for name, cohort in zip(replay.COHORTS, totals, strict=True):
        frozen = question_split["cohort_means"][name]
        replay.require(
            cohort.pairs == replay.SPLITS * len(replay.MODELS)
            and cohort.density_agreement / cohort.pairs == frozen["density_agreement"]
            and cohort.coverage_agreement / cohort.pairs == frozen["coverage_agreement"]
            and cohort.selector_disagreement / (2 * cohort.pairs) == frozen["selector_disagreement"]
            and cohort.tokens / (2 * cohort.pairs) == frozen["tokens_per_half"]
            and cohort.absolute_token_gap / cohort.pairs == frozen["absolute_token_gap"],
            f"question split replay differs from Experiment 10 for {name}",
        )
    return {
        "split_pairs": pairs,
        "directed_evaluations": 2 * pairs,
        "replayed_evaluation_tokens": tokens,
        **counts,
    }


def pinned_replay_file(name: str) -> bytes:
    return subprocess.check_output(
        ["git", "--no-pager", "show", f"{REPLAY_REVISION}:{REPLAY_PATH}/{name}"],
        cwd=replay.ROOT,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )


def analyze() -> dict:
    replay.require(
        Path(replay.__file__).read_bytes() == pinned_replay_file("split_stability.py"),
        "Experiment 10 code differs from the pinned source",
    )
    reference = json.loads(pinned_replay_file("summary.json"))
    cohorts, provenance = replay.load_panels()
    totals = measure(cohorts, replay.SPLITS, replay.SPLIT_SEED)
    receipt = verify_replay(totals, reference, provenance)
    means = dict(zip(replay.COHORTS, (cohort.mean_regrets() for cohort in totals), strict=True))
    rng = random.Random(replay.BOOTSTRAP_SEED)
    draws = [tuple(rng.randrange(len(cohorts)) for _ in cohorts) for _ in range(replay.BOOTSTRAPS)]
    estimates = describe(means, draws)
    density_ci, coverage_ci = (
        estimates[metric]["contrasts"]["density_minus_coverage"]["ci95"] for metric in METRICS
    )
    return {
        "replay_revision": REPLAY_REVISION,
        "observation_revision": replay.SOURCE,
        "cohorts": len(cohorts),
        "models_per_cohort": len(replay.MODELS),
        "candidates_per_panel": len(replay.CANDIDATES),
        "splits_per_panel": replay.SPLITS,
        "split_seed": replay.SPLIT_SEED,
        "bootstrap_draws": replay.BOOTSTRAPS,
        "bootstrap_seed": replay.BOOTSTRAP_SEED,
        "attempts_per_half_panel": len(replay.CANDIDATES) * replay.QUESTIONS * replay.ATTEMPTS // 2,
        "new_generated_tokens": 0,
        "regret_units": {
            "density": "corrected signal mass per million generated tokens",
            "effective_coverage": "percentage points",
        },
        "released_panel_checks": provenance,
        "question_replay_checks": receipt,
        "cohort_means": means,
        "estimates": estimates,
        "decision": decision(density_ci, coverage_ci),
    }


def main() -> int:
    try:
        result = analyze()
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Held-out replay failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
