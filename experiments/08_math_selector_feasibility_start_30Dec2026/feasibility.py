"""Check the attainable Holm bounds from choices alone, without loading RL outcomes."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from probe import COHORTS, HERE, OLD, digest, require, seed_for, v2

RHO = "anarres_rho"
COVER = "baseline_max_H"
RANDOM = "random_uniform"
FIVE = (*v2.PRIMARY_COMPARATORS, COVER)
MANIFEST = "7448a53c2e105dcc1f93b9bdb48391778ffd58c3f09cb1393f05185232264f34"
FORECAST = "ca3ada67ea41f5b4e2244afb2998168f4740042624b989aa045bb5a52a2eff6c"


def choices(scores):
    return {
        name: max(v2.ENV_NAMES, key=scores[name].__getitem__)
        for name in (RHO, *FIVE)
        if name != RANDOM
    }


def historical():
    path = OLD / "results/FROZEN_NATURAL_MATH_FORECAST.json"
    require(digest(path) == FORECAST, "forecast mismatch")
    return [
        {"model": p["policy_id"], "cohort": p["cohort_id"], "picks": choices(p["predictors"])}
        for p in json.loads(path.read_text())["panels"].values()
    ]


def bounds(panels, names=FIVE):
    # The same utility assignment realizes every lower bound. Each ordinary
    # disagreement costs the comparator 1 unit, random loses 3/4 on every panel.
    cohorts = sorted({p["cohort"] for p in panels})
    models = {p["model"] for p in panels}
    require(len(models) == 3 and len(cohorts) > 0, "need all three families")
    require(
        len({(p["model"], p["cohort"]) for p in panels}) == len(panels) == 3 * len(cohorts),
        "unbalanced panels",
    )
    rows = {}
    for name in names:
        totals = dict.fromkeys(cohorts, 0)
        n = 0
        for panel in panels:
            pick = panel["picks"]
            if name == RANDOM or pick[RHO] != pick[name]:
                totals[panel["cohort"]] += 3 if name == RANDOM else 4
                n += 1
        # Integer totals are 12 times the cohort-average ideal regret differences.
        active = [cid for cid in cohorts if totals[cid]]
        d = len(active)
        extreme = sum(
            sum(x * s for x, s in zip(totals.values(), signs, strict=True)) >= sum(totals.values())
            for signs in itertools.product((-1, 1), repeat=len(cohorts))
        )
        floor = extreme / (2 ** len(cohorts))
        require(floor == 2.0 ** (-d), "witness conflicts with analytical bound")
        rows[name] = {"distinct_panels": n, "active": active, "D": d, "raw_min": floor}
    adj = v2.holm_bonferroni({name: row["raw_min"] for name, row in rows.items()})
    for name, value in adj.items():
        rows[name]["adjusted_min"] = value
    return {
        "comparisons": rows,
        "worst_min": max(adj.values()),
        "feasible": max(adj.values()) <= 0.05,
    }


def read_panel(data, i, policy, cid, ids):
    pid = policy["policy_id"]
    require(
        data["revision"] == policy["revision"]
        and data["model"] == pid
        and data["cohort"] == cid
        and data["manifest"] == MANIFEST,
        "provenance",
    )
    require(
        data["batch"] in {32, 128} and set(data["environments"]) == set(v2.ENV_NAMES), "contract"
    )
    coords, half = {}, {}
    for j, e in enumerate(v2.ENV_NAMES):
        cell = data["environments"][e]
        require(seed_for(i, cid, j) == cell["seed"], "seed")
        require([item[0] for item in cell["items"]] == ids[e][:16], "task order")
        rows = []
        for _, bits, toks in cell["items"]:
            require(len(bits) == len(toks) == 8 and set(bits) <= {"0", "1"}, "invalid reward")
            require(all(type(t) is int and 1 <= t <= 384 for t in toks), "invalid tokens")
            rows.append(
                {
                    "attempts": [
                        {"strict_pass": int(b), "generated_tokens": t}
                        for b, t in zip(bits, toks, strict=True)
                    ]
                }
            )
        coords[e] = v2.compute_env_coordinates(rows)
        half[e] = v2.compute_env_coordinates(rows[:8])
    picks = choices(v2.build_predictor_scores(coords))
    small = choices(v2.build_predictor_scores(half))
    return {
        "model": pid,
        "cohort": cid,
        "picks": picks,
        "half": {k: small[k] for k in (RHO, COVER)},
        "tokens": sum(v["total_generated_tokens"] for v in coords.values()),
        "cells": {
            e: {
                k: v[k]
                for k in (
                    "strict_passes",
                    "total_generated_tokens",
                    "rho_per_1m_tokens",
                    "H_effective_coverage",
                )
            }
            for e, v in coords.items()
        },
    }


def describe(panels):
    draws = np.random.default_rng(20261230).integers(0, 8, size=(10000, 8))

    def summary(values):
        blocks = np.array(
            [
                np.mean([v for p, v in zip(panels, values, strict=True) if p["cohort"] == cid])
                for cid in COHORTS
            ]
        )
        estimates = blocks[draws].mean(axis=1)
        return {
            "mean": float(blocks.mean()),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        }

    cost = {}
    for budget in (240000, 60000):
        ratios = [p["tokens"] / budget for p in panels]
        cost[str(budget)] = {**summary(ratios), "range": [min(ratios), max(ratios)]}
    stability = {}
    for name in (RHO, COVER):
        same = [p["picks"][name] == p["half"][name] for p in panels]
        stability[name] = {"same": sum(same), **summary(same)}
    return {"cost": cost, "tokens": sum(p["tokens"] for p in panels), "stability": stability}


def analyze(folder):
    path = folder / "manifest.json"
    require(digest(path) == MANIFEST, "manifest mismatch")
    ids = json.loads(path.read_text())["cohorts"]
    expected = {"manifest.json"} | {
        f"{p['policy_id']}_{c}.json" for p in v2.NOMINATED_POLICIES for c in COHORTS
    }
    require(expected == {p.name for p in folder.glob("*.json")}, "missing or unexpected panel")
    panels = []
    for i, policy in enumerate(v2.NOMINATED_POLICIES):
        for cid in COHORTS:
            p = folder / f"{policy['policy_id']}_{cid}.json"
            data = json.loads(p.read_text())
            panels.append({**read_panel(data, i, policy, cid, ids[cid]), "sha256": digest(p)})
    prior = historical()
    return {
        "fresh": bounds(panels),
        "secondary": describe(panels),
        "old_four": bounds(prior, v2.PRIMARY_COMPARATORS),
        "old_five": bounds(prior),
        "panels": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=HERE / "observations")
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder), indent=2, sort_keys=True, allow_nan=False))
