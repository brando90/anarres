"""Replay the study and independently check the headline quantities."""

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from feasibility import COVER, FIVE, HERE, RANDOM, RHO, analyze, require, v2
from probe import COHORTS, OLD, digest

PAPER = HERE.parents[1] / "paper_latex/icml2027_anarres"
SYNTHESIS = OLD.parent / "cross-domain-synthesis-v1/results"


def check_old():
    score = json.loads((OLD / "results/NATURAL_MATH_PROSPECTIVE_SCORE.json").read_text())
    result = score["primary_sampled_g4"]
    require(score["completed_rl_arms"] == 144, "training denominator")
    for name in FIVE[:-1]:
        test = result["paired_tests_vs_anarres_rho"]["anarres_rho_vs_" + name]
        require(test["cohort_blocked_p_one_sided"] == 0.03125, "old raw p")
        require(test["cohort_blocked_holm_primary4"] == 0.125, "old Holm p")
    for name, expected in [(RHO, 0.2406), (COVER, 0.2355)]:
        require(
            round(result["predictors"][name]["mean_normalized_regret"], 4) == expected, "regret"
        )
    ledger = json.loads((SYNTHESIS / "cross_domain_synthesis_summary.json").read_text())
    require(len(ledger["per_intervention_chronology_ledger"]) == 21, "ledger count")
    require(digest(PAPER / "generated/paper_macros.tex") == ledger["paper_macros_sha256"], "macros")
    fig = "fig1_cross_domain_chronology_evidence.pdf"
    require(
        digest(PAPER / "figures" / fig) == digest(SYNTHESIS / "figures" / fig),
        "stale chronology plot",
    )


def check_new(summary, folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    all_ids = [t for c in manifest["cohorts"].values() for pool in c.values() for t in pool]
    prior = json.loads((OLD / "results/natural_math_cohorts.json").read_text())
    previous = {
        t["task_id"]
        for c in prior["cohorts"].values()
        for pool in [*c["environments"].values(), c["eval_tasks"]]
        for t in pool
    }
    require(
        len(set(all_ids)) == len(all_ids) == 2688
        and len(previous) == 2016
        and not previous.intersection(all_ids),
        "cohort overlap",
    )
    envs = v2.ENV_NAMES
    active = {n: set() for n in FIVE}
    count = dict.fromkeys(FIVE, 0)
    stable = {RHO: 0, COVER: 0}
    tokens = attempts = 0
    for p in summary["panels"]:
        cid = p["cohort"]
        require(cid in COHORTS, "unexpected cohort")
        raw = json.loads((folder / f"{p['model']}_{cid}.json").read_text())["environments"]
        for size, col in [(16, "picks"), (8, "half")]:
            scores = {name: [] for name in p[col]}
            for e in envs:
                items = raw[e]["items"][:size]
                mass = [b.count("1") * b.count("0") for _, b, _ in items]
                t = sum(sum(seq) for _, _, seq in items)
                k = sum(b.count("1") for _, b, _ in items)
                total = sum(mass)
                h = Fraction(total**2, size * sum(x * x for x in mass)) if total else 0
                rho = Fraction(2 * total * 10**6, 7 * t)
                if size == 16:
                    tokens += t
                    attempts += 8 * len(items)
                    cell = p["cells"][e]
                    require(
                        cell["strict_passes"] == k and t == cell["total_generated_tokens"], "cell"
                    )
                    require(
                        math.isclose(float(rho), cell["rho_per_1m_tokens"])
                        and math.isclose(float(h), cell["H_effective_coverage"]),
                        "coordinate",
                    )
                    scores[FIVE[0]].append(-abs(k - 4 * size))
                    scores[FIVE[1]].append(k)
                    scores[FIVE[2]].append(e == "E_uniform_mix")
                scores[RHO].append(rho)
                scores[COVER].append(h)
            for name, s in scores.items():
                require(
                    envs[s.index(max(s))] == p[col][name], f"check top choice {cid} {col} {name}"
                )
        for name in FIVE:
            if name == RANDOM or p["picks"][name] != p["picks"][RHO]:
                count[name] += 1
                active[name].add(cid)
        for name in stable:
            stable[name] += p["picks"][name] == p["half"][name]
    require(attempts == 12288 and tokens == summary["secondary"]["tokens"], "totals")
    for name, denom in summary["secondary"]["cost"].items():
        require(np.isclose(denom["mean"], tokens / (24 * int(name))), "cost")
    for name, k in stable.items():
        require(k == summary["secondary"]["stability"][name]["same"], "stability")
    # Independently draw whole cohorts. Each draw retains all three models.
    costs = np.array([p["tokens"] for p in summary["panels"]]).reshape(3, 8)
    indices = np.random.default_rng(20261230).choice(8, size=(10000, 8))
    token_draws = costs[:, indices].mean(axis=(0, 2))
    for budget in (60000, 240000):
        measured = summary["secondary"]["cost"][str(budget)]
        require(
            np.allclose([costs.min() / budget, costs.max() / budget], measured["range"])
            and np.allclose(np.percentile(token_draws / budget, [2.5, 97.5]), measured["ci95"]),
            "cost interval",
        )
    for selector in (RHO, COVER):
        same = np.array(
            [p["half"][selector] == p["picks"][selector] for p in summary["panels"]]
        ).reshape(3, 8)
        fractions = same[:, indices].mean(axis=(0, 2))
        require(
            np.allclose(
                np.percentile(fractions, [2.5, 97.5]),
                summary["secondary"]["stability"][selector]["ci95"],
            ),
            "stability interval",
        )
    running = 0.0
    for j, name in enumerate(sorted(FIVE, key=lambda k: -len(active[k]))):
        row = summary["fresh"]["comparisons"][name]
        require(
            set(row["active"]) == active[name] and count[name] == row["distinct_panels"], "blocks"
        )
        running = min(1, max(running, (5 - j) / 2 ** len(active[name])))
        require(row["adjusted_min"] == running, "Holm")
    require(summary["fresh"]["feasible"] == (running <= 0.05), "decision")
    print(f"Tasks {len(previous)} + {len(all_ids)}, {attempts} attempts, {tokens} tokens.")


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    check_old()
    summary = json.loads((base / "summary.json").read_text())
    require(summary == analyze(base / "observations"), "saved analysis differs")
    check_new(summary, base / "observations")
