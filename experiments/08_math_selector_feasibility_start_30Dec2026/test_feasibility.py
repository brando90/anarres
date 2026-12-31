"""Deterministic controls for Experiment 08."""

import json

import pytest
from feasibility import (
    COVER,
    FIVE,
    HERE,
    MANIFEST,
    RHO,
    analyze,
    bounds,
    choices,
    describe,
    historical,
    read_panel,
    v2,
)
from probe import COHORTS, seed_for


def panels(active):
    # All four deterministic comparators choose the second arm iff active.
    return [
        {
            "cohort": cid,
            "model": m,
            "picks": {RHO: 0, **dict.fromkeys(FIVE, int(i < active and m == 1))},
            "tokens": 120000,
            "half": {RHO: 0, COVER: 0},
        }
        for i, cid in enumerate(COHORTS)
        for m in range(3)
    ]


def test_disagreement_blocks_and_holm():
    for d in range(9):
        result = bounds(panels(d))
        row = result["comparisons"][COVER]
        assert row["D"] == row["distinct_panels"] == d
        assert row["raw_min"] == 2**-d
        assert row["adjusted_min"] == min(1, max(5 / 256, 4 * 2**-d))
        assert result["feasible"] == (d >= 7)


def test_holm_does_not_multiply_every_bound_by_five():
    rows = panels(8)
    for p in rows[15:]:
        p["picks"][COVER] = 0
    assert bounds(rows)["worst_min"] == 1 / 32
    assert bounds(rows)["feasible"]


def test_missing_family_or_duplicate_fails():
    rows = panels(8)
    for broken in [rows[:-1], [*rows[:-1], rows[0]], rows[:1]]:
        with pytest.raises(ValueError):
            bounds(broken)


def test_first_tied_choice_and_frozen_forecast():
    scores = {n: dict.fromkeys(reversed(v2.ENV_NAMES), 1) for n in (RHO, *FIVE)}
    assert set(choices(scores).values()) == {v2.ENV_NAMES[0]}
    old = historical()
    assert len(old) == 18
    assert bounds(old, v2.PRIMARY_COMPARATORS)["worst_min"] == 4 / 64
    assert bounds(old)["comparisons"][COVER]["D"] == 3


def test_bootstrap_blocks_and_cost():
    rows = panels(8)
    for p in rows:
        if p["model"] == 0:
            p["tokens"] = 240000
    s = describe(rows)
    assert s["cost"]["240000"]["ci95"] == pytest.approx([2 / 3, 2 / 3])
    assert s["cost"]["60000"]["mean"] == pytest.approx(8 / 3)
    assert s["stability"][COVER]["same"] == 16
    assert s["stability"][RHO]["same"] == 24


def test_parser_and_hand_scored_mass():
    for answer, score in [(r"\boxed{1/2}", 1), (r"\boxed{2}", 0), ("no answer", 0)]:
        assert v2.grade_math_completion(answer, "1/2")["strict_pass"] == score
    assert v2.compute_group_advantage_mass([0, 1] * 4) == pytest.approx(32 / 7)
    assert v2.compute_group_advantage_mass([1] * 8) == 0


def test_incomplete_data_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze(tmp_path)
    (tmp_path / "manifest.json").write_bytes((HERE / "observations/manifest.json").read_bytes())
    with pytest.raises(ValueError, match="missing or unexpected"):
        analyze(tmp_path)


def test_bad_cell_rejected():
    policy = v2.NOMINATED_POLICIES[0]
    cid = COHORTS[0]
    ids = json.loads((HERE / "observations/manifest.json").read_text())["cohorts"][cid]
    data = {
        "revision": policy["revision"],
        "model": policy["policy_id"],
        "cohort": cid,
        "manifest": MANIFEST,
        "batch": 128,
        "environments": {
            e: {
                "seed": seed_for(0, cid, j),
                "items": [[t, "11110000", [12] * 8] for t in ids[e][:16]],
            }
            for j, e in enumerate(v2.ENV_NAMES)
        },
    }
    assert read_panel(data, 0, policy, cid, ids)["tokens"] == 6144
    item = data["environments"][v2.ENV_NAMES[0]]["items"][0]
    for k, bad in enumerate(("wrong-id", "10010?10", [0] * 8)):
        orig = item[k]
        item[k] = bad
        with pytest.raises(ValueError):
            read_panel(data, 0, policy, cid, ids)
        item[k] = orig
