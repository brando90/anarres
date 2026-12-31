"""Typeset the design check and the supplementary choices from the verified JSON."""

import argparse
import json
from pathlib import Path

from feasibility import COVER, FIVE, HERE, RHO, v2

LABELS = ("Closest to 50\\%", "Easiest", "Uniform mix", "Random", "Coverage $H$")


def table(data):
    lines = [
        r"% Generated from Experiment 08 summary.json by paper_table.py.",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Comparator & Panels & $D_j$ & Raw & Holm \\",
        r"\midrule",
    ]
    for name, label in zip(FIVE, LABELS, strict=True):
        r = data["fresh"]["comparisons"][name]
        lines.append(
            f"{label} & {r['distinct_panels']}/24 & {r['D']}/8 & "
            + f"{r['raw_min']:.4f} & {r['adjusted_min']:.4f}"
            + r" \\"
        )
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def supplement(data):
    lines = [
        r"% Generated from Experiment 08 summary.json by paper_table.py.",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"Model & Cohort & Tokens & $\rho$ & $H$ & Closest & Easiest & $\rho_8$ & $H_8$ \\",
        r"\midrule",
    ]
    names = ("Qwen2.5", "SmolLM2", "Granite")
    labels = {p["policy_id"]: n for p, n in zip(v2.NOMINATED_POLICIES, names, strict=True)}
    arms = dict(zip(v2.ENV_NAMES, "GLHU", strict=True))
    for i, p in enumerate(data["panels"]):
        if i and i % 8 == 0:
            lines.append(r"\midrule")
        row = [labels[p["model"]], p["cohort"].split("_")[-1], f"{p['tokens']:,}"]
        row += [arms[p["picks"][n]] for n in (RHO, COVER, *FIVE[:2])]
        row += [arms[p["half"][n]] for n in (RHO, COVER)]
        lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((HERE / "summary.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "feasibility.tex").write_text(table(summary))
    (args.out / "choices.tex").write_text(supplement(summary))
