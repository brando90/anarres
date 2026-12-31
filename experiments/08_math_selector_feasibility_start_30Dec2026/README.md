# What eight fresh cohorts can establish before training (12-30-2026)

**Doc link:** <https://github.com/brando90/anarres/blob/main/experiments/08_math_selector_feasibility_start_30Dec2026/README.md>

**TLDR:** The [protocol](PREREG.md) tests whether two rules choose different environments often enough to make a five-comparison training study informative. See the [results](results.md) for the decision, uncertainty and cost.

## Scope and form response

As of 12-30-2026, this study is a live dependency of Section 7 of
*Predictable Post-Training Environment Selection*. Keep it here so the
paper tables can be regenerated. We used the original natural-math study's
three models, four environments and eight samples per question, with
16 of the 64 training questions per environment. No held-out responses
were generated. The earlier six cohorts remain a separate historical check.

**ICML 2027 submission answer: Yes.** The paper analyzes newly collected
model outputs, including sampled math responses and the earlier training
evaluations. The adjustments for multiple testing and the new analysis
were specified in [the pre-data commit](https://github.com/brando90/anarres/commit/9e40aa1dd674a73cdb8f9bba43e08e285e129fca).
We froze the written protocol before collection. We implemented it during
collection and committed the analysis code with the first eight panels
in [9093c84](https://github.com/brando90/anarres/commit/9093c842a9e90bf2910e8164407eb84c8e5fc783).
The word "Partly" in the immutable protocol describes which parts of the
paper were preregistered. The [submission question](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/)
asks about newly collected data. Leave the optional anonymous public
registration URL empty. The Git history identifies the authors.
No external registry deposit is claimed.

## Reproduce the design check

From the fork root, use the repository's Python environment with NumPy.
The analysis reads the old forecast and the fresh per-task counts. It never
uses downstream accuracy to choose a candidate. The verification command
also checks the older reported scores and the provenance of the paper figure.

```bash
study=experiments/08_math_selector_feasibility_start_30Dec2026
uv run --group surrogate-test python "$study/verify_numbers.py"
uv run --group surrogate-test --with pytest python -m pytest -q "$study"
uv run --group surrogate-test python "$study/feasibility.py" | cmp - "$study/summary.json"
uv run --group surrogate-test python "$study/paper_table.py" --out paper_latex/icml2027_anarres/generated
```

The manifest gives candidate IDs in probe order and separate test IDs.
Each observation file holds one panel. An item stores its task ID, eight
binary rewards in sample order and eight generated lengths. Its first eight
items per environment form the nested half-budget check. No inference calls
are necessary to reproduce the analysis.

## Reproduce generation separately

Use a fresh output directory, a single free accelerator, the model revisions
and Arrow files specified in [the protocol](PREREG.md) and the original
script pinned in probe.py. Set HF_HOME_PRIMARY to the local cache holding
the two datasets, Qwen and SmolLM2, and HF_HOME_ALT to the Granite cache.
Record the visible device before launching. New stochastic generations
may vary across hardware and library versions. Never overwrite observations.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python "$study/probe.py" --out "$new_directory" --split-only
python "$study/probe.py" --out "$new_directory"
```

To build both PDFs and verify the page limit, anonymous text, fonts and
generated tables, install LaTeX with latexmk and Poppler. From the root, run

~~~bash
uv run --group surrogate-test make -C paper_latex/icml2027_anarres check
~~~

The analysis pins the original manifest checksum. A changed cache or
dataset needs a provenance review. Each environment in each panel uses a separate seed.
Incomplete cells, duplicate panels, changed inputs and invalid counts stop
the analysis. As a scoring control, a group with four correct responses
has mass 32/7 and a group with eight correct responses has mass zero.
