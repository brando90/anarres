## Goal of this fork (Brando, 12-17-2026; read before running any experiment)

Anarres is Brando's priority project (with VeriBench, VeriBench private and corr vs ce). The goal: measure and compare training environments before committing the full training budget, so the choice of environment is predicted, not guessed. The current gate is **D12**: does the Qwen3-4B reinforcement learning (RL) pipeline reproduce the paper? It runs on included compute only (free queues and subscription plans), with no paid or non-included compute, and the label "does not reproduce" is locked before any data. Keep it moving; use another included GPU source rather than stalling.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anarres-logo-dark.png">
    <img src="docs/assets/anarres-logo-mark.png" alt="Anarres" height="128">
  </picture>
</p>

<h1 align="center">Anarres</h1>

<p align="center"><strong>Measure and compare training environments before committing the full training budget.</strong></p>

<p align="center">
  <a href="https://github.com/anarres-organization/anarres/actions/workflows/quality.yml"><img src="https://github.com/anarres-organization/anarres/actions/workflows/quality.yml/badge.svg" alt="Quality"></a>
  <a href="https://github.com/anarres-organization/anarres/releases"><img src="https://img.shields.io/github/v/release/anarres-organization/anarres?filter=anarres-cli-v%2A&amp;label=CLI" alt="Latest CLI release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/cli.md">Documentation</a> ·
  <a href="#research-program">Research</a> ·
  <a href="WORKSTREAMS.md">Workstreams</a> ·
  <a href="https://github.com/anarres-organization/anarres/releases">Releases</a> ·
  <a href="https://github.com/anarres-organization/anarres/issues">Issues</a>
</p>

Anarres is an open-source toolkit and research program for predicting how
training environments shape model improvement. It qualifies task sources,
measures the experience they produce under a starting policy, compares
compatible candidates, and preserves the evidence behind each decision.

Equal post-training budgets can improve a model, do little, or make it worse.
Anarres makes those differences measurable before an expensive training run.

## Install

On macOS or Linux:

```bash
brew install anarres-organization/tap/anarres && anarres --version
```

The standalone installer is available when Homebrew is not:

```bash
curl --proto '=https' --tlsv1.2 -LsSf \
  https://github.com/anarres-organization/anarres/releases/latest/download/anarres-cli-installer.sh | sh
"${CARGO_HOME:-$HOME/.cargo}/bin/anarres" --version
```

Open a new terminal after the standalone installer updates `PATH`. If the shell
still cannot find the command, run `~/.cargo/bin/anarres --version` to confirm
the installation and follow the [PATH troubleshooting guide](docs/releases.md#command-not-found).

Windows, pinned-version, archive, checksum, and source-install options are in
the [release guide](docs/releases.md).

## Quick start

Run the bundled CPU-only workflow:

```bash
anarres demo
```

The demo runs locally without an adapter or GPU. It qualifies two candidate
environments, measures the experience each produces under the same starting
policy, checks that they can be compared, and writes validated portable
records. The comparison makes their usable signal density and effective
coverage visible before training.

```text
  ✓ Qualified    math-reference-demo-v1
  ✓ Measured     math-reference-demo-v1
  ✓ Compatible   candidate panel

ENVIRONMENT               SIGNAL / 1M   COVERAGE  ADMITTED   REPAIR
math-alternative-demo-v1     214.2857     0.4154         2        1
math-reference-demo-v1       833.3333     0.6533         2        1
```

Use the generated records immediately:

```bash
anarres design \
  .anarres/demo/environment.json \
  .anarres/demo/environment-alternative.json
```

Generated records live in the local `.anarres/` working directory and can be
regenerated. The demo adds `.anarres/.gitignore` so these local records do not
appear in Git status. Run it from a project directory or pass `--output` to
choose a different location. Real domain data uses one of the domain workflows
described below.

The [CLI guide](docs/cli.md#first-run) includes the complete terminal output,
then continues with your own measurements, domain workflows, JSON output, and
shell completions.

## Core CLI and domain workflows

Bring two or more candidate sources and the starting model or system you want
to evaluate. A source may contain prompts, proof tasks, robot episodes, legal
matters, molecular structures, atomistic configurations, or another
domain-defined form of training experience.

Keep each source in its native format. Homebrew and the standalone installer
provide the core CLI; `uv` installs only the domain adapter you need from a
tagged Anarres release. The available adapter names are `formal`, `robotics`,
`legal`, `materials`, `molecular`, `finance`, `coding`, and `vulnerability`.
Follow the [adapter installation guide](docs/adapters.md) before connecting a
source:

```bash
anarres init ./candidate-a \
  --adapter <adapter> \
  --revision git:<full-commit> \
  --license <SPDX-identifier>
```

`inspect` reports what the installed adapter can do with that format. Adapters
that accept raw environments can qualify their declared native source. The
coding evidence adapter instead exports released profiles and audits public
Marin validation records without claiming a native runtime. Adapters that can
execute a starting policy also expose `probe`:

```bash
anarres inspect ./candidate-a
anarres qualify ./candidate-a
anarres probe ./candidate-a \
  --policy <policy> \
  --policy-revision <revision> \
  --output .anarres/probes/candidate-a
anarres measure .anarres/probes/candidate-a \
  --output .anarres/environments/candidate-a.json
```

The revision is preserved as supplied; use a full commit, content digest, or
immutable release identifier rather than a moving branch name. Native source
qualification is available across the maintained adapters, but only the
molecular adapter currently exposes the shared `probe` command, and that path
requires its policy weights, replay bank, and scientific contracts. The bundled
demo remains the only zero-setup path through qualification, measurement, and
comparison. See the [input guide](docs/cli.md#what-you-bring) and
[adapter guide](docs/adapters.md) for each domain's exact boundary.

Homebrew installs the native `anarres` binary. Its built-in commands operate on
portable records and do not require a domain runtime:

| What you want to do | Start with | What it returns |
| --- | --- | --- |
| Connect a native environment to an adapter | `anarres init <directory> ...` | A pinned `anarres.toml` source manifest |
| Inspect a native environment and its adapter | `anarres inspect <environment>` | Native format, source identity, adapter readiness, and missing requirements |
| Measure a source under the starting policy | `anarres probe <environment> ...` | A shared probe-run or domain-native profile input |
| Find invalid, unusable, or comparison-ready evidence | `anarres qualify <environment-or-evidence>` | Source checks, measurement status counts, or behavioral-pressure diagnostics |
| Create a portable environment record | `anarres measure <input> --output <record>` | Coordinates, provenance, costs, and a content digest |
| Compare a candidate panel | `anarres design <record-a> <record-b>` | Compatibility checks and candidate coordinate ranges |
| Check a record before using it | `anarres validate <record>` | Structural, semantic, and integrity results |

Domain workflows are installed separately because robotics simulators, legal
evaluators, chemistry packages, and executable sandboxes have different
dependencies. Once installed, they appear under the same CLI:

```bash
anarres adapter list
anarres legal status --repository .
anarres robotics status --repository .
```

The adapter preserves each study's measurements, units, failure states, and
costs rather than replacing them with one universal model. See
[Install domain workflows](docs/adapters.md) for the supported adapters and
their first useful commands.

Qualification can also audit whether reinforcement favors a monitored behavior
under the current policy. The [behavioral-pressure guide](docs/behavioral-pressure.md)
shows how to pin and validate trait detectors, condition on context, retain
negative controls, and keep these diagnostics separate from predictions of
post-training behavior.

## How it works

```text
task sources
    → verify fixtures and rewards
    → measure experience under the target policy
    → compare compatible candidates
    → evaluate domain-specific predictions with controlled training
```

Anarres keeps three questions separate: whether a task and verifier work,
whether the starting policy produces usable experience, and whether training on
that experience improves a held-out target. Infrastructure failures never
become ordinary unsuccessful attempts.

## Research program

| Area | Question | Status |
| --- | --- | --- |
| [Mathematics](experiments/mathematics/README.md) | Can starting-policy measurements predict finite-budget RL utility across model scale? | Four-scale evidence released |
| [Agentic systems](experiments/agentic/README.md) | Which measurements transfer to terminal, coding, and tool-using agents? | Domain workflows available |
| [Cyber: formal verification](experiments/cyber/formal-verification/README.md) | Which executable proof environments improve held-out verification under a fixed policy and budget? | Evidence and runtime qualification released |
| [Cyber: vulnerability exploitation](experiments/cyber/qualification/README.md) | Which authorized exploit-generation environments provide measurable signal and held-out improvement? | Source qualification released |
| [Molecular design](experiments/ai-for-science/molecular-design/README.md) | Which molecular environments and acquisition strategies improve target-specific outcomes under fixed compute or oracle budgets? | Prospective computational evidence released |
| [Materials science](experiments/ai-for-science/materials-science/README.md) | Which atomistic training distributions improve a materials model for a specified physical target and compute budget? | Prospective test scored |
| [Robotics](experiments/robotics/README.md) | Which environments help robots improve across diverse embodied tasks? | Prospective evidence released |
| [Legal reasoning](experiments/legal/README.md) | Can policy-relative measurements guide legal training-mixture selection? | Evidence and source qualification released |
| [Agentic finance](experiments/finance/README.md) | Which finance-task distributions improve held-out work under fixed training and control budgets? | Retrospective evidence and source qualification released |
| [Healthcare](experiments/healthcare/README.md) | Which clinical-documentation environments improve held-out note quality while preserving clinically important facts? | Source and evaluation-data qualification; prospective protocol |

Statuses describe released evidence, not a uniform claim of predictive support.
The [domain support matrix](docs/domain-support.md) separates public protocols,
runnable adapters, and downstream validation.

The flagship mathematics release also provides a compact, CPU-only view of one
prospective decision and its full evidence boundary:

```bash
python experiments/mathematics/environment-utility/scripts/inspect_release.py
```

The report traces candidate measurements to frozen predictions, observed
decisions, allocation regret, probe cost, and the failed composition-transfer
test without rerunning training.

## ICML 2027 paper-impact experiment ranking

The [Wave 5 fixed-cohort calculator](experiments/09_math_fixed_cohort_power_start_31Dec2026/README.md) sizes the five-comparator math study before probes or training so Anarres can identify an informative environment comparison before committing compute.

The [Wave 6 split analysis](experiments/10_math_selector_split_stability_start_01Jan2027/results.md) measures how repeatable environment choices are at a fixed probe size before Anarres commits to training.

The [Wave 7 held-out replay](experiments/11_math_selector_heldout_regret_start_01Jan2027/PREREG.md) tests whether an environment chosen on one probe half retains signal density and effective coverage on disjoint questions before Anarres commits a training budget.

**Predictable Post-Training Environment Selection** · [Anonymous paper](paper_latex/icml2027_anarres/anarres_icml2027_draft.pdf) · [Paper with supplementary tables](paper_latex/icml2027_anarres/00_main_arxiv.pdf) · [Technical report](paper_latex/mega_tech_report/mega_tech_report.pdf) · [Readiness history](docs/HONEST_ICML2027_READINESS_ASSESSMENT_12-26-2026.md)

**As of 12-30-2026, ICML 2027 main track readiness is 5.5/10. I would not submit yet. Award NO (1/10).** These are judgment scores. The strongest current fit is a workshop on evaluation methodology or negative results. The paper shows how a study can fail before training begins, but the 144 earlier runs did not establish a gain over simple rules. The cheaper probe still costs 2.21 times the token target of training one candidate.

**#1 blocker experiment [p 8/10].** Preregister a larger, fixed sample of independent math cohorts with the same five comparators, including maximum coverage. Plan the sample for a meaningful regret reduction before collecting more data. Retain every cohort. Before training, stop if the largest Holm-adjusted minimum exceeds 0.05. Otherwise train all four candidates with matched seeds and score held-out regret, starting-model lift and total cost including the probe. Require lower regret against all five rules after Holm at 0.05 to support the primary claim. The eight cohorts below fail at coverage even with perfect outcomes. More training seeds on them cannot fix this.

[Experiment 08](experiments/08_math_selector_feasibility_start_30Dec2026/results.md) checks whether a cheaper probe can distinguish training choices before committing to a five-comparator replication. Lower normalized regret means less accuracy lost relative to the best candidate. Rows are ranked by relevance to the claim. Grouped rows link the first study, with related controls described in the [earlier ranking](https://github.com/brando90/anarres/blob/4a29e75/README.md#icml-2027-paper-impact-experiment-ranking).

| Rank | Experiment Folder & Commit | Reviewer Objection Tested | Measured Result (n, CI/p) | Section/Appendix Placement |
| ---: | --- | --- | --- | --- |
| 1 | [experiments/surrogate-models/prospective-natural-math-rl-v2](experiments/surrogate-models/prospective-natural-math-rl-v2/) [`4a29e75`](https://github.com/brando90/anarres/commit/4a29e75791f1f9539154442bc9fde1aaebed72c2) | Does signal per token beat simple choices on natural math tasks? | 144 runs, 18 panels, 6 cohorts. Regret 0.2406 versus 0.4038 to 0.6405. Raw p = 0.03125, Holm p = 0.125 for each primary comparison. Coverage scored 0.2355. | §7, primary training result |
| 2 | [experiments/08_math_selector_feasibility_start_30Dec2026](experiments/08_math_selector_feasibility_start_30Dec2026/) [`bd6a591`](https://github.com/brando90/anarres/commit/bd6a5913ae2f80070b71bfc71af1bbdfc1ada6b1) | Can the cheaper probe distinguish all five comparisons before training? | 12,288 answers, 24 panels, 8 cohorts. Density and coverage differed on 5/24 panels in 4/8 cohorts. Best possible p = 0.0625. Probe / four-run token target 0.553 (95% interval 0.543–0.562). | §7, prospective design check |
| 3 | [experiments/surrogate-models/prospective-pi0-surrogate-validation-v1](experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/) [`da1ffff`](https://github.com/brando90/anarres/commit/da1ffff64acf947914902db25513ae8c53083a71) | Does the result transfer to executable programming tasks? | 48 runs, 6 panels, 3 cohorts. Sampled regret 0.2255, 4/6 wins. Greedy p = 0.125 against the uniform mix with cohort blocking. Baselines made identical choices on all 6 panels. | §6, engineered curricula |
| 4 | [experiments/surrogate-models/zero-leakage-nested-surrogate-v1](experiments/surrogate-models/zero-leakage-nested-surrogate-v1/) [`fcc6eb1`](https://github.com/brando90/anarres/commit/fcc6eb150eb3f87fd4bdb5deac6cac00acd52aa3) | Can ties and candidate counts explain apparent confidence? | 51 studies, 57 outer folds. Text versus ridge regret 0.2242 versus 0.2447, p = 0.5627. Panel size beats the standardized margin in 4/4 suites. | §8, retrospective controls |
| 5 | [experiments/mathematics/environment-utility](experiments/mathematics/environment-utility/) [`3f3b54c`](https://github.com/brando90/anarres/commit/3f3b54c1b466311a2868aa0681e8d6bbe63bb83b) | Does a forecast transfer to a larger model? | 32 runs at four scales. At 14B, prediction error 2.29 percentage points versus 2.3422 for zero improvement. Fixed heuristic ties regret at 0.2876 points, permutation p = 0.2500 for regret. | §5, scale transfer |
| 6 | [experiments/surrogate-models/identifiability-theory-lean4](experiments/surrogate-models/identifiability-theory-lean4/) [`3f3b54c`](https://github.com/brando90/anarres/commit/3f3b54c1b466311a2868aa0681e8d6bbe63bb83b) | Does relative regret identify improvement from the starting model? | 8/8 Lean declarations compiled. The prior study records 1,301 exact checks. Deterministic identities have no p-value. | §4 and Supplement A |
| 7 | [experiments/cyber/formal-verification/open-weight-lean-support-probe-v1](experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/) [`da1ffff`](https://github.com/brando90/anarres/commit/da1ffff64acf947914902db25513ae8c53083a71) | Can both starting models generate usable proof signal? | 363/426 tasks qualified. Goedel 416/1,137 versus DeepSeek 0/1,152 passes. Goedel density difference +29.9 per million tokens, 95% interval [−102.1, 165.3]. | §10, proof support |
| 8 | [experiments/mathematics/environment-utility/composition-feature-ablation-v1](experiments/mathematics/environment-utility/composition-feature-ablation-v1/) [`3f3b54c`](https://github.com/brando90/anarres/commit/3f3b54c1b466311a2868aa0681e8d6bbe63bb83b) | Does a richer mixture model improve predictions? | 915 lineages, 10 families. Best regret 0.1539 versus 0.2000 for the linear reference, raw p = 0.0273, Holm p = 0.2461. | §9, retrospective ablation |
| 9 | [experiments/cyber/formal-verification/prospective-lean4-grpo-v1](experiments/cyber/formal-verification/prospective-lean4-grpo-v1/) [`909d234`](https://github.com/brando90/anarres/commit/909d2345b2122389444fc31b3570c03028f63ee6) | Does the proof experiment isolate a training effect? | 8 runs, one panel, 0 to 3 updates per run. Regret 1.0000. Matched zero-update accuracy 21.53%. No replication interval. Chemistry outcomes remain unopened. | §10 and Supplement B, low training budget |
| 10 | [experiments/ai-for-science/molecular-design](experiments/ai-for-science/molecular-design/) [`70078ac`](https://github.com/brando90/anarres/commit/70078ac15d19d95a627b45019ff2e3d7f31e24f6) | How far do the acquisition results extend? | Protein regret 0.0559 across 7 datasets and antibody regret 0.2405 across 6 assays. Reaction panel issued 0/3 decisions. Intervals unavailable. | Supplement B, molecular acquisition |
| 11 | [experiments/ai-for-science/materials-science/mlip-phonon-environment-selection](experiments/ai-for-science/materials-science/mlip-phonon-environment-selection/) [`f7fac59`](https://github.com/brando90/anarres/commit/f7fac59e1950e9cb91701d563091bead967760a3) | Can the risk score detect a regression? | Materials risk area under the receiver operating characteristic curve 0.494. Separate robotics control trailed the reference by 3.91 points. Counts and intervals unavailable in the synthesis. | Supplement B, negative controls |
| 12 | [experiments/agentic/coding-environment-selection](experiments/agentic/coding-environment-selection/) [`3ad85e2`](https://github.com/brando90/anarres/commit/3ad85e20c499a8f3e50abcc7543458319ffb1cf8) | Do coding decisions replicate across targets? | Prospective 1/2 wins with 0.20 points of regret and one seed. Shadow reconstruction 2/2 wins. Intervals unavailable. | Supplement B, coding |
| 13 | [experiments/robotics/environment-selection/prospective-pusht](experiments/robotics/environment-selection/prospective-pusht/) [`1dde192`](https://github.com/brando90/anarres/commit/1dde192b691b5f528bddd6978b4ba36ad5a191b1) | Does every domain support prospective selection? | The robotics selector abstained on a three-arm panel. Legal regret was 0.00 points with a timing caveat. Finance transfer depended on the objective. Intervals unavailable. | Supplement B, scope |
| 14 | [experiments/agentic/trace-behavior-environment-prediction/cross-source-prefix-audit](experiments/agentic/trace-behavior-environment-prediction/cross-source-prefix-audit/) [`0981abd`](https://github.com/brando90/anarres/commit/0981abd14d031bab944300dbd05c8a6bc2242c10) | Are richer representations sufficient? | 6,584 and 1,794 traces. Ranking and log loss diverged on 3/4 holdout axes. Direction accuracy declined from 79.2% to 77.1% in a separate alignment control. Intervals unavailable. | §9, negative controls |

## Develop

The reference environment-processing path is CPU-only. Repository development
requires Rust, Python 3.11 or newer, [`uv`](https://docs.astral.sh/uv/), and
`make`.

```bash
git clone https://github.com/anarres-organization/anarres.git
cd anarres
make setup
make check
make study-check
make example
```

`make check` tests software and schemas. `make study-check` separately
reproduces the compact released study records and maintained adapter outputs.
The slower `make study-check-extended` also runs exhaustive isolated releases.

Install the native command from a checkout with
`cargo install --path crates/anarres-cli --locked`. Each study README contains
its own reproduction command and scientific scope.

## Repository map

```text
crates/       Native command-line and systems components
packages/     Reusable libraries with maintained interfaces
data/         Environment acquisition, qualification, and construction
experiments/  Domain-organized research and released evidence
schemas/      Versioned machine-readable contracts
docs/         Architecture, standards, and design decisions
examples/     Small examples that run without a cluster
tools/        Repository validation tools
tests/        Cross-package integration tests
```

Large model weights and checkpoints are distributed through versioned artifact stores rather than Git. Compact configurations, results, manifests, and analyses live beside the research they reproduce.

## Documentation

- **Use the software:** [CLI guide](docs/cli.md), [adapter installation](docs/adapters.md), [release and verification guide](docs/releases.md), and [first-run evaluation](docs/first-run-evaluation.md)
- **Integrate a domain:** [domain adapters](docs/architecture/domain-adapters.md), [adapter authoring](docs/architecture/adapter-authoring.md), and [measurement conventions](docs/conventions/README.md)
- **Understand the system:** [repository architecture](docs/architecture/repository.md), [scientific preservation](docs/architecture/scientific-preservation.md), [performance](docs/performance.md), and [domain support](docs/domain-support.md)
- **Contribute:** [contribution guide](CONTRIBUTING.md), [governance](GOVERNANCE.md), and [security policy](SECURITY.md)

## About the name

Anarres takes its name from the moon in Ursula K. Le Guin's [*The Dispossessed*](https://www.ursulakleguin.com/dispossessed), whose society develops under distinct environmental and social constraints. The project carries that question into learning systems: how does an environment shape the improvement a model can realize from a fixed compute budget?

## Contributing

Contributions to source adapters, qualification checks, shared measurements, evaluation, documentation, and scientific experiments are welcome. Use the [workstream registry](WORKSTREAMS.md) to find the relevant repository path, issue queue, and discussion channel, then read [CONTRIBUTING.md](CONTRIBUTING.md). Consequential changes to shared schemas or maintained interfaces begin with an RFC. Ordinary fixes and experiment-local improvements can proceed through a pull request.

## Citation

If you use Anarres in your research, please cite the project:

```bibtex
@software{anarres2026,
  author = {{Anarres contributors}},
  title = {Anarres: Open Infrastructure and Research for Predictable Post-Training},
  year = {2026},
  url = {https://github.com/anarres-organization/anarres}
}
```

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff). Study-specific citations will accompany their public research releases.

## Acknowledgements

Anarres draws on ideas and infrastructure from the broader open-source research community. We are especially grateful to [Marin](https://github.com/marin-community/marin), [LeRobot](https://github.com/huggingface/lerobot), [OpenSpiel](https://github.com/google-deepmind/open_spiel), and [vLLM](https://github.com/vllm-project/vllm) for demonstrating strong approaches to experiment organization, reusable components, evaluation, and open collaboration.

The documentation site is built with [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/). Its information architecture is informed by the public documentation of [uv](https://docs.astral.sh/uv/), [Bun](https://bun.com/docs), [vLLM](https://docs.vllm.ai/), and [Marin](https://marin.community/).

## License

Unless a subdirectory states otherwise, Anarres software is released under the [Apache License 2.0](LICENSE). Dataset and model artifacts retain their upstream licenses and terms.
