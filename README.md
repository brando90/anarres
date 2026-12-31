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

[Experiment 08](experiments/08_math_selector_feasibility_start_30Dec2026/PREREG.md) checks whether a cheaper probe can distinguish training choices before committing to a five-comparator replication.

This table ranks the repository's verified experiments in descending order of
impact for the International Conference on Machine Learning (ICML) 2027
manuscript ([working draft](paper_latex/icml2027_anarres/anarres_icml2027_draft.pdf);
[honest readiness assessment](docs/HONEST_ICML2027_READINESS_ASSESSMENT_12-26-2026.md)).
It is sorted so a human author can decide quickly what belongs in the main
body, what belongs in the appendix, and what remains compute-blocked.

| Rank | Placement | Experiment | Chronology | Verified headline metric | Why include (rationale) |
| ---: | --- | --- | --- | --- | --- |
| 1 | Main Body Core | [Pre-Registered Natural-Environment Math GRPO RL, 144 Arms, 3 Model Families](experiments/surrogate-models/prospective-natural-math-rl-v2/results.md) | `prospective` (`PREREG.md` and forecast SHA-256 `ca3ada67` frozen in `7ec1ecf` before RL; 144 arms scored 12-30-2026) | Primary sampled (`n=18` panels, `K=6` cohort blocks): `anarres_rho` regret `0.2406` (`+2.14` pp) vs closest-to-50% `0.4038`, Easiest `0.4296`, Random `0.5211`, Uniform `0.6405`, `5/6` cohorts won each; raw `p=0.0312`, Holm-4 `p=0.125` (pre-registered `H1` NOT confirmed; smallest attainable Holm-4 `p` with 6 blocks is `0.0625`); `max_H` is nominally lower and indistinguishable (`0.2355`, `3/6` tied); greedy regret `0.2608` (best Holm-4 `p=0.0625`); abstention AUC `0.525`; `43/144` arms below `pi0`; probing costs `2.2x` the target tokens of one training seed | The best-designed test in the paper: independent natural environments, three open families, frozen forecast, no engineering toward `rho`. It supports a point-estimate lead over four baselines, fails the corrected primary test, and does not separate `rho` from `max_H`. Reporting it verbatim is what makes the other ranked items credible. |
| 2 | Main Body Core | [Post-Freeze MBPP Curriculum Study & Equal-Cardinality `pi0` Audit](experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/README.md) | `prospective` (pre-RL freeze `3a435496`, 48 GRPO runs, custom split, post-QA amendment `v2`) | Primary sampled (`n=6`): regret `0.2255` (`+3.28` pp, `4/6` wins; Qwen `0.0000` vs Easiest `0.5569`; SmolLM2 `0.4510` vs Easiest `0.0417`; `p=0.3750/0.2969/0.1250`); greedy `0.1111` (`p=0.0156` 6-pair, `0.1250` cohort-blocked); `25/96 (26.0%)` cells `< pi0`; `raw_margin` AUC `0.3125` (`4/12` fails, `p=0.809`) | Adds a second verifiable RL domain with 100% `pi0` logging and equal cardinality (`m=4`), candidly reporting Qwen vs SmolLM2 divergence, 6/12 step-capped easy runs, surrogate scale collapse, and unsupported abstention. |
| 3 | Main Body Core | [Zero-Leakage Process-Separated Surrogate + Two-Confound Abstention Audit](experiments/surrogate-models/zero-leakage-nested-surrogate-v1/README.md) | `retrospective` (57 outer + 734 inner folds) | LOSO-51 TF-IDF `0.2242` vs ridge `0.2447` (`p=0.5627`); EB abstention tie-confounded (`0.4054` untied); on untied TF-IDF panels, `cardinality_only` beats `margin_z` on all 4 suites (`0.9924/0.6967/0.6778/0.6009`) | Strongest methodological contribution: demonstrates how tie detection and within-panel z-scoring (`margin_z=2`) create false-positive abstention AUC. |
| 4 | Main Body Core | [OpenR1-Math 4-Scale Utility Law + Stress Tests](experiments/mathematics/environment-utility/README.md) | `prospective` 14B + `retrospective` stress tests | 14B RMSE `2.29` pp (`2.3422` zero-util), regret `0.2876` pp (ties `Always-HL`), perm `p=0.1250/0.2500`, `25/48 (52.1%)` cells `< pi0` | Anchor multi-scale RL intervention (Qwen3 1.7B-14B, 32 GRPO runs) with transparent stress comparators and explicit negative-lift rates. |
| 5 | Main Body Core | [Lean 4.22 RAMDISK Qualification & Dual-Prover GPU Support Probe](experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/README.md) | `source_qualification` + GPU probe (`2,304` rollouts) | `363/426 (85.2%)` qualified (`144` probed); `Goedel-Prover-V2-8B` `416/1,137 (36.6%)` strict passes (observed `rho=239.5` `[157.7, 342.6]` olympiad vs `209.6` `[118.0, 312.8]` foundations) vs `DeepSeek-Prover-V2-7B` `0/1,152` | Establishes the observed open-weight formal-verification support gate and shows pre-RL probing catches zero-pass policy collapse before RL spend. |
| 6 | Main Body Core | [Lean 4 Formal Identifiability & Signal Lemmas](experiments/surrogate-models/identifiability-theory-lean4/README.md) | `formal_proof` | `8/8` Lean 4.18.0 integer/natural-number theorems (`0 sorry`, `[propext, Quot.sound]`, `1,301` exact `Fraction` checks) | Formalizes min-max shift invariance (`pi0` non-identifiability), positive-part reference-retention harm bounds, binary GRPO advantage mass, and cardinality monotonicity. |
| 7 | Main Body Core | [Marin Grug 10-Model 915-Lineage Composition Ablation](experiments/mathematics/environment-utility/composition-feature-ablation-v1/README.md) | `retrospective` (10-family LOFO) | `M5` content Hellinger-RBF best regret `0.1539` (raw `p=0.0273` vs `M1` `0.2000`, Holm `p=0.2461`); `M2a` entropy (`0.1768`) matches 7-feat `M2` (`0.1776`, `p=0.7422`); `M6` (`0.1654`) does not beat `M5` | Dissects why plug-in linear composition transfer fails and enforces Holm-Bonferroni correction across 10 families. |
| 8 | Appendix B / Synthesis Ledger | [Molecular Design Prospective Acquisition Panels](experiments/ai-for-science/molecular-design/README.md) | `2 prospective` + `1 prospective_with_caveat` (archival oracle studies) | Protein `0.0559` regret (`7` datasets), Antibody `0.2405` regret (`6` assays), Reaction Q07820 `3/3` point-correct (`3/3` abstentions, `0` issued decisions) | Non-RL prospective breadth across computational/oracle acquisition panels; tracked in the Appendix B synthesis ledger. |
| 9 | Appendix B / Synthesis Ledger | [Materials MLIP & Robotics Square Regression Negative Controls](experiments/ai-for-science/materials-science/mlip-phonon-environment-selection/README.md) | `prospective_negative` (regression risk) | Materials target regression ROC AUC `0.494`; Robotics Square regression-risk forecast reversed (selected subset also trailed all-data reference by `3.91` pp) | Documents clear prospective failure boundaries for pre-RL regression-risk proxies in the Appendix B synthesis ledger. |
| 10 | Appendix B / Supporting | [Agentic Coding RLVE & TMax Shadow Selection](experiments/agentic/coding-environment-selection/README.md) | `prospective_with_caveat` + `shadow` | Prospective RLVE `1/2` wins (`0.20` pp regret, 1 seed); shadow TMax `2/2` wins (`0.00` pp) | Caveated agentic coding datapoint because reward information alone matches the full rule and RLVE is single-seed. |
| 11 | Appendix B / Supporting | [Robotics PushT, Legal SylloGym, & Finance Held-Out Audits](experiments/robotics/environment-selection/prospective-pusht/README.md) | `prospective_with_caveat` + `retrospective` | PushT abstention correct; Legal `0.00` pp regret (chronology caveat); SNFinLLM CPT transfers while SFT/DPO do not | Cross-domain evidence breadth without overclaiming prospective validity where caveats apply. |
| 12 | Main Body Negative / Appendix B | [Representation Procrustes & Agentic Trace Prefix Audits](experiments/agentic/trace-behavior-environment-prediction/cross-source-prefix-audit/README.md) | `retrospective` | Procrustes degrades direction `79.2% -> 77.1%`; `6,584` Wild-Trajectory + `1,794` FaaP decouple AUC/log-loss on `3/4` axes | Clean negative controls showing richer hidden states and trace prefixes do not trivially solve environment selection. |
| 13 | Appendix B / Supporting + Frozen Queue | [Goedel-Prover-V2-8B Lean 4.22 Prospective GRPO RL (8 arms, scored)](experiments/cyber/formal-verification/prospective-lean4-grpo-v1/README.md) & Chemistry RetroEnv 24-Run Panel (PR #123) | `prospective` (Lean, under-budgeted) + `frozen_pre_rl` (Chemistry) | Lean: `anarres_rho` chose the lowest-scoring environment (regret `1.0000`, `1` panel, `0-3` gradient updates per arm; matched zero-update control `21.53%`, so the apparent drop from the unmatched `29.17%` probe is a decoding artifact); Chemistry `4 x 2 x 3` panel staged, outcomes unopened | Records an honest single-panel boundary for formal verification and keeps the remaining natural-environment panel visible, without any claim of support or refutation. |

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
