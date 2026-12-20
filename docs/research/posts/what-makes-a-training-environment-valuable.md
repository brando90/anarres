---
title: What Makes a Training Environment Valuable?
date: 2026-12-07
authors:
  - anarres
readtime: 7
description: How measurements from a starting model can forecast gains, regressions, and uncertainty across training environments.
hide:
  - navigation
  - toc
---

The scarce resource in model training is useful experience: data that the current model can learn from and that improves the intended target at a reasonable cost. Synthetic generation can now produce mathematical problems, code tasks, simulated robot trajectories, proof attempts, and candidate scientific structures faster than teams can train on and evaluate them. Greater supply therefore makes the selection problem more important.

<!-- more -->

The resulting question is simple to state and expensive to answer:

<p class="anarres-article-question">Given a starting model, a target evaluation, a training budget, and several qualified environments, which environment should the model learn from next?</p>

Anarres is an open research program built around that decision. It measures how a starting model interacts with candidate environments, then tests whether those measurements forecast downstream gains, regressions, and failure modes before the full training budget is spent.

## What creates environment value?

Environment qualification establishes whether training experience is usable. Tasks must execute, rewards must reflect the intended objective, and infrastructure failures must remain separate from model failures. Qualification creates an eligible set. Choosing among those candidates requires evidence about which environment will teach a particular model most effectively.

An environment becomes valuable when it creates learning opportunities that the current model can use and distributes them across the behaviors that matter. Those opportunities must also connect to the intended target strongly enough to justify the training cost. Valid feedback is necessary, but it cannot rescue an environment whose signal is too narrow or whose expected gain is smaller than the uncertainty around it.

Environment value is policy-relative. A task that creates useful variation for one model may already be solved by another or remain beyond its reach. The training procedure can also discard apparent signal through masking or concentrate it within a small fraction of tasks. The value of an environment therefore depends on the model being trained and the outcome the run is meant to improve.

## Measuring value before observing outcomes

Anarres begins with repeated attempts from the unchanged starting model. The model remains fixed during these probes, so no reinforcement-learning update occurs. The resulting record shows what experience each candidate environment produces before training begins.

The measurements remain native to each domain. Mathematical reinforcement learning can measure how much learning signal survives per generated token and how broadly that signal is distributed across prompts. Coding requires executable correctness, repository context, and tool reliability. Robotics depends on state coverage, task success, and embodiment. Legal work requires workflow and practice-area resolution. Scientific environments require target-specific validity and acquisition cost. The decision process is shared, while the measurements remain specific to the work being evaluated.

The procedure is prospective, meaning that the prediction is fixed before the corresponding training outcomes are opened. Candidate identities and starting-model measurements are recorded before matched training begins. The forecast is scored only after those runs are complete. This ordering matters because a retrospective fit can explain an observed result without predicting a new one.

## From one study to a cross-domain program

The program began with a controlled question in mathematical reasoning: can usable signal density and effective task coverage forecast the utility of a prompt environment? Changing only the prompt distribution shifted held-out pass@1 by as much as 11.4 percentage points at a matched generated-token budget. Equal compute improved one policy and degraded another, while starting accuracy and reward variation alone did not explain the spread.

That study also established the experimental discipline used throughout Anarres. We ran 32 controlled Qwen3 trajectories from 1.7B to 14B parameters. An initial forecast missed all three best-environment decisions at 8B. We scored that miss, revised the measurements, and froze the new predictor before inspecting the 14B outcomes. On the untouched test, its curve error was 2.29 percentage points, it correctly ordered 77.8% of environment pairs, and 11 of 12 environment-by-budget averages fell inside its empirical uncertainty range. Simple rules remained competitive for the three discrete choices, so the strongest result is prospective curve prediction within the controlled design.

<figure class="anarres-article-figure">
  <img src="../../assets/research/prospective_8b_14b.png" alt="Prospective utility predictions at 8B and 14B. The 8B test shows poor calibration, while the revised frozen model follows the untouched 14B curves more closely." loading="lazy">
  <figcaption>The initial 8B test exposed a calibration failure. After that result was scored, the revised model was frozen before the 14B outcomes were opened. The 14B test improved both curve error and uncertainty coverage.</figcaption>
</figure>

The framework has since expanded beyond a single pair of mathematical coordinates. In [agentic coding](https://github.com/anarres-organization/anarres/tree/main/experiments/agentic/coding-environment-selection), a policy-response rule made three of four best-candidate decisions across two training comparisons. Its choices finished an average of 0.10 points behind the best candidate. One comparison was prospective, while the other was reconstructed without using its outcomes. A broader analysis of completed studies covers 14 independent decisions across seven public sources and shows that reward-label integrity, target shift, and policy-relative feedback carry information that task count alone misses.

Robotics shows why overall utility and localized regression require separate models. In the prospective [RoboMimic Square study](https://github.com/anarres-organization/anarres/tree/main/experiments/robotics/environment-selection/prospective-square-regression-v1), the frozen choice was the strongest 150-demonstration subset and exceeded random selection by 9.77 points, although all-data training remained stronger and a simple length baseline was statistically unresolved. The preregistered state-level regression forecast failed in the opposite direction. A selector can therefore improve one allocation decision without explaining where the resulting policy will change.

The same separation appears in consequential workflows. A released [legal-agent intervention](https://github.com/anarres-organization/anarres/tree/main/experiments/legal/lab-learning-dynamics) improved on average while 27 of 180 tasks regressed by more than two points. Task and workflow structure predicted those regressions across held-out practice areas better than starting behavior alone, although the result comes from one intervention. In coding, a separate leave-one-repository-out audit similarly found that reward-label integrity and target shift helped prioritize severe regressions. Aggregate improvement can therefore coexist with declines in particular workflows.

Scientific decisions add target affinity and acquisition cost. In [molecular design](https://github.com/anarres-organization/anarres/tree/main/experiments/ai-for-science/molecular-design), a frozen graph-aware forecast correctly ordered two replay banks at all three budgets, yet the prespecified decision rule abstained because the observed margins were small relative to uncertainty. Frozen acquisition rules subsequently transferred across independent antibody and protein panels while leaving a smaller set of exploration-favorable landscapes unresolved. In [materials science](https://github.com/anarres-organization/anarres/tree/main/experiments/ai-for-science/materials-science), prospectively frozen selectors missed their best candidates when they extrapolated beyond the range covered by the development environments. These outcomes make evidence-range checks and abstention integral to the method.

## Choosing what to learn from

Across these studies, a useful environment creates learning opportunities that help a particular model improve on the intended target. Dataset size and apparent difficulty describe the available tasks, but neither reveals their teaching value. The relevant question is whether the environment is likely to produce enough improvement to justify the cost and uncertainty of training.

As candidate experience grows, this distinction becomes more consequential. [Synthetic generation](https://arxiv.org/abs/2505.17063) can create reinforcement-learning tasks from a task definition, and [physical-AI systems](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/) can produce simulated experience for robot training. Training and trustworthy evaluation remain expensive, so not every qualified environment can receive a full run. Measuring teaching value helps direct limited training budgets toward the candidates most likely to improve the target.

Environment selection becomes a learning loop when this decision is repeated as the model changes. Tasks that were once informative may become routine, while previously unreachable tasks may begin to produce usable experience. Repeating the measurements after each training round can therefore guide what the model learns from next. This loop should continue only within the range supported by the evidence. When candidates fall outside that range or predicted differences are small relative to training variation, the sound decision is to abstain.

Self-improving systems need a way to judge whether the experience they create is worth learning from. Anarres is built to measure that teaching value so each training decision reflects what the system is ready to learn next.

<footer class="anarres-article-footer" markdown>
Interested in contributing to Anarres? [Join us on Discord](https://discord.gg/xM5dU6Xyw9).
</footer>
