#!/usr/bin/env python3
"""Build the measurement plan for the Mochi RL data campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CANDIDATES = ROOT / "MOCHI_RL_CAMPAIGN_CANDIDATES.json"
CUTOFF = ROOT / "MOCHI_RL_CAMPAIGN_CUTOFF_V3.json"
IDENTITY = ROOT / "MOCHI_STARTING_POLICY_IDENTITY.json"
OUTPUT = ROOT / "MOCHI_STARTING_POLICY_PROBE_PLAN.json"


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object in {path}")
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict[str, Any]:
    candidate_artifact = read_object(CANDIDATES)
    cutoff = read_object(CUTOFF)
    identity = read_object(IDENTITY)
    if identity["model_uri"] != cutoff["campaign_initializer"]["uri"]:
        raise ValueError("starting-policy identity differs from the campaign initializer")
    candidates = {row["candidate_id"]: row for row in candidate_artifact["candidates"]}
    development_ids = sorted(row["candidate_id"] for row in cutoff["observed_outcomes"])
    development_sources = sorted(
        set().union(*(set(candidates[candidate_id]["sources"]) for candidate_id in development_ids))
    )
    development_source_set = set(development_sources)
    target_candidates = []
    for candidate_id, candidate in sorted(candidates.items()):
        if candidate_id in development_ids:
            continue
        sources = set(candidate["sources"])
        target_candidates.append(
            {
                "candidate_id": candidate_id,
                "source_count": len(sources),
                "represented_source_count": len(sources & development_source_set),
                "new_sources": sorted(sources - development_source_set),
            }
        )
    target_candidates.sort(
        key=lambda row: (len(row["new_sources"]), row["source_count"], row["candidate_id"])
    )

    prompt_groups_per_source = 16
    attempts_per_prompt_group = 8
    direct_prompt_groups_per_mixture = 64
    prospective_candidate_count = 4
    canary_prompt_groups = 8
    return {
        "artifact": "anarres_mochi_starting_policy_probe_plan_v3",
        "supersedes": "anarres_mochi_starting_policy_probe_plan_v2",
        "status": "proposed_not_executed",
        "inputs": {
            "candidates_sha256": digest(CANDIDATES),
            "cutoff_sha256": digest(CUTOFF),
            "starting_policy_identity_sha256": digest(IDENTITY),
        },
        "starting_policy": {
            **cutoff["campaign_initializer"],
            **identity,
        },
        "development_panel": {
            "candidate_ids": development_ids,
            "candidate_count": len(development_ids),
            "source_ids": development_sources,
            "source_count": len(development_sources),
        },
        "source_probe_bank": {
            "unit": "prompt group",
            "prompt_groups_per_source": prompt_groups_per_source,
            "attempts_per_prompt_group": attempts_per_prompt_group,
            "planned_prompt_groups": prompt_groups_per_source * len(development_sources),
            "planned_attempts": (
                prompt_groups_per_source * attempts_per_prompt_group * len(development_sources)
            ),
            "selection_rule": (
                "For each qualified source, rank eligible prompt groups by "
                "SHA-256(selection seed, source id, prompt-group id) and take the fixed prefix."
            ),
            "selection_seed": 20261129,
            "no_optimizer_updates": True,
            "shared_evidence_rule": (
                "Generate each source-level attempt once and reweight the same evidence for every "
                "candidate. Do not rerun a prompt because a candidate outcome is favorable."
            ),
        },
        "direct_mixture_probes": {
            "purpose": (
                "Test whether source-level measurements transfer through the native mixture "
                "sampler, verifier, admission rules, and shared runtime."
            ),
            "development_candidate_ids": development_ids,
            "development_candidate_count": len(development_ids),
            "prospective_candidate_count": prospective_candidate_count,
            "prompt_groups_per_mixture": direct_prompt_groups_per_mixture,
            "attempts_per_prompt_group": attempts_per_prompt_group,
            "planned_development_attempts": (
                len(development_ids) * direct_prompt_groups_per_mixture * attempts_per_prompt_group
            ),
            "planned_prospective_attempts": (
                prospective_candidate_count
                * direct_prompt_groups_per_mixture
                * attempts_per_prompt_group
            ),
            "selection_rule": (
                "Use each candidate's native equal-source mixture. Select prompt groups with a "
                "fixed hash seed before generation and retain actual source counts."
            ),
            "no_optimizer_updates": True,
        },
        "composition_transfer_gate": {
            "comparison": (
                "For every development mixture, compare the direct measurement vector with the "
                "vector reconstructed from the source probe bank."
            ),
            "primary_coordinates": [
                "starting-policy success rate",
                "admitted advantage mass per million generated tokens",
                "effective prompt-group coverage",
                "generated tokens per scientifically valid attempt",
            ],
            "decision": (
                "Use source-reweighted measurements for a prospective candidate only when its "
                "bootstrap interval covers the direct measurement. Otherwise use the direct "
                "mixture measurement and record composition transfer as failed."
            ),
            "minimum_development_coverage": "six of seven candidates for every primary coordinate",
        },
        "execution_route": {
            "repository": "marin-community/marin",
            "pipeline_binding": (
                "experiments.post_training.long_loop.evaluation.configured_evaluation_step"
            ),
            "entrypoint": "skyrl_train.entrypoints.main_generate",
            "operation": "generation-only evaluation",
            "training_inputs": [],
            "eval_n_samples_per_prompt": attempts_per_prompt_group,
            "runtime_requirements": {
                "reference_revision": identity["reference_measurement_runtime_revision"],
                "eligibility_retention_change": identity["required_runtime_change"],
                "minimum_trajectory_record_schema_version": identity[
                    "required_trajectory_record_schema_version"
                ],
                "required_disposition_fields": ["loss_eligible", "baseline_eligible"],
            },
            "trajectory_retention": {
                "phases": ["eval"],
                "eval_sample_fraction": 1.0,
                "always_retain_failures": True,
                "always_retain_non_terminating": True,
                "always_retain_loops": True,
                "required": True,
                "redact_fields": [],
                "max_bytes_per_step": None,
                "max_bytes_per_run": None,
            },
            "required_behavior": [
                "load the pinned SFT step-2100 model and tokenizer",
                "reuse the campaign generator, TaskSpec, tool, verifier, and sampling settings",
                "require the eligibility-retention change or an equivalent merged revision",
                (
                    "retain every evaluation trajectory with source id, prompt-group id, "
                    "repetition id, response tokens, loss mask, reward, verifier result, stop "
                    "reason, failure classification, and model provenance"
                ),
                "write no optimizer, checkpoint, or policy-update state",
            ],
            "reference_implementation": (
                "https://github.com/marin-community/marin/blob/"
                "1d6114d2332272b73d8e27b39331de794888ffb0/"
                "experiments/post_training/long_loop/evaluation.py"
            ),
            "why": (
                "Marin already binds evaluation-only policy rollouts to pinned data, model "
                "identity, generation topology, and complete trace retention. Reusing it avoids "
                "allocating trainer GPUs merely to collect starting-policy evidence."
            ),
        },
        "admission_replay": {
            "purpose": (
                "Reproduce the campaign's trainable-token and group-admission decisions from "
                "the retained evaluation trajectories without applying an optimizer update."
            ),
            "implementation_contract": [
                (
                    "use the exact pinned campaign revision's task projection, error-treatment, "
                    "group-advantage, and admission implementations"
                ),
                (
                    "reconstruct each eight-attempt group with its response tokens, loss masks, "
                    "verifier result, failure treatment, and baseline eligibility"
                ),
                (
                    "record physical count, trainable count, baseline-contributor count, every "
                    "rejection reason, raw advantage mass, and admitted advantage mass"
                ),
            ],
            "abstention_rule": (
                "If any field required by the pinned admission implementation is absent, report "
                "raw reward variation only and mark admitted signal, rho, and H unavailable. "
                "Never infer missing admission state from success alone."
            ),
        },
        "execution_stages": [
            {
                "stage": "canary",
                "scope": "one qualified development mixture",
                "prompt_groups": canary_prompt_groups,
                "planned_attempts": canary_prompt_groups * attempts_per_prompt_group,
                "gate": (
                    "all prompts and repetitions are identity-stable; at least 90 percent of "
                    "groups are scientifically complete; at least 95 percent of attempts have "
                    "token, verifier, failure, and admission-replay telemetry; no policy state "
                    "changes"
                ),
            },
            {
                "stage": "development",
                "scope": "26 source probes and seven direct development mixtures",
                "planned_attempts": (
                    prompt_groups_per_source * attempts_per_prompt_group * len(development_sources)
                    + len(development_ids)
                    * direct_prompt_groups_per_mixture
                    * attempts_per_prompt_group
                ),
                "gate": (
                    "validity gates and composition-transfer gate pass, or direct mixture "
                    "measurements replace failed source-reweighted coordinates"
                ),
            },
            {
                "stage": "prospective",
                "scope": "four unopened candidate mixtures",
                "planned_attempts": (
                    prospective_candidate_count
                    * direct_prompt_groups_per_mixture
                    * attempts_per_prompt_group
                ),
                "gate": (
                    "run only after the development model, target panel, and scoring rules are "
                    "frozen"
                ),
            },
        ],
        "measurements": [
            "starting-policy success rate",
            "mixed-outcome prompt-group rate",
            "admitted advantage mass per million generated tokens",
            "effective prompt-group coverage",
            "response-admission rate and advantage-weighted survival",
            "mean and upper-tail generated tokens",
            "verifier failures by source",
            "infrastructure failures by source",
            "target and protected-capability coverage without target outcomes",
        ],
        "validity_gates": [
            (
                "the exact campaign initializer passes a matched Micro210 evaluation without "
                "imputing missing scores"
            ),
            (
                "every source revision, license, task identity, verifier, and qualification "
                "rule is pinned"
            ),
            (
                "at least 90 percent of selected prompt groups retain all eight scientifically "
                "valid attempts"
            ),
            "at least 95 percent of attempts retain generated-token and admission telemetry",
            "the pinned admission replay reproduces group decisions without approximation",
            "verifier and infrastructure failures remain separate from scientific failures",
            "no optimizer update occurs during measurement",
        ],
        "candidate_aggregation": (
            "Apply each mixture's frozen source weights to the source-level records. Recompute "
            "coverage from weighted prompt-group advantage mass rather than averaging source "
            "coverage."
        ),
        "target_selection": {
            "rule": (
                "Among candidates unopened at the cutoff, first require every source to pass "
                "current qualification. Then minimize new sources outside the development probe "
                "bank, minimize total source count, and break ties by candidate id."
            ),
            "candidate_count": len(target_candidates),
            "metadata_only_ranking_top_10": target_candidates[:10],
            "selected_candidate": None,
            "reason_selection_is_deferred": (
                "The best metadata-only candidate contains a source with a documented verifier "
                "defect. Source qualification must run before a target is frozen."
            ),
            "source_qualification_evidence": (
                "https://github.com/marin-community/marin-logbooks/issues/91"
                "#issuecomment-7246490961"
            ),
        },
        "model_ladder": [
            "campaign base-rate and source-overlap baselines",
            "compact structured model using the probe measurements",
            "record-conditioned cross-domain model using the same normalized record",
        ],
        "advancement_gate": {
            "evaluation": "complete-candidate holdouts over the seven development mixtures",
            "requirements": [
                "ordering accuracy above 50 percent",
                "absolute error below the campaign base-rate baseline",
                "lower allocation regret than retaining the incumbent",
                "calibrated abstention when support or measurement validity is insufficient",
                "the composition-transfer gate passes or direct mixture measurements are used",
            ],
            "stronger_model_policy": (
                "Use a larger or multimodal model only after the structured record is complete "
                "and the same blinded holdouts show an improvement."
            ),
        },
        "repository_work": {
            "marin": [
                (
                    "bind the existing generation-only entry point to the exact campaign "
                    "initializer, source pools, and native task runtime"
                ),
                (
                    "retain source id, prompt-group id, all repeated outcomes, admission, token "
                    "cost, and failure class"
                ),
                "finish the forward telemetry repair before launching the probe bank",
            ],
            "marin-logbooks": [
                (
                    "publish the immutable run receipt, artifact references, hashes, coverage, "
                    "and failure accounting"
                ),
                "do not publish candidate training outcomes until the Anarres prediction is frozen",
            ],
            "anarres": [
                "validate and aggregate the released probe records",
                "score source-to-mixture composition transfer before fitting outcomes",
                "fit the model ladder under complete-candidate holdouts",
                (
                    "freeze the target, predictions, uncertainty, regression risks, and "
                    "abstention before scoring"
                ),
            ],
        },
        "claim_boundary": (
            "This artifact plans measurement; it does not claim that a probe ran or that an "
            "unopened candidate can already be ranked."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != encoded:
            raise SystemExit(f"stale artifact: {OUTPUT}")
        return
    OUTPUT.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
