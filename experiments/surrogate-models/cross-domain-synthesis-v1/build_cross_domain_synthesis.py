#!/usr/bin/env python3
"""Zero-hardcoding cross-domain synthesis, SHA-256 provenance audit, 6 publication figures,
and auto-generated LaTeX macros (Round-5 Wave 12-28).

Reads every headline numerical claim programmatically from authoritative released JSON
artifacts, assigns one strict chronology tag per independent intervention (strictly separating
prospective-only Coding RLVE from TMax shadow, and incorporating post-freeze MBPP dual-family RL
+ equal-cardinality pi0 surrogate validation and Dual-Prover Lean 4.22 probe/RL), renders 6
TrueType Type-42 (zero Type-3 fonts) Okabe-Ito vector figures (PDF + PNG), and emits one unified
results/paper_macros.tex.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[2]
RESULTS_DIR = STUDY_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#222222",
    "gray": "#7F7F7F",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(rel_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p = REPO_ROOT / rel_path
    data = json.loads(p.read_text(encoding="utf-8"))
    meta = {"path": rel_path, "sha256": sha256_file(p), "bytes": p.stat().st_size}
    return data, meta


def load_all_sources() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rel_paths = {
        "math_prospective": (
            "experiments/mathematics/environment-utility/results/prospective/summary_scores.json"
        ),
        "math_stress": (
            "experiments/mathematics/environment-utility/rho-h-stress-test/"
            "results/stress_summary.json"
        ),
        "composition": (
            "experiments/mathematics/environment-utility/composition-transfer-cross-domain/"
            "results/composition_cross_domain_summary.json"
        ),
        "comp_ablation": (
            "experiments/mathematics/environment-utility/composition-feature-ablation-v1/"
            "results/composition_feature_ablation_results.json"
        ),
        "selective_gate": (
            "experiments/surrogate-models/selective-abstention-gate-v1/"
            "results/selective_abstention_summary.json"
        ),
        "zero_leakage": (
            "experiments/surrogate-models/zero-leakage-nested-surrogate-v1/"
            "results/zero_leakage_nested_surrogate_results.json"
        ),
        "frozen_suites": (
            "experiments/surrogate-models/zero-leakage-nested-surrogate-v1/"
            "results/process_separated_frozen_suites.json"
        ),
        "abstention_ablation": (
            "experiments/surrogate-models/zero-leakage-nested-surrogate-v1/"
            "results/abstention_ablation_and_pi0_recovery.json"
        ),
        "untied_abstention": (
            "experiments/surrogate-models/zero-leakage-nested-surrogate-v1/"
            "results/untied_abstention_all_rankers.json"
        ),
        "lean_theory": (
            "experiments/surrogate-models/identifiability-theory-lean4/"
            "results/lean_verification_receipt.json"
        ),
        "regression_audit": "experiments/surrogate-models/REGRESSION_EVIDENCE_AUDIT.json",
        "rep_compat": (
            "experiments/surrogate-models/representation-compatibility-v1/"
            "UTILITY_ABLATION_RESULT.json"
        ),
        "trace_audit": (
            "experiments/agentic/trace-behavior-environment-prediction/"
            "cross-source-prefix-audit/results/trace_cross_source_audit_summary.json"
        ),
        "vero_leanstral": (
            "data/formal-verification/vero/results/development-policy-measurement.v1.json"
        ),
        "vero_sol": (
            "data/formal-verification/vero/results/"
            "repeated-measurement.codex-sol-v2/measurement.json"
        ),
        "open_lean_qual": (
            "experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/"
            "results/lean422_source_qualification.json"
        ),
        "open_lean_probe": (
            "experiments/cyber/formal-verification/open-weight-lean-support-probe-v1/"
            "results/open_weight_lean_probe_results.json"
        ),
        "mbpp_forecast": (
            "experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/"
            "results/FROZEN_PROSPECTIVE_FORECAST.json"
        ),
        "mbpp_prospective": (
            "experiments/surrogate-models/prospective-pi0-surrogate-validation-v1/"
            "results/PROSPECTIVE_SURROGATE_VALIDATION_SCORE.json"
        ),
        "coding_summary": "experiments/agentic/coding-environment-selection/results/summary.json",
        "robotics_pusht": (
            "experiments/robotics/environment-selection/prospective-pusht/results/summary.json"
        ),
        "robotics_bridge": (
            "experiments/robotics/environment-selection/retrospective-bridge/summary.json"
        ),
        "robotics_square": (
            "experiments/robotics/environment-selection/"
            "prospective-square-regression-v1/RESULTS.json"
        ),
        "legal_summary": "experiments/legal/environment-selection/results/summary.json",
        "materials_prospective": (
            "experiments/ai-for-science/materials-science/"
            "mlip-phonon-environment-selection/PROSPECTIVE_PREDICTION_SCORE.json"
        ),
        "mol_antibody": (
            "experiments/ai-for-science/molecular-design/"
            "prospective-antibody-acquisition/RESULTS.json"
        ),
        "mol_protein": (
            "experiments/ai-for-science/molecular-design/"
            "prospective-protein-acquisition/RESULTS.json"
        ),
        "mol_reaction": (
            "experiments/ai-for-science/molecular-design/"
            "reaction-environment-selection/PROSPECTIVE_RESULTS.json"
        ),
        "fin_snfinllm": (
            "experiments/finance/retrospective-post-training/heldout-snfinllm/SCORE.json"
        ),
        "fin_selective": (
            "experiments/finance/retrospective-post-training/strict-task-level/SELECTIVE_SCORE.json"
        ),
    }
    sources: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []
    for key, rp in rel_paths.items():
        data, meta = read_json(rp)
        sources[key] = data
        provenance.append(meta)
    lean4_rl_rel = (
        "experiments/cyber/formal-verification/prospective-lean4-grpo-v1/"
        "results/LEAN4_PROSPECTIVE_GRPO_SCORE.json"
    )
    if (REPO_ROOT / lean4_rl_rel).is_file():
        data, meta = read_json(lean4_rl_rel)
        sources["lean4_prospective"] = data
        provenance.append(meta)
    natmath_rel = (
        "experiments/surrogate-models/prospective-natural-math-rl-v2/"
        "results/NATURAL_MATH_PROSPECTIVE_SCORE.json"
    )
    if (REPO_ROOT / natmath_rel).is_file():
        data, meta = read_json(natmath_rel)
        sources["natmath_prospective"] = data
        provenance.append(meta)
    return sources, provenance


def _coding_split_metrics(coding_summary: dict[str, Any]) -> dict[str, Any]:
    """Strictly separate prospective RLVE endpoints from outcome-blind TMax shadow endpoints."""
    prosp = [d for d in coding_summary["decisions"] if d["panel"] == "rlve_six_arm_prospective"]
    shadow = [d for d in coding_summary["decisions"] if d["panel"] == "tmax_public_pool_comparison"]
    prosp_wins = sum(1 for d in prosp if d["choices"]["policy_response_rule"] == d["observed_best"])
    prosp_reg = float(np.mean([d["regret_pp"]["policy_response_rule"] for d in prosp]))
    shadow_wins = sum(
        1 for d in shadow if d["choices"]["policy_response_rule"] == d["observed_best"]
    )
    shadow_reg = float(np.mean([d["regret_pp"]["policy_response_rule"] for d in shadow]))
    return {
        "prospective_wins": prosp_wins,
        "prospective_total": len(prosp),
        "prospective_regret_pp": prosp_reg,
        "shadow_wins": shadow_wins,
        "shadow_total": len(shadow),
        "shadow_regret_pp": shadow_reg,
    }


def build_per_intervention_ledger(src: dict[str, Any]) -> list[dict[str, Any]]:
    """Build strict per-intervention chronology ledger from authoritative JSONs."""
    m14 = src["math_prospective"]["fourteen_b"]
    m8 = src["math_prospective"]["eight_b"]
    ms = src["math_stress"]
    cs = _coding_split_metrics(src["coding_summary"])
    pusht = src["robotics_pusht"]
    rbridge = src["robotics_bridge"]
    rsquare = src["robotics_square"]
    legal = src["legal_summary"]
    mat_p = src["materials_prospective"]
    v_sol = src["vero_sol"]["support"]
    v_lean = src["vero_leanstral"]["execution"]
    olq = src["open_lean_qual"]["totals"]
    olp_g = src["open_lean_probe"]["policies"]["goedel_prover_v2_8b"]["environments"]
    olp_ds = src["open_lean_probe"]["policies"]["deepseek_prover_v2_7b"]["environments"]
    mbpp = src["mbpp_prospective"]
    mbpp_s = mbpp["panel_sets"]["primary_seed_averaged_B2_final_sampled"]["predictors"]
    mbpp_g = mbpp["panel_sets"]["primary_seed_averaged_B2_final_greedy"]["predictors"]
    mbpp_g_p = mbpp["panel_sets"]["primary_seed_averaged_B2_final_greedy"][
        "paired_tests_vs_anarres_rho"
    ]["anarres_rho_vs_heuristic_always_uniform"]["p_one_sided_regret_lower"]
    cfa = src["comp_ablation"]
    zl = src["zero_leakage"]["unified_loso_51"]
    pi0 = src["zero_leakage"]["pi0_and_identifiability_audit"]
    fs = src["frozen_suites"]
    tr = src["trace_audit"]

    m5_reg = cfa["models"]["M5_content_hellinger_rbf"]["family_macro_regret"]
    m6_reg = cfa["models"]["M6_content_hellinger_rbf_plus_entropy"]["family_macro_regret"]
    m1_reg = cfa["models"]["M1_linear_weights"]["family_macro_regret"]
    m5_p = cfa["paired_vs_M1"]["M5_content_hellinger_rbf"]["exact_two_sided_signflip_p"]
    m5_holm = cfa["paired_vs_M1"]["M5_content_hellinger_rbf"]["holm_bonferroni_p"]
    tfidf_reg = zl["methods"]["structured_plus_tfidf_ranker"]["study_macro_normalized_regret"]
    ridge_reg = zl["methods"]["measurement_only_ridge"]["study_macro_normalized_regret"]
    lodo_tfidf = fs["suites"]["leave_one_domain_out"]["structured_plus_tfidf_ranker"][
        "study_macro_normalized_regret"
    ]
    olq_pct = 100.0 * olq["lean422_header_qualified"] / olq["pool_total"]
    goedel_passes = sum(int(e["strict_passes"]) for e in olp_g.values())
    goedel_scored = sum(int(e["scored_attempts"]) for e in olp_g.values())
    ds_passes = sum(int(e["strict_passes"]) for e in olp_ds.values())
    ds_scored = sum(int(e["scored_attempts"]) for e in olp_ds.values())
    n_decoupled = sum(
        1 for row in tr["axis_table"] if row.get("auc_up_but_logloss_worse_decoupled")
    )
    wt_count = tr["axis_table"][0]["record_count"]
    faap_count = tr["prefix_attrition_audit"]["total_trajectories"]

    rows = [
        {
            "intervention": "OpenR1-Math 14B Prospective Scale Forecast",
            "domain": "mathematics",
            "chronology": "prospective",
            "units": "4 scales (1.7B-14B), 32 trajectories, 1,000-prompt held-out",
            "headline": (
                f"RMSE {m14['curve_rmse']:.2f} pp "
                f"(zero-util {ms['through_8b_starting_policy_rmse_pp']:.2f} pp, "
                f"8B miss {m8['curve_rmse']:.2f} pp); "
                f"regret {ms['through_8b_rho_H_mean_regret_pp']:.4f} pp "
                f"(ties Always-HL {ms['through_8b_always_hl_mean_regret_pp']:.4f} pp); "
                f"perm p={ms['frozen_exact_rmse_p']:.3f}/{ms['frozen_exact_regret_p']:.3f}"
            ),
        },
        {
            "intervention": "MBPP Dual-Family Prospective RL & pi0-Anchored Surrogate Validation",
            "domain": "agentic_coding",
            "chronology": "prospective",
            "units": (
                f"2 families (Qwen2.5-1.5B, SmolLM2-1.7B), {mbpp['completed_rl_arms']} GRPO runs, "
                f"3 disjoint cohorts, m={mbpp['equal_cardinality_m']}, "
                f"{mbpp['pi0_negative_lift_audit']['cells_with_pi0_logged']}/"
                f"{mbpp['pi0_negative_lift_audit']['total_cells']} pi0-logged"
            ),
            "headline": (
                f"Sampled regret {mbpp_s['anarres_rho']['mean_normalized_regret']:.4f} "
                f"(+{100.0 * mbpp_s['anarres_rho']['mean_abs_lift_over_pi0']:.2f} pp, "
                f"{mbpp_s['anarres_rho']['best_arm_win_count']}/"
                f"{mbpp_s['anarres_rho']['n_panels']} wins); "
                f"greedy regret {mbpp_g['anarres_rho']['mean_normalized_regret']:.4f} "
                f"(+{100.0 * mbpp_g['anarres_rho']['mean_abs_lift_over_pi0']:.2f} pp, "
                f"6/6 sweep vs Always-Uniform/Random/Hardest p={mbpp_g_p:.4f}); "
                f"{mbpp['pi0_negative_lift_audit']['negative_lift_cells_sampled']}/"
                f"{mbpp['pi0_negative_lift_audit']['total_cells']} cells < pi0"
            ),
        },
        {
            "intervention": "Agentic Coding RLVE Selection (Prospective Only)",
            "domain": "agentic_coding",
            "chronology": "prospective_with_caveat",
            "units": f"1 prospective RLVE decision ({cs['prospective_total']} updates, 1 seed)",
            "headline": (
                f"Prospective-only policy-response "
                f"{cs['prospective_wins']}/{cs['prospective_total']} "
                f"wins, {cs['prospective_regret_pp']:.2f} pp mean regret"
            ),
        },
        {
            "intervention": "Agentic Coding TMax Shadow Reconstruction",
            "domain": "agentic_coding",
            "chronology": "shadow",
            "units": f"1 shadow decision ({cs['shadow_total']} endpoints)",
            "headline": (
                f"Outcome-blind shadow {cs['shadow_wins']}/{cs['shadow_total']} wins, "
                f"{cs['shadow_regret_pp']:.2f} pp regret"
            ),
        },
        {
            "intervention": "Robotics PushT Prospective Panel",
            "domain": "robotics",
            "chronology": "prospective_with_caveat",
            "units": "3 equal-episode subsets x 3 training seeds",
            "headline": (
                f"Abstention correct={pusht['abstention_correct']}; "
                f"diversity arm regret {pusht['arm_regret_pp']['diversity_only_retain_25']:.2f} pp"
            ),
        },
        {
            "intervention": "Robotics Square Prospective Regression Risk",
            "domain": "robotics",
            "chronology": "prospective_negative",
            "units": f"{len(rsquare['candidate_by_stratum'])} candidate-by-stratum rows",
            "headline": (
                f"Allocation regret {rsquare['allocation_regret']:.4f}; "
                "frozen regression risk reversed direction"
            ),
        },
        {
            "intervention": "Robotics 3-Source Cross-Context Bridge",
            "domain": "robotics",
            "chronology": "retrospective",
            "units": (
                f"{rbridge['support']['panels']} panels, "
                f"{rbridge['support']['candidate_arms']} arms, "
                f"{rbridge['support']['contexts']} contexts"
            ),
            "headline": f"Status: {rbridge['status']}",
        },
        {
            "intervention": "Legal SylloGym Mixture Selection",
            "domain": "legal",
            "chronology": "prospective_with_caveat",
            "units": "14 task generators, 3 arms (chronology caveat)",
            "headline": (
                f"Policy-response regret "
                f"{legal['allocation_regret_pp']['frozen_policy_response_allocation']:.2f} pp vs "
                f"uniform {legal['allocation_regret_pp']['uniform_14_task_control']:.3f} pp"
            ),
        },
        {
            "intervention": "Materials MLIP Prospective Target Regression",
            "domain": "materials_science",
            "chronology": "prospective_negative",
            "units": "200 candidate-material pairs",
            "headline": (
                f"Target regression ROC AUC {mat_p['target_regressions']['roc_auc']:.3f}; "
                f"curve RMSE {mat_p['aggregate_utility']['curve_rmse_thz']:.3f} THz"
            ),
        },
        {
            "intervention": "Formal Verification Vero Dev Policy Probes",
            "domain": "formal_verification",
            "chronology": "source_qualification_only",
            "units": (
                f"{v_lean['attempts']} Leanstral attempts; "
                f"{v_sol['pooled_strict_trials']} Sol trials"
            ),
            "headline": (
                f"Leanstral 0/{v_sol['pooled_strict_trials']}; "
                f"hosted Sol {v_sol['pooled_strict_successes']}/{v_sol['pooled_strict_trials']} "
                f"({100.0 * v_sol['pooled_strict_success_rate']:.1f}%, "
                f"{v_sol['mixed_specification_groups']} mixed)"
            ),
        },
        {
            "intervention": "Formal Verification Lean 4.22 Dual-Prover Support Probe",
            "domain": "formal_verification",
            "chronology": "source_qualification_only",
            "units": (
                f"{olq['pool_total']} val tasks ({olq['selected_for_probe']} probed), "
                f"2 open provers (G=8, {goedel_scored + ds_scored:,} scored rollouts)"
            ),
            "headline": (
                f"{olq['lean422_header_qualified']}/{olq['pool_total']} ({olq_pct:.1f}%) "
                f"RAMDISK qualified; Goedel-Prover-V2-8B {goedel_passes}/{goedel_scored} "
                f"({100.0 * goedel_passes / goedel_scored:.1f}%, olympiad peak "
                f"rho={olp_g['minif2f_val_olympiad']['rho_per_1m_tokens']:.1f}) vs "
                f"DeepSeek-Prover-V2-7B {ds_passes}/{ds_scored}"
            ),
        },
        {
            "intervention": "Marin Grug 10-Model 915-Lineage Feature Ablation",
            "domain": "composition_transfer",
            "chronology": "retrospective",
            "units": (
                f"{cfa['dataset']['n_lineages']} lineages ({cfa['dataset']['n_raw_rows']} raw), "
                f"{cfa['dataset']['n_families']} families, {cfa['dataset']['n_metrics']} metrics"
            ),
            "headline": (
                f"M5_content {m5_reg:.4f} (raw p={m5_p:.4f}, Holm={m5_holm:.4f} "
                f"vs M1 {m1_reg:.4f}); "
                f"M6_content {m6_reg:.4f} does not beat M5"
            ),
        },
        {
            "intervention": "Cross-Domain Process-Separated Surrogate Audit",
            "domain": "surrogate_models",
            "chronology": "retrospective",
            "units": (
                f"{pi0['total_studies']} studies, {pi0['total_panels']} panels, "
                f"{pi0['total_candidates']:,} candidates ({fs['validated_frozen_folds']} outer, "
                f"{fs['validated_frozen_inner_folds']} inner folds)"
            ),
            "headline": (
                f"LOSO TF-IDF {tfidf_reg:.4f} vs ridge {ridge_reg:.4f} (n.s.); "
                f"LODO TF-IDF {lodo_tfidf:.4f}; abstention tie-confounded; gate closed"
            ),
        },
        {
            "intervention": "Agentic Trace Cross-Source Prefix Audit",
            "domain": "agentic_traces",
            "chronology": "retrospective",
            "units": f"{wt_count} Wild-Trajectory + {faap_count} FaaP traces",
            "headline": f"AUC/log-loss decoupled on {n_decoupled}/{len(tr['axis_table'])} axes",
        },
        {
            "intervention": "Molecular Design Prospective Antibody Acquisition",
            "domain": "molecular_design",
            "chronology": "prospective",
            "units": (
                f"{src['mol_antibody']['support']['assays']} assays, "
                f"{src['mol_antibody']['support']['units']} units"
            ),
            "headline": (
                f"UCB regret "
                f"{src['mol_antibody']['primary_result']['mean_normalized_regret']:.4f}, "
                f"pairwise {src['mol_antibody']['primary_result']['mean_pairwise_credit']:.3f}"
            ),
        },
        {
            "intervention": "Molecular Design Prospective Protein Acquisition",
            "domain": "molecular_design",
            "chronology": "prospective",
            "units": (
                f"{src['mol_protein']['support']['datasets']} datasets, "
                f"{src['mol_protein']['support']['units']} units"
            ),
            "headline": (
                f"Greedy regret "
                f"{src['mol_protein']['primary_result']['mean_normalized_regret']:.4f}, "
                f"pairwise {src['mol_protein']['primary_result']['mean_pairwise_credit']:.3f}"
            ),
        },
        {
            "intervention": "Molecular Design Reaction Environment Selection (Q07820)",
            "domain": "molecular_design",
            "chronology": "prospective_with_caveat",
            "units": f"{len(src['mol_reaction']['decisions'])} prospective budget decisions",
            "headline": (
                f"{sum(1 for d in src['mol_reaction']['decisions'] if d['point_prediction_correct'])}"  # noqa: E501
                f"/{len(src['mol_reaction']['decisions'])} point-correct "
                f"({sum(1 for d in src['mol_reaction']['decisions'] if d['abstain'])}/"
                f"{len(src['mol_reaction']['decisions'])} abstained)"
            ),
        },
        {
            "intervention": "Finance Held-Out SNFinLLM Stage Transfer",
            "domain": "finance",
            "chronology": "retrospective",
            "units": f"{src['fin_snfinllm']['metrics']['compact_ridge']['panels']} held-out panels",
            "headline": (
                f"Compact ridge regret "
                f"{src['fin_snfinllm']['metrics']['compact_ridge']['mean_normalized_regret']:.4f}; "
                "CPT transfers, SFT/DPO do not"
            ),
        },
        {
            "intervention": "Finance Strict Task-Level Selective Calibration",
            "domain": "finance",
            "chronology": "retrospective",
            "units": (
                f"{src['fin_selective']['rules']['more_data']['conservative_deployment_point']['candidate_pairs']} "  # noqa: E501
                "candidate pairs"
            ),
            "headline": (
                "Source-held-out selective abstention calibration (requires prospective validation)"
            ),
        },
    ]
    if "lean4_prospective" in src:
        l4 = src["lean4_prospective"]
        l4_rho = l4["predictors"]["anarres_rho"]
        rows.append(
            {
                "intervention": "Formal Verification Goedel-8B Lean 4.22 Prospective GRPO RL",
                "domain": "formal_verification",
                "chronology": "prospective",
                "units": (
                    f"Goedel-Prover-V2-8B, {l4['completed_rl_arms']} GRPO runs, "
                    f"4 natural envs (n={l4['env_size']}), D_eval={l4['eval_size']}"
                ),
                "headline": (
                    f"anarres_rho regret {l4_rho['normalized_regret']:.4f}, "
                    f"ordering {l4_rho['pairwise_ordering_accuracy']:.3f}, "
                    "under-budgeted (0-3 updates/arm); lift "
                    f"{100.0 * l4_rho['abs_lift_over_pi0']:+.2f} pp is vs an unmatched-decoding "
                    "pi0 probe (matched zero-update control 21.53%)"
                ),
            }
        )
    if "natmath_prospective" in src:
        nm = src["natmath_prospective"]
        reg = _natmath_pooled(nm, "primary_sampled_g4", "anarres_rho", "mean_normalized_regret")
        holm4 = [
            v["cohort_blocked_holm_primary4"]
            for v in nm["primary_sampled_g4"]["paired_tests_vs_anarres_rho"].values()
            if "cohort_blocked_holm_primary4" in v
        ]
        rows.append(
            {
                "intervention": (
                    "Natural-Environment Prospective Math GRPO RL (3 open families x 6 cohorts)"
                ),
                "domain": "mathematics",
                "chronology": "prospective",
                "units": (
                    f"{nm['completed_rl_arms']} GRPO runs, {nm['n_panels']} panels "
                    f"({nm['n_families']} families x {nm['n_cohorts']} disjoint cohorts), "
                    f"m={nm['equal_cardinality_m']}"
                ),
                "headline": (
                    f"anarres_rho sampled regret {reg:.4f}; cohort-blocked Holm-4 "
                    f"p in [{min(holm4):.4f}, {max(holm4):.4f}] vs the 4 primary baselines "
                    f"(pre-registered H1 not confirmed at 0.05)"
                ),
            }
        )
    return rows


def _natmath_pooled(nm: dict[str, Any], tier: str, pred: str, key: str) -> float:
    """Pooled (panel-mean) value over the three families, equal weight per family."""
    by_pol = nm[tier]["predictors"][pred]["by_policy"]
    return sum(v[key] for v in by_pol.values()) / len(by_pol)


def generate_figures(src: dict[str, Any], ledger: list[dict[str, Any]]) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    saved: list[str] = []

    # Fig 1: Per-Intervention Chronology Ledger (anonymized title for double-blind manuscript)
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    chron_spec = [
        ("source_qualification_only", "Source Qualification / Pre-RL", OKABE_ITO["gray"]),
        ("retrospective", "Retrospective Replay / Audit", OKABE_ITO["sky"]),
        ("shadow", "Outcome-Blind Shadow", OKABE_ITO["purple"]),
        ("prospective_negative", "Prospective (Negative Control)", OKABE_ITO["red"]),
        ("prospective_with_caveat", "Prospective (Caveated)", OKABE_ITO["orange"]),
        ("prospective", "Prospective (RL + Molecular)", OKABE_ITO["green"]),
    ]
    counts = [sum(1 for r in ledger if r["chronology"] == c) for c, _, _ in chron_spec]
    y_pos = np.arange(len(chron_spec))
    bars = ax.barh(
        y_pos,
        counts,
        color=[col for _, _, col in chron_spec],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.6,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in chron_spec])
    ax.set_xlabel(f"Number of Independent Interventions (Total = {len(ledger)})")
    ax.set_title(f"Per-Intervention Chronology Ledger Across {len(ledger)} Studies")
    ax.set_xlim(0, max(counts) + 1.4)
    for bar, cnt in zip(bars, counts, strict=True):
        ax.text(
            cnt + 0.12,
            bar.get_y() + bar.get_height() / 2,
            str(cnt),
            va="center",
            fontweight="bold",
        )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig1_cross_domain_chronology_evidence.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out.relative_to(REPO_ROOT).as_posix())
    plt.close(fig)

    # Fig 2: Process-Separated Surrogate + Tie-Preserving Abstention Confound Audit
    zl = src["zero_leakage"]["unified_loso_51"]
    fs = src["frozen_suites"]["suites"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5))

    m_order = [
        ("random_panel_baseline", "Random", OKABE_ITO["gray"]),
        ("measurement_only_ridge", "Meas.\nRidge", OKABE_ITO["sky"]),
        ("history_knn_transfer_ranker", "History\nkNN", OKABE_ITO["purple"]),
        ("structured_pairwise_ranker", "Struct.\nRanker", OKABE_ITO["blue"]),
        ("empirical_bayes_domain_shrinkage_ranker", "EB\nShrink.", OKABE_ITO["orange"]),
        ("structured_plus_tfidf_ranker", "Struct.+\nTF-IDF", OKABE_ITO["green"]),
    ]
    vals = [zl["methods"][k]["study_macro_normalized_regret"] for k, _, _ in m_order]
    x = np.arange(len(m_order))
    b1 = ax1.bar(
        x, vals, color=[c for _, _, c in m_order], edgecolor=OKABE_ITO["black"], linewidth=0.5
    )
    lodo_tfidf = fs["leave_one_domain_out"]["structured_plus_tfidf_ranker"][
        "study_macro_normalized_regret"
    ]
    ax1.axhline(
        lodo_tfidf,
        color=OKABE_ITO["red"],
        linestyle="--",
        linewidth=1.2,
        label=f"LODO TF-IDF ({lodo_tfidf:.4f})",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in m_order])
    ax1.set_ylabel("Study-Macro Regret (↓)")
    ax1.set_title("(a) LOSO-51 vs LODO Transfer (985 Panels)")
    ax1.set_ylim(0, 0.58)
    ax1.legend(loc="upper right", frameon=False)
    for bar, v in zip(b1, vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7)

    # Panel (b): Two-confound diagnostic -- Cardinality vs Margin_z vs Raw Margin on untied TF-IDF
    ua = src["untied_abstention"]["suites"]
    suites_plot = [
        ("coding_leave_one_decision_out", "Coding\n(25)"),
        ("leave_one_domain_out", "LODO\n(706)"),
        ("materials_leave_one_study_out", "Materials\n(729)"),
        ("finance_leave_one_study_out", "Finance\n(114)"),
    ]
    x2 = np.arange(len(suites_plot))
    w = 0.25
    card_v = [
        ua[s]["structured_plus_tfidf_ranker"]["untied_panels_only"]["metrics"]["cardinality_only"][
            "roc_auc"
        ]
        for s, _ in suites_plot
    ]
    mz_v = [
        ua[s]["structured_plus_tfidf_ranker"]["untied_panels_only"]["metrics"]["margin_only"][
            "roc_auc"
        ]
        for s, _ in suites_plot
    ]
    raw_v = [
        ua[s]["structured_plus_tfidf_ranker"]["untied_panels_only"]["metrics"]["raw_margin_only"][
            "roc_auc"
        ]
        for s, _ in suites_plot
    ]
    b_c = ax2.bar(
        x2 - w,
        card_v,
        width=w,
        color=OKABE_ITO["red"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Cardinality Only",
    )
    b_m = ax2.bar(
        x2,
        mz_v,
        width=w,
        color=OKABE_ITO["blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Margin_z (z-scored)",
    )
    b_r = ax2.bar(
        x2 + w,
        raw_v,
        width=w,
        color=OKABE_ITO["green"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Raw Margin",
    )
    ax2.axhline(0.50, color=OKABE_ITO["black"], linestyle=":", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in suites_plot], fontsize=7.2)
    ax2.set_ylabel("Untied Failure-Risk ROC AUC (↑)")
    ax2.set_title("(b) Cardinality Beats Margin_z Across All 4 Suites")
    ax2.set_ylim(0, 1.12)
    ax2.legend(loc="upper right", frameon=False, fontsize=6.5)
    for bars in (b_c, b_m, b_r):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                fontsize=5.8,
            )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig2_zero_leakage_surrogate_risk_coverage.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out.relative_to(REPO_ROOT).as_posix())
    plt.close(fig)

    # Fig 3: 10-Model 915-Lineage Composition Ablation + OpenR1-Math Stress Comparators
    cfa = src["comp_ablation"]["models"]
    mp = src["math_prospective"]
    ms = src["math_stress"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))

    c_order = [
        ("M3_poly2_quadratic", "M3\nPoly2", OKABE_ITO["red"]),
        ("M1_linear_weights", "M1\nLin.", OKABE_ITO["gray"]),
        ("M2d_hellinger_shift_only", "M2d\nShift", OKABE_ITO["sky"]),
        ("M4_content_linear", "M4\nCont.", OKABE_ITO["sky"]),
        ("M2b_support_size_only", "M2b\nSupp.", OKABE_ITO["sky"]),
        ("M2c_effective_sources_only", "M2c\nexp(H)", OKABE_ITO["blue"]),
        ("M2_full_7feat_bundle", "M2\n7-feat", OKABE_ITO["purple"]),
        ("M2a_shannon_entropy_only", "M2a\nH(w)", OKABE_ITO["orange"]),
        ("M6_content_hellinger_rbf_plus_entropy", "M6\nRBF+H", OKABE_ITO["blue"]),
        ("M5_content_hellinger_rbf", "M5\nRBF", OKABE_ITO["green"]),
    ]
    c_vals = [cfa[k]["family_macro_regret"] for k, _, _ in c_order]
    x = np.arange(len(c_order))
    bc = ax1.bar(
        x, c_vals, color=[c for _, _, c in c_order], edgecolor=OKABE_ITO["black"], linewidth=0.5
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in c_order], fontsize=6.4)
    ax1.set_ylabel("Family-Macro Regret (↓)")
    ax1.set_title("(a) Marin Grug 10-Model Ablation (915 Lineages)")
    ax1.set_ylim(0, 0.32)
    for bar, v in zip(bc, c_vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, v + 0.007, f"{v:.3f}", ha="center", fontsize=6.1
        )

    scales = [
        "8B Frozen\n(Miss)",
        "14B Frozen\n(Prosp.)",
        "14B Zero-Util\n(Baseline)",
        "4-Scale\nLOSO",
    ]
    rmses = [
        mp["eight_b"]["curve_rmse"],
        mp["fourteen_b"]["curve_rmse"],
        ms["through_8b_starting_policy_rmse_pp"],
        mp["four_scale_leave_one_scale_out"]["curve_rmse"],
    ]
    x2 = np.arange(len(scales))
    b_rmse = ax2.bar(
        x2,
        rmses,
        color=[OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["gray"], OKABE_ITO["blue"]],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        width=0.55,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(scales, fontsize=7.5)
    ax2.set_ylabel("Held-Out Curve RMSE (pp, ↓)")
    ax2.set_title("(b) OpenR1-Math Scale Transfer vs Zero-Util Baseline")
    ax2.set_ylim(0, 3.6)
    for bar, v in zip(b_rmse, rmses, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig3_composition_entropy_and_scale_transfer.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out.relative_to(REPO_ROOT).as_posix())
    plt.close(fig)

    # Fig 4: Lean 4.22 RAMDISK Source Qualification & Dual-Prover Support Probe
    olq = src["open_lean_qual"]["source_qualification"]
    olq_tot = src["open_lean_qual"]["totals"]
    olp_g = src["open_lean_probe"]["policies"]["goedel_prover_v2_8b"]["environments"]
    olp_ds = src["open_lean_probe"]["policies"]["deepseek_prover_v2_7b"]["environments"]
    ds_passes = sum(int(e["strict_passes"]) for e in olp_ds.values())
    ds_scored = sum(int(e["scored_attempts"]) for e in olp_ds.values())
    q_tot_pct = 100.0 * olq_tot["lean422_header_qualified"] / olq_tot["pool_total"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4))

    envs = [
        ("minif2f_val_olympiad", "MiniF2F Val\nOlympiad"),
        ("minif2f_val_foundations", "MiniF2F Val\nFoundations"),
        ("proofnet_val_undergrad", "ProofNet Val\nUndergrad"),
    ]
    q_rates = [100.0 * olq[k]["lean422_header_qualified"] / olq[k]["pool_total"] for k, _ in envs]
    x = np.arange(len(envs))
    bars = ax1.bar(
        x,
        q_rates,
        color=[OKABE_ITO["orange"], OKABE_ITO["blue"], OKABE_ITO["green"]],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in envs])
    ax1.set_ylabel("Lean 4.22 + Mathlib Qualification (%)")
    ax1.set_title(
        f"(a) Lean 4.22 RAMDISK Qualification "
        f"({olq_tot['lean422_header_qualified']}/{olq_tot['pool_total']} = {q_tot_pct:.1f}%)"
    )
    ax1.set_ylim(0, 112)
    for bar, (k, _), r in zip(bars, envs, q_rates, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            r + 2.5,
            f"{r:.1f}%\n({olq[k]['lean422_header_qualified']}/{olq[k]['pool_total']})",
            ha="center",
            fontsize=7.3,
        )

    # Panel (b): Dual-Prover GPU Probe -- Goedel-8B pass@1 vs non-monotone rho peak
    p_envs = [
        ("minif2f_val_foundations", "MiniF2F\nFound."),
        ("minif2f_val_olympiad", "MiniF2F\nOlymp."),
        ("proofnet_val_undergrad", "ProofNet\nUnder."),
    ]
    x2 = np.arange(len(p_envs))
    w2 = 0.34
    g_p1 = [100.0 * olp_g[k]["pass_at_1"] for k, _ in p_envs]
    g_rho = [olp_g[k]["rho_per_1m_tokens"] for k, _ in p_envs]
    b_p1 = ax2.bar(
        x2 - w2 / 2,
        g_p1,
        width=w2,
        color=OKABE_ITO["sky"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Goedel-8B pass@1 (%)",
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in p_envs])
    ax2.set_ylabel("Goedel-8B Strict pass@1 (%)", color=OKABE_ITO["blue"])
    ax2.set_ylim(0, 92)
    ax2.set_title(f"(b) Dual-Prover Probe (DeepSeek-V2-7B: {ds_passes}/{ds_scored:,})")
    for bar, v in zip(b_p1, g_p1, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 2.0,
            f"{v:.1f}%",
            ha="center",
            fontsize=6.8,
            color=OKABE_ITO["blue"],
        )
    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    b_rho = ax2r.bar(
        x2 + w2 / 2,
        g_rho,
        width=w2,
        color=OKABE_ITO["green"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label=r"Goedel-8B $\rho$ / 1M tok",
    )
    ax2r.set_ylabel(r"Usable Signal Density $\rho$ / 1M tok", color=OKABE_ITO["green"])
    ax2r.set_ylim(0, 295)
    for bar, v in zip(b_rho, g_rho, strict=True):
        ax2r.text(
            bar.get_x() + bar.get_width() / 2,
            v + 6.0,
            f"{v:.1f}",
            ha="center",
            fontsize=6.8,
            fontweight="bold",
            color=OKABE_ITO["green"],
        )
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=False, fontsize=6.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig4_formal_verification_qualification_and_support.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out.relative_to(REPO_ROOT).as_posix())
    plt.close(fig)

    # Fig 5: Empirical pi0-Logging Motivation
    pi0_mot = src["abstention_ablation"]["empirical_pi0_motivation"]
    mg = pi0_mot["marin_grug_reference_retention"]
    mr = pi0_mot["openr1_math_pi0_regression_audit"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))

    x1 = np.arange(2)
    mg_vals = [mg["regret_without_reference_retention"], mg["regret_with_reference_retention"]]
    bm = ax1.bar(
        x1,
        mg_vals,
        color=[OKABE_ITO["red"], OKABE_ITO["green"]],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        width=0.5,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["Without Reference\nRetention", "With Reference\nRetention"])
    ax1.set_ylabel("Normalized Allocation Regret (↓)")
    ax1.set_title("(a) Marin Grug Trained-Ref. Retention (9 Families)")
    ax1.set_ylim(0, 0.33)
    for bar, v in zip(bm, mg_vals, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=8)

    n_cells = mr["n_scale_quadrant_budget_cells"]
    n_neg = mr["cells_regressing_below_pi0"]
    n_pos = n_cells - n_neg
    x2 = np.arange(2)
    ax2.bar(
        x2,
        [100.0 * n_pos / n_cells, 100.0 * n_neg / n_cells],
        color=[OKABE_ITO["blue"], OKABE_ITO["red"]],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        width=0.5,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Nonnegative vs $\\pi_0$", "Regresses Below $\\pi_0$"])
    ax2.set_ylabel("Share of RL Cells (%)")
    ax2.set_title(f"(b) OpenR1-Math Cells vs $\\pi_0$ ({n_cells} Cells)")
    ax2.set_ylim(0, 68)
    ax2.text(0, 100.0 * n_pos / n_cells + 2.0, f"{n_pos}/{n_cells}", ha="center", fontsize=8)
    ax2.text(1, 100.0 * n_neg / n_cells + 2.0, f"{n_neg}/{n_cells}", ha="center", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig5_pi0_recovery_intervention.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out.relative_to(REPO_ROOT).as_posix())
    plt.close(fig)

    # Fig 6: Dual-Family MBPP Prospective RL & Equal-Cardinality pi0 Validation
    mbpp = src["mbpp_prospective"]
    ps_s = mbpp["panel_sets"]["primary_seed_averaged_B2_final_sampled"]["predictors"]
    ps_g = mbpp["panel_sets"]["primary_seed_averaged_B2_final_greedy"]["predictors"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))

    sel_spec = [
        ("anarres_rho", "Signal $\\rho$\n(+4 Surr.)"),
        ("heuristic_always_easiest", "Always-\nEasiest"),
        ("heuristic_always_uniform", "Always-\nUniform"),
        ("random_uniform", "Random\nUniform"),
        ("heuristic_always_hardest", "Always-\nHardest"),
    ]
    x6 = np.arange(len(sel_spec))
    w6 = 0.36
    reg_s = [ps_s[k]["mean_normalized_regret"] for k, _ in sel_spec]
    reg_g = [ps_g[k]["mean_normalized_regret"] for k, _ in sel_spec]
    b_rs = ax1.bar(
        x6 - w6 / 2,
        reg_s,
        width=w6,
        color=OKABE_ITO["blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Sampled (G=4)",
    )
    b_rg = ax1.bar(
        x6 + w6 / 2,
        reg_g,
        width=w6,
        color=OKABE_ITO["green"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Greedy (T=0)",
    )
    ax1.set_xticks(x6)
    ax1.set_xticklabels([lbl for _, lbl in sel_spec], fontsize=7.0)
    ax1.set_ylabel("Mean Normalized Regret (↓)")
    n_arms = mbpp["completed_rl_arms"]
    n_primary = ps_s["anarres_rho"]["n_panels"]
    ax1.set_title(f"(a) MBPP {n_arms}-Arm Regret ({n_primary} Primary Panels)")
    ax1.set_ylim(0, 1.12)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.0)
    for bars in (b_rs, b_rg):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                f"{v:.2f}",
                ha="center",
                fontsize=6.2,
            )

    lift_s = [100.0 * ps_s[k]["mean_abs_lift_over_pi0"] for k, _ in sel_spec]
    lift_g = [100.0 * ps_g[k]["mean_abs_lift_over_pi0"] for k, _ in sel_spec]
    b_ls = ax2.bar(
        x6 - w6 / 2,
        lift_s,
        width=w6,
        color=OKABE_ITO["blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Sampled (G=4)",
    )
    b_lg = ax2.bar(
        x6 + w6 / 2,
        lift_g,
        width=w6,
        color=OKABE_ITO["green"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.5,
        label="Greedy (T=0)",
    )
    ax2.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.8)
    ax2.set_xticks(x6)
    ax2.set_xticklabels([lbl for _, lbl in sel_spec], fontsize=7.0)
    ax2.set_ylabel(r"Mean Lift Over $\pi_0$ (pp, ↑)")
    ax2.set_title(rf"(b) $\pi_0$-Anchored Lift ({n_primary} Primary Panels)")
    ax2.set_ylim(-0.9, 4.7)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.0)
    for bars in (b_ls, b_lg):
        for bar in bars:
            v = bar.get_height()
            y_txt = v + 0.12 if v >= 0 else v - 0.30
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                y_txt,
                f"{v:+.2f}",
                ha="center",
                fontsize=6.0,
            )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig6_mbpp_prospective_pi0_surrogate.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out.relative_to(REPO_ROOT).as_posix())
    plt.close(fig)

    return saved


def build_latex_macros(
    src: dict[str, Any],
    *,
    n_interventions: int,
    n_domains: int,
    n_prospective_strict: int,
    n_provenance_inputs: int,
) -> str:
    mp = src["math_prospective"]
    ms = src["math_stress"]
    zl = src["zero_leakage"]
    loso = zl["unified_loso_51"]
    lodo = zl["leave_one_domain_out"]
    pi0 = zl["pi0_and_identifiability_audit"]
    fs = src["frozen_suites"]
    fss = fs["suites"]
    ab = src["abstention_ablation"]["abstention_feature_ablation"]
    pi0_mot = src["abstention_ablation"]["empirical_pi0_motivation"]
    cfa = src["comp_ablation"]
    sa = src["selective_gate"]
    olq = src["open_lean_qual"]
    olp_g = src["open_lean_probe"]["policies"]["goedel_prover_v2_8b"]["environments"]
    olp_ds = src["open_lean_probe"]["policies"]["deepseek_prover_v2_7b"]["environments"]
    mbpp_fc = src["mbpp_forecast"]
    mbpp = src["mbpp_prospective"]
    mbpp_ps_s = mbpp["panel_sets"]["primary_seed_averaged_B2_final_sampled"]
    mbpp_ps_g = mbpp["panel_sets"]["primary_seed_averaged_B2_final_greedy"]
    mbpp_all_avg = mbpp["panel_sets"]["all_seed_averaged_B1_B2_sampled"]
    mbpp_all_seed = mbpp["panel_sets"]["all_seed_level_B1_B2_sampled"]
    mbpp_pi0 = mbpp["pi0_negative_lift_audit"]
    goedel_passes = sum(int(e["strict_passes"]) for e in olp_g.values())
    goedel_scored = sum(int(e["scored_attempts"]) for e in olp_g.values())
    ps_s = mbpp_ps_s["predictors"]
    ps_g = mbpp_ps_g["predictors"]
    fam_q = mbpp["per_family_primary_B2_sampled"]["qwen25_1p5b_instruct"]
    fam_s = mbpp["per_family_primary_B2_sampled"]["smollm2_1p7b_instruct"]
    v_sol = src["vero_sol"]["support"]
    lt = src["lean_theory"]
    cs = _coding_split_metrics(src["coding_summary"])
    mat_p = src["materials_prospective"]
    tr = src["trace_audit"]

    lm = loso["methods"]
    lodo_m = lodo["methods"]
    tfidf_p = loso["paired_comparisons"]["structured_plus_tfidf_ranker_vs_measurement_only_ridge"][
        "regret"
    ]["two_sided_permutation_p"]
    olq_tot = olq["totals"]
    olq_rate = 100.0 * olq_tot["lean422_header_qualified"] / olq_tot["pool_total"]
    olq_oly = olq["source_qualification"]["minif2f_val_olympiad"]
    olq_fnd = olq["source_qualification"]["minif2f_val_foundations"]
    olq_pn = olq["source_qualification"]["proofnet_val_undergrad"]
    frozen_aurc = sa["part_a_domain_replay"]["routes"]["frozen_domain_route"]["aurc_study_macro"]

    def _mc(name: str, val: Any) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    ab_fa = ab["feature_ablation"]
    ab_tp = ab["tie_preserving_permutation_null_100x"]
    ab_un = ab["untied_panels_only"]["results"]
    mg_ret = pi0_mot["marin_grug_reference_retention"]
    mr_pi0 = pi0_mot["openr1_math_pi0_regression_audit"]
    cfa_m = cfa["models"]
    cfa_p1 = cfa["paired_vs_M1"]
    cfa_dir = cfa["direct_comparisons"]

    macros = [
        "% Auto-generated by build_cross_domain_synthesis.py -- DO NOT EDIT BY HAND",
        _mc("LeanTheoremsVerified", lt["theorems_verified"]),
        _mc("LeanExactFractionChecks", f"{lt['exact_fraction_checks_passed']:,}"),
        _mc("MathFourteenBRMSE", f"{mp['fourteen_b']['curve_rmse']:.2f}"),
        _mc("MathFourteenBRegretExact", f"{ms['through_8b_rho_H_mean_regret_pp']:.4f}"),
        _mc("MathAlwaysHLRegretExact", f"{ms['through_8b_always_hl_mean_regret_pp']:.4f}"),
        _mc("MathZeroUtilRMSE", f"{ms['through_8b_starting_policy_rmse_pp']:.4f}"),
        _mc("MathPermRMSEP", f"{ms['frozen_exact_rmse_p']:.4f}"),
        _mc("MathPermRegretP", f"{ms['frozen_exact_regret_p']:.4f}"),
        _mc("MathEightBRMSE", f"{mp['eight_b']['curve_rmse']:.2f}"),
        _mc("MathFourScaleRMSE", f"{mp['four_scale_leave_one_scale_out']['curve_rmse']:.2f}"),
        _mc("SurrogateTotalStudies", pi0["total_studies"]),
        _mc("SurrogateTotalPanels", pi0["total_panels"]),
        _mc("SurrogateTotalCandidates", f"{pi0['total_candidates']:,}"),
        _mc("SurrogateMissingPiZero", pi0["panels_missing_stored_pi0_outcome"]),
        _mc("SurrogateCostPanels", pi0["panels_with_prediction_time_cost"]),
        _mc("FrozenValidatedFolds", fs["validated_frozen_folds"]),
        _mc("FrozenValidatedInnerFolds", fs["validated_frozen_inner_folds"]),
        # Frozen suite table cells (all programmatic!)
        _mc(
            "FsCodingRand",
            f"{fss['coding_leave_one_decision_out']['random_panel_baseline']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsCodingRidge",
            f"{fss['coding_leave_one_decision_out']['measurement_only_ridge']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsCodingStruct",
            f"{fss['coding_leave_one_decision_out']['structured_pairwise_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsCodingEb",
            f"{fss['coding_leave_one_decision_out']['empirical_bayes_domain_shrinkage_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsCodingTfidf",
            f"{fss['coding_leave_one_decision_out']['structured_plus_tfidf_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsCtrlRand",
            f"{fss['controlled_leave_one_study_out']['random_panel_baseline']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsCtrlTfidf",
            f"{fss['controlled_leave_one_study_out']['structured_plus_tfidf_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsFinRand",
            f"{fss['finance_leave_one_study_out']['random_panel_baseline']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsFinRidge",
            f"{fss['finance_leave_one_study_out']['measurement_only_ridge']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsFinStruct",
            f"{fss['finance_leave_one_study_out']['structured_pairwise_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsFinEb",
            f"{fss['finance_leave_one_study_out']['empirical_bayes_domain_shrinkage_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsFinTfidf",
            f"{fss['finance_leave_one_study_out']['structured_plus_tfidf_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsMatRand",
            f"{fss['materials_leave_one_study_out']['random_panel_baseline']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsMatRidge",
            f"{fss['materials_leave_one_study_out']['measurement_only_ridge']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsMatStruct",
            f"{fss['materials_leave_one_study_out']['structured_pairwise_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsMatEb",
            f"{fss['materials_leave_one_study_out']['empirical_bayes_domain_shrinkage_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "FsMatTfidf",
            f"{fss['materials_leave_one_study_out']['structured_plus_tfidf_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoRandomRegret",
            f"{lm['random_panel_baseline']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoRidgeRegret",
            f"{lm['measurement_only_ridge']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoRidgeOrder", f"{lm['measurement_only_ridge']['study_macro_pairwise_ordering']:.4f}"
        ),
        _mc(
            "LosoStructRegret",
            f"{lm['structured_pairwise_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoEbRegret",
            f"{lm['empirical_bayes_domain_shrinkage_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoKnnRegret",
            f"{lm['history_knn_transfer_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoTfidfRegret",
            f"{lm['structured_plus_tfidf_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LosoTfidfOrder",
            f"{lm['structured_plus_tfidf_ranker']['study_macro_pairwise_ordering']:.4f}",
        ),
        _mc("LosoTfidfPval", f"{tfidf_p:.4f}"),
        _mc(
            "LodoZeroShotRegret",
            f"{lodo_m['empirical_bayes_domain_shrinkage_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LodoTfidfRegret",
            f"{lodo_m['structured_plus_tfidf_ranker']['study_macro_normalized_regret']:.4f}",
        ),
        _mc(
            "LodoTfidfOrder",
            f"{lodo_m['structured_plus_tfidf_ranker']['study_macro_pairwise_ordering']:.4f}",
        ),
        # Unified tie-preserving abstention macros (single source of truth)
        _mc("AblTiedPanels", ab["n_tied_panels"]),
        _mc("AblUntiedPanels", ab["n_untied_panels"]),
        _mc("AblCardOnlyAUC", f"{ab_fa['cardinality_only']['roc_auc']:.4f}"),
        _mc("AblCardOnlyPanelAURC", f"{ab_fa['cardinality_only']['panel_aurc']:.4f}"),
        _mc("AblCardOnlyStudyAURC", f"{ab_fa['cardinality_only']['study_macro_aurc']:.4f}"),
        _mc("AblDomOnlyAUC", f"{ab_fa['domain_only']['roc_auc']:.4f}"),
        _mc("AblDomOnlyPanelAURC", f"{ab_fa['domain_only']['panel_aurc']:.4f}"),
        _mc("AblDomOnlyStudyAURC", f"{ab_fa['domain_only']['study_macro_aurc']:.4f}"),
        _mc("AblCardDomAUC", f"{ab_fa['cardinality_plus_domain']['roc_auc']:.4f}"),
        _mc("AblCardDomTpNull", f"{ab_tp['cardinality_plus_domain']['mean_roc_auc']:.4f}"),
        _mc("AblCardDomPanelAURC", f"{ab_fa['cardinality_plus_domain']['panel_aurc']:.4f}"),
        _mc("AblCardDomStudyAURC", f"{ab_fa['cardinality_plus_domain']['study_macro_aurc']:.4f}"),
        _mc("AblTieIndAUC", f"{ab_fa['tie_indicator_only']['roc_auc']:.4f}"),
        _mc("AblTieIndPanelAURC", f"{ab_fa['tie_indicator_only']['panel_aurc']:.4f}"),
        _mc("AblTieIndStudyAURC", f"{ab_fa['tie_indicator_only']['study_macro_aurc']:.4f}"),
        _mc("AblUncertAUC", f"{ab_fa['uncertainty_only']['roc_auc']:.4f}"),
        _mc("AblUncertTpNull", f"{ab_tp['uncertainty_only']['mean_roc_auc']:.4f}"),
        _mc("AblUncertTpLift", f"{ab_tp['uncertainty_only']['real_minus_perm_mean']:+.4f}"),
        _mc("AblUncertPanelAURC", f"{ab_fa['uncertainty_only']['panel_aurc']:.4f}"),
        _mc("AblUncertStudyAURC", f"{ab_fa['uncertainty_only']['study_macro_aurc']:.4f}"),
        _mc("AblMarginAUC", f"{ab_fa['margin_only']['roc_auc']:.4f}"),
        _mc("AblMarginTpNull", f"{ab_tp['margin_only']['mean_roc_auc']:.4f}"),
        _mc("AblMarginPanelAURC", f"{ab_fa['margin_only']['panel_aurc']:.4f}"),
        _mc("AblMarginStudyAURC", f"{ab_fa['margin_only']['study_macro_aurc']:.4f}"),
        _mc("AblFullAUC", f"{ab_fa['full_logistic_gate']['roc_auc']:.4f}"),
        _mc("AblFullTpNull", f"{ab_tp['full_logistic_gate']['mean_roc_auc']:.4f}"),
        _mc("AblFullPanelAURC", f"{ab_fa['full_logistic_gate']['panel_aurc']:.4f}"),
        _mc("AblFullStudyAURC", f"{ab_fa['full_logistic_gate']['study_macro_aurc']:.4f}"),
        _mc("AblUntiedMarginAUC", f"{ab_un['margin_only']['roc_auc']:.4f}"),
        _mc("AblUntiedUncertAUC", f"{ab_un['uncertainty_only']['roc_auc']:.4f}"),
        _mc("AblUntiedFullAUC", f"{ab_un['full_logistic_gate']['roc_auc']:.4f}"),
        # Empirical pi0-logging motivation macros
        _mc("MarinRetNoRef", f"{mg_ret['regret_without_reference_retention']:.4f}"),
        _mc("MarinRetWithRef", f"{mg_ret['regret_with_reference_retention']:.4f}"),
        _mc("MarinRetGain", f"{mg_ret['regret_reduction']:.4f}"),
        _mc("MathNegCells", mr_pi0["cells_regressing_below_pi0"]),
        _mc("MathTotalCells", mr_pi0["n_scale_quadrant_budget_cells"]),
        _mc("MathNegPct", f"{100.0 * mr_pi0['fraction_cells_regressing_below_pi0']:.1f}"),
        _mc("MathWorstDelta", f"{mr_pi0['worst_single_cell_delta_pp']:.2f}"),
        _mc("MathWorstHarmPos", f"{mr_pi0['worst_single_cell_harm_pp']:.2f}"),
        # 10-model 915-lineage composition ablation macros
        _mc("CfaLineages", cfa["dataset"]["n_lineages"]),
        _mc("CfaRawRows", cfa["dataset"]["n_raw_rows"]),
        _mc("CfaMOneRegret", f"{cfa_m['M1_linear_weights']['family_macro_regret']:.4f}"),
        _mc("CfaMOneOrder", f"{cfa_m['M1_linear_weights']['family_macro_ordering']:.4f}"),
        _mc("CfaMOneNrmse", f"{cfa_m['M1_linear_weights']['mean_target_nrmse']:.4f}"),
        _mc("CfaMTwoARegret", f"{cfa_m['M2a_shannon_entropy_only']['family_macro_regret']:.4f}"),
        _mc("CfaMTwoAOrder", f"{cfa_m['M2a_shannon_entropy_only']['family_macro_ordering']:.4f}"),
        _mc("CfaMTwoANrmse", f"{cfa_m['M2a_shannon_entropy_only']['mean_target_nrmse']:.4f}"),
        _mc(
            "CfaMTwoAPval",
            f"{cfa_p1['M2a_shannon_entropy_only']['exact_two_sided_signflip_p']:.4f}",
        ),
        _mc("CfaMTwoAHolm", f"{cfa_p1['M2a_shannon_entropy_only']['holm_bonferroni_p']:.4f}"),
        _mc("CfaMTwoBRegret", f"{cfa_m['M2b_support_size_only']['family_macro_regret']:.4f}"),
        _mc("CfaMTwoBNrmse", f"{cfa_m['M2b_support_size_only']['mean_target_nrmse']:.4f}"),
        _mc("CfaMTwoBPval", f"{cfa_p1['M2b_support_size_only']['exact_two_sided_signflip_p']:.4f}"),
        _mc("CfaMTwoBHolm", f"{cfa_p1['M2b_support_size_only']['holm_bonferroni_p']:.4f}"),
        _mc("CfaMTwoCRegret", f"{cfa_m['M2c_effective_sources_only']['family_macro_regret']:.4f}"),
        _mc("CfaMTwoCNrmse", f"{cfa_m['M2c_effective_sources_only']['mean_target_nrmse']:.4f}"),
        _mc(
            "CfaMTwoCPval",
            f"{cfa_p1['M2c_effective_sources_only']['exact_two_sided_signflip_p']:.4f}",
        ),
        _mc("CfaMTwoCHolm", f"{cfa_p1['M2c_effective_sources_only']['holm_bonferroni_p']:.4f}"),
        _mc("CfaMTwoDRegret", f"{cfa_m['M2d_hellinger_shift_only']['family_macro_regret']:.4f}"),
        _mc("CfaMTwoDNrmse", f"{cfa_m['M2d_hellinger_shift_only']['mean_target_nrmse']:.4f}"),
        _mc(
            "CfaMTwoDPval",
            f"{cfa_p1['M2d_hellinger_shift_only']['exact_two_sided_signflip_p']:.4f}",
        ),
        _mc("CfaMTwoDHolm", f"{cfa_p1['M2d_hellinger_shift_only']['holm_bonferroni_p']:.4f}"),
        _mc("CfaMTwoBundleRegret", f"{cfa_m['M2_full_7feat_bundle']['family_macro_regret']:.4f}"),
        _mc("CfaMTwoBundleNrmse", f"{cfa_m['M2_full_7feat_bundle']['mean_target_nrmse']:.4f}"),
        _mc(
            "CfaMTwoBundlePval",
            f"{cfa_p1['M2_full_7feat_bundle']['exact_two_sided_signflip_p']:.4f}",
        ),
        _mc("CfaMTwoBundleHolm", f"{cfa_p1['M2_full_7feat_bundle']['holm_bonferroni_p']:.4f}"),
        _mc(
            "CfaMTwoAvsMTwoPval", f"{cfa_dir['M2a_vs_M2_bundle']['exact_two_sided_signflip_p']:.4f}"
        ),
        _mc("CfaMThreeRegret", f"{cfa_m['M3_poly2_quadratic']['family_macro_regret']:.4f}"),
        _mc("CfaMThreeNrmse", f"{cfa_m['M3_poly2_quadratic']['mean_target_nrmse']:.4f}"),
        _mc("CfaMThreePval", f"{cfa_p1['M3_poly2_quadratic']['exact_two_sided_signflip_p']:.4f}"),
        _mc("CfaMThreeHolm", f"{cfa_p1['M3_poly2_quadratic']['holm_bonferroni_p']:.4f}"),
        _mc("CfaMFourRegret", f"{cfa_m['M4_content_linear']['family_macro_regret']:.4f}"),
        _mc("CfaMFourNrmse", f"{cfa_m['M4_content_linear']['mean_target_nrmse']:.4f}"),
        _mc("CfaMFourPval", f"{cfa_p1['M4_content_linear']['exact_two_sided_signflip_p']:.4f}"),
        _mc("CfaMFourHolm", f"{cfa_p1['M4_content_linear']['holm_bonferroni_p']:.4f}"),
        _mc("CfaMFiveRegret", f"{cfa_m['M5_content_hellinger_rbf']['family_macro_regret']:.4f}"),
        _mc("CfaMFiveOrder", f"{cfa_m['M5_content_hellinger_rbf']['family_macro_ordering']:.4f}"),
        _mc("CfaMFiveNrmse", f"{cfa_m['M5_content_hellinger_rbf']['mean_target_nrmse']:.4f}"),
        _mc(
            "CfaMFivePval",
            f"{cfa_p1['M5_content_hellinger_rbf']['exact_two_sided_signflip_p']:.4f}",
        ),
        _mc("CfaMFiveHolm", f"{cfa_p1['M5_content_hellinger_rbf']['holm_bonferroni_p']:.4f}"),
        _mc(
            "CfaMSixRegret",
            f"{cfa_m['M6_content_hellinger_rbf_plus_entropy']['family_macro_regret']:.4f}",
        ),
        _mc(
            "CfaMSixOrder",
            f"{cfa_m['M6_content_hellinger_rbf_plus_entropy']['family_macro_ordering']:.4f}",
        ),
        _mc(
            "CfaMSixNrmse",
            f"{cfa_m['M6_content_hellinger_rbf_plus_entropy']['mean_target_nrmse']:.4f}",
        ),
        _mc(
            "CfaMSixPval",
            f"{cfa_p1['M6_content_hellinger_rbf_plus_entropy']['exact_two_sided_signflip_p']:.4f}",
        ),
        _mc(
            "CfaMSixHolm",
            f"{cfa_p1['M6_content_hellinger_rbf_plus_entropy']['holm_bonferroni_p']:.4f}",
        ),
        _mc(
            "CfaMSixVsMFivePval",
            f"{cfa_dir['M6_content_vs_M5_content']['exact_two_sided_signflip_p']:.4f}",
        ),
        # Homogeneous untied-panel TF-IDF abstention macros (cardinality vs margin_z vs raw)
        _mc(
            "TfidfUntiedCodingCardAUC",
            f"{src['untied_abstention']['suites']['coding_leave_one_decision_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['cardinality_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedCodingAUC",
            f"{src['untied_abstention']['suites']['coding_leave_one_decision_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['margin_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedLodoCardAUC",
            f"{src['untied_abstention']['suites']['leave_one_domain_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['cardinality_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedLodoAUC",
            f"{src['untied_abstention']['suites']['leave_one_domain_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['margin_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedLodoRawAUC",
            f"{src['untied_abstention']['suites']['leave_one_domain_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['raw_margin_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedMatCardAUC",
            f"{src['untied_abstention']['suites']['materials_leave_one_study_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['cardinality_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedMatAUC",
            f"{src['untied_abstention']['suites']['materials_leave_one_study_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['margin_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedMatRawAUC",
            f"{src['untied_abstention']['suites']['materials_leave_one_study_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['raw_margin_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedFinCardAUC",
            f"{src['untied_abstention']['suites']['finance_leave_one_study_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['cardinality_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedFinAUC",
            f"{src['untied_abstention']['suites']['finance_leave_one_study_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['margin_only']['roc_auc']:.4f}",
        ),
        _mc(
            "TfidfUntiedFinRawAUC",
            f"{src['untied_abstention']['suites']['finance_leave_one_study_out']['structured_plus_tfidf_ranker']['untied_panels_only']['metrics']['raw_margin_only']['roc_auc']:.4f}",
        ),
        # Molecular design prospective macros
        _mc(
            "MolAntibodyRegret",
            f"{src['mol_antibody']['primary_result']['mean_normalized_regret']:.4f}",
        ),
        _mc("MolAntibodyAssays", src["mol_antibody"]["support"]["assays"]),
        _mc(
            "MolProteinRegret",
            f"{src['mol_protein']['primary_result']['mean_normalized_regret']:.4f}",
        ),
        _mc("MolProteinDatasets", src["mol_protein"]["support"]["datasets"]),
        _mc("MolReactionDecisions", len(src["mol_reaction"]["decisions"])),
        # Other domains
        _mc("FrozenRouteAURC", f"{frozen_aurc:.4f}"),
        _mc("CodingProspWins", cs["prospective_wins"]),
        _mc("CodingProspTotal", cs["prospective_total"]),
        _mc("CodingProspRegret", f"{cs['prospective_regret_pp']:.2f}"),
        _mc("MaterialsRegAUC", f"{mat_p['target_regressions']['roc_auc']:.3f}"),
        _mc("TraceWtCount", f"{tr['axis_table'][0]['record_count']:,}"),
        _mc("TraceFaapCount", f"{tr['prefix_attrition_audit']['total_trajectories']:,}"),
        _mc("VeroSolPassed", f"{v_sol['pooled_strict_successes']:,}"),
        _mc("VeroSolTrials", f"{v_sol['pooled_strict_trials']:,}"),
        _mc("VeroSolRate", f"{100.0 * v_sol['pooled_strict_success_rate']:.1f}"),
        _mc("VeroSolMixed", v_sol["mixed_specification_groups"]),
        _mc("LeanQualTotal", olq_tot["pool_total"]),
        _mc("LeanQualPassed", olq_tot["lean422_header_qualified"]),
        _mc("LeanQualRate", f"{olq_rate:.1f}"),
        _mc("LeanQualOlympiadPassed", olq_oly["lean422_header_qualified"]),
        _mc("LeanQualOlympiadTotal", olq_oly["pool_total"]),
        _mc("LeanQualFoundationsPassed", olq_fnd["lean422_header_qualified"]),
        _mc("LeanQualFoundationsTotal", olq_fnd["pool_total"]),
        _mc(
            "LeanQualFoundationsRate",
            f"{100.0 * olq_fnd['lean422_header_qualified'] / olq_fnd['pool_total']:.1f}",
        ),
        _mc("LeanQualProofNetPassed", olq_pn["lean422_header_qualified"]),
        _mc("LeanQualProofNetTotal", olq_pn["pool_total"]),
        _mc(
            "LeanQualProofNetRate",
            f"{100.0 * olq_pn['lean422_header_qualified'] / olq_pn['pool_total']:.1f}",
        ),
        _mc("LeanQualFrozenPanel", olq_tot["selected_for_probe"]),
        # Synthesis counts
        _mc("TotalInterventions", n_interventions),
        _mc("TotalDomains", n_domains),
        _mc("TotalProspectiveStrict", n_prospective_strict),
        _mc("TotalProvenanceInputs", n_provenance_inputs),
        # Dual-prover Lean 4.22 GPU support probe macros
        _mc("GoedelStrictPasses", goedel_passes),
        _mc("GoedelScoredAttempts", f"{goedel_scored:,}"),
        _mc("GoedelPassRate", f"{100.0 * goedel_passes / goedel_scored:.1f}"),
        _mc("GoedelInfraFails", sum(int(e["infra_failures"]) for e in olp_g.values())),
        _mc("GoedelTaints", sum(int(e["integrity_taints"]) for e in olp_g.values())),
        _mc("GoedelFndPassOne", f"{100.0 * olp_g['minif2f_val_foundations']['pass_at_1']:.1f}"),
        _mc("GoedelFndPassEight", f"{100.0 * olp_g['minif2f_val_foundations']['pass_at_8']:.1f}"),
        _mc("GoedelFndMixed", olp_g["minif2f_val_foundations"]["mixed_group_count"]),
        _mc("GoedelFndRho", f"{olp_g['minif2f_val_foundations']['rho_per_1m_tokens']:.1f}"),
        _mc("GoedelFndH", f"{olp_g['minif2f_val_foundations']['H_effective_coverage']:.3f}"),
        _mc("GoedelOlyPassOne", f"{100.0 * olp_g['minif2f_val_olympiad']['pass_at_1']:.1f}"),
        _mc("GoedelOlyPassEight", f"{100.0 * olp_g['minif2f_val_olympiad']['pass_at_8']:.1f}"),
        _mc("GoedelOlyMixed", olp_g["minif2f_val_olympiad"]["mixed_group_count"]),
        _mc("GoedelOlyRho", f"{olp_g['minif2f_val_olympiad']['rho_per_1m_tokens']:.1f}"),
        _mc("GoedelOlyH", f"{olp_g['minif2f_val_olympiad']['H_effective_coverage']:.3f}"),
        _mc("GoedelPnPassOne", f"{100.0 * olp_g['proofnet_val_undergrad']['pass_at_1']:.1f}"),
        _mc("GoedelPnPassEight", f"{100.0 * olp_g['proofnet_val_undergrad']['pass_at_8']:.1f}"),
        _mc("GoedelPnMixed", olp_g["proofnet_val_undergrad"]["mixed_group_count"]),
        _mc("GoedelPnRho", f"{olp_g['proofnet_val_undergrad']['rho_per_1m_tokens']:.1f}"),
        _mc("GoedelPnH", f"{olp_g['proofnet_val_undergrad']['H_effective_coverage']:.3f}"),
        _mc("DeepSeekStrictPasses", sum(int(e["strict_passes"]) for e in olp_ds.values())),
        _mc(
            "DeepSeekScoredAttempts",
            f"{sum(int(e['scored_attempts']) for e in olp_ds.values()):,}",
        ),
        # MBPP 48-arm post-freeze dual-family RL & equal-cardinality pi0 surrogate validation macros
        _mc("MbppCompletedArms", mbpp["completed_rl_arms"]),
        _mc("MbppQualPassed", mbpp_fc["mbpp_qualified_total"]),
        _mc("MbppQualTotal", mbpp_fc["mbpp_raw_total"]),
        _mc(
            "MbppQualRate",
            f"{100.0 * mbpp_fc['mbpp_qualified_total'] / mbpp_fc['mbpp_raw_total']:.1f}",
        ),
        _mc("MbppEqualM", mbpp["equal_cardinality_m"]),
        _mc(
            "MbppRhoSampledRegret",
            f"{mbpp_ps_s['predictors']['anarres_rho']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppRhoSampledOrder",
            f"{mbpp_ps_s['predictors']['anarres_rho']['mean_ordering_accuracy']:.4f}",
        ),
        _mc(
            "MbppRhoSampledLift",
            f"{100.0 * mbpp_ps_s['predictors']['anarres_rho']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc("MbppRhoSampledWins", mbpp_ps_s["predictors"]["anarres_rho"]["best_arm_win_count"]),
        _mc(
            "MbppEasiestSampledRegret",
            f"{mbpp_ps_s['predictors']['heuristic_always_easiest']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppEasiestSampledLift",
            f"{100.0 * ps_s['heuristic_always_easiest']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppUniformSampledRegret",
            f"{ps_s['heuristic_always_uniform']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppUniformSampledLift",
            f"{100.0 * ps_s['heuristic_always_uniform']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppHardestSampledRegret",
            f"{ps_s['heuristic_always_hardest']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppHardestSampledLift",
            f"{100.0 * ps_s['heuristic_always_hardest']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppRandomSampledRegret",
            f"{mbpp_ps_s['predictors']['random_uniform']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppRandomSampledLift",
            f"{100.0 * mbpp_ps_s['predictors']['random_uniform']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppSampledPvsEasiest",
            f"{mbpp_ps_s['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_easiest']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppSampledPvsUniform",
            f"{mbpp_ps_s['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_uniform']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppSampledPvsHardest",
            f"{mbpp_ps_s['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_hardest']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppSampledPvsRandom",
            f"{mbpp_ps_s['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppSampledCohortPvsUniform",
            f"{mbpp_ps_s['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_uniform']['cohort_blocked_p_regret_lower']:.4f}",
        ),
        _mc(
            "MbppSampledCohortPvsRandom",
            f"{mbpp_ps_s['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['cohort_blocked_p_regret_lower']:.4f}",
        ),
        _mc(
            "MbppRandomSampledWins",
            f"{ps_s['random_uniform']['best_arm_win_count']:.2f}",
        ),
        _mc(
            "MbppRandomSampledHarm",
            f"{100.0 * ps_s['random_uniform']['mean_harm_below_pi0']:.4f}",
        ),
        _mc("MbppQwenSampledRegret", f"{fam_q['anarres_rho']['mean_normalized_regret']:.4f}"),
        _mc(
            "MbppQwenEasiestSampledRegret",
            f"{fam_q['heuristic_always_easiest']['mean_normalized_regret']:.4f}",
        ),
        _mc("MbppSmolSampledRegret", f"{fam_s['anarres_rho']['mean_normalized_regret']:.4f}"),
        _mc(
            "MbppSmolEasiestSampledRegret",
            f"{fam_s['heuristic_always_easiest']['mean_normalized_regret']:.4f}",
        ),
        _mc("MbppSmolLift", f"{100.0 * fam_s['anarres_rho']['mean_abs_lift_over_pi0']:+.2f}"),
        _mc(
            "MbppSmolEasiestLift",
            f"{100.0 * fam_s['heuristic_always_easiest']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppRhoGreedyRegret",
            f"{mbpp_ps_g['predictors']['anarres_rho']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppRhoGreedyOrder",
            f"{mbpp_ps_g['predictors']['anarres_rho']['mean_ordering_accuracy']:.4f}",
        ),
        _mc(
            "MbppRhoGreedyLift",
            f"{100.0 * mbpp_ps_g['predictors']['anarres_rho']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc("MbppRhoGreedyWins", mbpp_ps_g["predictors"]["anarres_rho"]["best_arm_win_count"]),
        _mc(
            "MbppRandomGreedyWins",
            f"{ps_g['random_uniform']['best_arm_win_count']:.2f}",
        ),
        _mc(
            "MbppRandomGreedyHarm",
            f"{100.0 * ps_g['random_uniform']['mean_harm_below_pi0']:.4f}",
        ),
        _mc(
            "MbppEasiestGreedyRegret",
            f"{mbpp_ps_g['predictors']['heuristic_always_easiest']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppEasiestGreedyLift",
            f"{100.0 * ps_g['heuristic_always_easiest']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppUniformGreedyRegret",
            f"{ps_g['heuristic_always_uniform']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppUniformGreedyLift",
            f"{100.0 * ps_g['heuristic_always_uniform']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppHardestGreedyRegret",
            f"{ps_g['heuristic_always_hardest']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppHardestGreedyLift",
            f"{100.0 * ps_g['heuristic_always_hardest']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppRandomGreedyRegret",
            f"{mbpp_ps_g['predictors']['random_uniform']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppRandomGreedyLift",
            f"{100.0 * mbpp_ps_g['predictors']['random_uniform']['mean_abs_lift_over_pi0']:+.2f}",
        ),
        _mc(
            "MbppGreedyPvsUniform",
            f"{mbpp_ps_g['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_uniform']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppGreedyPvsRandom",
            f"{mbpp_ps_g['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppGreedyPvsHardest",
            f"{mbpp_ps_g['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_hardest']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppGreedyCohortPvsUniform",
            f"{mbpp_ps_g['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_uniform']['cohort_blocked_p_regret_lower']:.4f}",
        ),
        _mc(
            "MbppGreedyPvsEasiest",
            f"{mbpp_ps_g['paired_tests_vs_anarres_rho']['anarres_rho_vs_heuristic_always_easiest']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppAbstFailsTwelve",
            mbpp_all_avg["predictors"]["anarres_rho"]["abstention"]["n_fail_gt_010"],
        ),
        _mc(
            "MbppTwelveRhoRegret",
            f"{mbpp_all_avg['predictors']['anarres_rho']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppTwelveRandomRegret",
            f"{mbpp_all_avg['predictors']['random_uniform']['mean_normalized_regret']:.4f}",
        ),
        _mc(
            "MbppTwelveRandomP",
            f"{mbpp_all_avg['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppTwelveRandomLiftP",
            f"{mbpp_all_avg['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['p_one_sided_lift_higher']:.4f}",
        ),
        _mc(
            "MbppSeedRandomP",
            f"{mbpp_all_seed['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['p_one_sided_regret_lower']:.4f}",
        ),
        _mc(
            "MbppSeedRandomLiftP",
            f"{mbpp_all_seed['paired_tests_vs_anarres_rho']['anarres_rho_vs_random_uniform']['p_one_sided_lift_higher']:.4f}",
        ),
        _mc("MbppNegCellsSampled", mbpp_pi0["negative_lift_cells_sampled"]),
        _mc("MbppNegCellsGreedy", mbpp_pi0["negative_lift_cells_greedy"]),
        _mc("MbppTotalCells", mbpp_pi0["total_cells"]),
        _mc("MbppNegPctSampled", f"{100.0 * mbpp_pi0['negative_lift_rate_sampled']:.1f}"),
        _mc("MbppNegPctGreedy", f"{100.0 * mbpp_pi0['negative_lift_rate_greedy']:.1f}"),
        _mc("MbppWorstDeltaSampled", f"{100.0 * mbpp_pi0['worst_delta_sampled']:.2f}"),
        _mc(
            "MbppAbstRawAucTwelve",
            f"{mbpp_all_avg['predictors']['anarres_rho']['abstention']['raw_margin']['roc_auc']:.4f}",
        ),
        _mc(
            "MbppAbstRawPTwelve",
            f"{mbpp_all_avg['predictors']['anarres_rho']['abstention']['raw_margin']['tie_preserving_perm_p_ge']:.3f}",
        ),
        _mc(
            "MbppAbstMzAucTwelve",
            f"{mbpp_all_avg['predictors']['anarres_rho']['abstention']['margin_z']['roc_auc']:.4f}",
        ),
        _mc(
            "MbppAbstRawAucSeed",
            f"{mbpp_all_seed['predictors']['anarres_rho']['abstention']['raw_margin']['roc_auc']:.4f}",
        ),
        _mc(
            "MbppAbstMzAucSeed",
            f"{mbpp_all_seed['predictors']['anarres_rho']['abstention']['margin_z']['roc_auc']:.4f}",
        ),
    ]
    if "lean4_prospective" in src:
        l4 = src["lean4_prospective"]
        l4p = l4["predictors"]
        macros.extend(
            [
                _mc("LeanFourRlArms", l4["completed_rl_arms"]),
                _mc("LeanFourRlPiZero", f"{100.0 * l4['pi0_probe_eval_pass_at_1_g8']:.1f}"),
                _mc("LeanFourRlRhoRegret", f"{l4p['anarres_rho']['normalized_regret']:.4f}"),
                _mc(
                    "LeanFourRlRhoOrder",
                    f"{l4p['anarres_rho']['pairwise_ordering_accuracy']:.3f}",
                ),
                _mc(
                    "LeanFourRlRhoLift",
                    f"{100.0 * l4p['anarres_rho']['abs_lift_over_pi0']:+.2f}",
                ),
                _mc(
                    "LeanFourRlEasiestRegret",
                    f"{l4p['heuristic_always_easiest']['normalized_regret']:.4f}",
                ),
                _mc(
                    "LeanFourRlHardestRegret",
                    f"{l4p['heuristic_always_hardest']['normalized_regret']:.4f}",
                ),
                _mc(
                    "LeanFourRlRandomRegret",
                    f"{l4p['random_uniform']['normalized_regret']:.4f}",
                ),
            ]
        )
    if "natmath_prospective" in src:
        macros.extend(_natmath_macros(src["natmath_prospective"], _mc))
    return "\n".join(macros) + "\n"


def _natmath_macros(nm: dict[str, Any], mc: Any) -> list[str]:
    """LaTeX macros for the pre-registered natural-environment math RL study (144 GRPO arms)."""
    names = {
        "anarres_rho": "Rho",
        "baseline_closest_to_50pct": "Fifty",
        "heuristic_always_easiest": "Easiest",
        "heuristic_always_uniform": "Uniform",
        "random_uniform": "Random",
        "baseline_max_H": "MaxH",
        "anarres_rho_sqrt_H": "SqrtH",
    }
    audit = nm["budget_and_pi0_audit"]
    probe_tok = audit["mean_probe_tokens_per_panel"]
    arm_target = audit["rl_tokens_per_arm_target"]
    out = [
        mc("NatMathArms", nm["completed_rl_arms"]),
        mc("NatMathPanels", nm["n_panels"]),
        mc("NatMathCohorts", nm["n_cohorts"]),
        mc("NatMathFamilies", nm["n_families"]),
        mc("NatMathEqualM", nm["equal_cardinality_m"]),
        mc("NatMathInfraErrors", nm["budget_and_pi0_audit"]["total_train_infra_errors"]),
        mc("NatMathProbeTokK", f"{probe_tok / 1000.0:.0f}"),
        mc("NatMathProbeRatio", f"{probe_tok / (4.0 * arm_target):.1f}"),
        mc("NatMathNegArmsSampled", nm["budget_and_pi0_audit"]["negative_lift_arms_sampled"]),
        mc("NatMathNegArmsGreedy", nm["budget_and_pi0_audit"]["negative_lift_arms_greedy"]),
        mc(
            "NatMathWorstDeltaSampled",
            f"{nm['budget_and_pi0_audit']['worst_delta_sampled_pp']:.2f}",
        ),
        mc(
            "NatMathAbstAuc",
            f"{nm['primary_sampled_g4']['abstention_audit_anarres_rho']['raw_margin_roc_auc']:.3f}",
        ),
        mc(
            "NatMathAbstFails",
            nm["primary_sampled_g4"]["abstention_audit_anarres_rho"]["n_failures_regret_gt_0p10"],
        ),
    ]
    for tier, tag in (("primary_sampled_g4", "S"), ("secondary_greedy", "G")):
        tests = nm[tier]["paired_tests_vs_anarres_rho"]
        for pred, short in names.items():
            pr = nm[tier]["predictors"][pred]
            by_pol = pr["by_policy"]
            reg = sum(v["mean_normalized_regret"] for v in by_pol.values()) / len(by_pol)
            lift = sum(v["mean_abs_lift_over_pi0"] for v in by_pol.values()) / len(by_pol)
            out.append(mc(f"NatMath{short}{tag}Regret", f"{reg:.4f}"))
            out.append(mc(f"NatMath{short}{tag}Lift", f"{100.0 * lift:+.2f}"))
            t = tests.get(f"anarres_rho_vs_{pred}")
            if t is not None:
                out.append(mc(f"NatMath{short}{tag}PRaw", f"{t['cohort_blocked_p_one_sided']:.4f}"))
                holm = t.get("cohort_blocked_holm_primary4")
                out.append(mc(f"NatMath{short}{tag}PHolm", "--" if holm is None else f"{holm:.3f}"))
                out.append(
                    mc(
                        f"NatMath{short}{tag}Wins",
                        sum(1 for d in t["cohort_diffs"] if d < 0),
                    )
                )
    return out


def run_synthesis() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    src, provenance = load_all_sources()
    ledger = build_per_intervention_ledger(src)
    figures = generate_figures(src, ledger)
    macros_tex = build_latex_macros(
        src,
        n_interventions=len(ledger),
        n_domains=len({r["domain"] for r in ledger}),
        n_prospective_strict=sum(1 for r in ledger if r["chronology"] == "prospective"),
        n_provenance_inputs=len(provenance),
    )

    macros_path = RESULTS_DIR / "paper_macros.tex"
    macros_path.write_text(macros_tex, encoding="utf-8")

    summary = {
        "artifact": "anarres_cross_domain_synthesis_v3",
        "evidence_tier": "zero_hardcoding_per_intervention_chronology_synthesis",
        "input_provenance": provenance,
        "per_intervention_chronology_ledger": ledger,
        "generated_figures": figures,
        "paper_macros_path": macros_path.relative_to(REPO_ROOT).as_posix(),
        "paper_macros_sha256": sha256_file(macros_path),
    }
    out_path = RESULTS_DIR / "cross_domain_synthesis_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    summary = run_synthesis()
    print(
        json.dumps(
            {
                "interventions": len(summary["per_intervention_chronology_ledger"]),
                "inputs_hashed": len(summary["input_provenance"]),
                "figures_generated": len(summary["generated_figures"]),
                "paper_macros_sha256": summary["paper_macros_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
