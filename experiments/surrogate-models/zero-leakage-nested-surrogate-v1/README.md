# Zero-leakage end-to-end nested surrogate, process-separated frozen suites (57 outer + 734 inner folds), tie-preserving abstention ablation, and empirical pi0-logging motivation

**Status:** Complete retrospective CPU audit (Round-4, 12-27-2026). Released
surrogate files outside this directory remain unchanged.

## Reproduce

```bash
# 1. Process-separated 5-suite frozen-split audit (57 outer + 734 frozen inner folds, 29,336 predictions)
uv run --group surrogate-test python \
  experiments/surrogate-models/zero-leakage-nested-surrogate-v1/run_process_separated_audit.py --predict
uv run --group surrogate-test python \
  experiments/surrogate-models/zero-leakage-nested-surrogate-v1/run_process_separated_audit.py --score

# 2. Tie-preserving selective-abstention ablation (100x perms + untied slice) + empirical pi0 motivation
uv run --group surrogate-test python \
  experiments/surrogate-models/zero-leakage-nested-surrogate-v1/run_abstention_ablation_and_pi0_recovery.py

# 3. Homogeneous-suite all-4-rankers two-confound abstention audit (cardinality vs margin_z vs raw_margin + study-clustered 95% CIs)
uv run --group surrogate-test python \
  experiments/surrogate-models/zero-leakage-nested-surrogate-v1/run_untied_abstention_all_rankers.py

# 4. Unified LOSO-51 + LODO audit
uv run --group surrogate-test python \
  experiments/surrogate-models/zero-leakage-nested-surrogate-v1/run_zero_leakage_nested_surrogate.py

# 5. Unit tests (9/9)
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/zero-leakage-nested-surrogate-v1/tests -p 'test_*.py' -v
```

## Key verified findings

1. **Process-separated 5-suite frozen-split audit (`57` outer + `734` frozen inner folds, `29,336` SHA-256-hashed predictions in deterministic `results/outer_predictions.jsonl.gz`):**
   - During `--predict`, `load_candidates(include_outcomes=False)` reads only public `scoring` split-alignment selectors and drops `outcome` and `cost` at parse time (`c.outcome is None and c.utility is None` on all `3,665` candidates).
   - `coding_leave_one_decision_out` (`14` folds): `structured_pairwise_ranker` & `eb_shrinkage` `0.0166` regret (`0.8440` order), `+tfidf` `0.0492` (`0.8584`), `ridge` `0.0880`, `random` `0.5344`.
   - `controlled_leave_one_study_out` (`5` folds): `structured_plus_tfidf_ranker` `0.4038` (`0.6800` order) vs structured-only `0.5271` (`random`).
   - `finance_leave_one_study_out` (`16` folds): `structured_pairwise_ranker` `0.2460` (`0.7291` order), `+tfidf` `0.2685`, `eb` `0.2772`, `ridge` `0.3133`, `random` `0.4923`.
   - `materials_leave_one_study_out` (`17` folds): `measurement_only_ridge` `0.3181` (`0.6302` order), `struct`/`eb` `0.3227`, `+tfidf` `0.3553`, `random` `0.4535`.
   - `leave_one_domain_out` (`5` domains): structured-only collapses to `0.4910` (`0.5000` order) from disjoint feature schemas, while `structured_plus_tfidf_ranker` recovers modest transfer (`0.4263` regret, `0.5659` order).
2. **Unified LOSO-51 (`51` studies, `985` panels, `3,665` candidates):**
   - No learned ranker significantly beats `measurement_only_ridge` (`0.2447` regret, `0.6972` order; best point `structured_plus_tfidf_ranker` `0.2242`, diff `-0.0205 [-0.0909, +0.0389]`, `p = 0.5627`).
3. **Honest negative finding on selective abstention (`985` panels: `788` tied, `197` untied):**
   - Across all `985` panels, a pure `tie_indicator_only` feature achieves **`0.9320` ROC AUC** (`0.3023` panel AURC, `0.0913` study-macro AURC), beating every learned gate.
   - Under a **valid tie-preserving 100x within-panel permutation null** (preserving tie sets, cardinalities, and domains), apparent uncertainty signal vanishes completely:
     - `uncertainty_only`: `0.8958` observed vs `0.9038 +/- 0.0191` tie-preserving null (`lift = -0.0080`, `p_ge = 0.65`).
     - `margin_only`: `0.9267` observed vs `0.9231 +/- 0.0115` tie-preserving null (`lift = +0.0036`, `p_ge = 0.42`).
     - `full_logistic_gate`: `0.8916` observed vs `0.8953 +/- 0.0205` tie-preserving null (`lift = -0.0037`, `p_ge = 0.61`).
   - On the **`197` untied panels only**, `margin_only` (`0.4054` ROC AUC) and `uncertainty_only` (`0.4069` ROC AUC) collapse below chance (`0.50`), proving that naive single-pick permutation nulls create a tie-detection false positive on sparse multi-domain archives.
4. **Homogeneous-suite all-4-rankers two-confound abstention audit (`run_untied_abstention_all_rankers.py`, `results/untied_abstention_all_rankers.json`; `controlled_leave_one_study_out` omitted because only `2/5` panels are untied):**
   - Even under `structured_plus_tfidf_ranker` (untied on `25/27` Coding, `114/149` Finance, `729/805` Materials, `706/985` LODO), within-panel z-scoring mechanically pins `margin_z = 2.0` on every distinct 2-candidate panel (`5/25` Coding, `57/114` Finance, `397/729` Materials, `402/706` LODO).
   - Consequently, **monotone `cardinality_only` (`+n_candidates`) strictly beats `margin_z` in every single suite**, and 2,000-draw study-clustered 95% CIs for `margin_z` cross `0.50` on 3 of 4 suites (`656` panels overlap between untied Materials and LODO):
     - `coding_leave_one_decision_out` (`25` untied): `cardinality_only` **`0.9924`** vs `margin_z` `0.9470` (`[0.648, 1.000]`) vs `raw_margin` `0.9470`.
     - `leave_one_domain_out` (`706` untied): `cardinality_only` **`0.6967`** vs `margin_z` `0.6663` (`[0.424, 0.754]`) vs `raw_margin` `0.7123`.
     - `materials_leave_one_study_out` (`729` untied): `cardinality_only` **`0.6778`** vs `margin_z` `0.6316` (`[0.264, 0.776]`) vs `raw_margin` `0.4649`.
     - `finance_leave_one_study_out` (`114` untied): `cardinality_only` **`0.6009`** vs `margin_z` `0.5254` (`[0.301, 0.655]`) vs `raw_margin` `0.7155`.
5. **Identifiability bottleneck and empirical `pi0`-logging motivation (descriptive, not prospective recovery on the 985-panel archive):**
   - `985 / 985` normalized utility panels omit a stored `pi0` baseline outcome field (`1 / 985` records native lift upstream; `3,665 / 3,665` candidate records retain `native_mean`), and `137 / 985 (13.9%)` store cost.
   - On OpenR1-Math (`48` scale x quadrant x budget cells), `25 / 48 (52.1%)` of RL cells regress below `pi0` (worst regression `-5.60` pp, harm `5.60` pp), and `12 / 12` panels contain at least one regressing arm.
   - On Marin Grug (`915` mixtures, `9` non-reference families, `162` metrics), retaining an already-trained reference mixture cuts regret from `0.2591` to `0.1330` (reduction `+0.1261 [+0.0472, +0.2431]`).

## Claim boundary

Retrospective nested development audit only. Prospective advancement gate
remains CLOSED (`0` independent post-freeze prospective surrogate validations).
