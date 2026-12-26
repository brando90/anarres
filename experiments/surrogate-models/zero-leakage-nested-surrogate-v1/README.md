# Zero-leakage end-to-end nested surrogate and pi0-identifiability audit

**Status:** Complete retrospective CPU audit (12-26-2026). Released surrogate
files outside this directory remain unchanged.

## Research question

When every modeling step (feature scaling, TF-IDF vocabulary, domain-shrinkage
regularization, kNN history retrieval, and selective-abstention calibration) is
fit strictly inside outer training folds with zero cached LLM predictions, does
any cross-domain surrogate beat a simple measurement-only ridge baseline across
all 51 independent studies (985 native panels, 3,665 candidate lineages)?

## Reproduce

```bash
uv run --group surrogate-test python \
  experiments/surrogate-models/zero-leakage-nested-surrogate-v1/run_zero_leakage_nested_surrogate.py
uv run --group surrogate-test python -m unittest discover \
  -s experiments/surrogate-models/zero-leakage-nested-surrogate-v1/tests -p 'test_*.py' -v
```

## Key verified findings

1. **No statistically significant gain over `measurement_only_ridge` under LOSO-51 (51 studies, 985 panels, 3,665 candidates):**
   - `random_panel_baseline`: study-macro regret `0.4910`, pairwise ordering `0.5000`, tie-aware top-1 credit `0.3126`.
   - `measurement_only_ridge`: study-macro regret `0.2447`, pairwise ordering `0.6972`, top-1 credit `0.6209`.
   - `structured_pairwise_ranker`: study-macro regret `0.2370` (diff `-0.0078 [-0.0551, +0.0260]`, two-sided cluster permutation `p = 0.8676`), ordering `0.6963`.
   - `empirical_bayes_domain_shrinkage_ranker`: study-macro regret `0.2370` (`p = 0.8676`), ordering `0.6958`.
   - `history_knn_transfer_ranker`: study-macro regret `0.2449` (`+0.0001 [-0.0542, +0.0478]`, `p = 0.9940`), ordering `0.7113`.
   - `structured_plus_tfidf_ranker`: lowest point regret `0.2242` (`-0.0205 [-0.0909, +0.0389]`, `p = 0.5627`) and highest ordering `0.7209` (`+0.0237 [-0.0286, +0.0764]`, `p = 0.3773`).
2. **Leave-One-Domain-Out (LODO, 5 domains, 985 panels):**
   - `measurement_only_ridge`, `structured_pairwise_ranker`, and `empirical_bayes_domain_shrinkage_ranker` collapse to exact random performance (`0.4910` regret, `0.5000` ordering) because structured measurement schemas have zero cross-domain overlap across held-out domains.
   - Adding shared intervention/context text (`structured_plus_tfidf_ranker`) recovers modest above-random transfer (`0.4263` regret, `0.5659` ordering), still far behind within-domain `measurement_only_ridge` (`0.2447` regret, `0.6972` ordering).
3. **Selective abstention (panel-weighted vs study-macro reversal and scramble control):**
   - On panel-weighted metrics, the simple `margin_only_gate` outperforms the learned `logistic_failure_risk_gate` (stored under key `conformal_gate` in the JSON) on panel AURC (`0.3041` vs `0.3244`, E-AURC `0.1184` vs `0.1386`) and at every strictly partial coverage tier (`60%`: `0.3476` vs `0.3877`; `80%`: `0.3675` vs `0.3955`; both equal `0.3789` at `100%`). On study-macro AURC, the ordering slightly reverses (`0.1225` logistic gate vs `0.1246` margin gate).
   - Under the single global 51-fold label-scramble negative control (`51/51` leakage assertions passed), `empirical_bayes_domain_shrinkage_ranker` ordering collapses to `0.4693` (regret `0.4932`), confirming zero ranker leakage. Failure-risk ROC AUC (`regret > 0.10`) stays at `0.7565` under scrambled labels (vs `0.9057` on real labels), indicating a strong structural-prior / panel-cardinality confound (`log(1 + n_candidates)` and domain identity) that should be ablated with repeated within-panel permutations before interpreting raw failure-risk AUC.
4. **Identifiability bottleneck (`pi0` and cost missingness):**
   - `985 / 985` normalized utility label panels omit a stored starting-policy (`pi0`) outcome field (`1 / 985` records native lift in the upstream inventory), only `137 / 985 (13.9%)` panels record prediction-time cost, and `legal` remains a single-study domain (`1` study, `1` panel).
   - **Advancement verdict:** Prospective advancement gate remains CLOSED (`0` independent post-freeze prospective surrogate validations). Note: this script enforces fold-local training splits inside a single process; a future release should separate outer prediction serialization from scoring for full protocol parity with `DOMAIN_AWARE_TRAINING_VIEW.json`.

## Claim boundary

Retrospective nested development audit only. Establishes leak-free cross-study
and cross-domain transfer ceilings on the current archive; does not authorize
prospective surrogate deployment without matched starting-policy (`pi0`)
outcomes and an independent post-freeze validation study.
